"""Independent real-object preview; relation sampling affects display only."""
import math

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
from PyQt5 import QtCore, QtGui, QtWidgets

from weiview.rendering.rendering import VolumeView
from weiview.app.theme import TOKENS, theme_events


def _endpoints(rows):
    """Yield finite physical XYZ witnesses, including zero-distance contacts."""
    names = ('a_x', 'a_y', 'a_z', 'b_x', 'b_y', 'b_z')
    for row in rows:
        if row.get('target_id', row.get('id_b')) is None:
            continue
        try:
            distance = float(row.get('distance'))
            coordinates = tuple(float(row.get(name)) for name in names)
        except (TypeError, ValueError, OverflowError):
            continue
        if distance >= 0 and math.isfinite(distance) and all(map(math.isfinite, coordinates)):
            yield coordinates


class RelationPreview(QtWidgets.QWidget):
    """Owns its VolumeView and at most 5000 batched relation lines.

    Results are source snapshots: identity/array replacement invalidates the
    geometry cache. In-place edits require a new result mapping. displayed_links
    is the number of lines in the current actor, not an analysis count.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.displayed_links = 0
        self._eligible_links = 0
        self._link_actor = None
        self._closed = False
        self._source_keys = [None, None]
        self._source_results = (None, None)
        self._source_values = ((), ())
        self._source_count = 2
        self._layout = QtWidgets.QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(4)
        self.view = self._new_view()
        self._layout.addWidget(self.view, 1)
        self.status = QtWidgets.QLabel('请选择对象来源')
        self.status.setWordWrap(True)
        self.status.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self._layout.addWidget(self.status)
        self.setAccessibleName('对象关系三维预览')
        theme_events().changed.connect(self._apply_theme)
        self._apply_theme()

    def _new_view(self):
        view = VolumeView(self)
        view.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        view.vtk_widget.setToolTip('左键旋转，右键平移，滚轮缩放；仅操作本预览。')
        camera = view.renderer.GetActiveCamera()
        camera.SetPosition(1, -1, .8)
        camera.SetViewUp(0, 0, 1)
        return view

    def sizeHint(self):
        return QtCore.QSize(480, 320)

    def set_sources(self, kind_a, result_a, color_a, kind_b, result_b, color_b, spacing):
        self.set_source_list(((kind_a, result_a, color_a), (kind_b, result_b, color_b)), spacing)

    def set_source_list(self, sources, spacing):
        """Show two or three sources through the same cached scene owner."""
        sources = tuple(sources)
        if len(sources) not in (2, 3):
            raise ValueError('relation preview needs two or three sources')
        spacing = tuple(float(value) for value in spacing)
        if len(spacing) != 3 or not all(math.isfinite(value) and value > 0 for value in spacing):
            raise ValueError('spacing must contain three finite positive XYZ values')
        for kind, result, _ in sources:
            if result is not None and kind not in ('spots', 'surface', 'cells', 'filaments'):
                raise ValueError('Unsupported relation source kind: ' + str(kind))
        fields = ('points', 'radii', 'radii_xyz', 'labels', 'rows')
        graph_fields = ('edges', 'node_ids', 'edge_ids', 'segment_ids',
                        'node_component_ids', 'edge_types', 'node_degrees',
                        'branches', 'filament_meta')
        values = [tuple(result.get(name) if result is not None else None
                        for name in fields + (graph_fields if kind == 'filaments' else ()))
                  for kind, result, _ in sources]
        keys = [(kind, id(result), spacing, *(id(value) for value in source_values))
                for (kind, result, _), source_values in zip(sources, values)]
        if self._closed:
            old = self.view
            self._layout.removeWidget(old)
            old.hide()
            old.deleteLater()
            self.view = self._new_view()
            self._layout.insertWidget(0, self.view, 1)
            self._closed = False
            self._apply_theme()
        changed = len(sources) != self._source_count
        for name in tuple(self.view.objects):
            if name not in tuple('abc'[:len(sources)]):
                self._remove_source(name)
        self._source_keys = (self._source_keys + [None] * len(sources))[:len(sources)]
        self._source_count = len(sources)
        for index, (kind, result, color) in enumerate(sources):
            key = keys[index]
            name = 'abc'[index]
            invalid = key != self._source_keys[index]
            changed = changed or invalid
            actor = self.view.objects.get(name)
            shared = next(('abc'[j] for j in range(index)
                           if result is not None and keys[j] == key
                           and tuple(sources[j][2]) == tuple(color)), None)
            if shared is not None:
                if actor is not self.view.objects.get(shared):
                    self._remove_source(name)
                    if shared in self.view.objects:
                        self.view.objects[name] = self.view.objects[shared]
            elif invalid or (actor is not None and any(actor is self.view.objects.get('abc'[j]) for j in range(index))):
                self._remove_source(name)
                if result is not None:
                    point_source = kind in ('spots', 'filaments')
                    geometry = result['points'] if point_source else result['labels']
                    present = np.asarray(geometry).size > 0
                    if present and (point_source or np.any(geometry)):
                        self.view.add_object(name, kind, result, spacing, color)
            self._source_keys[index] = key
            actor = self.view.objects.get(name)
            if actor is not None:
                actor.GetProperty().SetColor(*color)
        self._source_results = tuple(result for _, result, _ in sources)
        # Keep every keyed object alive: replacing a field in the same result
        # mapping must not let Python recycle its old id into a false cache hit.
        self._source_values = values
        self.view.spacing = spacing
        if changed:
            self.clear_relations()
            self.fit()
        self._update_status()
        if self.isVisible() and not self.view.initialized:
            self.view.initialize()
        self.view.request_render()

    def _remove_source(self, name):
        actor = self.view.objects.pop(name, None)
        if actor is not None and not any(actor is other for other in self.view.objects.values()):
            self.view.renderer.RemoveActor(actor)
            self.view.request_render()

    def set_relations(self, rows):
        self.clear_relations()
        if self._closed:
            return
        # Two passes avoid retaining all endpoint arrays. Only references are
        # copied, so generators work too, and caller rows remain untouched.
        rows = tuple(rows)
        count = sum(1 for _ in _endpoints(rows))
        if not count:
            return
        selected = set(np.linspace(0, count - 1, min(count, 5000), dtype=np.int64))
        points = np.array([coordinates for index, coordinates in enumerate(_endpoints(rows))
                           if index in selected], dtype=np.float64).reshape(-1, 3)
        vtk_points = vtk.vtkPoints()
        vtk_points.SetData(numpy_to_vtk(points, deep=True))
        lines = vtk.vtkCellArray()
        offsets = np.arange(0, len(points) + 1, 2, dtype=np.int64)
        connections = np.arange(len(points), dtype=np.int64)
        lines.SetData(numpy_to_vtkIdTypeArray(offsets, deep=True),
                      numpy_to_vtkIdTypeArray(connections, deep=True))
        mesh = vtk.vtkPolyData()
        mesh.SetPoints(vtk_points)
        mesh.SetLines(lines)
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(mesh)
        mapper.ScalarVisibilityOff()
        self._link_actor = vtk.vtkActor()
        self._link_actor.SetMapper(mapper)
        self._link_actor.PickableOff()
        self._link_actor.UseBoundsOff()
        self._link_actor.GetProperty().LightingOff()
        self.view.renderer.AddActor(self._link_actor)
        self.displayed_links = len(selected)
        self._eligible_links = count
        self._apply_theme()
        self._update_status()
        self.view.request_render()

    def clear_relations(self):
        if self._link_actor is not None:
            self.view.renderer.RemoveActor(self._link_actor)
            self._link_actor = None
        self.displayed_links = 0
        self._eligible_links = 0
        self._update_status()
        if not self._closed:
            self.view.request_render()

    def _update_status(self):
        count = len(self.view.objects)
        self.status.setText(f'来源 {count}/{self._source_count} · 关系线 {self.displayed_links}' +
                            (f' / {self._eligible_links}（显示采样）'
                             if self._eligible_links > self.displayed_links else ''))
        self.status.setToolTip('关系线仅显示有限且距离非负的几何见证端点；最多均匀采样 5000 条，不改变统计。')

    def fit(self):
        if self._closed or not self.view.objects:
            return
        self.view.navigation.stop()
        bounds = np.array([actor.GetBounds() for actor in self.view.objects.values()])
        if not np.isfinite(bounds).all():
            return
        combined = np.empty(6)
        combined[::2] = bounds[:, ::2].min(axis=0)
        combined[1::2] = bounds[:, 1::2].max(axis=0)
        if np.any(combined[1::2] < combined[::2]):
            return
        self.view.fit_bounds(combined)

    def _apply_theme(self):
        if self._closed:
            return
        background = QtGui.QColor(TOKENS['image_well'])
        self.view.renderer.GradientBackgroundOff()
        self.view.renderer.SetBackground(background.redF(), background.greenF(), background.blueF())
        if self._link_actor is not None:
            color = QtGui.QColor(TOKENS['science_interaction'])
            self._link_actor.GetProperty().SetColor(color.redF(), color.greenF(), color.blueF())
            self._link_actor.GetProperty().SetLineWidth(2 * self.devicePixelRatioF())
        self.view.request_render()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # QVTK owns native framebuffer sizing; no camera fit or geometry rebuild.
        self._apply_theme()

    def event(self, event):
        if event.type() == getattr(QtCore.QEvent, 'ScreenChangeInternal', 216) and hasattr(self, 'view'):
            self._apply_theme()
        return super().event(event)

    def showEvent(self, event):
        super().showEvent(event)
        if not self._closed:
            self.view.initialize()
            self.view.request_render()

    def close_renderer(self):
        if self._closed:
            return
        self._closed = True
        # QVTK paint/timer callbacks render through the native interactor,
        # bypassing VolumeView.render_now's initialized guard. Disable both
        # routes before Finalize, including callbacks already in Qt's queue.
        self.view.initialized = False
        self.view.interactor.EnableRenderOff()
        self.view.interactor.Disable()
        self.view.vtk_widget.DestroyTimer(None, None)
        self.view.vtk_widget.setUpdatesEnabled(False)
        self.view.hide()
        self.view.close_renderer()
        self.clear_relations()
        for name in tuple(self.view.objects):
            self._remove_source(name)
        self._source_keys = [None, None]
        self._source_results = (None, None)
        self._source_values = ((), ())
        self._update_status()

    def closeEvent(self, event):
        self.close_renderer()
        super().closeEvent(event)
