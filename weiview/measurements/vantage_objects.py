"""Independent, bounded real-object views of canonical Vantage catalog rows.

Source snapshots own scientific geometry. Actor transforms and properties own
display mappings; neither operation writes into a result or a catalog row.
"""
import math
from numbers import Integral, Real

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from PyQt5 import QtCore, QtGui, QtWidgets

from weiview.rendering.rendering import VolumeView, make_spots, make_surface
from weiview.filaments.filament_rendering import make_graph_actor
from weiview.scene.graph_selection import GraphSelectionIndex
from weiview.tracking.tracking_graph import delete_observations, normalize_tracks
from weiview.tracking.tracking_rendering import make_tracks_actor
from weiview.app.theme import TOKENS, theme_events
from weiview.measurements.vantage_workflow import field_title


def _integer(value):
    return int(value) if isinstance(value, Integral) and not isinstance(value, (bool, np.bool_)) else None


def _number(value):
    if not isinstance(value, Real) or isinstance(value, (bool, np.bool_)):
        return None
    try:
        value = float(value)
    except OverflowError:
        return None
    return value if math.isfinite(value) else None


def _groups(values):
    """Index a source once, rather than scanning all nodes/cells per ID."""
    result = {}
    for index, value in enumerate(values):
        result.setdefault(int(value), []).append(index)
    return {key: np.asarray(indices, dtype=np.intp) for key, indices in result.items()}


def _extract(mesh, cells):
    selection = vtk.vtkExtractCells()
    selection.SetInputData(mesh)
    indices = vtk.vtkIdList()
    for index in cells:
        indices.InsertNextId(int(index))
    selection.SetCellList(indices)
    surface = vtk.vtkGeometryFilter()
    surface.SetInputConnection(selection.GetOutputPort())
    surface.Update()
    result = vtk.vtkPolyData()
    result.ShallowCopy(surface.GetOutput())
    return result


def _actor(mesh, identifier, dtype=None):
    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(mesh)
    mapper.ScalarVisibilityOff()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetLineWidth(2.)
    actor.GetProperty().SetPointSize(5.)
    # Numeric label IDs retain their dtype. Arbitrarily large row IDs remain
    # Python integers and decimal VTK strings, never float or vtkIdType casts.
    actor._instance_ids = (np.full(mesh.GetNumberOfCells(), identifier, dtype=dtype)
                           if dtype is not None else (identifier,))
    ids = vtk.vtkStringArray()
    ids.SetName('VantageId')
    for _ in range(mesh.GetNumberOfCells()):
        ids.InsertNextValue(str(identifier))
    mesh.GetCellData().AddArray(ids)
    return actor


class _SourceGeometry:
    """Retains identity witnesses so Python cannot recycle an array cache key."""

    FIELDS = ('points', 'radii', 'radii_xyz', 'labels', 'rows', 'edges', 'node_ids',
              'node_component_ids', 'edge_ids', 'edge_types', 'segment_ids',
              'filament_meta', 'track_meta', 'branches', 'node_degrees',
              'node_soma_ids', 'soma_labels', 'soma_ids', 'soma_points',
              'soma_radii', 'somas', 'soma_meta', 'seed_meta', 'spine_meta',
              'seed_points', 'seed_radii', 'seed_ids', 'seed_scores',
              'seed_manual', 'seed_labels', 'seed_predictions', 'seed_features',
              'spine_seed_points', 'spine_seed_radii', 'spine_seed_ids',
              'spine_seed_scores', 'spine_seed_manual', 'spine_seed_labels',
              'spine_seed_predictions', 'spine_seed_features',
              'spine_path_points', 'spine_path_offsets', 'spine_root_edge_ids',
              'spine_root_parameters', 'spine_lengths', 'spine_status')

    @classmethod
    def key(cls, obj):
        result = obj.get('result') or {}
        return (obj.get('kind'), tuple(obj.get('spacing', (1, 1, 1))), id(result),
                *(id(result.get(name)) for name in cls.FIELDS))

    def __init__(self, obj):
        self.result = obj.get('result') or {}
        self.refs = (self.result, *(self.result.get(name) for name in self.FIELDS))
        self.kind = obj.get('kind')
        self.spacing = tuple(float(v) for v in obj.get('spacing', (1, 1, 1)))
        if len(self.spacing) != 3 or not all(math.isfinite(v) and v > 0 for v in self.spacing):
            raise ValueError('来源 spacing 需要三个正有限数')
        self.entries = {}
        self.ids = {}
        self.graph = None
        self.axes = None
        self.selection = None
        self.level_positions = {}
        self.soma_values = self.soma_inverse = None
        self.label_values = self.label_inverse = None
        result = self.result
        if self.kind == 'spots':
            points = np.asarray(result['points'])
            radii = np.asarray(result['radii'])
            if points.shape != (len(result['rows']), 3) or radii.shape != (len(points),):
                raise ValueError('Spots 点、半径与行数不一致')
            if 'radii_xyz' in result:
                from weiview.spots.spot_geometry import axes_for_spots
                self.axes = axes_for_spots(result)
            self.ids = {int(r['id']): i for i, r in enumerate(result['rows'])}
        elif self.kind in ('surface', 'cells'):
            labels = np.asarray(result['labels'])
            if labels.ndim != 3 or labels.dtype.kind not in 'iu':
                raise ValueError('标签需要三维整数数组')
            # Only one full-volume indexing pass; IDs never enter float32 or
            # uint32. The bounded render batch uses dense uint32 local codes.
            values, inverse = np.unique(labels, return_inverse=True)
            self.label_values = values
            self.label_inverse = inverse.reshape(labels.shape)
            self.ids = {int(value): i for i, value in enumerate(values) if value > 0}
        elif self.kind == 'filaments':
            self.nodes = _groups(result['node_component_ids'])
            edges = np.asarray(result['edges'], dtype=np.intp).reshape(-1, 2)
            self.edges = _groups(np.asarray(result['node_component_ids'])[edges[:, 0]])
            self.ids = self.nodes
        elif self.kind == 'tracks':
            self.graph = result if 'track_meta' in result else normalize_tracks(result)
            if any(_integer(r.get('frame')) is None or r['frame'] < 0 for r in self.graph['rows']):
                raise ValueError('轨迹观察点缺少有效 T；请提供完整来源快照')
            self.observations = {int(r['id']): i for i, r in enumerate(self.graph['rows'])}
            self.track_nodes = _groups(r['track_id'] for r in self.graph['rows'])
            self.ids = self.observations
        else:
            raise ValueError('不支持的对象来源类型')

    def identity(self, row):
        identifier = _integer(row.get('_v_id', row.get('id')))
        level = row.get('_v_level', 'instance')
        if identifier is None:
            return None
        if self.kind == 'tracks':
            level = 'observation' if level == 'instance' else level
            ids = self.track_nodes if level == 'track' else self.observations
            return (level, identifier) if level in ('track', 'observation') and identifier in ids else None
        if self.kind == 'filaments':
            if level == 'filament':
                level = 'instance'
            if level in ('node', 'edge', 'branch', 'soma', 'seed', 'spine_head'):
                # Old component-only snapshots remain usable. Typed levels
                # require the canonical membership owner, never row-number IDs.
                if 'branches' not in self.result or 'rows' not in self.result:
                    return None
                return (level, identifier) if identifier in self._positions(level) else None
        return ('instance', identifier) if level == 'instance' and identifier in self.ids else None

    def _positions(self, level):
        if self.selection is None:
            self.selection = GraphSelectionIndex('filaments', self.result)
        if level not in self.level_positions:
            self.level_positions[level] = {value: i for i, value in
                                           enumerate(self.selection.level_ids(level))}
        return self.level_positions[level]

    def time(self, row, key):
        if self.kind == 'tracks':
            indices = self.track_nodes[key[1]] if key[0] == 'track' else [self.observations[key[1]]]
            return min(self.graph['rows'][i]['frame'] for i in indices)
        value = _integer(row.get('_v_frame'))
        return value if value is not None and value >= 0 else None

    def at_frame(self, row, key, frame):
        if frame is None:
            return True
        if self.kind == 'tracks' and key[0] == 'track':
            return any(self.graph['rows'][i]['frame'] == frame for i in self.track_nodes[key[1]])
        return self.time(row, key) == frame

    def ensure(self, keys):
        # Keep at most the current displayed batch; revisiting a different
        # sample can rebuild geometry, but recolor/resize/layout never does.
        keys = list(dict.fromkeys(('instance', identifier) if self.kind == 'filaments' and level == 'filament'
                                  else (level, identifier) for level, identifier in keys))
        self.entries = {key: value for key, value in self.entries.items() if key in keys}
        missing = [key for key in keys if key not in self.entries]
        if not missing:
            return
        if self.kind in ('surface', 'cells'):
            self._labels(missing)
        elif self.kind == 'tracks':
            self._tracks(missing)
        elif self.kind == 'filaments':
            self._filaments(missing)
        else:
            for key in missing:
                identifier = key[1]
                if self.kind == 'spots':
                    i = self.ids[identifier]
                    point = np.asarray(self.result['points'])[i:i+1]
                    radius = np.asarray(self.result['radii'])[i:i+1]
                    if not np.isfinite(point).all() or not np.isfinite(radius).all() or np.any(radius < 0):
                        continue
                    actor = make_spots(point, radius, (1, 1, 1), ids=[identifier],
                                       radii_xyz=self.axes[i:i+1] if self.axes is not None else None)
                self.entries[key] = actor

    def _graph_subset(self, nodes, edges):
        """Remap only selected source positions; source XYZ/radii stay physical."""
        indices = {int(n): i for i, n in enumerate(nodes)}
        subset = {name: np.asarray(self.result[name])[nodes]
                  for name in ('points', 'radii', 'node_ids')}
        subset.update({name: np.asarray(self.result[name])[edges]
                       for name in ('edge_ids', 'edge_types', 'segment_ids')})
        subset['edges'] = np.array([[indices[int(a)], indices[int(b)]]
            for a, b in np.asarray(self.result['edges'])[edges]], dtype=np.int64).reshape(-1, 2)
        return subset

    def _filaments(self, missing):
        for key in missing:
            level, identifier = key
            if level == 'instance':
                nodes = self.nodes[identifier]
                edges = self.edges.get(identifier, np.empty(0, dtype=np.intp))
            elif level in ('node', 'edge', 'branch'):
                node_positions, edge_positions = self._positions('node'), self._positions('edge')
                members = self.selection.members(level, [identifier])
                nodes = np.array(sorted(node_positions[n] for n in members['node_ids']), dtype=np.intp)
                edges = np.array(sorted(edge_positions[e] for e in members['edge_ids']), dtype=np.intp)
            else:
                continue
            owner = make_graph_actor(self._graph_subset(nodes, edges), (1, 1, 1),
                                     show_somas=False, show_seeds=False, show_spine_heads=False)
            self.entries[key] = _actor(owner.GetMapper().GetInput(), identifier)
        self._filament_accessories([key for key in missing if key[0] in ('soma', 'seed', 'spine_head')])

    def _filament_accessories(self, missing):
        if not missing:
            return
        empty = np.empty(0, dtype=np.intp)
        subset = self._graph_subset(empty, empty)
        originals = None
        for level, prefix in (('soma', 'soma'), ('seed', 'seed'), ('spine_head', 'spine_seed')):
            ids = [identifier for kind, identifier in missing if kind == level]
            if not ids:
                continue
            positions = self._positions(level)
            geometry = self.selection.accessory_geometry(level, ids)
            ids = geometry['ids']
            if level == 'soma':
                if 'soma_labels' not in self.result:
                    continue
                if self.soma_values is None:
                    self.soma_values, inverse = np.unique(self.result['soma_labels'], return_inverse=True)
                    self.soma_inverse = inverse.reshape(self.result['soma_labels'].shape)
                # One bounded batch remap, not a full-volume equality mask per
                # soma. Dense contours also avoid high uint32 scalar rounding.
                codes = np.zeros(len(self.soma_values), dtype=np.uint32)
                codes[np.searchsorted(self.soma_values, ids)] = np.arange(1, len(ids)+1, dtype=np.uint32)
                subset['soma_labels'] = codes[self.soma_inverse]
                subset['soma_ids'] = np.arange(1, len(ids)+1, dtype=np.int64)
                originals = np.array((0, *ids), dtype=np.int64)
                subset['filament_meta'] = self.result.get('filament_meta', {})
            else:
                subset[prefix+'_ids'] = np.asarray(ids, dtype=np.int64)
                selected = [positions[identifier] for identifier in ids]
                for field in ('scores', 'labels', 'predictions'):
                    subset[prefix+'_'+field] = np.asarray(self.result[prefix+'_'+field])[selected]
            subset[prefix+'_points'] = geometry['points']
            subset[prefix+'_radii'] = geometry['radii']
        owner = make_graph_actor(subset, (1, 1, 1), show_segments=False, show_spines=False)
        mesh = owner.GetMapper().GetInput()
        if originals is not None:
            for attributes in (mesh.GetPointData(), mesh.GetCellData()):
                values = vtk_to_numpy(attributes.GetArray('SomaId'))
                restored = numpy_to_vtk(originals[values], deep=True)
                restored.SetName('SomaId')
                attributes.AddArray(restored)
        for level, name in (('soma', 'SomaId'), ('seed', 'SeedId'), ('spine_head', 'SpineHeadId')):
            values = mesh.GetCellData().GetArray(name)
            if values is None:
                continue
            groups = _groups(vtk_to_numpy(values))
            for key in missing:
                if key[0] == level and key[1] in groups:
                    self.entries[key] = _actor(_extract(mesh, groups[key[1]]), key[1])

    def _labels(self, missing):
        # Dense codes avoid the existing surface owner's uint32 cast truncating
        # uint64 IDs. Background zero and touching boundaries survive this map.
        codes = np.zeros(len(self.label_values), dtype=np.uint32)
        originals = np.zeros(len(missing)+1, dtype=self.label_values.dtype)
        for code, key in enumerate(missing, 1):
            codes[self.ids[key[1]]] = code
            originals[code] = key[1]
        owner = make_surface(codes[self.label_inverse], self.spacing, (1, 1, 1))
        mesh = owner.GetMapper().GetInput()
        array = mesh.GetCellData().GetArray('BoundaryLabels')
        if array is None:
            return
        boundaries = vtk_to_numpy(array).copy()
        # Restore BOTH sides of the boundary in the original integer dtype.
        restored = numpy_to_vtk(originals[boundaries], deep=True)
        restored.SetName('BoundaryLabels')
        mesh.GetCellData().RemoveArray('BoundaryLabels')
        mesh.GetCellData().AddArray(restored)
        groups = {}
        for side in range(2):
            for code, indices in _groups(boundaries[:, side]).items():
                if code:
                    groups.setdefault(code, []).append(indices)
        for code, key in enumerate(missing, 1):
            if code in groups:
                cells = np.unique(np.concatenate(groups[code]))
                self.entries[key] = _actor(_extract(mesh, cells), key[1], self.label_values.dtype)

    def _tracks(self, missing):
        wanted = set()
        for level, identifier in missing:
            indices = self.track_nodes[identifier] if level == 'track' else [self.observations[identifier]]
            wanted.update(self.graph['rows'][i]['id'] for i in indices)
        # The graph owner retains original edges only: no link is invented
        # across a removed observation. Run it ONCE for this bounded batch.
        subset = delete_observations(self.graph, self.observations.keys() - wanted)
        original = {r['id']: r for r in self.graph['rows']}
        for r in subset['rows']:
            r.update(track_id=original[r['id']]['track_id'], lineage_id=original[r['id']]['lineage_id'])
        owner = make_tracks_actor(subset, (1, 1, 1), color_by='uniform')
        mesh = owner.GetMapper().GetInput()
        data = mesh.GetCellData()
        sources = data.GetAbstractArray('SourceObservationId')
        targets = data.GetAbstractArray('TargetObservationId')
        groups = {}
        for cell in range(mesh.GetNumberOfCells()):
            a, b = int(sources.GetValue(cell)), int(targets.GetValue(cell))
            if a == b:
                groups.setdefault(('observation', a), []).append(cell)
            tid = original[a]['track_id']
            if original[b]['track_id'] == tid:
                groups.setdefault(('track', tid), []).append(cell)
        for key in missing:
            if key in groups:
                self.entries[key] = _actor(_extract(mesh, groups[key]), key[1])


class VantageObjects(QtWidgets.QWidget):
    """Real geometry, maximum 128 displayed rows; full statistics stay with host.

    In-place scientific edits require a new result/array snapshot. Strong
    references pin every identity used by the source geometry cache.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.displayed_count = self.total_count = 0
        self.displayed_indices = ()
        self._source_geometry = {}
        self._closed = False
        self._layout = QtWidgets.QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(4)
        bar = QtWidgets.QWidget(self)
        bar_layout = QtWidgets.QHBoxLayout(bar)
        bar_layout.setContentsMargins(0, 0, 0, 0)
        self.title = QtWidgets.QLabel('真实对象')
        self.title.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.fit_button = QtWidgets.QToolButton()
        self.fit_button.setText('适应')
        self.fit_button.setToolTip('适应本预览的全部显示对象')
        self.fit_button.clicked.connect(self.fit)
        bar_layout.addWidget(self.title, 1)
        bar_layout.addWidget(self.fit_button)
        self._layout.addWidget(bar)
        self.view = self._new_view()
        self._layout.addWidget(self.view, 1)
        self.status = QtWidgets.QLabel('请选择对象来源')
        self.status.setWordWrap(True)
        self.status.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self._layout.addWidget(self.status)
        self.setAccessibleName('Vantage 真实对象预览')
        theme_events().changed.connect(self._apply_theme)
        self._apply_theme()

    def _new_view(self):
        view = VolumeView(self)
        view.setMinimumSize(100, 100)
        view.vtk_widget.setMinimumSize(100, 100)
        view.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        view.vtk_widget.setToolTip('左键旋转，右键平移，滚轮缩放；仅操作本预览。')
        camera = view.renderer.GetActiveCamera()
        camera.SetPosition(1, -1, .8)
        camera.SetViewUp(0, 0, 1)
        self._grid_view = False
        self._alternate_camera = dict(view.camera_state(), position=(0., 0., 1.),
                                      up=(0., 1., 0.), parallel=True)
        return view

    def sizeHint(self):
        return QtCore.QSize(480, 320)

    def _reopen(self):
        if self._closed:
            old = self.view
            self._layout.removeWidget(old)
            old.hide()
            old.deleteLater()
            self.view = self._new_view()
            self._layout.insertWidget(1, self.view, 1)
            self._closed = False
            self._apply_theme()

    def set_data(self, objects, rows, *, layout='xyz', color=None, size=None,
                 sort=None, frame=None, columns=6, x=None, y=None, z=None):
        """Set source snapshots + canonical rows; setters are signal-silent.

        XYZ uses physical geometry; gallery uses a grid; time uses actual
        zero-based T intervals (labels show T+1); scatter centers real geometry
        at finite row fields x/y/z (default names 'x', 'y', 'z').
        """
        if layout not in ('xyz', 'gallery', 'time', 'scatter'):
            raise ValueError('layout must be xyz, gallery, time or scatter')
        if _integer(columns) is None or columns < 1:
            raise ValueError('columns must be a positive integer')
        if frame is not None and (_integer(frame) is None or frame < 0):
            raise ValueError('frame must be None or a nonnegative integer')
        self._reopen()
        self.view.navigation.stop()
        self.view.clear_objects()
        objects, rows = tuple(objects), tuple(rows)
        self.total_count = len(rows)
        self.displayed_count = 0
        self.displayed_indices = ()
        caches, active = {}, {}
        errors = set()
        for i, obj in enumerate(objects):
            try:
                key = _SourceGeometry.key(obj)
                cache = active.get(key) or self._source_geometry.get(key)
                if cache is None:
                    cache = _SourceGeometry(obj)
                caches[i] = cache
                active[key] = cache
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                errors.add(str(exc))
        self._source_geometry = active
        fields = (x or 'x', y or 'y', z or 'z')
        candidates, seen = [], set()
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            src = _integer(row.get('_v_source'))
            cache = caches.get(src)
            key = cache.identity(row) if cache else None
            if key is None or (src, key) in seen or not cache.at_frame(row, key, frame):
                continue
            t = cache.time(row, key)
            coordinates = tuple(_number(row.get(field)) for field in fields)
            if layout == 'time' and t is None:
                continue
            if layout == 'scatter' and None in coordinates:
                continue
            seen.add((src, key))
            candidates.append((i, src, key, t, coordinates))
        if sort:
            candidates.sort(key=lambda item: (_number(rows[item[0]].get(sort)) is None,
                                              _number(rows[item[0]].get(sort)) or 0.))
        eligible = len(candidates)
        selected = [candidates[i] for i in np.linspace(0, eligible-1, min(eligible, 128), dtype=np.intp)]
        requested = {}
        for _, src, key, _, _ in selected:
            requested.setdefault(caches[src], set()).add(key)
        for cache in active.values():
            try:
                cache.ensure(sorted(requested.get(cache, ())))
            except (KeyError, TypeError, ValueError, IndexError, OverflowError) as exc:
                errors.add(str(exc))
        prepared = []
        scales, color_values = self._mapping(rows, size), self._mapping(rows, color)
        cmap = None
        if color:
            from matplotlib import colormaps
            cmap = colormaps['viridis']
        for item in selected:
            i, src, key, t, coordinates = item
            raw = caches[src].entries.get(key)
            if raw is None:
                continue
            actor = vtk.vtkActor()
            actor.SetMapper(raw.GetMapper())
            actor.GetProperty().DeepCopy(raw.GetProperty())
            actor._instance_ids = raw._instance_ids
            bounds = np.asarray(raw.GetBounds()).reshape(3, 2)
            if not np.isfinite(bounds).all() or np.any(bounds[:, 1] < bounds[:, 0]):
                continue
            center = bounds.mean(axis=1)
            scale = .5 + 1.5*scales[i] if size and scales[i] is not None else 1.
            actor.SetOrigin(*center)
            actor.SetScale(scale)
            # Keep logical pixel size separate from DPI so a resize/theme
            # refresh preserves the data mapping without multiplying twice.
            actor._vantage_point_size=raw.GetProperty().GetPointSize()*(scale if size and raw.GetMapper().GetInput().GetNumberOfVerts() else 1.)
            actor.GetProperty().SetPointSize(actor._vantage_point_size*self.devicePixelRatioF())
            actor.GetProperty().SetLineWidth(2*self.devicePixelRatioF())
            rgb = objects[src].get('color', (.3, .8, .65))
            if color:
                rgb = cmap(color_values[i])[:3] if color_values[i] is not None else (.59, .59, .59)
            actor.GetProperty().SetColor(*rgb)
            prepared.append((item, actor, center, (bounds[:, 1]-bounds[:, 0])*scale))
        pitch = max((float(np.max(p[3])) for p in prepared), default=1.) * 1.3
        pitch = max(pitch, 1e-6)
        time_counts = {}
        for j, (item, actor, center, _) in enumerate(prepared):
            i, src, key, t, coordinates = item
            if layout == 'scatter':
                actor.SetPosition(*(np.asarray(coordinates)-center))
            elif layout == 'gallery':
                actor.SetPosition(*(np.array([(j % columns)*pitch, -(j // columns)*pitch, 0.])-center))
            elif layout == 'time':
                lane = time_counts.get(t, 0)
                time_counts[t] = lane+1
                actor.SetPosition(*(np.array([t*pitch, -lane*pitch, 0.])-center))
            self.view.objects[i] = actor
            self.view.renderer.AddActor(actor)
        self.displayed_indices = tuple(p[0][0] for p in prepared)
        self.displayed_count = len(prepared)
        names = dict(xyz='原位 XYZ', gallery='实例画廊', time='时间排列', scatter='统计散点')
        title = names[layout]
        kinds = {row.get('_v_kind') for row in rows if isinstance(row, dict)}
        if layout == 'scatter':
            title += ' · ' + ' / '.join(field_title(key, kinds) for key in fields)
        if layout == 'time':
            title += ' · T+1（保留实际间隔）'
        self.title.setText(title)
        self.title.setToolTip(title)
        skipped = self.total_count-eligible
        message = f'显示 {self.displayed_count} / {self.total_count}'
        if eligible > 128:
            message += ' · 上限 128（仅显示采样）'
        if skipped or eligible > self.displayed_count and eligible <= 128:
            message += ' · 已筛选或缺少几何/坐标'
        if not self.total_count:
            message += ' · 请选择对象来源'
        if color or size:
            message += ' · ' + '，'.join(f'{label} {field_title(key, kinds)}'
                                            for label, key in (('颜色', color), ('大小', size)) if key)
        self.status.setText(message)
        details = ['完整统计由主流程保留；显示变换不改原数据。',
                   '颜色：viridis 全输入有限值范围；缺失灰色。大小：0.5–2 倍；缺失原尺寸。']
        if errors:
            details.extend(sorted(errors))
        self.status.setToolTip('\n'.join(details))
        self.fit_button.setEnabled(bool(prepared))
        # 排列视图首次正对网格，随后保留两组视图各自的旋转和投影方式。
        grid_view = layout in ('gallery', 'time')
        if grid_view != self._grid_view:
            previous = self.view.camera_state()
            self.view.restore_camera(self._alternate_camera)
            self._alternate_camera = previous
            self._grid_view = grid_view
        self.fit()
        if self.isVisible() and not self.view.initialized:
            self.view.initialize()
        self.view.request_render()

    @staticmethod
    def _mapping(rows, field):
        values = [_number(row.get(field)) if field and isinstance(row, dict) else None for row in rows]
        finite = [v for v in values if v is not None]
        if not finite:
            return values
        lo, hi = min(finite), max(finite)
        # Divide before subtracting to avoid overflow for opposite-sign values.
        span = max(abs(lo), abs(hi), 1.)
        low, high = lo/span, hi/span
        return [None if v is None else ((v/span-low)/(high-low) if high > low else .5) for v in values]

    def clear(self):
        if not self._closed:
            self.view.clear_objects()
        self._source_geometry.clear()
        self.displayed_count = self.total_count = 0
        self.displayed_indices = ()
        self.status.setText('显示 0 / 0 · 请选择对象来源')
        self.status.setToolTip('')
        self.fit_button.setEnabled(False)

    def fit(self):
        if self._closed or not self.view.objects:
            return
        self.view.navigation.stop()
        bounds = np.asarray([actor.GetBounds() for actor in self.view.objects.values()])
        combined = np.empty(6)
        combined[::2] = bounds[:, ::2].min(axis=0)
        combined[1::2] = bounds[:, 1::2].max(axis=0)
        self.view.fit_bounds(combined)

    def _apply_theme(self):
        if self._closed:
            return
        background = QtGui.QColor(TOKENS['image_well'])
        self.view.renderer.GradientBackgroundOff()
        self.view.renderer.SetBackground(background.redF(), background.greenF(), background.blueF())
        for actor in self.view.objects.values():
            actor.GetProperty().SetLineWidth(2*self.devicePixelRatioF())
            actor.GetProperty().SetPointSize(actor._vantage_point_size*self.devicePixelRatioF())
        self.view.request_render()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._apply_theme()

    def showEvent(self, event):
        super().showEvent(event)
        if not self._closed:
            self.view.initialize()
            self.view.request_render()

    def close_renderer(self):
        if self._closed:
            return
        # QVTK paint/timers can bypass VolumeView's initialized guard. Disable
        # their native route before Finalize, including already queued events.
        self._closed = True
        self.view.initialized = False
        self.view.interactor.EnableRenderOff()
        self.view.interactor.Disable()
        self.view.vtk_widget.DestroyTimer(None, None)
        self.view.vtk_widget.setUpdatesEnabled(False)
        self.view.hide()
        self.view.close_renderer()
        for actor in self.view.objects.values():
            self.view.renderer.RemoveActor(actor)
        self.view.objects.clear()
        self.clear()

    def closeEvent(self, event):
        self.close_renderer()
        super().closeEvent(event)
