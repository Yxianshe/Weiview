"""Physical-plane Surface cuts: preview, caller-owned sparse draft, scene apply."""
from copy import deepcopy
from threading import Event

import numpy as np
import vtk
from PyQt5 import QtCore, QtWidgets

from weiview.analysis import analysis
from weiview.rendering.rendering import VolumeView, color_instances
from weiview.measurements.statistics_model import StatisticsModel, StatisticsProxy
from weiview.surfaces.surface_box import apply_surface_box_patch
from weiview.app.widgets import ParameterNumber, note
from weiview.app.theme import TOKENS, theme_events


class _CutStatisticsModel(StatisticsModel):
    _names = dict(id='实例 ID', source_id='原实例 ID', label='标签', side='半空间',
                  voxel_count='体素数', physical_volume='物理体积', x='中心 X', y='中心 Y', z='中心 Z')

    def headerData(self, section, orientation, role=QtCore.Qt.DisplayRole):
        if orientation == QtCore.Qt.Horizontal and 0 <= section < len(self.columns):
            key = self.columns[section]
            if role == QtCore.Qt.DisplayRole: return self._names.get(key, key)
            if role == QtCore.Qt.ToolTipRole: return key
        return super().headerData(section, orientation, role)


class SurfaceCutDialog(QtWidgets.QDialog):
    def __init__(self, host, obj, ids):
        super().__init__(host)
        from weiview.surfaces.surface_cut_interaction import SurfaceCutInteraction
        self.host, self.obj = host, obj
        self.dataset = host.dataset; self.data_source = self.dataset.data
        self.base_result = obj['result']; self.frame = obj['frame']; self.channel = obj['channel']
        self.spacing = tuple(self.dataset.spacing); self.unit = self.dataset.unit
        self.volume = self.dataset.volume(self.frame, self.channel)
        self.labels = self.base_result['labels'].copy()
        self.maximum = max(int(self.labels.max(initial=0)), int(obj['params'].get('surface_box_max_id', 0)),
                           int(obj['params'].get('surface_cut_max_id', 0)))
        self.label_names = {int(r['id']):r.get('label', '') for r in self.base_result['rows']}
        self.changes = 0; self.history = []; self.operations = []
        self.patch = None; self._context = None; self._generation = 0; self._revision = 0
        self._closed = False; self.running = False; self.cancel_event = Event()
        self.setWindowTitle('三维交互切割 · '+obj['name'])
        self.setWindowModality(QtCore.Qt.WindowModal); self.resize(1150, 770); self.setMinimumSize(740, 540)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(note(f'T {self.frame+1} · 通道 {self.channel+1} · {self.unit}。Shift+左键拖切割线；普通左键旋转、滚轮缩放。原始图像不改写。'))
        split = QtWidgets.QSplitter(); layout.addWidget(split, 1)
        left = QtWidgets.QWidget(); ll = QtWidgets.QVBoxLayout(left); ll.setContentsMargins(0, 0, 0, 0)
        self.view = VolumeView(); ll.addWidget(self.view, 1); split.addWidget(left)
        self._plane_box = vtk.vtkCubeSource(); self._plane_box.SetOutputPointsPrecision(vtk.vtkAlgorithm.DOUBLE_PRECISION)
        self._physical_plane = vtk.vtkPlane(); self._plane_cutter = vtk.vtkCutter()
        self._plane_cutter.SetInputConnection(self._plane_box.GetOutputPort()); self._plane_cutter.SetCutFunction(self._physical_plane)
        self._plane_edges = vtk.vtkCleanPolyData(); self._plane_edges.SetInputConnection(self._plane_cutter.GetOutputPort())
        self._plane_cap = vtk.vtkContourTriangulator(); self._plane_cap.SetInputConnection(self._plane_edges.GetOutputPort())
        plane_mapper = vtk.vtkPolyDataMapper(); plane_mapper.SetInputConnection(self._plane_cap.GetOutputPort())
        self.plane_actor = vtk.vtkActor(); self.plane_actor.SetMapper(plane_mapper); self.plane_actor.PickableOff()
        self.plane_actor.GetProperty().SetOpacity(.14); self.plane_actor.GetProperty().LightingOff()
        self.view.renderer.AddActor(self.plane_actor)
        self._plane_boundary = vtk.vtkFeatureEdges(); self._plane_boundary.SetInputConnection(self._plane_cap.GetOutputPort())
        self._plane_boundary.BoundaryEdgesOn(); self._plane_boundary.FeatureEdgesOff()
        self._plane_boundary.ManifoldEdgesOff(); self._plane_boundary.NonManifoldEdgesOff(); self._plane_boundary.ColoringOff()
        border_mapper = vtk.vtkPolyDataMapper(); border_mapper.SetInputConnection(self._plane_boundary.GetOutputPort()); border_mapper.ScalarVisibilityOff()
        self.plane_border = vtk.vtkActor(); self.plane_border.SetMapper(border_mapper); self.plane_border.PickableOff()
        self.plane_border.GetProperty().LightingOff(); self.plane_border.GetProperty().SetLineWidth(2)
        self.view.renderer.AddActor(self.plane_border)
        self.interaction = SurfaceCutInteraction(self.view)
        bar = QtWidgets.QHBoxLayout(); ll.addLayout(bar)
        self.fit_button = QtWidgets.QPushButton('适应视图'); self.fit_button.clicked.connect(lambda:self.view.fit(True)); bar.addWidget(self.fit_button)
        self.orientation = QtWidgets.QComboBox()
        for title, value in [('当前视角', None), ('正视 XY', 'XY'), ('正视 XZ', 'XZ'), ('正视 YZ', 'YZ')]: self.orientation.addItem(title, value)
        self.orientation.currentIndexChanged.connect(self.orient); bar.addWidget(self.orientation)
        self.parallel = QtWidgets.QCheckBox('正交相机'); self.parallel.setChecked(True)
        self.parallel.toggled.connect(self.view.set_parallel); bar.addWidget(self.parallel)
        self.raw_visible = QtWidgets.QCheckBox('原始体数据'); self.raw_visible.toggled.connect(self.toggle_raw); bar.addWidget(self.raw_visible)
        body = QtWidgets.QWidget(); form = QtWidgets.QVBoxLayout(body)
        group = QtWidgets.QGroupBox('01  选择要切割的实例'); gl = QtWidgets.QVBoxLayout(group)
        self.ids = QtWidgets.QLineEdit(', '.join(map(str, ids))); self.ids.setPlaceholderText('实例 ID，以逗号分隔；也可多选下方统计行')
        gl.addWidget(self.ids); form.addWidget(group)
        group = QtWidgets.QGroupBox('02  切割平面 · 物理 XYZ'); gl = QtWidgets.QVBoxLayout(group)
        gl.addWidget(note('拖线固定一个物理平面；之后旋转相机不会改变该平面。点为物理坐标，法向为方向。'))
        grid = QtWidgets.QGridLayout(); gl.addLayout(grid)
        for col, axis in enumerate(('X', 'Y', 'Z'), 1): grid.addWidget(QtWidgets.QLabel(axis), 0, col)
        center = (np.asarray(self.labels.shape[::-1])-1)*np.asarray(self.spacing)/2
        self.point_fields = [ParameterNumber(float(v)) for v in center]
        self.normal_fields = [ParameterNumber(v) for v in (1., 0., 0.)]
        for row, (title, fields) in enumerate([('平面点', self.point_fields), ('法向', self.normal_fields)], 1):
            grid.addWidget(QtWidgets.QLabel(title), row, 0)
            for col, field in enumerate(fields, 1):
                field.setMinimumWidth(0); field.setAccessibleName(title+' '+('XYZ'[col-1])); grid.addWidget(field, row, col)
                field.textChanged.connect(self.invalidate_preview)
        row = QtWidgets.QHBoxLayout(); gl.addLayout(row); row.addWidget(QtWidgets.QLabel('三维邻接'))
        self.connectivity = QtWidgets.QComboBox()
        for n in (6, 18, 26): self.connectivity.addItem(str(n), n)
        self.connectivity.setCurrentIndex(self.connectivity.findData(26))
        self.connectivity.setToolTip('默认26邻接，与表面分割一致；6/18邻接会拆开部分对角接触，可能产生更多碎片。')
        row.addWidget(self.connectivity)
        self.plane_visible = QtWidgets.QCheckBox('显示物理切割平面'); self.plane_visible.setChecked(True)
        self.plane_visible.toggled.connect(self.refresh_plane); gl.addWidget(self.plane_visible); form.addWidget(group)
        self.preview_button = QtWidgets.QPushButton('预览切割'); self.preview_button.setProperty('primary', True)
        self.preview_button.clicked.connect(self.preview_cut); form.addWidget(self.preview_button)
        self.commit_button = QtWidgets.QPushButton('切割表面 · 加入草稿'); self.commit_button.clicked.connect(self.commit_cut); form.addWidget(self.commit_button)
        self.summary = note('先选择实例和切割线，再预览。尚未改变草稿或场景。'); form.addWidget(self.summary)
        self.tabs = QtWidgets.QTabWidget(); form.addWidget(self.tabs)
        self.source_table, self.source_model, self.source_proxy = self.make_table()
        self.table, self.model, self.proxy = self.make_table()
        self.tabs.addTab(self.source_table, '草稿实例'); self.tabs.addTab(self.table, '切割报告')
        self.tabs.setMinimumHeight(200)
        form.addWidget(note('切割保留全部前景体素；最大部分保留原 ID，其余分配新 ID。分割面上的体素归正半空间。新部分继承原自定义标签。'))
        form.addStretch()
        self.scroll = QtWidgets.QScrollArea(); self.scroll.setWidgetResizable(True); self.scroll.setWidget(body)
        self.scroll.setMinimumWidth(310); split.addWidget(self.scroll); split.setSizes([760, 365])
        footer = QtWidgets.QHBoxLayout(); layout.addLayout(footer)
        self.status = QtWidgets.QLabel('草稿尚未修改'); self.status.setWordWrap(True)
        self.status.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred); footer.addWidget(self.status, 1)
        self.cancel_button = QtWidgets.QPushButton('取消任务'); self.cancel_button.clicked.connect(self.cancel_job); footer.addWidget(self.cancel_button)
        self.undo_button = QtWidgets.QPushButton('撤销一步'); self.undo_button.clicked.connect(self.undo); footer.addWidget(self.undo_button)
        self.apply_button = QtWidgets.QPushButton('应用到场景'); self.apply_button.clicked.connect(self.apply); footer.addWidget(self.apply_button)
        self.discard_button = QtWidgets.QPushButton('放弃并关闭'); self.discard_button.clicked.connect(self.reject); footer.addWidget(self.discard_button)
        self.ids.textChanged.connect(self.invalidate_preview); self.connectivity.currentIndexChanged.connect(self.invalidate_preview)
        self.source_table.selectionModel().selectionChanged.connect(self.ids_from_table)
        self.interaction.planeDrawn.connect(self.plane_drawn); self.finished.connect(self._finished)
        theme_events().changed.connect(self.refresh_plane)
        for button in self.findChildren(QtWidgets.QPushButton): button.setAutoDefault(False)
        self.refresh_source()
        state = {**host.channels[self.channel], 'visible':True, 'opacity':.3}
        self.view.set_data([self.volume], self.spacing, [state],unit=self.unit); self.view.set_parallel(True)
        self.toggle_raw(); self.refresh_view(self.labels); self.refresh_plane(); self.view.fit(True); self.set_task_enabled(True)
        from weiview.app.screen_layout import fit_dialog_size
        fit_dialog_size(self)

    def make_table(self):
        model = _CutStatisticsModel(self); proxy = StatisticsProxy(self); proxy.setSourceModel(model)
        table = QtWidgets.QTableView(); table.setModel(proxy); table.setSortingEnabled(True)
        table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows); table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        table.setAlternatingRowColors(True); table.horizontalHeader().setDefaultSectionSize(105)
        return table, model, proxy

    def source_valid(self):
        return (not self._closed and self.host.dataset is self.dataset and self.dataset.data is self.data_source
                and tuple(self.dataset.spacing) == self.spacing and self.dataset.unit == self.unit
                and any(o is self.obj for o in self.host.objects) and self.obj['result'] is self.base_result
                and self.obj['frame'] == self.frame and self.obj['channel'] == self.channel)

    def ready(self):
        if self._closed or self.host.busy or self.running: return False
        if not self.source_valid():
            self.status.setText('源数据或对象已改变，请关闭后重新打开切割窗口。'); return False
        return True

    def set_task_enabled(self, enabled):
        if self._closed: return
        idle = bool(enabled and not self.running and self.source_valid())
        for widget in (self.ids, self.connectivity, self.source_table, self.fit_button, self.orientation,
                       self.parallel, self.raw_visible, self.plane_visible, *self.point_fields, *self.normal_fields, self.view): widget.setEnabled(idle)
        self.interaction.set_active(idle)
        self.preview_button.setEnabled(idle)
        self.commit_button.setEnabled(idle and self.patch is not None and bool(len(self.patch['indices'])))
        self.undo_button.setEnabled(idle and bool(self.history)); self.apply_button.setEnabled(idle and self.changes > 0)
        self.cancel_button.setEnabled(self.running and not self.cancel_event.is_set())
        self.discard_button.setEnabled(bool(enabled and not self.running))

    def set_plane(self, origin, normal):
        if len(origin) != 3 or len(normal) != 3: raise ValueError('平面点和法向必须为XYZ三元组')
        values = tuple(float(v) for v in (*origin, *normal))
        if not np.isfinite(values).all() or not any(values[3:]): raise ValueError('平面点/法向必须有限，法向不能为零')
        for field, value in zip((*self.point_fields, *self.normal_fields), values):
            blocked = field.blockSignals(True); field.setValue(value); field.blockSignals(blocked)
        self.invalidate_preview()

    def plane_drawn(self, plane):
        if not self.ready(): return
        self.set_plane(plane['origin'], plane['normal'])
        self.status.setText('切割平面已固定；点击预览检查各部分，再加入草稿。')

    def parameters(self):
        ids = tuple(sorted(set(int(t.strip()) for t in self.ids.text().replace('，', ',').split(',') if t.strip())))
        available = {r['id'] for r in self.source_model._rows}
        if not ids or any(i <= 0 or i not in available for i in ids): raise ValueError('请选择当前草稿中存在的正整数实例 ID。')
        origin = tuple(f.value() for f in self.point_fields); normal = tuple(f.value() for f in self.normal_fields)
        if not np.isfinite((*origin, *normal)).all() or not any(normal): raise ValueError('平面点/法向必须有限，法向不能为零。')
        return dict(ids=ids, origin=origin, normal=normal, connectivity=self.connectivity.currentData())

    def invalidate_preview(self, *_):
        if self._closed: return
        had_preview = self.patch is not None
        self._revision += 1; self.patch = None; self._context = None
        self.model.set_rows([]); self.commit_button.setEnabled(False)
        self.summary.setText('参数已改变，请重新预览；尚未提交本次切割。')
        self.refresh_plane()
        if had_preview: self.refresh_view(self.labels)

    def preview_cut(self):
        if not self.ready(): return
        try: parameters = self.parameters()
        except (ValueError, TypeError, OverflowError) as exc: self.status.setText(str(exc)); return
        from weiview.surfaces.surface_cut import prepare_surface_cut
        labels = self.labels; generation = self._generation; revision = self._revision; maximum = self.maximum
        self.running = True; self.cancel_event = Event(); event = self.cancel_event; self.set_task_enabled(False)
        def work():
            try:
                patch = prepare_surface_cut(labels, **parameters, spacing=self.spacing, first_id=maximum+1, cancel=event.is_set)
                if event.is_set(): raise InterruptedError()
                preview = apply_surface_box_patch(labels, patch) if len(patch['indices']) else labels
                return patch, preview
            except InterruptedError: return None
        def done(payload):
            if self._closed: return
            if event.is_set() or payload is None:
                self.status.setText('已取消，草稿和场景未改变。'); return
            try: same_parameters = self.parameters() == parameters
            except (ValueError, TypeError, OverflowError): same_parameters = False
            if (not self.source_valid() or self.labels is not labels or self._generation != generation
                    or self._revision != revision or self.maximum != maximum or not same_parameters):
                self.status.setText('来源、草稿或参数已改变，迟到预览已丢弃。'); return
            self.patch, preview = payload
            self._context = (labels, generation, revision, maximum, parameters)
            self.model.set_rows(self.patch['rows']); self.tabs.setCurrentIndex(1)
            self.show_report_summary(self.patch['report'])
            self.refresh_view(preview); self.status.setText('预览完成；尚未加入草稿。')
        if not self.host.run_job('预览三维切割', work, done, on_finished=self.task_finished):
            self.task_finished()
            self.status.setText('当前任务尚未结束，稍后可重试。')

    def show_report_summary(self, report):
        ids = report['new_ids']
        summary = (', '.join(map(str, ids)) or '无') if len(ids) <= 6 else f'{ids[0]} … {ids[-1]}（{len(ids)}个，完整见报告）'
        self.summary.setText(f'分割 {len(report["split_ids"])} 个原实例；新增 ID：{summary}\n'
                             f'重新标记 {report["changed_voxels"]} 体素；前景体素完整保留。体积单位 {self.unit}³。')

    def task_finished(self):
        if self._closed: return
        self.running = False; self.set_task_enabled(not self.host.busy)

    def cancel_job(self):
        if not self.running: return
        self.cancel_event.set(); self.invalidate_preview(); self.cancel_button.setEnabled(False)
        self.status.setText('正在取消；计算结束后丢弃结果。')

    def commit_cut(self):
        if not self.ready() or self._context is None: return
        labels, generation, revision, maximum, parameters = self._context
        try: valid = self.parameters() == parameters
        except (ValueError, TypeError, OverflowError): valid = False
        if (self.labels is not labels or self._generation != generation or self._revision != revision
                or self.maximum != maximum or not valid):
            self.invalidate_preview(); self.status.setText('预览已失效，请重新预览。'); return
        patch = self.patch
        if not len(patch['indices']): return
        try: apply_surface_box_patch(self.labels, patch, inplace=True)
        except ValueError as exc: self.invalidate_preview(); self.status.setText(str(exc)); return
        record = dict(parameters=deepcopy(patch['parameters']), report=deepcopy(patch['report']))
        self.history.append(patch); del self.history[:-2]; self.operations.append(record)
        for piece in patch['rows']: self.label_names[int(piece['id'])] = self.label_names.get(int(piece['source_id']), '')
        self.maximum = max(self.maximum, int(patch['report']['max_assigned_id'] or 0))
        self._generation += 1; self.changes += 1; self.refresh_source(); self.invalidate_preview()
        self.set_task_enabled(True); self.status.setText(f'草稿已修改 {self.changes} 步；尚未应用到场景。')

    def undo(self):
        if not self.ready() or not self.history: return
        patch = self.history[-1]
        try: apply_surface_box_patch(self.labels, patch, reverse=True, inplace=True)
        except ValueError as exc: self.status.setText(str(exc)); return
        self.history.pop(); self.operations.pop(); self.changes -= 1; self._generation += 1
        had_preview = self.patch is not None
        self.refresh_source(); self.invalidate_preview()
        if not had_preview: self.refresh_view(self.labels)
        self.set_task_enabled(True)
        self.status.setText(f'草稿修改 {self.changes} 步；已分配 ID 不自动复用。')

    def apply(self):
        if not self.ready() or not self.changes: return
        labels = self.labels; names = dict(self.label_names)
        event = Event()
        def calculate():
            result = analysis.measure_labels(labels, self.volume, self.spacing, cancel=event.is_set)
            for row in result['rows']: row['label'] = names.get(int(row['id']), '')
            return result
        records = deepcopy([*self.obj['params'].get('surface_cut_edits', []), *self.operations])
        self.running = True; self.cancel_event = event; self.set_task_enabled(False)
        started = self.host.run_object_operation(self.obj, '应用三维交互切割', calculate,
            {'surface_cut_max_id':self.maximum, 'surface_cut_edits':records}, on_done=self.accept,
            on_discard=lambda:self.status.setText('已取消或来源改变，场景未采用切割结果。'),
            cancel_event=event, on_finished=self.task_finished)
        if not started:
            self.task_finished()
            self.status.setText('当前任务尚未结束，稍后可重试。')

    def refresh_source(self):
        ids, counts = np.unique(self.labels, return_counts=True)
        blocked = self.source_table.selectionModel().blockSignals(True)
        self.source_model.set_rows([dict(id=int(i), label=self.label_names.get(int(i), ''), voxel_count=int(n))
                                    for i, n in zip(ids, counts) if i])
        self.source_table.selectionModel().blockSignals(blocked)
        self._source_view_context = (self.labels, self._generation)

    def ids_from_table(self, *_):
        rows = self.source_table.selectionModel().selectedRows()
        if rows: self.ids.setText(', '.join(str(self.source_model.row_record(self.source_proxy.mapToSource(i).row())['id']) for i in rows))

    def refresh_view(self, labels):
        if self._closed: return
        camera = self.view.camera_state()
        self.view.clear_objects()
        source, generation = self._source_view_context
        rows = ([dict(id=row['id']) for row in self.source_model._rows]
                if labels is source and self._generation == generation
                else [dict(id=int(i)) for i in np.unique(labels) if i])
        actor = self.view.add_object('cut-draft', 'surface', dict(labels=labels, rows=rows), self.spacing, self.obj['color'])
        color_instances(actor, rows, 'id'); actor.GetProperty().SetOpacity(.9)
        self.view.restore_camera(camera)

    def refresh_plane(self, *_):
        if self._closed: return
        self.plane_actor.SetVisibility(False)
        self.plane_border.SetVisibility(False)
        try:
            origin = np.array([f.value() for f in self.point_fields], dtype=float)
            normal = np.array([f.value() for f in self.normal_fields], dtype=float)
            if not np.isfinite(origin).all() or not np.isfinite(normal).all() or not normal.any(): return
            normal /= np.max(np.abs(normal)); normal /= np.linalg.norm(normal)
            spacing = np.asarray(self.spacing); low = -spacing/2; high = (np.asarray(self.labels.shape[::-1])-.5)*spacing
            self._plane_box.SetBounds(*(float(value) for pair in zip(low, high) for value in pair))
            self._physical_plane.SetOrigin(*origin); self._physical_plane.SetNormal(*normal); self._plane_cap.Update()
            from PyQt5.QtGui import QColor
            color = QColor(TOKENS['science_interaction'])
            self.plane_actor.GetProperty().SetColor(color.redF(), color.greenF(), color.blueF())
            self.plane_border.GetProperty().SetColor(color.redF(), color.greenF(), color.blueF()); self._plane_boundary.Update()
            self.plane_actor.SetVisibility(self.plane_visible.isChecked() and self._plane_cap.GetOutput().GetNumberOfPolys() > 0)
            self.plane_border.SetVisibility(self.plane_actor.GetVisibility())
        except (ValueError, TypeError, OverflowError): return
        finally: self.view.request_render()

    def toggle_raw(self, *_):
        self.view.volume.SetVisibility(self.raw_visible.isChecked()); self.view.request_render()

    def orient(self, *_):
        plane = self.orientation.currentData()
        if plane: self.view.orient(plane)

    def _finished(self, *_):
        if self._closed: return
        self._closed = True; self.cancel_event.set(); self.interaction.set_active(False); self.view.close_renderer()

    def reject(self):
        if not self.running and not self.host.busy: super().reject()

    def closeEvent(self, event):
        if self.running or self.host.busy: event.ignore()
        else: super().closeEvent(event)
