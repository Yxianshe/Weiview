"""Linked, source-bound host for tracked surface contact episodes."""
import copy
import threading
from datetime import datetime
from uuid import uuid4

from weiview.app import save_paths
from weiview.colocalization.analysis_dialog_job import run_analysis_dialog_job
from PyQt5 import QtCore, QtWidgets

from weiview.colocalization import contact_workflow as workflow
from weiview.colocalization.relation_dialog import choices, RelationTable
from weiview.colocalization.relation_workflow import object_context, record_source
from weiview.colocalization.relation_preview import RelationPreview
from weiview.app.screen_layout import fit_dialog_size
from weiview.measurements.statistics_model import StatisticsProxy
from weiview.tracking.track_timeline import TrackTimeline
from weiview.app.widgets import heading, note, ParameterNumber, NoWheelEdits


class FrameSources(QtWidgets.QListWidget):
    """Explicit scene selections; names are display text, never grouping keys."""
    def __init__(self, objects):
        super().__init__()
        self.setMaximumHeight(136); self.setMinimumHeight(90)
        for obj in objects:
            item = QtWidgets.QListWidgetItem(f'T{obj["frame"]+1} · C{obj["channel"]+1} · {obj["name"]}')
            item.setData(QtCore.Qt.UserRole, obj['id']); item.setToolTip(item.text())
            item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
            item.setCheckState(QtCore.Qt.Unchecked); self.addItem(item)

    def selected_ids(self):
        return [self.item(i).data(QtCore.Qt.UserRole) for i in range(self.count())
                if self.item(i).checkState() == QtCore.Qt.Checked]

    def set_ids(self, identities):
        identities = set(identities)
        for i in range(self.count()):
            item = self.item(i)
            item.setCheckState(QtCore.Qt.Checked if item.data(QtCore.Qt.UserRole) in identities else QtCore.Qt.Unchecked)


class ContactTable(RelationTable):
    names = dict(RelationTable.names, id='ID', track_id='轨迹 ID', label_id='表面 ID',
                 frame='帧索引（从 0 起）', observation_id='观察 ID', within_contact='接触',
                 overlap_fraction='A 重叠比例', accepted='达到最少样本数', sample_count='接触样本数',
                 start_frame='起始帧索引', end_frame='结束帧索引', sampled_duration='采样支持时长',
                 elapsed_duration='首末跨度', left_censored='左侧截尾', right_censored='右侧截尾',
                 known_samples='已知样本数', unknown_samples='未知样本数', missing_frames='缺失帧数',
                 contact_samples='接触样本数', contact_percent='已知样本接触比例 %',
                 accepted_event_count='达标事件数', event_count='全部事件数', max_event_duration='最长达标支持时长')

    def data(self, index, role=QtCore.Qt.DisplayRole):
        if index.isValid() and role == QtCore.Qt.DisplayRole and self.columns[index.column()] in (
                'within_contact', 'accepted', 'left_censored', 'right_censored'):
            value = super().data(index, QtCore.Qt.UserRole)
            return '未知' if value is None else '是' if value else '否'
        return super().data(index, role)


class ContactAnalysisDialog(QtWidgets.QDialog):
    def __init__(self, host, record=None):
        super().__init__(host)
        self.host = host; self.dataset = host.dataset
        self.result = self.record = self.binding = self.context = None
        self.loading = True; self.populating = False
        self.running = self.closed = self.close_after = self.saved = False
        self.revision = 0; self.cancel_event = threading.Event(); self.selected_observations = set()
        self._contact_index=None;self._frame_sources={'a':{},'b':{}}
        self._wheel_guard=NoWheelEdits(self)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose); self.setWindowModality(QtCore.Qt.WindowModal)
        self.setWindowTitle('表面时序关系'); self.resize(1250, 860); self.setMinimumSize(800, 550)
        outer = QtWidgets.QVBoxLayout(self)
        outer.addWidget(heading('表面接触事件 · 选择逐帧来源 → 检查时序 → 创建轨迹副本'))
        outer.addWidget(note('A 为被追踪表面，B 为目标表面并集。按实际标签测量；缺帧会断开事件，不插值。'))
        split = QtWidgets.QSplitter(); split.setChildrenCollapsible(False); outer.addWidget(split, 1)
        self.controls = QtWidgets.QWidget(); left = QtWidgets.QVBoxLayout(self.controls); left.setContentsMargins(2, 0, 8, 2)
        self.scroll = QtWidgets.QScrollArea(); self.scroll.setWidgetResizable(True)
        self.scroll.setMinimumWidth(285); self.scroll.setMaximumWidth(370); self.scroll.setWidget(self.controls); split.addWidget(self.scroll)
        group = QtWidgets.QGroupBox('01 · 逐帧标签来源'); form = QtWidgets.QVBoxLayout(group); left.addWidget(group)
        objects = [o for o in host.objects if o.get('kind') in ('surface', 'cells') and 'labels' in o.get('result', {}) and o.get('frame', -1) >= 0]
        self.source_a = FrameSources(objects); self.source_b = FrameSources(objects)
        channels = [('选择通道…', None)]+[(f'C{i+1} · {name}', i) for i, name in enumerate(self.dataset.channel_names)]
        self.channel_a = choices(channels); self.channel_b = choices(channels)
        for side, source, channel in [('A · 被追踪表面', self.source_a, self.channel_a), ('B · 目标表面', self.source_b, self.channel_b)]:
            form.addWidget(QtWidgets.QLabel(side)); row = QtWidgets.QHBoxLayout(); row.addWidget(channel)
            button = QtWidgets.QPushButton('选中该通道'); row.addWidget(button); form.addLayout(row); form.addWidget(source)
            button.clicked.connect(lambda _=False, s=source, c=channel: s.set_ids([o['id'] for o in objects if o['channel'] == c.currentData()]))
        form.addWidget(note('每组每个分析帧恰好一个对象。可同通道，但 A/B 必须是不同的场景对象。'))
        self.history = choices([('当前来源设置', None)]+[(r.get('title', '接触事件'), i) for i, r in enumerate(host.contact_records)])
        form.addWidget(self.history)
        group = QtWidgets.QGroupBox('02 · A 的身份与分析范围'); form = QtWidgets.QFormLayout(group); left.addWidget(group)
        form.setRowWrapPolicy(form.WrapLongRows)
        self.tracking = choices([('由 A 标签重叠追踪', 'auto'), ('使用已有标签轨迹', 'existing')]); form.addRow('身份关联', self.tracking)
        self.track_source = choices([(o['name'], o['id']) for o in host.objects if o['kind'] == 'tracks']); form.addRow('已有轨迹', self.track_source)
        self.track_min_overlap = ParameterNumber(.5)
        form.addRow('追踪最小重叠', self.track_min_overlap)
        self.allow_divisions = QtWidgets.QCheckBox('允许一分为二'); self.allow_divisions.setChecked(True); form.addRow(self.allow_divisions)
        self.all_frames = QtWidgets.QCheckBox('分析全部时间帧'); self.all_frames.setChecked(True); form.addRow(self.all_frames)
        self.start_frame = QtWidgets.QSpinBox(); self.end_frame = QtWidgets.QSpinBox()
        for field in (self.start_frame, self.end_frame): field.setRange(1, self.dataset.n_frames)
        self.end_frame.setValue(self.dataset.n_frames); form.addRow('起始 T（含）', self.start_frame); form.addRow('结束 T（含）', self.end_frame)
        group = QtWidgets.QGroupBox('03 · 空间与时间定义'); form = QtWidgets.QFormLayout(group); left.addWidget(group)
        form.setRowWrapPolicy(form.WrapLongRows)
        self.method = choices([('实体表面最近距离', 'distance'), ('A 与 B 并集体素重叠', 'overlap')]); form.addRow('接触定义', self.method)
        self.distance = QtWidgets.QLineEdit('1.0'); form.addRow('距离 ≤ '+str(self.dataset.unit), self.distance)
        self.overlap = ParameterNumber(0.); form.addRow('A 最小重叠比例', self.overlap)
        self.min_samples = QtWidgets.QSpinBox(); self.min_samples.setRange(1, 2147483647); form.addRow('最少连续接触样本', self.min_samples)
        self.time_unit = choices([('按帧计', 'frame'), ('秒 · s', 's'), ('毫秒 · ms', 'ms'), ('分钟 · min', 'min'), ('小时 · h', 'h')]); form.addRow('时间单位', self.time_unit)
        self.interval = QtWidgets.QLineEdit('1.0'); form.addRow('相邻帧采样间隔', self.interval)
        self.definition = note(''); form.addRow(self.definition)
        form.addRow(note('支持时长 = 样本数 × 间隔；首末跨度 =（末帧 − 首帧）× 间隔。窗边或未知邻帧标记截尾。'))
        self.include_unmatched = QtWidgets.QCheckBox('另创建无达标事件的完整轨迹副本'); left.addWidget(self.include_unmatched)
        row = QtWidgets.QHBoxLayout(); self.save_parameters_button = QtWidgets.QPushButton('保存参数…'); self.load_parameters_button = QtWidgets.QPushButton('载入参数…')
        row.addWidget(self.save_parameters_button); row.addWidget(self.load_parameters_button); left.addLayout(row); left.addStretch()
        right = QtWidgets.QWidget(); body = QtWidgets.QVBoxLayout(right); body.setContentsMargins(6, 0, 0, 0); split.addWidget(right)
        self.views = QtWidgets.QTabWidget(); body.addWidget(self.views, 1)
        tab = QtWidgets.QWidget(); layout = QtWidgets.QVBoxLayout(tab); layout.setContentsMargins(0, 4, 0, 0)
        row = QtWidgets.QHBoxLayout(); row.addWidget(QtWidgets.QLabel('预览时间'))
        self.frame_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal); self.frame_slider.setRange(0, self.dataset.n_frames-1); row.addWidget(self.frame_slider, 1)
        self.frame_label = QtWidgets.QLabel('T 1'); row.addWidget(self.frame_label)
        self.fit_button = QtWidgets.QPushButton('适应'); row.addWidget(self.fit_button); self.snapshot_button = QtWidgets.QPushButton('三维 PNG…'); row.addWidget(self.snapshot_button); layout.addLayout(row)
        self.preview_stack = QtWidgets.QStackedWidget(); self.placeholder = note('计算后显示当前时间帧的实际 A / B 表面；黄色为 A 的接触或所选观察。')
        self.placeholder.setAlignment(QtCore.Qt.AlignCenter); self.preview = RelationPreview()
        self.preview_stack.addWidget(self.placeholder); self.preview_stack.addWidget(self.preview)
        vertical = QtWidgets.QSplitter(QtCore.Qt.Vertical); vertical.setChildrenCollapsible(False); vertical.addWidget(self.preview_stack)
        self.timeline = TrackTimeline(); self.timeline.setMinimumHeight(100); vertical.addWidget(self.timeline); vertical.setSizes([460, 160]); layout.addWidget(vertical, 1)
        self.views.addTab(tab, '三维与时序'); self.models = []; self.proxies = []; self.tables = []
        for title in ('接触事件', '逐帧测量', '每轨迹汇总'):
            model = ContactTable(self); proxy = StatisticsProxy(self); proxy.setSourceModel(model)
            table = QtWidgets.QTableView(); table.setModel(proxy); table.setSortingEnabled(True); table.setAlternatingRowColors(True)
            table.setShowGrid(False); table.verticalHeader().hide(); table.setSelectionBehavior(table.SelectRows); table.setSelectionMode(table.ExtendedSelection)
            table.horizontalHeader().setDefaultSectionSize(126)
            self.models.append(model); self.proxies.append(proxy); self.tables.append(table); self.views.addTab(table, title)
            table.selectionModel().selectionChanged.connect(self.selection_changed)
        split.setSizes([325, 900]); split.setStretchFactor(1, 1)
        self.status = note('先选择完整逐帧来源。物理时间只使用这里明确填写的采样间隔。'); self.status.setMaximumHeight(60); outer.addWidget(self.status)
        row = QtWidgets.QHBoxLayout(); self.compute_button = QtWidgets.QPushButton('计算 / 更新事件'); self.compute_button.setProperty('role', 'run')
        self.cancel_button = QtWidgets.QPushButton('取消计算'); self.export_button = QtWidgets.QPushButton('导出完整统计…'); self.close_button = QtWidgets.QPushButton('关闭')
        for button in (self.compute_button, self.cancel_button, self.export_button): row.addWidget(button)
        row.addStretch(); row.addWidget(self.close_button); outer.addLayout(row)
        row = QtWidgets.QHBoxLayout(); self.copy_button = QtWidgets.QPushButton('创建达标完整轨迹副本'); self.copy_button.setProperty('role', 'primary')
        self.remember_button = QtWidgets.QPushButton('保存事件记录到工程'); row.addWidget(self.copy_button); row.addStretch(); row.addWidget(self.remember_button); outer.addLayout(row)
        for source in (self.source_a, self.source_b): source.itemChanged.connect(self.changed)
        for field in (self.tracking, self.track_source, self.method, self.time_unit): field.currentIndexChanged.connect(self.changed)
        for field in (self.distance, self.interval, self.track_min_overlap, self.overlap): field.textChanged.connect(self.changed)
        for field in (self.min_samples, self.start_frame, self.end_frame): field.valueChanged.connect(self.changed)
        for field in (self.all_frames, self.allow_divisions): field.toggled.connect(self.changed)
        self.history.currentIndexChanged.connect(self.history_changed); self.views.currentChanged.connect(self.selection_changed)
        self.frame_slider.valueChanged.connect(self.update_preview); self.timeline.observationPicked.connect(self.select_observation)
        self.compute_button.clicked.connect(self.compute); self.copy_button.clicked.connect(self.copy_selected); self.remember_button.clicked.connect(self.remember)
        self.export_button.clicked.connect(self.export_dialog); self.save_parameters_button.clicked.connect(self.save_parameters); self.load_parameters_button.clicked.connect(self.load_parameters)
        self.close_button.clicked.connect(self.reject); self.cancel_button.clicked.connect(lambda: self.cancel_event.set())
        self.fit_button.clicked.connect(self.preview.fit); self.snapshot_button.clicked.connect(self.snapshot)
        self._guard_controls()
        self.loading = False; self.changed()
        if record is not None: self.load_record(record)
        fit_dialog_size(self)

    def _guard_controls(self):
        for control in self.findChildren(QtWidgets.QWidget):
            if isinstance(control,(QtWidgets.QAbstractSpinBox,QtWidgets.QComboBox,QtWidgets.QSlider,QtWidgets.QLineEdit)):
                control.installEventFilter(self._wheel_guard);control.installEventFilter(self)
            elif isinstance(control,QtWidgets.QPushButton):control.installEventFilter(self)
            if isinstance(control,QtWidgets.QPushButton):control.setAutoDefault(False);control.setDefault(False)

    def eventFilter(self,obj,event):
        if event.type()==QtCore.QEvent.KeyPress and event.key() in (QtCore.Qt.Key_Return,QtCore.Qt.Key_Enter):
            event.accept();return True
        return super().eventFilter(obj,event)

    def keyPressEvent(self,event):
        if event.key() in (QtCore.Qt.Key_Return,QtCore.Qt.Key_Enter):event.accept();return
        super().keyPressEvent(event)

    def showEvent(self,event):
        super().showEvent(event);self._guard_controls()

    def message(self, text):
        self.status.setText(text); self.status.setToolTip(text)

    def parameters(self):
        try:
            distance = float(self.distance.text()) if self.method.currentData() == 'distance' else 0.
            interval = float(self.interval.text()) if self.time_unit.currentData() != 'frame' else 1.
            overlap=self.overlap.value() if self.method.currentData()=='overlap' else 0.
            track_overlap=self.track_min_overlap.value() if self.tracking.currentData()=='auto' else .5
        except ValueError: raise ValueError('距离、采样间隔和重叠比例须填写有限数值。') from None
        return workflow.validate_parameters(dict(method=self.method.currentData(), max_distance=distance,
            min_overlap_fraction=overlap, min_samples=self.min_samples.value(),
            start_frame=0 if self.all_frames.isChecked() else self.start_frame.value()-1,
            end_frame=None if self.all_frames.isChecked() else self.end_frame.value()-1,
            interval=interval, time_unit=self.time_unit.currentData(), tracking=self.tracking.currentData(),
            track_min_overlap=track_overlap, allow_divisions=self.allow_divisions.isChecked()))

    def sources(self):
        return workflow.resolve_sources(self.dataset, self.host.objects, self.source_a.selected_ids(),
            self.source_b.selected_ids(), self.parameters(), track_id=self.track_source.currentData())

    def capture_binding(self, a, b, track):
        objects = tuple(a)+tuple(b)+((track,) if track is not None else ())
        return dict(dataset=self.dataset, data=self.dataset.data, shape=tuple(self.dataset.shape), source=self.dataset.source,
            spacing=tuple(self.dataset.spacing), unit=self.dataset.unit, a=self.source_a.selected_ids(), b=self.source_b.selected_ids(),
            track=self.track_source.currentData() if track else None,
            objects=[(o, o['result'], object_context(o), tuple((k, o['result'].get(k)) for k in
                     ('labels', 'rows', 'points', 'edges', 'track_meta', 'lineage'))) for o in objects])

    def binding_valid(self, binding):
        if (not binding or self.closed or self.host.dataset is not binding['dataset'] or self.dataset is not binding['dataset']
                or self.dataset.data is not binding['data'] or tuple(self.dataset.shape) != binding['shape']
                or self.dataset.source != binding['source'] or tuple(self.dataset.spacing) != binding['spacing']
                or self.dataset.unit != binding['unit'] or self.source_a.selected_ids() != binding['a']
                or self.source_b.selected_ids() != binding['b']
                or binding['track'] is not None and self.track_source.currentData() != binding['track']): return False
        present={id(obj) for obj in self.host.objects}
        return all(id(o) in present and o['result'] is result
            and object_context(o) == context and all(result.get(k) is value for k, value in arrays)
            for o, result, context, arrays in binding['objects'])

    def parameters_match(self, parameters):
        try: return self.parameters() == parameters
        except (ValueError, TypeError): return False

    def current_result_valid(self, result, binding):
        return not self.closed and self.result is result and self.binding_valid(binding) and self.parameters_match(result['parameters'])

    def fresh(self):
        if self.result is None: return False
        if self.current_result_valid(self.result, self.binding): return True
        self.changed(); self.message('来源或参数已改变，请重新计算。'); return False

    def changed(self, *_):
        if self.loading or self.closed: return
        self.revision += 1; self.result = self.record = self.binding = self.context = None; self.saved = False
        self._contact_index=None;self._frame_sources={'a':{},'b':{}}
        self.loading = True; self.history.setCurrentIndex(0); self.loading = False; self.selected_observations.clear()
        self.populating = True
        for model in self.models: model.set_rows([])
        self.populating = False; self.timeline.set_graph(None); self.preview.clear_relations(); self.preview_stack.setCurrentWidget(self.placeholder)
        distance = self.method.currentData() == 'distance'; auto = self.tracking.currentData() == 'auto'
        self.distance.setEnabled(distance); self.overlap.setEnabled(not distance); self.track_source.setEnabled(not auto)
        self.track_min_overlap.setEnabled(auto); self.allow_divisions.setEnabled(auto)
        self.start_frame.setEnabled(not self.all_frames.isChecked()); self.end_frame.setEnabled(not self.all_frames.isChecked())
        self.interval.setEnabled(self.time_unit.currentData() != 'frame')
        self.definition.setText('闭体素实体间最短距离；相切或重叠为 0。阈值为 0 时允许相切。' if distance else
                               'A 与全部正标签 B 的重叠占比；须至少重叠一个体素。共享面不算重叠；不计算距离。')
        self.message('来源或科学参数已变化，请重新计算。'); self.set_task_enabled(not self.host.busy)

    def job(self,title,work,accepted,*,writes=False,valid=None):
        return run_analysis_dialog_job(self,title,work,accepted,writes=writes,valid=valid)

    @QtCore.pyqtSlot(object, result=bool)
    def _validate_write(self, check):
        return not self.closed and bool(check())

    def compute(self):
        try: a, b, track, _ = self.sources(); parameters = self.parameters()
        except (ValueError, TypeError) as exc: self.message(str(exc)); return
        binding = self.capture_binding(a, b, track)
        def accepted(result):
            result['context'].setdefault('analysis_uid', uuid4().hex)
            self.result = result; self.record = None; self.binding = binding; self.context = result['context']; self.saved = False
            self.show_rows(result); self.timeline.set_graph(result['graph']); self.preview_stack.setCurrentWidget(self.preview)
            self.update_preview(); self.preview.fit(); summary = result['summary']
            self.message(f'达标事件 {summary["accepted_event_count"]} / 全部 {summary["event_count"]} · 接触观测 {summary["contact_observations"]} · 时间单位 {parameters["time_unit"]} · 支持时长与首末跨度分别报告。')
        self.job('计算表面接触事件', lambda event: workflow.build_contacts(self.dataset, a, b, parameters, tracks=track, cancel=event.is_set), accepted,
                 valid=lambda: self.binding_valid(binding) and self.parameters_match(parameters))

    def show_rows(self, result):
        self._contact_index=None;self._frame_sources={'a':{},'b':{}}
        if self.result is result:
            from weiview.colocalization.contact_index import ContactIndex
            self._contact_index=ContactIndex(result['measurements'])
            by_uid={}
            for obj in self.host.objects:by_uid.setdefault(obj.get('scene_uid'),[]).append(obj)
            for side in ('a','b'):
                self._frame_sources[side]={saved['frame']:record_source(by_uid.get(saved.get('scene_uid'),()),saved)
                    for saved in result['context'][side]}
        self.populating = True
        for model, table, rows in zip(self.models, self.tables, (result['events'], result['measurements'], result['tracks'])):
            model.set_rows(rows)
            for i, key in enumerate(model.columns): table.setColumnHidden(i, key in ('a_x', 'a_y', 'a_z', 'b_x', 'b_y', 'b_z'))
        self.populating = False

    def update_preview(self, *_):
        frame = self.frame_slider.value(); self.frame_label.setText(f'T {frame+1} / {self.dataset.n_frames}')
        self.timeline.set_current_frame(frame)
        if self.result is None or not self.fresh(): return
        a,b=(self._frame_sources[side].get(frame) for side in ('a','b'))
        self.preview.set_sources(a['kind'] if a else 'surface', a['result'] if a else None, a['color'] if a else (1., .3, .3),
            b['kind'] if b else 'surface', b['result'] if b else None, b['color'] if b else (.2, 1., .4), self.dataset.spacing)
        rows = self._contact_index.frame_rows(frame)
        selected = [r for r in rows if r['id'] in self.selected_observations] if self.selected_observations else [r for r in rows if r['within_contact']]
        self.preview.view.selection.set_selection({'a': [r['label_id'] for r in selected]}, emit=False)
        self.preview.set_relations(selected)

    def select_observation(self, identity):
        if self.result is None or not self.fresh(): return
        row = self._contact_index.observation(identity)
        if row is None: return
        self.selected_observations = {identity}; self.timeline.set_selected_ids([identity])
        previous=self.frame_slider.value();self.frame_slider.setValue(row['frame'])
        if previous==row['frame']:self.update_preview()

    def selection_changed(self, *_):
        if self.populating or self.result is None: return
        index = self.views.currentIndex()-1
        if not 0 <= index < 3: return
        table = self.tables[index]; model = self.models[index]; proxy = self.proxies[index]
        selected = [model._rows[proxy.mapToSource(i).row()] for i in table.selectionModel().selectedRows()]
        if index == 0:
            chosen = self._contact_index.event_rows(selected)
        elif index == 1: chosen = selected
        else:
            chosen = self._contact_index.track_rows(r['id'] for r in selected)
        self.selected_observations = {r['id'] for r in chosen}; self.timeline.set_selected_ids(self.selected_observations)
        previous=self.frame_slider.value()
        if chosen:self.frame_slider.setValue(min(r['frame'] for r in chosen))
        if previous==self.frame_slider.value():self.update_preview()

    def copy_selected(self):
        if not self.fresh(): return
        result = self.result; binding = self.binding; include = self.include_unmatched.isChecked()
        a, _, _, _ = self.sources()
        def accepted(prepared):
            try: created = self.host.accept_contact_tracks(prepared, a)
            except (ValueError, TypeError, RuntimeError) as exc: self.message(str(exc)); return
            blocked = QtCore.QSignalBlocker(self.track_source)
            for obj in created: self.track_source.addItem(obj['name'], obj['id'])
            del blocked; self.message(f'已创建 {len(created)} 个完整轨迹副本；每条轨迹只属于一组，不按事件重复复制。')
        self.job('准备接触轨迹副本', lambda event: workflow.prepare_contact_track_copies(result, include_unmatched=include, cancel=event.is_set), accepted,
            valid=lambda: self.current_result_valid(result, binding) and self.include_unmatched.isChecked() == include)

    def remember(self):
        if not self.fresh() or self.saved: return
        result = self.result; binding = self.binding
        def accepted(record):
            record.update(kind='contact_analysis', title='表面接触事件 · '+datetime.now().strftime('%H:%M:%S'), created_at=datetime.now().isoformat(timespec='seconds'))
            self.host.contact_records.append(record); self.saved = True; self.loading = True
            self.history.addItem(record['title'], len(self.host.contact_records)-1); self.loading = False; self.message('接触事件数值记录已加入当前工程。')
        self.job('保存接触事件记录', lambda event: copy.deepcopy({k: v for k, v in result.items() if k != 'graph'}), accepted,
            valid=lambda: self.current_result_valid(result, binding))

    def restore_parameters(self, parameters):
        for field, key in ((self.method, 'method'), (self.tracking, 'tracking'), (self.time_unit, 'time_unit')): field.setCurrentIndex(field.findData(parameters[key]))
        self.distance.setText(repr(parameters['max_distance'])); self.overlap.setValue(parameters['min_overlap_fraction'])
        self.min_samples.setValue(parameters['min_samples']); self.interval.setText(repr(parameters['interval']))
        self.all_frames.setChecked(parameters['end_frame'] is None); self.start_frame.setValue(parameters['start_frame']+1)
        self.end_frame.setValue(self.dataset.n_frames if parameters['end_frame'] is None else parameters['end_frame']+1)
        self.track_min_overlap.setValue(parameters['track_min_overlap']); self.allow_divisions.setChecked(parameters['allow_divisions'])

    def restore_sources(self, context):
        for side, source in (('a', self.source_a), ('b', self.source_b)):
            source.set_ids([o['id'] for saved in context[side] if (o := record_source(self.host.objects, saved)) is not None])
        saved = context.get('track_source'); obj = record_source(self.host.objects, saved) if saved else None
        self.track_source.setCurrentIndex(self.track_source.findData(obj['id']) if obj else -1)

    def history_changed(self, *_):
        if self.loading: return
        index = self.history.currentData()
        if index is None: self.changed()
        else: self.load_record(self.host.contact_records[index])

    def load_record(self, record):
        self.loading = True; self.restore_parameters(record['parameters']); self.restore_sources(record['context']); self.loading = False
        self.changed(); self.record = record; self.context = copy.deepcopy(record['context']); self.saved = True
        index = next((i for i, r in enumerate(self.host.contact_records) if r is record), None)
        self.loading = True; self.history.setCurrentIndex(max(0, self.history.findData(index))); self.loading = False
        self.show_rows(record); self.views.setCurrentIndex(1); self.message('历史数值可导出；实际预览和轨迹副本需重新计算。'); self.set_task_enabled(not self.host.busy)

    def save_parameters(self):
        try: a, b, track, context = self.sources(); parameters = self.parameters()
        except (ValueError, TypeError) as exc: self.message(str(exc)); return
        binding = self.capture_binding(a, b, track)
        path=save_paths.choose_save_path(self,'保存接触分析参数',self.host.save_destination('接触分析参数.json'),
                                        'JSON (*.json)','.json',('.json',))
        if not path or self.closed: return
        valid = lambda: self.binding_valid(binding) and self.parameters_match(parameters)
        if not valid(): self.changed(); self.message('选择文件期间来源或参数已改变，未保存。'); return
        self.job('保存接触分析参数', lambda event: workflow.save_parameters(path, parameters, context), lambda _: self.message('参数已保存。'), writes=True, valid=valid)

    def load_parameters(self):
        # Loading must also work from empty/invalid current selections. Capture
        # their UI state without asking the numerical resolver to validate it.
        state = self.control_state()
        a = [o for o in self.host.objects if o['id'] in self.source_a.selected_ids()]
        b = [o for o in self.host.objects if o['id'] in self.source_b.selected_ids()]
        track = next((o for o in self.host.objects if o['id'] == self.track_source.currentData()), None)
        binding = self.capture_binding(a, b, track)
        valid = lambda: self.binding_valid(binding) and self.control_state() == state
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, '载入接触分析参数', '', 'JSON (*.json)')
        if not path or self.closed: return
        if not valid(): self.changed(); self.message('选择文件期间来源或参数已改变，未载入。'); return
        objects = list(self.host.objects)
        def accepted(payload):
            a, b, track, parameters = payload; self.loading = True; self.restore_parameters(parameters)
            self.source_a.set_ids(a); self.source_b.set_ids(b); self.track_source.setCurrentIndex(self.track_source.findData(track))
            self.loading = False; self.changed()
        self.job('载入接触分析参数', lambda event: workflow.resolve_parameters(self.dataset, objects, workflow.load_parameters(path)), accepted, valid=valid)

    def control_state(self):
        return (self.source_a.selected_ids(), self.source_b.selected_ids(), self.track_source.currentData(),
                self.history.currentData(), self.tracking.currentData(), self.method.currentData(),
                self.distance.text(), self.overlap.text(), self.min_samples.value(), self.all_frames.isChecked(),
                self.start_frame.value(), self.end_frame.value(), self.time_unit.currentData(), self.interval.text(),
                self.track_min_overlap.text(), self.allow_divisions.isChecked())

    def export_dialog(self):
        if self.result is not None and not self.fresh(): return
        result = self.result if self.result is not None else self.record
        if result is None: return
        binding = self.binding; context = self.context; revision = self.revision; current = self.result is result
        history = self.history.currentData(); a = self.source_a.selected_ids(); b = self.source_b.selected_ids(); track = self.track_source.currentData()
        path=save_paths.choose_save_path(self,'导出完整接触事件统计',self.host.save_destination('完整接触事件统计.json'),
                                        'JSON (*.json)','.json',('.json',))
        if not path or self.closed: return
        valid = (lambda: self.current_result_valid(result, binding)) if current else (
            lambda: not self.closed and self.record is result and self.context is context and self.revision == revision
            and self.history.currentData() == history and self.parameters_match(result['parameters'])
            and self.source_a.selected_ids() == a and self.source_b.selected_ids() == b and self.track_source.currentData() == track
            and isinstance(history, int) and 0 <= history < len(self.host.contact_records)
            and self.host.contact_records[history] is result)
        if not valid(): self.changed(); self.message('选择文件期间来源、参数或记录已改变，未导出。'); return
        self.job('导出接触事件统计', lambda event: workflow.export_results(path, result),
                 lambda files: self.message(f'已导出 {len(files)} 个 JSON / CSV 文件，含未达标事件。'), writes=True, valid=valid)

    def snapshot(self):
        if not self.fresh(): return
        result = self.result; binding = self.binding; frame = self.frame_slider.value()
        path=save_paths.choose_save_path(self,'导出当前帧接触预览',self.host.save_destination('当前帧接触预览.png'),
                                        'PNG (*.png)','.png',('.png',))
        if not path or self.closed: return
        if not self.current_result_valid(result, binding) or self.frame_slider.value() != frame:
            self.changed(); self.message('选择文件期间来源、参数或预览帧已改变，未导出。'); return
        try: self.preview.view.capture(path); self.message('已导出当前帧真实三维预览。')
        except (OSError, ValueError, RuntimeError) as exc: self.message(str(exc))

    def set_task_enabled(self, enabled):
        idle = bool(enabled) and not self.running and not self.closed
        self.controls.setEnabled(idle); self.views.setEnabled(idle); self.compute_button.setEnabled(idle)
        self.cancel_button.setEnabled(self.running);self.cancel_button.setVisible(self.running); self.copy_button.setEnabled(idle and self.result is not None)
        self.remember_button.setEnabled(idle and self.result is not None and not self.saved)
        self.export_button.setEnabled(idle and (self.result is not None or self.record is not None))
        self.fit_button.setEnabled(idle and self.result is not None); self.snapshot_button.setEnabled(idle and self.result is not None)

    def reject(self):
        if self.running:
            self.close_after = True; self.cancel_event.set(); self.message('正在取消，当前阶段结束后关闭。'); return
        self.discard()

    def discard(self):
        self._contact_index=None;self._frame_sources={'a':{},'b':{}}
        self.cancel_event.set(); self.closed = True; self.preview.close_renderer(); super().done(QtWidgets.QDialog.Rejected)

    def closeEvent(self, event):
        if self.running: self.reject(); event.ignore(); return
        self._contact_index=None;self._frame_sources={'a':{},'b':{}}
        self.closed = True; self.preview.close_renderer(); super().closeEvent(event)
