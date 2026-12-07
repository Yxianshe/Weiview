"""Host adapter for complete two-/three-source spot colocalization."""
import copy
import threading
from datetime import datetime

from weiview.app import save_paths
from weiview.colocalization.analysis_dialog_job import run_analysis_dialog_job
from PyQt5 import QtCore, QtWidgets

from weiview.colocalization import spot_coloc_workflow as workflow
from weiview.colocalization.relation_dialog import choices, RelationTable
from weiview.colocalization.relation_workflow import object_context, record_source
from weiview.colocalization.relation_preview import RelationPreview
from weiview.app.screen_layout import fit_dialog_size
from weiview.measurements.statistics_model import StatisticsProxy
from weiview.app.widgets import heading, note


class ColocTable(RelationTable):
    names = dict(RelationTable.names, source_a='来源', source_b='配对来源', id_a='斑点 ID',
                 id_b='配对斑点 ID', id_c='C 斑点 ID', distance='中心距离',
                 distance_ab='A–B 距离', distance_ac='A–C 距离', distance_bc='B–C 距离',
                 in_colocalization='参与共定位', cluster_id='连通组', source_index='来源',
                 name='对象名称', source_count='原斑点数', matched_count='共定位斑点数',
                 unmatched_count='未共定位斑点数', matched_percent='共定位比例 %')

    def data(self, index, role=QtCore.Qt.DisplayRole):
        if index.isValid() and role == QtCore.Qt.DisplayRole:
            key = self.columns[index.column()]
            value = super().data(index, QtCore.Qt.UserRole)
            if key in ('source_a', 'source_b', 'source_index'):
                return chr(65+value) if isinstance(value, int) else value
            if key == 'in_colocalization':
                return '是' if value else '否'
        return super().data(index, role)


class SpotColocDialog(QtWidgets.QDialog):
    def __init__(self, host, record=None):
        super().__init__(host)
        self.host = host; self.dataset = host.dataset
        self.result = self.record = self.binding = self.context = None
        self.loading = True; self.running = self.closed = self.close_after = self.saved = False
        self.populating = False; self.revision = 0; self.cancel_event = threading.Event()
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self.setWindowModality(QtCore.Qt.WindowModal)
        self.setWindowTitle('斑点共定位 · 两组 / 三组')
        self.resize(1220, 840); self.setMinimumSize(800, 580)
        outer = QtWidgets.QVBoxLayout(self)
        outer.addWidget(heading('斑点共定位 · 选择来源 → 检查组合 → 创建副本 / 保存'))
        outer.addWidget(note('按物理中心距离判断。保留全部达标组合；每个来源的斑点去重计数，源对象保持。'))
        split = QtWidgets.QSplitter(); split.setChildrenCollapsible(False); outer.addWidget(split, 1)
        self.controls = QtWidgets.QWidget(); left = QtWidgets.QVBoxLayout(self.controls)
        left.setContentsMargins(2, 0, 8, 2); left.setSpacing(10)
        self.scroll = QtWidgets.QScrollArea(); self.scroll.setWidgetResizable(True)
        self.scroll.setMinimumWidth(280); self.scroll.setMaximumWidth(370)
        self.scroll.setWidget(self.controls); split.addWidget(self.scroll)
        group = QtWidgets.QGroupBox('01 · 同一时间帧的斑点来源'); form = QtWidgets.QFormLayout(group)
        form.setRowWrapPolicy(form.WrapLongRows); left.addWidget(group)
        self.count = choices([('两组斑点', 2), ('三组斑点', 3)]); form.addRow('来源数量', self.count)
        items = [(f'{obj["name"]} · T{obj["frame"]+1}', obj['id'])
                 for obj in host.objects if obj.get('kind') == 'spots']
        self.source_fields = []; self.source_labels = []
        for index, name in enumerate('ABC'):
            field = choices(items); field.setCurrentIndex(min(index, len(items)-1))
            label = QtWidgets.QLabel('来源 '+name)
            form.addRow(label, field); self.source_fields.append(field); self.source_labels.append(label)
        self.source_a, self.source_b, self.source_c = self.source_fields
        self.source_info = note(''); form.addRow(self.source_info)
        self.history = choices([('当前来源设置', None)]+[(item.get('title', '斑点共定位'), index)
                               for index, item in enumerate(host.relation_records)
                               if item.get('kind') == 'spot_colocalization'])
        form.addRow('工程内记录', self.history)
        group = QtWidgets.QGroupBox('02 · 共定位规则'); form = QtWidgets.QFormLayout(group)
        form.setRowWrapPolicy(form.WrapLongRows); left.addWidget(group)
        self.distance = QtWidgets.QLineEdit('1.0'); form.addRow('中心距离 ≤', self.distance)
        self.definition = note(''); form.addRow(self.definition)
        form.addRow(note('半径不参与。组合数与唯一斑点数分别报告；连通组只是达标关系图的分组。'))
        self.include_unmatched = QtWidgets.QCheckBox('复制时另保留各来源未共定位斑点')
        form.addRow(self.include_unmatched)
        row = QtWidgets.QHBoxLayout()
        self.save_parameters_button = QtWidgets.QPushButton('保存参数…')
        self.load_parameters_button = QtWidgets.QPushButton('载入参数…')
        row.addWidget(self.save_parameters_button); row.addWidget(self.load_parameters_button)
        left.addLayout(row); left.addStretch()
        right = QtWidgets.QWidget(); body = QtWidgets.QVBoxLayout(right); body.setContentsMargins(6, 0, 0, 0)
        split.addWidget(right); self.views = QtWidgets.QTabWidget(); body.addWidget(self.views, 1)
        tab = QtWidgets.QWidget(); layout = QtWidgets.QVBoxLayout(tab); layout.setContentsMargins(0, 4, 0, 0)
        row = QtWidgets.QHBoxLayout(); self.fit_button = QtWidgets.QPushButton('适应对象')
        self.snapshot_button = QtWidgets.QPushButton('导出三维 PNG…')
        row.addWidget(self.fit_button); row.addWidget(self.snapshot_button); row.addStretch(); layout.addLayout(row)
        self.preview_stack = QtWidgets.QStackedWidget()
        self.placeholder = note('计算后显示真实来源和共定位关系线；历史记录保留数值快照。')
        self.placeholder.setAlignment(QtCore.Qt.AlignCenter)
        self.preview = RelationPreview(); self.preview_stack.addWidget(self.placeholder)
        self.preview_stack.addWidget(self.preview); layout.addWidget(self.preview_stack, 1)
        self.views.addTab(tab, '三维关系'); self.models = []; self.tables = []; self.proxies = []
        for title in ('全部达标配对', '完整三重组合', '各来源汇总'):
            model = ColocTable(self); proxy = StatisticsProxy(self); proxy.setSourceModel(model)
            table = QtWidgets.QTableView(); table.setModel(proxy); table.setSortingEnabled(True)
            table.setAlternatingRowColors(True); table.setShowGrid(False); table.verticalHeader().hide()
            table.setSelectionBehavior(table.SelectRows); table.setSelectionMode(table.ExtendedSelection)
            table.horizontalHeader().setDefaultSectionSize(120)
            self.models.append(model); self.proxies.append(proxy); self.tables.append(table); self.views.addTab(table, title)
            table.selectionModel().selectionChanged.connect(self.selection_changed)
        split.setSizes([320, 880]); split.setStretchFactor(1, 1)
        self.status = note('计算不会修改原斑点；先检查组合，再按各来源创建独立副本。')
        self.status.setMaximumHeight(66); outer.addWidget(self.status)
        row = QtWidgets.QHBoxLayout()
        self.compute_button = QtWidgets.QPushButton('计算 / 更新共定位'); self.compute_button.setProperty('role', 'run')
        self.cancel_button = QtWidgets.QPushButton('取消计算'); self.export_button = QtWidgets.QPushButton('导出完整统计…')
        self.close_button = QtWidgets.QPushButton('关闭')
        for button in (self.compute_button, self.cancel_button, self.export_button): row.addWidget(button)
        row.addStretch(); row.addWidget(self.close_button); outer.addLayout(row)
        row = QtWidgets.QHBoxLayout(); self.copy_button = QtWidgets.QPushButton('创建各来源共定位副本')
        self.copy_button.setProperty('role', 'primary'); self.remember_button = QtWidgets.QPushButton('保存共定位记录到工程')
        row.addWidget(self.copy_button); row.addStretch(); row.addWidget(self.remember_button); outer.addLayout(row)
        for field in [self.count, *self.source_fields]: field.currentIndexChanged.connect(self.changed)
        self.distance.textChanged.connect(self.changed); self.history.currentIndexChanged.connect(self.history_changed)
        self.views.currentChanged.connect(self.selection_changed)
        self.compute_button.clicked.connect(self.compute); self.copy_button.clicked.connect(self.copy_selected)
        self.cancel_button.clicked.connect(self.cancel_event_set); self.close_button.clicked.connect(self.reject)
        self.export_button.clicked.connect(self.export_dialog); self.remember_button.clicked.connect(self.remember)
        self.save_parameters_button.clicked.connect(self.save_parameters); self.load_parameters_button.clicked.connect(self.load_parameters)
        self.fit_button.clicked.connect(self.preview.fit); self.snapshot_button.clicked.connect(self.snapshot)
        for button in self.findChildren(QtWidgets.QPushButton): button.setAutoDefault(False)
        self.loading = False; self.changed()
        if record is not None: self.load_record(record)
        fit_dialog_size(self)

    def message(self, text):
        self.status.setText(text); self.status.setToolTip(text)

    def parameters(self):
        try: value = float(self.distance.text())
        except ValueError: raise ValueError('请输入有限非负的物理距离。') from None
        return workflow.validate_parameters(dict(source_count=self.count.currentData(), max_distance=value))

    def sources(self):
        count = self.parameters()['source_count']; objects = []
        for field in self.source_fields[:count]:
            obj = next((item for item in self.host.objects if item['id'] == field.currentData()), None)
            if obj is None: raise ValueError('斑点来源不存在，请重新选择。')
            objects.append(obj)
        workflow.validate_sources(objects, self.parameters()); return objects

    def make_context(self, sources):
        return dict(source=self.dataset.source, shape=list(self.dataset.shape[-3:]),
                    spacing=list(self.dataset.spacing), unit=self.dataset.unit,
                    **{key: object_context(obj) for key, obj in zip('abc', sources)})

    def capture_binding(self, sources):
        return dict(dataset=self.dataset, data=self.dataset.data, spacing=tuple(self.dataset.spacing),
                    unit=self.dataset.unit, objects=[(obj, obj['result'], object_context(obj),
                    tuple((key, obj['result'].get(key)) for key in ('points', 'radii', 'rows')))
                    for obj in sources])

    def binding_valid(self, binding):
        if (not binding or self.closed or self.host.dataset is not binding['dataset']
                or self.dataset is not binding['dataset'] or self.dataset.data is not binding['data']
                or tuple(self.dataset.spacing) != binding['spacing'] or self.dataset.unit != binding['unit']
                or self.count.currentData() != len(binding['objects'])): return False
        for field, (obj, result, context, arrays) in zip(self.source_fields, binding['objects']):
            if (field.currentData() != context['id'] or not any(item is obj for item in self.host.objects)
                    or obj['result'] is not result or object_context(obj) != context
                    or any(result.get(key) is not value for key, value in arrays)): return False
        return True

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
        self.loading = True; self.history.setCurrentIndex(0); self.loading = False
        self.populating = True
        for model in self.models: model.set_rows([])
        self.populating = False; self.preview.clear_relations(); self.preview_stack.setCurrentWidget(self.placeholder)
        triple = self.count.currentData() == 3
        self.source_c.setVisible(triple); self.source_labels[2].setVisible(triple); self.views.setTabEnabled(2, triple)
        self.definition.setText('三组须A–B、A–C、B–C三条中心距离全部≤阈值；完整保留每个三重组合，不将链式邻近算作三重。' if triple
                                else '两组间全部中心距离≤阈值的配对均列出；允许一个斑点匹配多个斑点，各来源按原ID去重计数。')
        self.source_info.setText('时间帧须相同 · 长度单位 '+str(self.dataset.unit))
        self.message('来源或参数已变化，请重新计算。'); self.set_task_enabled(not self.host.busy)

    def job(self,title,work,accepted,*,writes=False,valid=None):
        return run_analysis_dialog_job(self,title,work,accepted,writes=writes,valid=valid)

    @QtCore.pyqtSlot(object, result=bool)
    def _validate_write(self, check):
        return not self.closed and bool(check())

    def compute(self):
        try: sources = self.sources(); parameters = self.parameters()
        except (ValueError, TypeError) as exc: self.message(str(exc)); return
        binding = self.capture_binding(sources); context = self.make_context(sources)
        results = [obj['result'] for obj in sources]
        def accepted(result):
            self.result = result; self.record = None; self.binding = binding; self.context = context; self.saved = False
            self.show_rows(result)
            self.preview.set_source_list([('spots', obj['result'], obj['color']) for obj in sources], self.dataset.spacing)
            self.preview_stack.setCurrentWidget(self.preview); self.selection_changed(); self.preview.fit()
            summary = result['summary']
            counts = ' · '.join(f'{name} {matched}/{total}' for name, matched, total in
                                zip('ABC', summary['matched_counts'], summary['source_counts']))
            combinations = f'三重组合 {summary["triple_count"]}' if parameters['source_count'] == 3 else f'配对 {summary["pair_count"]}'
            self.message(f'共定位斑点：{counts} · {combinations} · 连通组 {summary["cluster_count"]} · 单位 {context["unit"]}')
        self.job('计算斑点共定位', lambda event: workflow.build_colocalization(results, parameters, cancel=event.is_set), accepted,
                 valid=lambda: self.binding_valid(binding) and self.parameters_match(parameters))

    def show_rows(self, result):
        self.populating = True
        counts = result['summary']; context = self.context
        sources = [dict(source_index=i, name=context[key]['name'], source_count=total,
                        matched_count=matched, unmatched_count=unmatched,
                        matched_percent=100.*matched/total if total else None)
                   for i, (key, total, matched, unmatched) in enumerate(zip('abc', counts['source_counts'],
                   counts['matched_counts'], counts['unmatched_counts']))]
        for model, table, rows in zip(self.models, self.tables, (result['pairs'], result['triples'], sources)):
            model.set_rows(rows)
            for index, key in enumerate(model.columns):
                table.setColumnHidden(index, key.startswith('index_') or key in ('a_x', 'a_y', 'a_z', 'b_x', 'b_y', 'b_z'))
        self.populating = False

    def selection_changed(self, *_):
        if self.populating or self.result is None: return
        rows = [row for row in self.result['pairs'] if row['in_colocalization']]
        index = self.views.currentIndex()-1
        if 0 <= index < len(self.tables):
            selected = [self.models[index]._rows[self.proxies[index].mapToSource(item).row()]
                        for item in self.tables[index].selectionModel().selectedRows()]
            if selected:
                if index == 0: rows = selected
                elif index == 1:
                    keys = set()
                    for item in selected:
                        for a, b in ((0, 1), (0, 2), (1, 2)):
                            keys.add((a, item['index_'+'abc'[a]], b, item['index_'+'abc'[b]]))
                    rows = [row for row in rows if (row['source_a'], row['index_a'], row['source_b'], row['index_b']) in keys]
                else:
                    sources = {item['source_index'] for item in selected}
                    rows = [row for row in rows if row['source_a'] in sources or row['source_b'] in sources]
        self.preview.set_relations(rows)

    def copy_selected(self):
        if not self.fresh(): return
        result = self.result; binding = self.binding; context = self.context
        sources = self.sources(); include = self.include_unmatched.isChecked()
        valid = lambda: self.current_result_valid(result, binding) and self.include_unmatched.isChecked() == include
        def accepted(prepared):
            try: created = self.host.accept_spot_colocalization(prepared, sources)
            except (ValueError, TypeError, RuntimeError) as exc: self.message(str(exc)); return
            for field in self.source_fields:
                blocked = QtCore.QSignalBlocker(field)
                for obj in created: field.addItem(f'{obj["name"]} · T{obj["frame"]+1}', obj['id'])
                del blocked
            self.message(f'已创建 {len(created)} 个独立斑点副本；源对象保留。')
        self.job('准备各来源共定位副本', lambda event: workflow.prepare_colocalization_copies(
                 [obj['result'] for obj in sources], result, context, include_unmatched=include, cancel=event.is_set),
                 accepted, valid=valid)

    def remember(self):
        if not self.fresh() or self.saved: return
        result = self.result; binding = self.binding; context = self.context
        def accepted(record):
            record.update(kind='spot_colocalization', title=f'T{context["a"]["frame"]+1} · 斑点共定位 · '+
                          ' / '.join(context[key]['name'] for key in 'abc'[:result['parameters']['source_count']]),
                          created_at=datetime.now().isoformat(timespec='seconds'))
            self.host.relation_records.append(record); self.saved = True; self.loading = True
            self.history.addItem(record['title'], len(self.host.relation_records)-1); self.loading = False
            self.message('共定位记录已加入当前工程；保存工程后保留。')
        self.job('保存共定位记录', lambda event: copy.deepcopy(dict(context=context, **result)), accepted,
                 valid=lambda: self.current_result_valid(result, binding))

    def restore_parameters(self, parameters):
        self.count.setCurrentIndex(self.count.findData(parameters['source_count']))
        self.distance.setText(repr(parameters['max_distance']))

    def history_changed(self, *_):
        if self.loading: return
        index = self.history.currentData()
        if index is None: self.changed()
        else: self.load_record(self.host.relation_records[index])

    def load_record(self, record):
        self.loading = True
        self.restore_parameters(record['parameters'])
        for key, field in zip('abc', self.source_fields):
            obj = record_source(self.host.objects, record['context'][key]) if key in record['context'] else None
            field.setCurrentIndex(field.findData(obj['id']) if obj else -1)
        self.loading = False; self.changed(); self.record = record
        self.context = copy.deepcopy(record['context']); self.saved = True
        index = next((i for i, item in enumerate(self.host.relation_records) if item is record), None)
        self.loading = True; self.history.setCurrentIndex(max(0, self.history.findData(index))); self.loading = False
        self.show_rows(record); self.views.setCurrentIndex(3)
        self.message('历史数值快照可导出；复制副本和实际几何预览需重新计算。')
        self.set_task_enabled(not self.host.busy)

    def save_parameters(self):
        try: sources = self.sources(); parameters = self.parameters(); context = self.make_context(sources)
        except (ValueError, TypeError) as exc: self.message(str(exc)); return
        binding = self.capture_binding(sources)
        path=save_paths.choose_save_path(self,'保存斑点共定位参数',self.host.save_destination('斑点共定位参数.json'),
                                        'JSON (*.json)','.json',('.json',))
        if not path or self.closed: return
        valid = lambda: self.binding_valid(binding) and self.parameters_match(parameters)
        if not valid(): self.changed(); self.message('选择文件期间来源或参数已改变，未保存。'); return
        self.job('保存共定位参数', lambda event: workflow.save_parameters(path, parameters, context),
                 lambda _: self.message('参数已保存。'), writes=True, valid=valid)

    def load_parameters(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, '载入斑点共定位参数', '', 'JSON (*.json)')
        if not path: return
        objects = list(self.host.objects); unit = self.dataset.unit
        def accepted(payload):
            identities, parameters = payload; self.loading = True; self.restore_parameters(parameters)
            for field, ident in zip(self.source_fields, identities): field.setCurrentIndex(field.findData(ident))
            self.loading = False; self.changed()
        self.job('载入共定位参数', lambda event: workflow.resolve_parameters(objects, workflow.load_parameters(path), unit), accepted)

    def export_dialog(self):
        if self.result is not None and not self.fresh(): return
        result = self.result if self.result is not None else self.record
        if result is None: return
        current = self.result is result; binding = self.binding; context = self.context; revision = self.revision
        path=save_paths.choose_save_path(self,'导出斑点共定位完整统计',self.host.save_destination('斑点共定位完整统计.json'),
                                        'JSON (*.json)','.json',('.json',))
        if not path or self.closed: return
        valid = (lambda: self.current_result_valid(result, binding)) if current else (
                lambda: not self.closed and self.record is result and self.context is context and self.revision == revision)
        if not valid(): self.changed(); self.message('选择文件期间来源、参数或记录已改变，未导出。'); return
        self.job('导出斑点共定位统计', lambda event: workflow.export_results(path, result, context),
                 lambda files: self.message(f'已导出 {len(files)} 个JSON / CSV文件，包含全部数值组合。'), writes=True, valid=valid)

    def snapshot(self):
        if not self.fresh(): return
        result = self.result; binding = self.binding
        path=save_paths.choose_save_path(self,'导出共定位三维预览',self.host.save_destination('共定位三维预览.png'),
                                        'PNG (*.png)','.png',('.png',))
        if not path or self.closed: return
        if not self.current_result_valid(result, binding): self.changed(); self.message('选择文件期间来源或参数已改变，未导出。'); return
        try: self.preview.view.capture(path); self.message('三维预览已导出；完整数值请使用导出统计。')
        except (OSError, ValueError, RuntimeError) as exc: self.message(str(exc))

    def set_task_enabled(self, enabled):
        idle = bool(enabled) and not self.running and not self.closed
        self.controls.setEnabled(idle); self.views.setEnabled(idle); self.compute_button.setEnabled(idle)
        self.copy_button.setEnabled(idle and self.result is not None)
        self.remember_button.setEnabled(idle and self.result is not None and not self.saved)
        self.export_button.setEnabled(idle and (self.result is not None or self.record is not None))
        self.cancel_button.setEnabled(self.running);self.cancel_button.setVisible(self.running); self.fit_button.setEnabled(idle and self.result is not None)
        self.snapshot_button.setEnabled(idle and self.result is not None)

    def cancel_event_set(self):
        self.cancel_event.set()

    def reject(self):
        if self.running:
            self.close_after = True; self.cancel_event.set(); self.message('正在取消，当前阶段结束后关闭。'); return
        self.discard()

    def discard(self):
        self.cancel_event.set(); self.closed = True; self.preview.close_renderer(); super().done(QtWidgets.QDialog.Rejected)

    def closeEvent(self, event):
        if self.running: self.reject(); event.ignore(); return
        self.closed = True; self.preview.close_renderer(); super().closeEvent(event)
