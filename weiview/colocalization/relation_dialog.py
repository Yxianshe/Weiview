"""Scene adapter for independent object distance and label contact analysis."""
import copy,threading
from datetime import datetime
import numpy as np
from weiview.app import save_paths
from weiview.colocalization.analysis_dialog_job import run_analysis_dialog_job
from PyQt5 import QtCore,QtWidgets
from weiview.app.widgets import heading, note
from weiview.app.screen_layout import fit_dialog_size
from weiview.measurements.statistics_model import StatisticsModel, StatisticsProxy
from weiview.colocalization import relation_workflow as workflow
from weiview.colocalization.relation_preview import RelationPreview


def choices(items):
    field=QtWidgets.QComboBox();field.setMinimumContentsLength(10);field.setSizeAdjustPolicy(field.AdjustToMinimumContentsLengthWithIcon)
    for text,value in items:field.addItem(text,value)
    field.currentTextChanged.connect(field.setToolTip);return field


class RelationTable(StatisticsModel):
    names=dict(id='A ID',target_id='最近 B ID',distance='最近距离',center_distance='配对质心距离',within_distance='阈内',
               id_a='A ID',id_b='B ID',overlap_voxels='重叠体素',overlap_volume='重叠体积',shared_face_area='共享面面积',
               spot_count='归属斑点数',voxel_count='体素数',volume='体积',density='斑点数 / 体积',membership_count='归属数',
               target_edge_id='B 边 ID',target_segment_id='B 分支 ID',target_node_id='B 孤立节点 ID',
               axis_distance='匹配位置轴距',edge_t='边内位置 t',filament_radius='匹配丝状半径',spot_radius='斑点半径')
    def headerData(self,section,orientation,role=QtCore.Qt.DisplayRole):
        if orientation==QtCore.Qt.Horizontal and role==QtCore.Qt.DisplayRole:return self.names.get(self.columns[section],self.columns[section])
        return super().headerData(section,orientation,role)
    def data(self,index,role=QtCore.Qt.DisplayRole):
        if index.isValid() and role==QtCore.Qt.DisplayRole and self.columns[index.column()]=='within_distance':return '是' if super().data(index,QtCore.Qt.UserRole) else '否'
        return super().data(index,role)


class RelationDialog(QtWidgets.QDialog):
    def __init__(self,host,record=None):
        super().__init__(host);self.host=host;self.dataset=host.dataset;self.result=None;self.record=None;self.binding=None;self.context=None
        self.loading=True;self.running=False;self.closed=False;self.close_after=False;self.revision=0;self.cancel_event=threading.Event();self.saved=False;self.populating=False
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose);self.setWindowModality(QtCore.Qt.WindowModal)
        self.setWindowTitle('对象关系 · 距离、归属与接触');self.resize(1200,820);self.setMinimumSize(800,580)
        outer=QtWidgets.QVBoxLayout(self);outer.addWidget(heading('对象关系 · 选择来源 → 计算 → 检查 → 复制 / 保存'))
        outer.addWidget(note('使用同一时间帧的对象。支持球 / Z轴椭球 / 体素盒间距、Spots 到 Filament 主图距离，以及按表面分组斑点；标签共享面与重叠体积分开报告。'))
        split=QtWidgets.QSplitter();split.setChildrenCollapsible(False);outer.addWidget(split,1)
        self.controls=QtWidgets.QWidget();left=QtWidgets.QVBoxLayout(self.controls);left.setContentsMargins(2,0,8,2);left.setSpacing(10)
        self.scroll=QtWidgets.QScrollArea();self.scroll.setWidgetResizable(True);self.scroll.setMinimumWidth(280);self.scroll.setMaximumWidth(370);self.scroll.setWidget(self.controls);split.addWidget(self.scroll)
        box=QtWidgets.QGroupBox('01 · 来源与时间');form=QtWidgets.QFormLayout(box);form.setRowWrapPolicy(form.WrapLongRows);left.addWidget(box)
        items=[(f'{o["name"]} · T{o["frame"]+1}',o['id']) for o in host.objects if workflow.eligible(o)]
        self.source_a=choices([(f'{o["name"]} · T{o["frame"]+1}',o['id']) for o in host.objects if workflow.eligible(o) and o['kind']!='filaments']);self.source_b=choices(items)
        selected=host.selected_object();a=self.source_a.findData(selected['id']) if selected else 0;self.source_a.setCurrentIndex(max(0,a))
        self.source_b.setCurrentIndex(next((i for i,(_,ident) in enumerate(items) if ident!=self.source_a.currentData()),0))
        form.addRow('来源 A',self.source_a);form.addRow('来源 B',self.source_b)
        self.source_info=note('');form.addRow(self.source_info)
        self.history=choices([('当前来源设置',None)]+[(r.get('title',f'关系记录 {i+1}'),i) for i,r in enumerate(host.relation_records) if r.get('kind')!='spot_colocalization'])
        form.addRow('工程内记录',self.history)
        box=QtWidgets.QGroupBox('02 · 关系定义');form=QtWidgets.QFormLayout(box);form.setRowWrapPolicy(form.WrapLongRows);left.addWidget(box)
        self.mode=choices([('质心距离','center'),('实体间距','boundary'),('Spots → Filament 中心线','filament_centerline'),('Spots → Filament 带半径间距','filament_boundary'),('Spots → 表面内部归属','spots_in_labels')]);form.addRow('分析方式',self.mode)
        self.distance=QtWidgets.QLineEdit('5.0');self.distance_label=QtWidgets.QLabel('邻近距离 ≤');form.addRow(self.distance_label,self.distance)
        self.contacts=QtWidgets.QCheckBox('计算标签重叠 / 共享面');self.contacts.setChecked(True);form.addRow(self.contacts)
        self.include_unassigned=QtWidgets.QCheckBox('分组复制时保留未归属斑点');form.addRow(self.include_unassigned)
        self.definition=note('');form.addRow(self.definition)
        self.relation_rule=note('');form.addRow(self.relation_rule)
        file_row=QtWidgets.QHBoxLayout();self.save_parameters_button=QtWidgets.QPushButton('保存参数…');self.load_parameters_button=QtWidgets.QPushButton('载入参数…')
        file_row.addWidget(self.save_parameters_button);file_row.addWidget(self.load_parameters_button);left.addLayout(file_row);left.addStretch()
        right=QtWidgets.QWidget();right_layout=QtWidgets.QVBoxLayout(right);right_layout.setContentsMargins(6,0,0,0);split.addWidget(right)
        self.views=QtWidgets.QTabWidget();right_layout.addWidget(self.views,1)
        preview_tab=QtWidgets.QWidget();preview_layout=QtWidgets.QVBoxLayout(preview_tab);preview_layout.setContentsMargins(0,4,0,0)
        nav=QtWidgets.QHBoxLayout();self.fit_button=QtWidgets.QPushButton('适应对象');self.snapshot_button=QtWidgets.QPushButton('导出三维 PNG…');nav.addWidget(self.fit_button);nav.addWidget(self.snapshot_button);nav.addStretch();preview_layout.addLayout(nav)
        self.preview_stack=QtWidgets.QStackedWidget();self.placeholder=note('计算后显示真实对象和最近关系线；此预览独立于主场景。');self.placeholder.setAlignment(QtCore.Qt.AlignCenter);self.placeholder.setWordWrap(True)
        self.preview=RelationPreview();self.preview_stack.addWidget(self.placeholder);self.preview_stack.addWidget(self.preview);preview_layout.addWidget(self.preview_stack,1);self.views.addTab(preview_tab,'三维关系')
        self.models=[];self.proxies=[];self.tables=[]
        for title in ('最近关系','标签重叠 / 共享面'):
            model=RelationTable(self);proxy=StatisticsProxy(self);proxy.setSourceModel(model);table=QtWidgets.QTableView();table.setModel(proxy);table.setSortingEnabled(True)
            table.setAlternatingRowColors(True);table.setShowGrid(False);table.setSelectionBehavior(table.SelectRows);table.setSelectionMode(table.ExtendedSelection);table.verticalHeader().hide();table.horizontalHeader().setDefaultSectionSize(115)
            self.models.append(model);self.proxies.append(proxy);self.tables.append(table);self.views.addTab(table,title)
        split.setSizes([320,850]);split.setStretchFactor(1,1)
        self.status=note('计算不会修改源对象；复制为新对象和保存记录分别操作。');self.status.setMaximumHeight(66);outer.addWidget(self.status)
        row=QtWidgets.QHBoxLayout();self.compute_button=QtWidgets.QPushButton('计算 / 更新关系');self.compute_button.setProperty('role','run');self.cancel_button=QtWidgets.QPushButton('取消计算');self.export_button=QtWidgets.QPushButton('导出统计…');self.close_button=QtWidgets.QPushButton('关闭')
        for button in (self.compute_button,self.cancel_button,self.export_button):row.addWidget(button)
        row.addStretch();row.addWidget(self.close_button);outer.addLayout(row)
        row=QtWidgets.QHBoxLayout();self.copy_mode=choices([('全部阈内 A','within'),('全部阈外 A（有配对）','outside'),('表中选中的 A','selected'),('按表面分组复制','groups')]);self.copy_button=QtWidgets.QPushButton('复制筛选 A 为新对象');self.copy_button.setProperty('role','primary');self.remember_button=QtWidgets.QPushButton('保存关系记录到工程')
        row.addWidget(self.copy_mode);row.addWidget(self.copy_button);row.addStretch();row.addWidget(self.remember_button);outer.addLayout(row)
        for field in (self.source_a,self.mode):field.currentIndexChanged.connect(self.changed)
        self.source_b.currentIndexChanged.connect(self.source_changed)
        self.distance.textChanged.connect(self.changed);self.contacts.toggled.connect(self.changed);self.history.currentIndexChanged.connect(self.history_changed)
        self.compute_button.clicked.connect(self.compute);self.cancel_button.clicked.connect(lambda:self.cancel_event.set());self.close_button.clicked.connect(self.reject)
        self.copy_button.clicked.connect(self.copy_selected);self.remember_button.clicked.connect(self.remember);self.export_button.clicked.connect(self.export_dialog)
        self.copy_mode.currentIndexChanged.connect(self.update_copy_controls)
        self.save_parameters_button.clicked.connect(self.save_parameters);self.load_parameters_button.clicked.connect(self.load_parameters)
        self.fit_button.clicked.connect(self.preview.fit);self.snapshot_button.clicked.connect(self.snapshot)
        self.tables[0].selectionModel().selectionChanged.connect(self.selection_changed)
        for button in self.findChildren(QtWidgets.QPushButton):button.setAutoDefault(False)
        self.loading=False
        if record is not None:self.load_record(record)
        else:self.source_changed()
        fit_dialog_size(self)

    def message(self,text):self.status.setText(text);self.status.setToolTip(text)
    def sources(self):
        objects=[]
        for field in (self.source_a,self.source_b):
            obj=next((o for o in self.host.objects if o['id']==field.currentData()),None)
            if obj is None:raise ValueError('来源对象不存在，请重新选择。')
            objects.append(obj)
        workflow.check_sources(*objects,self.parameters());return objects
    def parameters(self):
        mode=self.mode.currentData()
        try:distance=0. if mode=='spots_in_labels' else float(self.distance.text())
        except ValueError:raise ValueError('请输入有效的邻近距离。') from None
        selected=[next((o for o in self.host.objects if o['id']==field.currentData()),None) for field in (self.source_a,self.source_b)]
        both_labels=all(obj is not None and 'labels' in obj['result'] for obj in selected)
        return workflow.validate_parameters(dict(mode=mode,max_distance=distance,contacts=self.contacts.isChecked() and both_labels))
    def make_context(self,a,b):
        return dict(source=self.dataset.source,shape=list(self.dataset.shape[-3:]),spacing=list(self.dataset.spacing),unit=self.dataset.unit,a=workflow.object_context(a),b=workflow.object_context(b))
    def capture_binding(self,a,b):
        keys=('labels','points','radii','radii_xyz','edges','node_ids','edge_ids','segment_ids','node_component_ids','rows')
        return [(o,o['result'],o['frame'],o['channel'],tuple(self.dataset.spacing),self.dataset.unit,tuple((key,o['result'].get(key)) for key in keys),self.dataset.data) for o in (a,b)]
    def binding_valid(self,binding):
        return bool(binding) and self.dataset is self.host.dataset and all(field.currentData()==entry[0]['id'] for field,entry in zip((self.source_a,self.source_b),binding)) and all(any(o is obj for o in self.host.objects) and obj['result'] is result and obj['frame']==frame and obj['channel']==channel and self.dataset.data is data and tuple(self.dataset.spacing)==spacing and self.dataset.unit==unit and all(result.get(key) is value for key,value in arrays) for obj,result,frame,channel,spacing,unit,arrays,data in binding)
    def parameters_match(self,parameters):
        try:return self.parameters()==parameters
        except (ValueError,TypeError):return False
    def current_result_valid(self,result,binding):
        return not self.closed and self.result is result and self.binding_valid(binding) and self.parameters_match(result['parameters'])
    def source_changed(self,*_):
        if self.loading or self.closed:return
        target=next((o for o in self.host.objects if o['id']==self.source_b.currentData()),None)
        filament=target is not None and target['kind']=='filaments'
        mode=self.mode.currentData() or ''
        if filament!=mode.startswith('filament_'):
            block=QtCore.QSignalBlocker(self.mode)
            self.mode.setCurrentIndex(self.mode.findData('filament_centerline' if filament else 'center'));del block
        self.changed()
    def changed(self,*_):
        if self.loading or self.closed:return
        self.revision+=1;self.result=None;self.record=None;self.binding=None;self.saved=False;self.context=None;self.populating=True
        self.loading=True;self.history.setCurrentIndex(0);self.loading=False
        for model in self.models:model.set_rows([])
        self.populating=False;self.preview.clear_relations();self.preview_stack.setCurrentIndex(0)
        try:
            a,b=self.sources();both_labels='labels' in a['result'] and 'labels' in b['result'];self.contacts.setEnabled(both_labels and not self.mode.currentData().startswith('filament_') and self.mode.currentData()!='spots_in_labels')
            self.source_info.setText(f'T {a["frame"]+1} · 单位 {self.dataset.unit}\nA {len(a["result"].get("rows",[])):,} 个 · B {len(b["result"].get("rows",[])):,} 个')
        except ValueError as exc:self.source_info.setText(str(exc));self.contacts.setEnabled(False)
        definitions=dict(center='质心间欧氏距离；球径和体素形状不影响此模式。',boundary='闭实体最近间距；相切或重叠为0。标签采用体素盒并集。',filament_centerline='斑点中心到主图连续线段 / 孤立节点的最短距离。坐标为物理XYZ；半径不影响此模式。',filament_boundary='斑点球 / Z轴椭球到主图变半径扫掠球体的最短间距；重叠为0。半径沿边线性插值。独立模型，不含单独的胞体 / 种子 / 头部附件。')
        inside=self.mode.currentData()=='spots_in_labels'
        if inside:
            self.definition.setText('斑点中心位于目标标签的闭合体素盒内，按每个表面 ID 归属；半径不影响。共享边界可属于多个表面，表中保留每一对；零斑点表面也列入汇总。')
            if not getattr(self,'_membership_mode',False):self.copy_mode.setCurrentIndex(self.copy_mode.findData('groups'))
        else:self.definition.setText(definitions.get(self.mode.currentData(),''))
        self._membership_mode=inside
        self.relation_rule.setText('明细列出每个斑点的全部归属；未归属单独报告，复制时可选择保留。' if inside else 'A 的每个实例只列最近 B；同一对象目录排除自身 ID。面积仅计实际共享的体素面，边/角相碰面积为0。')
        self.distance.setVisible(not inside);self.distance_label.setVisible(not inside);self.contacts.setVisible(not inside);self.include_unassigned.setVisible(inside)
        self.copy_mode.model().item(self.copy_mode.findData('groups')).setEnabled(inside)
        if not inside and self.copy_mode.currentData()=='groups':self.copy_mode.setCurrentIndex(self.copy_mode.findData('within'))
        self.views.setTabText(1,'斑点归属明细' if inside else '最近关系');self.views.setTabText(2,'表面归属汇总' if inside else '标签重叠 / 共享面')
        self.views.setTabEnabled(2,not (self.mode.currentData() or '').startswith('filament_'))
        self.message('参数或来源已变化，请重新计算。');self.set_task_enabled(not self.host.busy)
    def job(self,title,work,accepted,*,writes=False,valid=None):
        return run_analysis_dialog_job(self,title,work,accepted,writes=writes,valid=valid)

    @QtCore.pyqtSlot(object,result=bool)
    def _validate_write(self,check):
        return not self.closed and bool(check())
    def compute(self):
        try:a,b=self.sources();p=self.parameters()
        except (ValueError,TypeError) as exc:self.message(str(exc));return
        binding=self.capture_binding(a,b);context=self.make_context(a,b);spacing=tuple(self.dataset.spacing);result_a=a['result'];result_b=b['result']
        def accepted(result):
            if not self.binding_valid(binding):self.message('来源对象已改变，结果已丢弃。');return
            self.result=result;self.record=None;self.context=context;self.binding=binding;self.saved=False
            self.show_rows(result)
            self.preview.set_sources(a['kind'],a['result'],a['color'],b['kind'],b['result'],b['color'],spacing);self.preview.set_relations(result['rows']);self.preview_stack.setCurrentIndex(1)
            self.report_summary(result)
        self.job('计算对象关系',lambda event:workflow.build_relations(result_a,result_b,spacing,p,same=a is b,cancel=event.is_set),accepted,
                 valid=lambda:self.binding_valid(binding) and self.parameters_match(p))
    def show_rows(self,result):
        self.populating=True
        inside=result['parameters']['mode']=='spots_in_labels'
        for model,key,table in zip(self.models,('rows','groups' if inside else 'contacts'),self.tables):
            model.names=dict(RelationTable.names)
            if inside:model.names.update(id='斑点 ID',target_id='所属表面 ID',id_b='表面 ID',within_distance='位于表面内')
            model.set_rows(result[key])
            for i,column in enumerate(model.columns):table.setColumnHidden(i,column.startswith(('a_','b_')) or inside and column in ('distance','center_distance','point_index'))
        self.populating=False
    def report_summary(self,result):
        rows=result['rows'];matched=sum(r['target_id'] is not None for r in rows);within=sum(r['within_distance'] for r in rows)
        if result['parameters']['mode']=='spots_in_labels':
            s=result['summary'];self.message(f'斑点 {s["source_count"]:,} 个 · 已归属 {s["assigned_count"]:,} · 未归属 {s["unassigned_count"]:,} · 归属对 {s["assignment_count"]:,} · 多重边界归属 {s["multiple_assignment_count"]:,} 个。表面 {s["target_count"]:,} 个；体积 {self.dataset.unit}³，密度 1/{self.dataset.unit}³。')
        elif result['parameters']['mode'].startswith('filament_'):
            self.message(f'Spots {len(rows):,} 个 · 主图组件 {result["summary"]["target_count"]:,} 个 · 有配对 {matched:,} · 阈内 {within:,}。距离单位 {self.dataset.unit}；三维最多显示5000条关系线，统计完整。')
        else:self.message(f'A {len(rows):,} 个 · 有配对 {matched:,} · 阈内 {within:,} · 标签关系 {len(result["contacts"]):,} 对。三维最多显示5000条线，统计完整；距离 / 面积 / 体积单位为 {self.dataset.unit} / {self.dataset.unit}² / {self.dataset.unit}³。')
    def selected_ids(self):
        return [self.models[0].row_record(self.proxies[0].mapToSource(index).row())['id'] for index in self.tables[0].selectionModel().selectedRows()]
    def selection_changed(self,*_):
        if self.populating or self.result is None or not self.fresh():return
        ids=set(self.selected_ids());self.preview.set_relations([r for r in self.result['rows'] if r['id'] in ids] if ids else self.result['rows'])
    def fresh(self):
        if self.closed or self.result is None:return False
        if not self.current_result_valid(self.result,self.binding):self.changed();self.message('来源或参数已改变，请重新计算。');return False
        return True
    def copy_selected(self):
        if not self.fresh():return
        source=self.binding[0][0];mode=self.copy_mode.currentData()
        if mode=='groups':
            if self.result['parameters']['mode']!='spots_in_labels':self.message('按表面分组复制需要先计算表面内部归属。');return
            from weiview.spots.spot_partition_workflow import prepare_group_copies
            binding=self.binding;result=self.result;context=self.context;outside=self.include_unassigned.isChecked()
            def accepted_groups(prepared):
                if not prepared:self.message('没有可复制的斑点分组；空表面仅保留在汇总中。');return
                try:created=self.host.accept_spot_partitions(prepared,source)
                except Exception as exc:
                    self.message('创建斑点分组失败：'+str(exc));return
                self.loading=True
                for obj in created:
                    for field in (self.source_a,self.source_b):field.addItem(f'{obj["name"]} · T{obj["frame"]+1}',obj['id'])
                self.loading=False;self.message(f'已创建 {len(created):,} 个独立斑点分组；共享边界的斑点可出现在多个组中，源对象保留。')
            self.job('按表面分组复制斑点',lambda event:prepare_group_copies(binding[0][1],result,context,include_unassigned=outside,cancel=event.is_set),accepted_groups,
                valid=lambda:self.current_result_valid(result,binding) and self.copy_mode.currentData()==mode and self.include_unassigned.isChecked()==outside)
            return
        ids=self.selected_ids() if mode=='selected' else [r['id'] for r in self.result['rows'] if r['distance'] is not None and bool(r['within_distance'])==(mode=='within')]
        if not ids:self.message('此条件下没有可复制的 A 实例。');return
        binding=self.binding;preview_result=self.result
        def accepted(result):
            if not self.binding_valid(binding):self.changed();self.message('来源已改变，未复制对象。');return
            obj=self.host.accept_result(source['kind'],result,source['channel'],source['frame'],dict(relation_filter=mode),name=source['name']+' · 关系筛选副本',color=source['color'])
            self.loading=True
            for field in (self.source_a,self.source_b):field.addItem(f'{obj["name"]} · T{obj["frame"]+1}',obj['id'])
            self.loading=False;self.message(f'已复制 {len(result["rows"]):,} 个 A 实例，源对象保留。')
        self.job('复制关系筛选实例',lambda event:workflow.copy_source(binding[0][1],ids),accepted,valid=lambda:self.current_result_valid(preview_result,binding))
    def remember(self):
        if not self.fresh() or self.saved:return
        binding=self.binding;result=self.result;context=self.context
        def accepted(record):
            if not self.binding_valid(binding):self.changed();self.message('来源已改变，未保存记录。');return
            record.update(title=f'T{context["a"]["frame"]+1} · {context["a"]["name"]} → {context["b"]["name"]}',created_at=datetime.now().isoformat(timespec='seconds'))
            self.host.relation_records.append(record);self.saved=True;self.loading=True;self.history.addItem(record['title'],len(self.host.relation_records)-1);self.loading=False;self.message('关系记录已加入当前工程；保存工程后随工程保留。')
        self.job('保存关系记录',lambda event:copy.deepcopy(dict(context=context,**result)),accepted,valid=lambda:self.current_result_valid(result,binding))
    def history_changed(self,*_):
        if self.loading:return
        index=self.history.currentData()
        if index is None:self.changed()
        else:self.load_record(self.host.relation_records[index])
    def restore_parameters(self,p):
        self.mode.setCurrentIndex(self.mode.findData(p['mode']));self.distance.setText(repr(p['max_distance']));self.contacts.setChecked(p['contacts'])
    def load_record(self,record):
        self.loading=True;missing=False
        for key,field in (('a',self.source_a),('b',self.source_b)):
            obj=workflow.record_source(self.host.objects,record['context'][key]);field.setCurrentIndex(field.findData(obj['id']) if obj else -1);missing=missing or obj is None
        self.restore_parameters(record['parameters']);self.loading=False;self.changed();self.record=record;self.context=copy.deepcopy(record['context']);self.saved=True
        index=next((i for i,item in enumerate(self.host.relation_records) if item is record),None)
        self.loading=True;self.history.setCurrentIndex(max(0,self.history.findData(index)));self.loading=False
        self.show_rows(record);self.views.setCurrentIndex(1);self.message('历史来源已改变或缺失，请重新选择后计算；历史统计仍可导出。' if missing else '历史统计快照；几何预览、复制或更新结果需重新计算。');self.set_task_enabled(not self.host.busy)
    def save_parameters(self):
        try:a,b=self.sources();p=self.parameters();context=self.make_context(a,b)
        except (ValueError,TypeError) as exc:self.message(str(exc));return
        binding=self.capture_binding(a,b)
        path=save_paths.choose_save_path(self,'保存对象关系参数',self.host.save_destination('对象关系参数.json'),
                                        'JSON (*.json)','.json',('.json',))
        if not path or self.closed:return
        if not self.binding_valid(binding) or not self.parameters_match(p):
            self.changed();self.message('选择文件期间来源或参数已改变，未保存参数。');return
        self.job('保存关系参数',lambda event:workflow.save_parameters(path,p,context),lambda _:self.message('参数已保存。'),writes=True,
                 valid=lambda:self.binding_valid(binding) and self.parameters_match(p))
    def load_parameters(self):
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,'载入对象关系参数','','JSON (*.json)')
        if not path:return
        objects=list(self.host.objects);unit=self.dataset.unit
        def accepted(payload):
            a,b,p=payload;self.loading=True;self.source_a.setCurrentIndex(self.source_a.findData(a));self.source_b.setCurrentIndex(self.source_b.findData(b));self.restore_parameters(p);self.loading=False;self.changed()
        self.job('载入关系参数',lambda event:workflow.resolve_parameters(objects,workflow.load_parameters(path),unit),accepted)
    def export_dialog(self):
        if self.result is not None and not self.fresh():return
        result=self.result or self.record
        if result is None:return
        current=self.result is result;binding=self.binding;context=self.context;revision=self.revision
        path=save_paths.choose_save_path(self,'导出对象关系统计',self.host.save_destination('对象关系统计.json'),
                                        'JSON (*.json)','.json',('.json',))
        if not path or self.closed:return
        valid=(lambda:self.current_result_valid(result,binding)) if current else (lambda:self.record is result and self.context is context and self.revision==revision)
        if not valid():
            if current and self.result is result:self.changed()
            self.message('选择文件期间来源、参数或记录已改变，未导出。');return
        self.job('导出关系统计',lambda event:workflow.export_results(path,result,context),lambda _:self.message('已导出JSON、斑点归属CSV及表面汇总CSV。' if result['parameters']['mode']=='spots_in_labels' else '已导出JSON、最近关系CSV及标签关系CSV。'),writes=True,valid=valid)
    def snapshot(self):
        if not self.fresh():return
        result=self.result;binding=self.binding
        path=save_paths.choose_save_path(self,'导出关系三维预览',self.host.save_destination('关系三维预览.png'),
                                        'PNG (*.png)','.png',('.png',))
        if not path or self.closed:return
        if not self.current_result_valid(result,binding):
            if self.result is result:self.changed()
            self.message('选择文件期间来源或参数已改变，未导出快照。');return
        try:self.preview.view.capture(path);self.message('三维预览已导出；统计请使用导出统计。')
        except (OSError,ValueError) as exc:self.message(str(exc))
    def set_task_enabled(self,enabled):
        idle=enabled and not self.running and not self.closed
        self.controls.setEnabled(idle);self.views.setEnabled(idle);self.compute_button.setEnabled(idle);self.copy_mode.setEnabled(idle)
        self.copy_button.setEnabled(idle and self.result is not None);self.remember_button.setEnabled(idle and self.result is not None and not self.saved)
        self.export_button.setEnabled(idle and (self.result is not None or self.record is not None));self.cancel_button.setEnabled(self.running);self.cancel_button.setVisible(self.running)
        self.fit_button.setEnabled(idle and self.result is not None);self.snapshot_button.setEnabled(idle and self.result is not None)
        self.update_copy_controls()
    def update_copy_controls(self,*_):
        grouped=self.mode.currentData()=='spots_in_labels' and self.copy_mode.currentData()=='groups'
        self.copy_button.setText('按表面分组复制' if grouped else '复制筛选 A 为新对象')
        self.include_unassigned.setEnabled(grouped and not self.running and not self.host.busy and not self.closed)
    def reject(self):
        if self.running:self.close_after=True;self.cancel_event.set();self.message('正在取消，当前阶段结束后关闭。');return
        self.discard()
    def discard(self):
        self.cancel_event.set();self.closed=True;self.preview.close_renderer();super().done(QtWidgets.QDialog.Rejected)
    def closeEvent(self,event):
        if self.running:self.reject();event.ignore();return
        self.closed=True;self.preview.close_renderer();super().closeEvent(event)
