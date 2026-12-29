"""Vantage host adapter: explicit sources, five views and inspectable statistics."""
import copy,threading
from PyQt5 import QtCore,QtWidgets
from weiview.app.widgets import heading, note, NoWheelEdits
from weiview.app.screen_layout import fit_dialog_size
from weiview.measurements.statistics_model import StatisticsModel, StatisticsProxy
from weiview.measurements import vantage_workflow as workflow
from weiview.measurements.vantage_plot import VantagePlot
from weiview.measurements.vantage_objects import VantageObjects
from weiview.measurements.vantage_export import ChartExport, chart_menu


def choice(items):
    field=QtWidgets.QComboBox();field.setMinimumContentsLength(9);field.setSizeAdjustPolicy(field.AdjustToMinimumContentsLengthWithIcon)
    for text,value in items:field.addItem(text,value)
    field.currentTextChanged.connect(field.setToolTip);return field


def integer(value,lo,hi):
    field=QtWidgets.QSpinBox();field.setRange(lo,hi);field.setValue(value);field.setKeyboardTracking(False);return field


class VantageTable(StatisticsModel):
    def headerData(self,section,orientation,role=QtCore.Qt.DisplayRole):
        if orientation==QtCore.Qt.Horizontal and role==QtCore.Qt.DisplayRole:
            key=self.columns[section];return dict(_v_group='来源分组',_v_frame='T',_v_unit='长度单位',_v_name='对象来源',frame='T').get(key,key)
        return super().headerData(section,orientation,role)
    def data(self,index,role=QtCore.Qt.DisplayRole):
        if index.isValid() and role==QtCore.Qt.DisplayRole and self.columns[index.column()] in ('frame','_v_frame'):
            raw=super().data(index,QtCore.Qt.UserRole);return str(raw+1) if isinstance(raw,int) and raw>=0 else '—'
        return super().data(index,role)


class VantageDialog(QtWidgets.QDialog):
    def __init__(self,host,record=None):
        super().__init__(host);self.host=host;self.dataset=host.dataset;self.result=None;self.record=None;self.binding=None;self.saved=False
        self.loading=True;self.closed=False;self.running=False;self.close_after=False;self.revision=0;self.cancel_event=threading.Event()
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose);self.setWindowModality(QtCore.Qt.WindowModal);self.setWindowTitle('Vantage · 多维、时间与空间统计');self.resize(1240,860);self.setMinimumSize(800,600)
        outer=QtWidgets.QVBoxLayout(self);outer.addWidget(heading('Vantage · 来源 → 变量 → 检查 → 导出'))
        outer.addWidget(note('图表、空间模拟和真实对象共用统计来源；显示抽样不改变完整数据。时间以帧为单位，不将不同T的同号标签当成轨迹。'))
        split=QtWidgets.QSplitter();split.setChildrenCollapsible(False);outer.addWidget(split,1)
        self.controls=QtWidgets.QWidget();left=QtWidgets.QVBoxLayout(self.controls);left.setContentsMargins(2,0,8,2);left.setSpacing(10)
        self.scroll=QtWidgets.QScrollArea();self.scroll.setWidgetResizable(True);self.scroll.setWidget(self.controls);self.scroll.setMinimumWidth(280);self.scroll.setMaximumWidth(385);split.addWidget(self.scroll)
        self.host_sources=[o for o in host.objects if workflow.eligible(o)];self.objects=[dict(o,spacing=tuple(self.dataset.spacing)) for o in self.host_sources]
        box=QtWidgets.QGroupBox('01 · 对象来源');layout=QtWidgets.QVBoxLayout(box);left.addWidget(box)
        self.sources=QtWidgets.QListWidget();self.sources.setMaximumHeight(150);self.sources.setMinimumHeight(90);layout.addWidget(self.sources)
        selected=host.selected_object()
        for i,obj in enumerate(self.objects):
            item=QtWidgets.QListWidgetItem(f'{obj["name"]} · '+('全部T' if obj['frame']<0 else f'T{obj["frame"]+1}'));item.setData(QtCore.Qt.UserRole,i);item.setFlags(item.flags()|QtCore.Qt.ItemIsUserCheckable)
            item.setCheckState(QtCore.Qt.Checked if selected is self.host_sources[i] or selected is None and i==0 else QtCore.Qt.Unchecked);item.setToolTip(item.text());self.sources.addItem(item)
        all_button=QtWidgets.QPushButton('选择全部来源');all_button.clicked.connect(lambda:self.select_sources(range(len(self.objects))));layout.addWidget(all_button)
        self.refresh_sources_button=QtWidgets.QPushButton('刷新来源列表');self.refresh_sources_button.clicked.connect(self.refresh_sources);layout.addWidget(self.refresh_sources_button)
        form=QtWidgets.QFormLayout();form.setRowWrapPolicy(form.WrapLongRows);layout.addLayout(form)
        self.level=choice([('实例 / 轨迹观察点','instances'),('整段轨迹统计','tracks')]);self.group_by=choice([('按对象来源','source'),('按通道','channel'),('按对象类型','kind')]);form.addRow('统计层级',self.level);form.addRow('分组',self.group_by)
        self.source_form=form
        self.filament_level=choice([('节点 · Node','node'),('单边 · Segment','edge'),('分支 · Branch','branch'),('整丝状体 · Filament','filament'),('胞体 · Soma','soma'),('种子候选 · Seed','seed'),('棘突头候选 · Head','spine_head')])
        self.filament_level.setCurrentIndex(self.filament_level.findData('filament'));form.addRow('Filament 层级',self.filament_level)
        box=QtWidgets.QGroupBox('02 · 视图与变量');form=QtWidgets.QFormLayout(box);form.setRowWrapPolicy(form.WrapLongRows);left.addWidget(box);self.field_form=form
        self.mode=choice([('1D · 分布','1d'),('参数关系 · 2D/3D','2d'),('Time · 时间','time'),('Spatial · 空间','spatial'),('Objects · 对象','objects')]);form.addRow('视图',self.mode)
        self.scatter_mode=choice([('二维 · X / Y','scatter'),('三维 · X / Y / Z','scatter3d')]);form.addRow('关系图维度',self.scatter_mode)
        self._scatter_wheel_guard=NoWheelEdits(self);self.scatter_mode.installEventFilter(self._scatter_wheel_guard)
        self.track_lines=QtWidgets.QCheckBox('连接轨迹连续观察点');form.addRow(self.track_lines)
        keys=workflow.available_fields(self.objects) or ['x','y','z'];self.variables={}
        defaults=dict(x='x',y='volume' if 'volume' in keys else 'speed' if 'speed' in keys else keys[0],z='z')
        for key,label in (('x','X'),('y','Y / 统计量'),('z','Z'),('color','颜色参数'),('size','大小参数'),('sort','排列依据')):
            field=choice(([('原始 / 不映射',None)] if key in ('color','size','sort') else [])+[(k,k) for k in keys]);self.variables[key]=field;form.addRow(label,field)
            if key in defaults:field.setCurrentIndex(max(0,field.findData(defaults[key])))
        self.hist_type=choice([('直方图','histogram'),('分组箱图','box')]);self.bins=integer(32,1,512);self.time_traces=QtWidgets.QCheckBox('每条轨迹分别绘制')
        self.objects_layout=choice([('XYZ · 原位','xyz'),('Gallery · 排列','gallery'),('Time · 按T排列','time'),('Scatter · 五维映射','scatter')]);self.columns=integer(6,1,32)
        self.current_only=QtWidgets.QCheckBox('仅对象预览的指定 T');self.frame=integer(host.current_frame+1,1,self.dataset.n_frames)
        for label,field in (('1D样式',self.hist_type),('直方图区间数',self.bins),('',self.time_traces),('对象布局',self.objects_layout),('每行列数',self.columns),('',self.current_only),('预览 T',self.frame)):form.addRow(label,field)
        box=QtWidgets.QGroupBox('03 · 空间随机模型');form=QtWidgets.QFormLayout(box);form.setRowWrapPolicy(form.WrapLongRows);left.addWidget(box);self.spatial_box=box
        self.spatial_a=choice([(o['name']+f' · T{o["frame"]+1}',i) for i,o in enumerate(self.objects) if o['kind']=='spots' and o['frame']>=0])
        self.spatial_b=choice([(o['name']+f' · T{o["frame"]+1}',i) for i,o in enumerate(self.objects) if o['kind'] in ('surface','cells','spots') and o['frame']>=0])
        if self.spatial_b.count()>1:self.spatial_b.setCurrentIndex(next((i for i in range(self.spatial_b.count()) if self.spatial_b.itemData(i)!=self.spatial_a.currentData()),0))
        self.spatial_mode=choice([('到闭球 / 标签实体','boundary'),('到目标质心','center')]);self.use_roi=QtWidgets.QCheckBox('使用主窗口当前 XYZ 范围');self.use_roi.setChecked(host.crop_scope.isChecked())
        self.simulations=integer(1000,1,10000);self.seed=QtWidgets.QLineEdit('0');self.radius_max=QtWidgets.QLineEdit('0')
        for label,field in (('点来源',self.spatial_a),('固定目标',self.spatial_b),('距离',self.spatial_mode),('',self.use_roi),('模拟次数',self.simulations),('随机种子',self.seed),('距离轴上限 · 0自动',self.radius_max)):form.addRow(label,field)
        form.addRow(note('固定窗口内点数N不变，每轮连续均匀XYZ；目标固定。点态95%参考带不是全局检验。p基于平均最近距离；不能直接证明生物吸引/排斥。'))
        box=QtWidgets.QGroupBox('04 · 单次组间检验');form=QtWidgets.QFormLayout(box);form.setRowWrapPolicy(form.WrapLongRows);left.addWidget(box);self.test_box=box
        self.group_a=choice([]);self.group_b=choice([]);self.test=choice([('Welch · 双侧','welch'),('Mann–Whitney · 双侧','mannwhitney'),('KS · 双侧','ks')]);self.sample_unit=choice([('来源汇总','sources'),('逐记录 · 探索','rows'),('轨迹汇总','tracks')])
        for label,field in (('组 A',self.group_a),('组 B',self.group_b),('方法',self.test),('样本单位',self.sample_unit)):form.addRow(label,field)
        self.test_button=QtWidgets.QPushButton('检验当前 Y 统计量');form.addRow(self.test_button);form.addRow(note('来源均值不自动等于独立生物重复。逐记录含重复观察风险；这里是单次检验，未做多重比较校正。'))
        left.addStretch();self.views=QtWidgets.QTabWidget();split.addWidget(self.views);split.setSizes([330,880]);split.setStretchFactor(1,1)
        graph=QtWidgets.QWidget();graph_layout=QtWidgets.QVBoxLayout(graph);graph_layout.setContentsMargins(0,4,0,0)
        self.graph_stack=QtWidgets.QStackedWidget();self.plot=VantagePlot();self.object_view=VantageObjects();self.empty=note('选择来源与变量后计算；历史对象几何需重新计算。');self.empty.setAlignment(QtCore.Qt.AlignCenter)
        for widget in (self.plot,self.object_view,self.empty):self.graph_stack.addWidget(widget)
        graph_layout.addWidget(self.graph_stack,1);self.views.addTab(graph,'图表 / 对象')
        self.models=[];self.proxies=[];self.tables=[]
        for title in ('完整数据','描述统计','检验 / 模拟'):
            model=VantageTable(self);proxy=StatisticsProxy(self);proxy.setSourceModel(model);table=QtWidgets.QTableView();table.setModel(proxy);table.setSortingEnabled(True);table.setAlternatingRowColors(True);table.setShowGrid(False);table.setSelectionBehavior(table.SelectRows);table.verticalHeader().hide();table.horizontalHeader().setDefaultSectionSize(120)
            self.models.append(model);self.proxies.append(proxy);self.tables.append(table);self.views.addTab(table,title)
        self.status=note('就绪');self.status.setMaximumHeight(66);outer.addWidget(self.status)
        row=QtWidgets.QHBoxLayout();self.compute_button=QtWidgets.QPushButton('计算 / 刷新视图');self.compute_button.setProperty('role','run');self.cancel_button=QtWidgets.QPushButton('取消任务');self.export_button=QtWidgets.QPushButton('导出数据…');self.chart_button=QtWidgets.QPushButton('导出图表…');self.close_button=QtWidgets.QPushButton('关闭')
        self.vector_action = chart_menu(self.chart_button, self.export_chart)
        for button in (self.compute_button, self.cancel_button, self.export_button, self.chart_button):
            row.addWidget(button)
        row.addStretch();row.addWidget(self.close_button);outer.addLayout(row)
        row=QtWidgets.QHBoxLayout();self.remember_button=QtWidgets.QPushButton('保存视图记录到工程');self.save_button=QtWidgets.QPushButton('保存参数…');self.load_button=QtWidgets.QPushButton('载入参数…');self.history=choice([('查看工程内记录',None)]+[(r.get('title','Vantage'),i) for i,r in enumerate(host.vantage_records)])
        for field in (self.remember_button,self.save_button,self.load_button):row.addWidget(field)
        row.addWidget(self.history,1);outer.addLayout(row)
        self.sources.itemChanged.connect(self.sources_changed)
        for field in (self.level,self.filament_level):field.currentIndexChanged.connect(self.sources_changed)
        for field in (self.mode,self.scatter_mode,self.group_by,self.hist_type,self.objects_layout,self.spatial_a,self.spatial_b,self.spatial_mode,*self.variables.values()):field.currentIndexChanged.connect(self.changed)
        for field in (self.bins,self.columns,self.frame,self.simulations):field.valueChanged.connect(self.changed)
        for field in (self.time_traces,self.track_lines,self.current_only,self.use_roi):field.toggled.connect(self.changed)
        for field in (self.seed,self.radius_max):field.textChanged.connect(self.changed)
        self.compute_button.clicked.connect(self.compute);self.cancel_button.clicked.connect(lambda:self.cancel_event.set());self.close_button.clicked.connect(self.reject);self.export_button.clicked.connect(self.export_dialog)
        self.test_button.clicked.connect(self.compare);self.remember_button.clicked.connect(self.remember);self.save_button.clicked.connect(self.save_parameters);self.load_button.clicked.connect(self.load_parameters);self.history.currentIndexChanged.connect(self.history_changed)
        for field in (self.group_a,self.group_b,self.test,self.sample_unit):field.currentIndexChanged.connect(self.comparison_changed)
        self.plot.pointPicked.connect(self.point_picked)
        for button in self.findChildren(QtWidgets.QPushButton):button.setAutoDefault(False)
        self.loading=False;self.sources_changed()
        if record is not None:self.load_record(record)
        fit_dialog_size(self)

    def message(self,text):self.status.setText(text);self.status.setToolTip(text)
    def select_sources(self,indices):
        self.loading=True
        for i in range(self.sources.count()):self.sources.item(i).setCheckState(QtCore.Qt.Checked if i in indices and self.sources.item(i).flags()&QtCore.Qt.ItemIsEnabled else QtCore.Qt.Unchecked)
        self.loading=False;self.sources_changed()

    def refresh_variables(self,*,preserve_missing=False):
        selected=[obj for i,obj in enumerate(self.objects) if self.sources.item(i).checkState()==QtCore.Qt.Checked
                  and (self.level.currentData()!='tracks' or obj['kind']=='tracks')]
        keys = workflow.available_fields(selected, filament_level=self.filament_level.currentData(),
                                         level=self.level.currentData()) or ['x', 'y', 'z']
        kinds = {obj['kind'] for obj in selected}
        for name,field in self.variables.items():
            old=field.currentData();optional=name in ('color','size','sort')
            with QtCore.QSignalBlocker(field):
                field.clear()
                if optional:field.addItem('原始 / 不映射',None)
                for key in keys:
                    title = workflow.field_title(key, kinds)
                    if title != key and not key.startswith('_v_'):
                        title += ' / ' + key
                    field.addItem(title, key)
                if preserve_missing and old is not None and old not in keys:field.addItem(old,old)
                preferred='radius' if name=='y' and 'radius' in keys else 'length' if name=='y' and 'length' in keys else name
                target=old if old in keys or optional and old is None or preserve_missing and old is not None else preferred if preferred in keys else None if optional else keys[0]
                field.setCurrentIndex(field.findData(target))

    def sources_changed(self,*_):
        if self.loading or self.closed:return
        self.refresh_variables();self.changed()
    def sync_sources(self,selected=()):
        self.loading=True;invalid=[]
        for i,obj in enumerate(self.host_sources):
            valid=any(o is obj for o in self.host.objects) and workflow.eligible(obj)
            if valid:self.objects[i]=dict(obj,spacing=tuple(self.dataset.spacing))
            else:self.objects[i]=dict(self.objects[i],scene_uid=None,result=dict(rows=[]));invalid.append(i)
            item=self.sources.item(i);item.setText(('' if valid else '已失效 · ')+obj['name']+' · '+('全部T' if obj['frame']<0 else f'T{obj["frame"]+1}'));item.setToolTip(item.text())
            if not valid:item.setCheckState(QtCore.Qt.Unchecked);item.setFlags(item.flags()&~QtCore.Qt.ItemIsEnabled)
            else:item.setFlags(item.flags()|QtCore.Qt.ItemIsEnabled)
            for field in (self.spatial_a,self.spatial_b):
                at=field.findData(i)
                if at>=0:field.setItemText(at,item.text());field.model().item(at).setEnabled(valid)
        for obj in self.host.objects:
            if workflow.eligible(obj) and not any(o is obj for o in self.host_sources):
                index=len(self.objects);self.host_sources.append(obj);self.objects.append(dict(obj,spacing=tuple(self.dataset.spacing)))
                item=QtWidgets.QListWidgetItem(obj['name']+' · '+('全部T' if obj['frame']<0 else f'T{obj["frame"]+1}'));item.setData(QtCore.Qt.UserRole,index);item.setFlags(item.flags()|QtCore.Qt.ItemIsUserCheckable);item.setCheckState(QtCore.Qt.Unchecked);item.setToolTip(item.text());self.sources.addItem(item)
                if obj['frame']>=0:
                    if obj['kind']=='spots':self.spatial_a.addItem(item.text(),index)
                    if obj['kind'] in ('spots','surface','cells'):self.spatial_b.addItem(item.text(),index)
        self.refresh_variables(preserve_missing=True)
        self.loading=False
        if any(i in invalid for i in selected):raise ValueError('来源已删除或替换，请刷新并明确重新选择。')
    def refresh_sources(self):
        if self.running or self.closed:return
        self.sync_sources();self.changed()
    def parameters(self):
        try:seed=int(self.seed.text());radius_max=float(self.radius_max.text())
        except ValueError:raise ValueError('请输入有效整数种子及数值距离上限。') from None
        p=dict(selected=[i for i in range(self.sources.count()) if self.sources.item(i).checkState()==QtCore.Qt.Checked],mode=self.mode.currentData(),level=self.level.currentData(),filament_level=self.filament_level.currentData(),group_by=self.group_by.currentData(),
            scatter_mode=self.scatter_mode.currentData(),track_lines=self.track_lines.isChecked(),hist_type=self.hist_type.currentData(),bins=self.bins.value(),time_traces=self.time_traces.isChecked(),objects_layout=self.objects_layout.currentData(),columns=self.columns.value(),frame=self.frame.value()-1 if self.current_only.isChecked() else None,
            spatial_a=self.spatial_a.currentData(),spatial_b=self.spatial_b.currentData(),spatial_mode=self.spatial_mode.currentData(),use_roi=self.use_roi.isChecked(),simulations=self.simulations.value(),seed=seed,radius_max=radius_max,**{k:f.currentData() for k,f in self.variables.items()})
        if p['mode']=='spatial':p['selected']=list(dict.fromkeys(i for i in (p['spatial_a'],p['spatial_b']) if i is not None))
        return workflow.validate_parameters(p)
    def visible_field(self,field,visible):
        field.setVisible(visible);label=self.field_form.labelForField(field)
        if label:label.setVisible(visible)
    def update_fields(self):
        mode=self.mode.currentData();objects=mode=='objects';scatter=mode=='2d' or objects and self.objects_layout.currentData()=='scatter'
        filament=mode!='spatial' and self.level.currentData()=='instances' and any(obj['kind']=='filaments' and self.sources.item(i).checkState()==QtCore.Qt.Checked for i,obj in enumerate(self.objects))
        self.filament_level.setVisible(filament);self.source_form.labelForField(self.filament_level).setVisible(filament)
        self.visible_field(self.scatter_mode,mode=='2d')
        self.visible_field(self.track_lines,mode=='2d' and self.level.currentData()=='instances' and any(obj['kind']=='tracks' and self.sources.item(i).checkState()==QtCore.Qt.Checked for i,obj in enumerate(self.objects)))
        z_visible=scatter and (objects or self.scatter_mode.currentData()=='scatter3d')
        for key,field in self.variables.items():self.visible_field(field,mode!='spatial' and (key=='y' or key=='x' and scatter or key=='z' and z_visible or key in ('color','size') and (scatter or objects) or key=='sort' and objects))
        for field,visible in ((self.hist_type,mode=='1d'),(self.bins,mode=='1d' and self.hist_type.currentData()=='histogram'),(self.time_traces,mode=='time'),(self.objects_layout,objects),(self.columns,objects and self.objects_layout.currentData() in ('gallery','time')),(self.current_only,objects),(self.frame,objects and self.current_only.isChecked())):self.visible_field(field,visible)
        self.spatial_box.setVisible(mode=='spatial');self.test_box.setVisible(mode!='spatial')
    def changed(self,*_):
        if self.loading or self.closed:return
        self.revision+=1;self.result=None;self.record=None;self.binding=None;self.saved=False;self.loading=True;self.history.setCurrentIndex(0);self.loading=False
        for model in self.models:model.set_rows([])
        self.graph_stack.setCurrentIndex(2);self.update_fields();self.message('设置已变化，计算后显示完整结果。');self.set_task_enabled(not self.host.busy)
    def comparison_changed(self,*_):
        if self.loading or self.closed:return
        self.revision+=1;self.saved=False;self.models[2].set_rows([])
        if self.result is not None:self.result['comparison']=None
        self.set_task_enabled(not self.host.busy)
    def capture_binding(self,indices):
        from weiview.filaments.filament_io import ARRAY_KEYS, RECORD_KEYS, SOMA_ARRAY_KEYS, SEED_ARRAY_KEYS, SPINE_ARRAY_KEYS, OPTIONAL_RECORD_KEYS
        keys=(*ARRAY_KEYS,*RECORD_KEYS,'summary','labels',*SOMA_ARRAY_KEYS,*SEED_ARRAY_KEYS,*SPINE_ARRAY_KEYS,*OPTIONAL_RECORD_KEYS)
        return [(self.host_sources[i],self.host_sources[i]['result'],self.host_sources[i]['frame'],self.host_sources[i]['channel'],tuple((key,self.host_sources[i]['result'].get(key)) for key in keys)) for i in indices]
    def binding_valid(self,binding):
        return self.host.dataset is self.dataset and tuple(self.dataset.spacing)==self.calibration[0] and self.dataset.unit==self.calibration[1] and self.dataset.data is self.calibration[2] and all(any(o is obj for o in self.host.objects) and obj['result'] is result and obj['frame']==frame and obj['channel']==channel and all(result.get(k) is v for k,v in arrays) for obj,result,frame,channel,arrays in binding)
    @QtCore.pyqtSlot(result=bool)
    def validate_pending_write(self):
        """Read controls on their GUI thread immediately before a writer starts."""
        return not self.closed and not self.cancel_event.is_set() and (self._write_preflight is None or bool(self._write_preflight()))

    def write_is_current(self):
        if self.closed:return False
        if QtCore.QThread.currentThread()==self.thread():return self.validate_pending_write()
        return QtCore.QMetaObject.invokeMethod(self,'validate_pending_write',QtCore.Qt.BlockingQueuedConnection,QtCore.Q_RETURN_ARG(bool))

    def job(self,title,work,accepted,*,writes=False,binding=None,preflight=None,current=None):
        if self.closed or self.running or self.host.busy or self.dataset is not self.host.dataset:return
        event=threading.Event();started=threading.Event();self.cancel_event=event;self.running=True;revision=self.revision;self._write_preflight=preflight;self.set_task_enabled(False)
        def calculate():
            try:
                workflow.check(event.is_set)
                if writes and (self.closed or self.host.dataset is not self.dataset or self.revision!=revision or binding is not None and not self.binding_valid(binding)):
                    raise InterruptedError('来源或参数已变化，未开始写入。')
                if writes and not self.write_is_current():raise InterruptedError('来源或参数已变化，未开始写入。')
                started.set();return work(event),None
            except Exception as exc:return None,str(exc)
        def done(payload):
            self.running=False;self._write_preflight=None
            if self.closed:return
            if self.close_after:self.discard();return
            value,error=payload
            if event.is_set():self.message('已请求取消；文件写入可能已开始，已写内容不回滚。' if writes and started.is_set() else '已取消，结果未提交。')
            elif self.host.dataset is not self.dataset or self.revision!=revision or binding is not None and not self.binding_valid(binding) or current is not None and not current():self.message('来源或参数已变化，迟到结果已丢弃。')
            elif error:self.message(error)
            else:accepted(value)
            self.set_task_enabled(True)
        self.host.run_job(title,calculate,done)
    def compute(self):
        if self.running or self.closed or self.host.busy:return
        try:
            p=self.parameters();self.sync_sources(p['selected'])
            if not self.parameters_match(p):raise ValueError('所选统计列不存在或来源已变化，请重新选择变量。')
            bounds=workflow.window_bounds(self.dataset.shape[-3:],self.dataset.spacing,self.host.roi_bounds() if p['use_roi'] else None)
        except (ValueError,TypeError) as exc:self.message(str(exc));return
        self.calibration=(tuple(self.dataset.spacing),self.dataset.unit,self.dataset.data);binding=self.capture_binding(p['selected']);objects=list(self.objects);unit=self.dataset.unit;spacing=tuple(self.dataset.spacing)
        def accepted(result):self.result=result;self.record=None;self.binding=binding;self.saved=False;self.show_result(result,True)
        self.message('正在计算完整数据；空间模拟可取消。')
        self.job('计算Vantage视图',lambda event:workflow.prepare_view(objects,p,unit,spacing=spacing,bounds=bounds,cancel=event.is_set),accepted,binding=binding,current=lambda:self.parameters_match(p))
    def show_result(self,result,fresh):
        p=result['parameters'];rows=result['rows'];self.models[0].set_rows(rows);self.models[1].set_rows(result['summary']);self.models[2].set_rows([result['comparison']] if result.get('comparison') else [])
        for i,key in enumerate(self.models[0].columns):self.tables[0].setColumnHidden(i,key.startswith('_v_') and key not in ('_v_group','_v_frame','_v_unit'))
        mode=p['mode']
        if mode=='objects':
            if fresh:self.object_view.set_data(self.objects,rows,layout=p['objects_layout'],color=p['color'],size=p['size'],sort=p['sort'],frame=p['frame'],columns=p['columns'],x=p['x'],y=p['y'],z=p['z']);self.graph_stack.setCurrentIndex(1)
            else:self.graph_stack.setCurrentIndex(2);self.views.setCurrentIndex(1)
        else:
            self.graph_stack.setCurrentIndex(0)
            if mode=='spatial':
                self.plot.set_spatial(result['spatial']);s=result['spatial'];self.models[2].set_rows([{k:v for k,v in s.items() if not isinstance(v,(list,tuple)) and not hasattr(v,'shape')}])
            else:self.plot.set_data(p['hist_type'] if mode=='1d' else p.get('scatter_mode','scatter') if mode=='2d' else 'time',result['time_rows'] if mode=='time' else rows,x=p['y'] if mode=='1d' else p['x'] if mode=='2d' else '_v_frame',y=p['y'],z=p['z'],color=p['color'],size=p['size'],bins=p['bins'],track_lines=p.get('track_lines',False))
        self.loading=True;groups=list(dict.fromkeys(r['_v_group'] for r in rows));old=[self.group_a.currentData(),self.group_b.currentData()]
        for field in (self.group_a,self.group_b):field.clear();[field.addItem(g,g) for g in groups]
        for i,field in enumerate((self.group_a,self.group_b)):field.setCurrentIndex(field.findData(old[i]) if old[i] in groups else min(i,len(groups)-1))
        if len(groups)>1 and self.group_a.currentData()==self.group_b.currentData():self.group_b.setCurrentIndex(next(i for i,g in enumerate(groups) if g!=self.group_a.currentData()))
        self.loading=False;self.message(f'{len(rows):,} 条完整记录 · {len(groups)} 组 · 长度单位 {result["context"]["unit"]}。'+('历史统计快照；对象几何需重新计算。' if not fresh else '图表和对象预览可能显示采样，导出保留全量。'))
    def point_picked(self,index):
        displayed=self.result or self.record
        if displayed is None or displayed['parameters']['mode']!='2d' or not 0<=index<self.models[0].rowCount():return
        target=self.proxies[0].mapFromSource(self.models[0].index(index,0));self.tables[0].selectRow(target.row());self.tables[0].scrollTo(target);self.views.setCurrentIndex(1)
    def fresh(self):
        if self.closed or self.result is None:return False
        if not self.binding_valid(self.binding):self.changed();self.message('来源已改变，请重新计算。');return False
        if not self.parameters_match(self.result['parameters']):self.changed();self.message('参数已改变，请重新计算。');return False
        return True

    def parameters_match(self,parameters):
        if self.closed:return False
        try:return self.parameters()==parameters
        except (ValueError,TypeError):return False
    def compare(self):
        if not self.fresh():return
        a,b=self.group_a.currentData(),self.group_b.currentData()
        if a is None or b is None or a==b:self.message('请选择两个不同分组。');return
        from weiview.measurements.vantage_stats import compare_groups
        result=self.result;key=result['parameters']['y'];test=self.test.currentData();unit=self.sample_unit.currentData();binding=self.binding
        def accepted(value):result['comparison']=value;self.models[2].set_rows([value]);self.views.setCurrentIndex(3);self.saved=False;self.message('检验已计算；样本单位、有效数和未定义原因在表中查看。')
        self.job('计算组间检验',lambda event:compare_groups(result['rows'],key,a,b,test=test,sample_unit=unit),accepted,binding=binding,current=lambda:self.parameters_match(result['parameters']) and (self.group_a.currentData(),self.group_b.currentData(),self.test.currentData(),self.sample_unit.currentData())==(a,b,test,unit))
    def remember(self):
        if not self.fresh() or self.saved:return
        result=self.result;binding=self.binding
        def accepted(record):
            record['title']=f'{record["parameters"]["mode"]} · {len(record["rows"]):,}条';self.host.vantage_records.append(record);self.saved=True;self.loading=True;self.history.addItem(record['title'],len(self.host.vantage_records)-1);self.loading=False;self.message('记录已加入当前会话；保存工程后保留。')
        self.job('保存Vantage记录',lambda event:workflow.json_ready(result),accepted,binding=binding,current=lambda:self.parameters_match(result['parameters']))
    def restore_options(self,p):
        p=workflow.validate_parameters(p)
        self.loading=True
        for i in range(self.sources.count()):self.sources.item(i).setCheckState(QtCore.Qt.Checked if i in p['selected'] else QtCore.Qt.Unchecked)
        for key in ('mode','scatter_mode','level','filament_level','group_by','hist_type','objects_layout','spatial_a','spatial_b','spatial_mode'):
            field=getattr(self,key);field.setCurrentIndex(field.findData(p[key]))
        self.refresh_variables()
        for key,field in self.variables.items():
            if p[key] is not None and field.findData(p[key])<0:field.addItem(p[key],p[key])
            field.setCurrentIndex(field.findData(p[key]))
        for key in ('bins','columns','simulations'):getattr(self,key).setValue(p[key])
        self.track_lines.setChecked(p['track_lines'])
        self.seed.setText(str(p['seed']));self.radius_max.setText(str(p['radius_max']));self.time_traces.setChecked(p['time_traces']);self.use_roi.setChecked(p['use_roi']);self.current_only.setChecked(p['frame'] is not None);self.frame.setValue((p['frame'] or 0)+1)
        self.loading=False;self.changed()
    def load_record(self,record):
        self.sync_sources()
        indices=workflow.resolve_history(self.objects,record['context']);p=workflow._map_parameters(record['parameters'],record['context'],indices) if indices is not None else dict(record['parameters'],selected=[],spatial_a=None,spatial_b=None)
        self.restore_options(p);self.record=record;self.saved=True;self.show_result(record,False)
        if indices is None:self.message('历史来源已改变或缺失；统计仍可查看/导出，重新计算需明确选择来源。')
        self.loading=True;index=next((i for i,r in enumerate(self.host.vantage_records) if r is record),None);self.history.setCurrentIndex(max(0,self.history.findData(index)));self.loading=False;self.set_task_enabled(not self.host.busy)
    def history_changed(self,*_):
        if self.loading:return
        index=self.history.currentData()
        if index is None:self.changed()
        else:self.load_record(self.host.vantage_records[index])
    def save_parameters(self):
        if self.closed or self.running or self.host.busy:return
        try:
            p=self.parameters();self.sync_sources(p['selected']);p=self.parameters()
            context=workflow.source_context(self.objects,p['selected'],self.dataset.unit);binding=self.capture_binding(p['selected'])
        except (ValueError,TypeError) as exc:self.message(str(exc));return
        revision=self.revision
        path,_=QtWidgets.QFileDialog.getSaveFileName(self,'保存Vantage参数','','JSON (*.json)')
        if self.closed or not path:return
        if self.revision!=revision or not self.parameters_match(p) or not self.binding_valid(binding):self.message('来源或参数已变化，未写入旧参数。');return
        self.job('保存视图参数',lambda event:workflow.save_parameters(path,p,context),lambda _:self.message('参数已保存。'),writes=True,binding=binding,preflight=lambda:self.parameters_match(p))
    def load_parameters(self):
        if self.closed or self.running or self.host.busy:return
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,'载入Vantage参数','','JSON (*.json)')
        if self.closed or self.host.dataset is not self.dataset:return
        if path:
            self.sync_sources();objects=list(self.objects);unit=self.dataset.unit
            self.job('载入视图参数',lambda event:workflow.resolve_parameters(objects,workflow.load_parameters(path),unit),self.restore_options)

    def export_current(self,result,revision):
        if self.closed:return False
        if self.revision!=revision or (self.result or self.record) is not result:
            self.message('来源或参数已变化，请重新选择要导出的结果。');return False
        return self.fresh() if self.result is result else True

    def export_dialog(self):
        if self.closed or self.running or self.host.busy:return
        result=self.result or self.record
        if result is None:return
        revision=self.revision
        path,_=QtWidgets.QFileDialog.getSaveFileName(self,'导出完整Vantage统计','','JSON (*.json)')
        if not path or not self.export_current(result,revision):return
        self.job('导出Vantage统计',lambda event:workflow.export_results(path,result),lambda _:self.message('已导出JSON和对应完整CSV；frame为零基。'),writes=True,binding=self.binding if self.result is result else None,preflight=lambda:self.export_current(result,revision))

    def export_chart(self, mode='screen'):
        result = self.result or self.record
        if self.closed or self.running or self.host.busy or not result:
            return
        objects = result['parameters']['mode'] == 'objects'
        if objects and self.result is None:
            self.message('请先重新计算历史记录中的对象几何。')
            return
        revision = self.revision
        source = self.object_view if objects else self.plot
        chart = ChartExport(self, source, objects=objects,
                            is_current=lambda: self.export_current(result, revision))
        chart.run(mode)

    def set_task_enabled(self,enabled):
        idle=enabled and not self.running and not self.closed;available=self.result is not None or self.record is not None
        self.controls.setEnabled(idle);self.views.setEnabled(idle);self.history.setEnabled(idle)
        self.compute_button.setEnabled(idle);self.cancel_button.setEnabled(self.running);self.export_button.setEnabled(idle and available)
        result = self.result or self.record
        objects = available and result['parameters']['mode'] == 'objects'
        can_capture = idle and available and (not objects or self.result is not None)
        self.chart_button.setEnabled(can_capture)
        self.vector_action.setVisible(not objects)
        self.test_button.setEnabled(idle and self.result is not None and self.result['parameters']['mode']!='spatial');self.remember_button.setEnabled(idle and self.result is not None and not self.saved)
        self.save_button.setEnabled(idle);self.load_button.setEnabled(idle)
    def reject(self):
        if self.running:self.close_after=True;self.cancel_event.set();self.message('正在取消，当前阶段结束后关闭。');return
        self.discard()
    def discard(self):self.cancel_event.set();self.closed=True;self.object_view.close_renderer();super().done(QtWidgets.QDialog.Rejected)
    def closeEvent(self,event):
        if self.running:self.reject();event.ignore();return
        self.closed=True;self.object_view.close_renderer();super().closeEvent(event)
