"""Explicit voxel-colocalization analysis, preview and derived-channel adapter."""
import copy,threading
import numpy as np
from weiview.app import save_paths
from weiview.colocalization.analysis_dialog_job import run_analysis_dialog_job
from PyQt5 import QtCore,QtWidgets
from weiview.app.widgets import heading, note, SliceCanvas, composite_slice
from weiview.measurements.statistics_model import StatisticsModel, StatisticsProxy
from weiview.app.screen_layout import fit_dialog_size
from weiview.filaments.filament_slice import AXES
from weiview.colocalization.coloc_scatter import ColocScatter


def integer(value,low,high):
    field=QtWidgets.QSpinBox();field.setRange(low,high);field.setValue(value);field.setKeyboardTracking(False);return field


def combo(items):
    field=QtWidgets.QComboBox();field.setSizeAdjustPolicy(field.AdjustToMinimumContentsLengthWithIcon);field.setMinimumContentsLength(9)
    for label,value in items:field.addItem(label,value)
    field.currentTextChanged.connect(field.setToolTip);return field


class NumberEdit(QtWidgets.QLineEdit):
    """Finite float entry without spin-box magnitude/precision clipping."""
    def __init__(self,value):super().__init__();self.setValue(value)
    def value(self):
        try:value=float(self.text())
        except ValueError:raise ValueError('请输入有效数值。') from None
        if not np.isfinite(value):raise ValueError('阈值必须为有限数值。')
        return value
    def setValue(self,value):self.setText(repr(float(value)))


def group(title,layout):
    box=QtWidgets.QGroupBox(title);form=QtWidgets.QFormLayout(box);form.setRowWrapPolicy(form.WrapLongRows);form.setFormAlignment(QtCore.Qt.AlignTop);layout.addWidget(box);return form


def error_text(exc):
    from weiview.colocalization.coloc_workflow import AutomaticThresholdError
    if isinstance(exc,AutomaticThresholdError):
        reasons=dict(insufficient_pairs='有效数据对少于3个',constant_channel='至少一个通道没有强度变化',
            nonpositive_relationship='不满足自动方法的正相关条件',unrepresentable_regression='回归数值不可表示',
            no_in_range_threshold_path='没有有效的阈值搜索范围',no_nonpositive_boundary='没有找到适用的低信号边界',unstable_boundary='阈值边界数值不稳定')
        return f'T {exc.frame+1} 自动阈值不适用：{reasons.get(exc.reason,exc.reason)}。未生成通道；可调整选区或使用手工阈值。'
    return str(exc)


class ColocTable(StatisticsModel):
    labels=dict(frame='T',pearson='Pearson r',manders_m1='阈上 tM1',manders_m2='阈上 tM2',threshold_a='阈值 A',threshold_b='阈值 B',
        selected_both='共定位体素',valid_voxels='有限体素',roi_voxels='选区体素',total_voxels='总体素',selected_a='A 阈上',selected_b='B 阈上')
    def headerData(self,section,orientation,role=QtCore.Qt.DisplayRole):
        if orientation==QtCore.Qt.Horizontal and role==QtCore.Qt.DisplayRole:return self.labels.get(self.columns[section],self.columns[section])
        return super().headerData(section,orientation,role)
    def data(self,index,role=QtCore.Qt.DisplayRole):
        if index.isValid() and role==QtCore.Qt.DisplayRole and self.columns[index.column()]=='frame':return str(super().data(index,QtCore.Qt.UserRole)+1)
        return super().data(index,role)


class ColocDialog(QtWidgets.QDialog):
    def __init__(self,host,record=None):
        super().__init__(host);self.host=host;self.dataset=host.dataset;self.record=record;self.result=None
        self.source_binding=host.image_processing_binding()
        self.loading=True;self.running=False;self.closed=False;self.revision=0;self.cancel_event=threading.Event();self.close_after=False;self.density_source=None;self.mask_binding=None
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose);self.setWindowModality(QtCore.Qt.WindowModal)
        self.setWindowTitle('共定位 · 选区、阈值与结果通道');self.resize(1220,850);self.setMinimumSize(780,560)
        outer=QtWidgets.QVBoxLayout(self);outer.addWidget(heading('体素共定位 · 选区 → 阈值 → 检查 → 创建通道'))
        outer.addWidget(note('计算使用三维原始体素；切片中的白色为阈上交集预览。此流程不进行通道配准，也不证明分子相互作用。'))
        split=QtWidgets.QSplitter();split.setChildrenCollapsible(False);outer.addWidget(split,1)
        self.controls=QtWidgets.QWidget();left=QtWidgets.QVBoxLayout(self.controls);left.setContentsMargins(2,0,8,4);left.setSpacing(10)
        self.scroll=QtWidgets.QScrollArea();self.scroll.setWidgetResizable(True);self.scroll.setMinimumWidth(285);self.scroll.setMaximumWidth(405);self.scroll.setWidget(self.controls)
        names=self.dataset.channel_names or [f'Channel {i+1}' for i in range(self.dataset.n_channels)]
        channels=[(f'{i+1} · {name}',i) for i,name in enumerate(names)]
        form=group('01 · 通道与时间',left);self.channel_a=combo(channels);self.channel_b=combo(channels)
        a=max(0,host.channel_combo.currentIndex());self.channel_a.setCurrentIndex(a);self.channel_b.setCurrentIndex(next(i for i in range(len(names)) if i!=a))
        form.addRow('通道 A',self.channel_a);form.addRow('通道 B',self.channel_b)
        self.frames=combo([('仅当前时间帧','current'),('逐帧分析整个序列','all')]);form.addRow('计算范围',self.frames)
        self.time=integer(host.current_frame+1,1,self.dataset.n_frames);form.addRow('预览 / 当前 T',self.time)
        form=group('02 · 选区与掩膜',left);self.use_roi=QtWidgets.QCheckBox('使用 XYZ 限定范围');self.use_roi.setChecked(host.crop_scope.isChecked());form.addRow(self.use_roi)
        self.roi_fields=[]
        try:roi=host.roi_bounds()
        except ValueError:
            if self.use_roi.isChecked():raise
            roi=host._full_roi_bounds()
        for axis,(lo,hi),length in zip('XYZ',roi,self.dataset.shape[-3:][::-1]):
            row=QtWidgets.QHBoxLayout();fields=(integer(lo,0,length-1),integer(hi,0,length-1));self.roi_fields.append(fields)
            for field in fields:row.addWidget(field)
            form.addRow(axis+' 含端点',row)
        self.mask_kind=combo([('不使用额外掩膜','none'),('指定通道 > 阈值','channel'),('指定标签对象 > 0','object')]);form.addRow('掩膜来源',self.mask_kind)
        self.mask_channel=combo(channels);self.mask_threshold=NumberEdit(0)
        self.mask_object=combo([(f'{o["name"]} · T{o["frame"]+1}',o['id']) for o in host.objects if 'labels' in o['result']])
        form.addRow('掩膜通道',self.mask_channel);form.addRow('掩膜阈值 >',self.mask_threshold);form.addRow('标签对象',self.mask_object);self.mask_form=form
        form.addRow(note('掩膜和 XYZ 范围取交集。标签对象仅用于其所属 T；完整时间序列请使用逐帧掩膜通道。'))
        form=group('03 · 阈值与随机化',left);self.threshold_mode=combo([('手工阈值','manual'),('自动阈值 · 独立 Costes 思路','auto')]);form.addRow('阈值方式',self.threshold_mode)
        self.threshold_a=NumberEdit(host.threshold.value());self.threshold_b=NumberEdit(host.threshold_b.value());form.addRow('A 阈值 >',self.threshold_a);form.addRow('B 阈值 >',self.threshold_b)
        self.quick=QtWidgets.QCheckBox('快速自动估计 · 最多262144对');form.addRow(self.quick)
        self.randomize=QtWidgets.QCheckBox('运行随机块置换检验');form.addRow(self.randomize)
        self.randomizations=integer(100,10,10000);form.addRow('置换次数',self.randomizations)
        row=QtWidgets.QHBoxLayout();self.blocks=[integer(3,1,10000) for _ in range(3)]
        for axis,field in zip('XYZ',self.blocks):field.setToolTip(axis+' 方向块宽度，体素');row.addWidget(field)
        form.addRow('块宽 XYZ / 体素',row)
        from weiview.colocalization.psf_blocks import PsfBlocksDialog
        self.psf_button = QtWidgets.QPushButton('由 PSF 半高全宽换算块宽…')
        self.psf_button.clicked.connect(lambda: PsfBlocksDialog(self).open())
        form.addRow(self.psf_button)
        self.seed=QtWidgets.QLineEdit('0');form.addRow('随机种子',self.seed)
        form.addRow(note('块宽应按成像分辨率设置，只影响置换检验。经验上尾 p 与“随机 r 更小的比例”分别报告，不混用名称。自动估计不适用时保留原输入。'))
        files=QtWidgets.QHBoxLayout();self.save_parameters_button=QtWidgets.QPushButton('保存参数…');self.load_parameters_button=QtWidgets.QPushButton('载入参数…')
        files.addWidget(self.save_parameters_button);files.addWidget(self.load_parameters_button);left.addLayout(files);left.addStretch()
        from weiview.app.workbench_ui import section_navigation
        section_navigation(split, self.scroll, ('通道与时间', '选区与掩膜', '阈值与检验'))
        right_widget=QtWidgets.QWidget();right=QtWidgets.QVBoxLayout(right_widget);right.setContentsMargins(6,0,0,0)
        self.preview_scroll=QtWidgets.QScrollArea();self.preview_scroll.setWidgetResizable(True)
        self.preview_scroll.setFrameShape(QtWidgets.QFrame.NoFrame);self.preview_scroll.setWidget(right_widget);split.addWidget(self.preview_scroll)
        nav=QtWidgets.QHBoxLayout();self.plane=combo([(p,p) for p in AXES]);self.index=integer(self.dataset.shape[-3]//2,0,self.dataset.shape[-3]-1)
        nav.addWidget(self.plane);nav.addWidget(self.index);self.fit_button=QtWidgets.QPushButton('适应');nav.addWidget(self.fit_button);nav.addStretch();right.addLayout(nav)
        self.views = QtWidgets.QTabWidget()
        comparison = QtWidgets.QWidget()
        compare_layout = QtWidgets.QVBoxLayout(comparison)
        compare_layout.setContentsMargins(0, 5, 0, 0)
        self.comparison = QtWidgets.QSplitter()
        self.comparison.setChildrenCollapsible(False)
        self.canvas = SliceCanvas('XY')
        self.scatter = ColocScatter()
        self.comparison.addWidget(self.canvas)
        self.comparison.addWidget(self.scatter)
        self.comparison.setSizes([400, 420])
        compare_layout.addWidget(self.comparison, 1)
        compare_layout.addWidget(note('白色为阈上交集。计算后可在密度图拖动 A 阈值，按住 Shift 拖动 B。修改后需重新计算统计。'))
        self.views.addTab(comparison, '切片与强度密度')
        right.addWidget(self.views, 1)
        self.preview_scroll.viewport().installEventFilter(self)
        statistics=QtWidgets.QWidget();statistics_layout=QtWidgets.QVBoxLayout(statistics);statistics_layout.setContentsMargins(0,4,0,0)
        self.result_info=note('设置参数后计算；只有检查后的新结果才能创建通道。');self.result_info.setMaximumHeight(64);statistics_layout.addWidget(self.result_info)
        self.model=ColocTable(self);self.proxy=StatisticsProxy(self);self.proxy.setSourceModel(self.model);self.table=QtWidgets.QTableView();self.table.setModel(self.proxy);self.table.setSortingEnabled(True)
        self.table.setAlternatingRowColors(True);self.table.setShowGrid(False);self.table.verticalHeader().hide();self.table.setSelectionBehavior(self.table.SelectRows);self.table.horizontalHeader().setDefaultSectionSize(110);statistics_layout.addWidget(self.table,1);self.views.addTab(statistics,'逐帧统计')
        split.setSizes([340,850]);split.setStretchFactor(1,1)
        self.status=note('结果通道为0/1；创建前不会修改场景。');self.status.setMaximumHeight(60);outer.addWidget(self.status)
        footer=QtWidgets.QHBoxLayout();self.compute_button=QtWidgets.QPushButton('计算 / 更新预览');self.compute_button.setProperty('role','run');self.cancel_button=QtWidgets.QPushButton('取消计算')
        self.export_button=QtWidgets.QPushButton('导出统计…');self.create_button=QtWidgets.QPushButton('创建结果通道 · 0/1');self.create_button.setProperty('role','primary');self.close_button=QtWidgets.QPushButton('关闭')
        for button in (self.compute_button,self.cancel_button,self.export_button):footer.addWidget(button)
        footer.addStretch()
        for button in (self.create_button,self.close_button):footer.addWidget(button)
        outer.addLayout(footer)
        for field in self.controls.findChildren(QtWidgets.QComboBox):field.currentIndexChanged.connect(self.changed)
        for field in self.controls.findChildren(QtWidgets.QLineEdit):
            if not isinstance(field.parentWidget(),QtWidgets.QAbstractSpinBox):field.textChanged.connect(self.changed)
        for field in self.controls.findChildren(QtWidgets.QSpinBox):
            if field is not self.time:field.valueChanged.connect(self.changed)
        for field in (self.quick,self.randomize,self.use_roi):field.toggled.connect(self.changed)
        self.time.valueChanged.connect(self.time_changed);self.plane.currentIndexChanged.connect(self.plane_changed);self.index.valueChanged.connect(self.refresh_preview);self.fit_button.clicked.connect(self.canvas.fit)
        self.scatter.thresholdsChanged.connect(self.scatter_changed);self.table.selectionModel().currentRowChanged.connect(self.table_changed)
        self.compute_button.clicked.connect(self.compute);self.cancel_button.clicked.connect(lambda:self.cancel_event.set());self.close_button.clicked.connect(self.reject)
        self.create_button.clicked.connect(self.create_channel);self.export_button.clicked.connect(self.export_dialog)
        self.save_parameters_button.clicked.connect(self.save_parameters);self.load_parameters_button.clicked.connect(self.load_parameters)
        for button in self.findChildren(QtWidgets.QPushButton):button.setAutoDefault(False)
        if record:
            self.restore_parameters(record['parameters']);self.show_rows(record['frames']);self.views.setCurrentWidget(statistics);self.message('已保存统计；重新计算后可更新密度图或创建新通道。')
        self.loading=False;self.update_fields();self.refresh_preview();self.set_task_enabled(True);fit_dialog_size(self)

    def eventFilter(self, obj, event):
        if event.type() == QtCore.QEvent.Resize and obj is self.preview_scroll.viewport():
            self.comparison.setOrientation(QtCore.Qt.Horizontal if event.size().width() >= 650 else QtCore.Qt.Vertical)
        return super().eventFilter(obj, event)

    def message(self,text):self.status.setText(text);self.status.setToolTip(text)
    def source_valid(self):return not self.closed and self.host.image_processing_current(self.source_binding)
    def parameters(self):
        from weiview.colocalization.coloc_workflow import validate_parameters
        params=dict(channel_a=self.channel_a.currentData(),channel_b=self.channel_b.currentData(),threshold_a=self.threshold_a.value(),threshold_b=self.threshold_b.value(),
            threshold_mode=self.threshold_mode.currentData(),frames=self.frames.currentData(),frame=self.time.value()-1 if self.frames.currentData()=='current' else None,
            roi=[[a.value(),b.value()] for a,b in self.roi_fields] if self.use_roi.isChecked() else None,
            mask_kind=self.mask_kind.currentData(),mask_channel=self.mask_channel.currentData(),mask_threshold=self.mask_threshold.value(),mask_object_id=self.mask_object.currentData(),
            randomizations=self.randomizations.value() if self.randomize.isChecked() else 0,block_xyz=[f.value() for f in self.blocks],seed=int(self.seed.text()),max_samples=262144 if self.quick.isChecked() else None,bins=128)
        return validate_parameters(self.dataset,params)

    def update_fields(self):
        kind=self.mask_kind.currentData()
        for field,visible in ((self.mask_channel,kind=='channel'),(self.mask_threshold,kind=='channel'),(self.mask_object,kind=='object')):
            field.setVisible(visible);self.mask_form.labelForField(field).setVisible(visible)
        for fields in self.roi_fields:
            for field in fields:field.setEnabled(self.use_roi.isChecked())
        self.quick.setEnabled(self.threshold_mode.currentData()=='auto')
        for field in (self.randomizations,self.seed,self.psf_button,*self.blocks):field.setEnabled(self.randomize.isChecked())
    def changed(self,*_):
        if self.loading or self.closed:return
        self.revision+=1;self.result=None;self.record=None;self.mask_binding=None;self.model.set_rows([]);self.update_fields();self.message('参数已变化，请重新计算。');self.result_info.setText('统计已失效，请重新计算；密度仅在来源和选区未改变时保留。');self.set_task_enabled(not self.host.busy)
        try:self.scatter.set_thresholds(self.threshold_a.value(),self.threshold_b.value())
        except ValueError:pass
        if self.density_key()!=self.density_source:
            self.clear_density()
            self.result_info.setText('来源或选区已变化；计算后显示当前密度和统计。')
        self.refresh_preview()
    def density_key(self):
        try:p=self.parameters()
        except (ValueError,TypeError):return None
        return {k:p[k] for k in ('channel_a','channel_b','roi','mask_kind','mask_channel','mask_threshold','mask_object_id')}|dict(frame=self.time.value()-1)
    def clear_density(self):
        try:a,b=self.threshold_a.value(),self.threshold_b.value()
        except ValueError:a,b=0.,0.
        self.scatter.set_density(np.empty((0,0),np.uint64),[0.],[0.],a,b);self.density_source=None
    def time_changed(self,*_):
        if self.loading:return
        if self.frames.currentData()=='current':self.changed()
        else:
            self.refresh_result();self.refresh_preview()
            if self.result is None and self.density_key()!=self.density_source:
                self.clear_density()
    def scatter_changed(self,a,b):
        self.loading=True;self.threshold_a.setValue(a);self.threshold_b.setValue(b);self.threshold_mode.setCurrentIndex(0);self.loading=False;self.changed()
    def plane_changed(self,*_):
        normal=AXES[self.plane.currentText()][2];self.index.setMaximum(self.dataset.shape[-3:][2-normal]-1);self.refresh_preview();self.canvas.fit()
    def label_input(self,params):
        if params['mask_kind']!='object':return None
        obj=next((o for o in self.host.objects if o['id']==params['mask_object_id']),None)
        if obj is None or 'labels' not in obj['result']:raise ValueError('标签对象已不存在，请重新选择。')
        return dict(id=obj['id'],frame=obj['frame'],labels=obj['result']['labels'])
    def binding_valid(self,binding):
        if binding is None:return True
        obj,frame,labels=binding
        return any(o is obj for o in self.host.objects) and obj['frame']==frame and obj['result'].get('labels') is labels

    def parameters_match(self,expected):
        try:draft=self.parameters()
        except (ValueError,TypeError):return False
        if expected['threshold_mode']=='auto':
            # The threshold edits show the computed values while automatic mode is active.
            draft.update(threshold_a=expected['threshold_a'],threshold_b=expected['threshold_b'])
        return draft==expected

    def result_valid(self,result,binding):
        return (self.source_valid() and self.result is result and self.binding_valid(binding)
                and self.parameters_match(result['parameters']))

    def clear_stale_result(self):
        self.clear_density();self.changed();self.message('来源或参数已改变，请重新计算。')
    def refresh_preview(self,*_):
        if self.loading or self.closed or not self.source_valid():return
        try:p=self.parameters();labels=self.label_input(p)
        except (ValueError,TypeError):return
        plane=self.plane.currentText();u,v,normal=AXES[plane];index=self.index.value();t=self.time.value()-1
        selection=(index,slice(None),slice(None)) if plane=='XY' else (slice(None),index,slice(None)) if plane=='XZ' else (slice(None),slice(None),index)
        a=self.dataset.volume(t,p['channel_a'])[selection];b=self.dataset.volume(t,p['channel_b'])[selection]
        states=[dict(self.host.channels[c],visible=True) for c in (p['channel_a'],p['channel_b'])]
        base_key=(id(self.dataset),plane,index,t,p['channel_a'],p['channel_b'],tuple((tuple(s['color']),s['low'],s['high'],s['gamma'],s['opacity']) for s in states))
        preview_key=(base_key,p['threshold_a'],p['threshold_b'],p['roi'],p['mask_kind'],p['mask_channel'],p['mask_threshold'],None if labels is None else (labels['frame'],id(labels['labels'])))
        if getattr(self,'preview_key',None)==preview_key:return
        if getattr(self,'base_key',None)!=base_key:self.base_rgb=composite_slice([a,b],states);self.base_key=base_key
        rgb=self.base_rgb.copy();domain=np.isfinite(a)&np.isfinite(b)
        if p['roi'] is not None:
            yy,xx=np.ogrid[:a.shape[0],:a.shape[1]];lo,hi=p['roi'][normal]
            domain&=(index>=lo)&(index<=hi)&(xx>=p['roi'][u][0])&(xx<=p['roi'][u][1])&(yy>=p['roi'][v][0])&(yy<=p['roi'][v][1])
        if p['mask_kind']=='channel':
            mask=self.dataset.volume(t,p['mask_channel'])[selection];domain&=np.isfinite(mask)&(mask>p['mask_threshold'])
        if labels is not None:domain&=(labels['frame']==t)&(labels['labels'][selection]>0)
        rgb[~domain]//=4;rgb[domain&(a>p['threshold_a'])&(b>p['threshold_b'])]=255
        spacing=np.asarray(self.dataset.spacing)[[u,v]];self.canvas.set_image(rgb,spacing,(-100,-100),self.dataset.unit)
        for item in self.canvas.crosshair:item.hide()
        self.preview_key=preview_key

    def job(self,title,work,accepted,*,writes=False,valid=None):
        return run_analysis_dialog_job(self,title,work,accepted,writes=writes,valid=valid,error_text=error_text)


    @QtCore.pyqtSlot(object,result=bool)
    def _validate_write(self,check):
        return not self.closed and bool(check())
    def compute(self):
        from weiview.colocalization.coloc_workflow import build_coloc
        try:p=self.parameters();label=self.label_input(p)
        except (ValueError,TypeError) as exc:self.message(str(exc));return
        dataset=self.dataset
        obj=next((o for o in self.host.objects if o['id']==p['mask_object_id']),None) if label is not None else None
        binding=(obj,label['frame'],label['labels']) if label is not None else None
        def accepted(result):
            if not self.binding_valid(binding):self.message('掩膜对象或所属时间已改变，结果已丢弃。');return
            self.result=result;self.record=None;self.mask_binding=binding;self.show_rows(result['frames']);self.refresh_result();self.message('计算完成，检查逐帧统计后可创建0/1通道。')
        self.job('计算体素共定位',lambda event:build_coloc(dataset,p,label_input=label,cancel=event.is_set),accepted,
                 valid=lambda:self.source_valid() and self.binding_valid(binding) and self.parameters_match(p))
    def show_rows(self,frames):self.model.set_rows([dict(frame=f['frame'],**f['metrics']) for f in frames])
    def table_changed(self,index,*_):
        if index.isValid():self.time.setValue(self.model.row_record(self.proxy.mapToSource(index).row())['frame']+1)
    def refresh_result(self):
        if self.result is None:return
        frame=next((r for r in self.result['frames'] if r['frame']==self.time.value()-1),None)
        if frame is None:return
        self.loading=True;self.threshold_a.setValue(frame['metrics']['threshold_a']);self.threshold_b.setValue(frame['metrics']['threshold_b']);self.loading=False
        auto=frame.get('automatic') or {};regression=dict(slope=auto['slope'],intercept=auto['intercept']) if auto.get('slope') is not None and auto.get('intercept') is not None else None
        self.scatter.set_density(frame['histogram'],frame['edges_a'],frame['edges_b'],self.threshold_a.value(),self.threshold_b.value(),regression=regression)
        self.density_source=self.density_key();random=frame.get('randomization')
        detail='未运行随机化检验。' if not random else '经验上尾 p = '+str(random.get('p_upper'))+'；随机 r 更小比例 = '+str(random.get('random_less_fraction'))
        if random and random.get('status') not in (None,'ok','completed'):
            reasons=dict(no_effective_exchangeable_blocks='没有可交换的有效块，可调整块宽或选区',observed_pearson_undefined='原始相关系数未定义')
            detail='随机化不可用：'+reasons.get(random.get('reason'),str(random.get('reason',random['status'])))
        estimate=(' · 自动估计 '+str(auto.get('sample_voxels'))+'/'+str(auto.get('full_voxels'))+' 对') if auto else ''
        self.result_info.setText('当前 T '+str(frame['frame']+1)+estimate+' · 指标在表格查看。\n'+detail)
        self.refresh_preview()

    def create_channel(self):
        if self.result is None:return
        result=self.result;dataset=self.dataset;binding=self.mask_binding
        if not self.result_valid(result,binding):self.clear_stale_result();return
        def work(event):
            from weiview.data_io.data import VolumeDataset
            if event.is_set():raise InterruptedError('已取消。')
            data=np.concatenate((dataset.data,result['coloc'][:,None].astype(dataset.data.dtype,copy=False)),axis=1)
            names=dataset.channel_names or [f'Channel {i+1}' for i in range(dataset.n_channels)]
            derived=VolumeDataset(data,spacing=dataset.spacing,unit=dataset.unit,source=dataset.source,name=dataset.name,
                channel_names=[*names,'Coloc · 0/1'],frame_times=dataset.frame_times,time_origin=dataset.time_origin,
                spatial_provenance=dataset.spatial_provenance)
            record=dict(context=copy.deepcopy(result['context']),parameters=copy.deepcopy(result['parameters']),frames=[{k:copy.deepcopy(f[k]) for k in ('frame','seed','metrics','automatic','randomization')} for f in result['frames']])
            return derived,record
        def accepted(payload):
            derived,record=payload
            if not self.host.accept_coloc_channel(dataset,derived,record):return
            self.dataset=derived;self.source_binding=self.host.image_processing_binding()
            self.result=None;self.record=record;self.mask_binding=None
            self.message('已追加 0/1 结果通道。Ctrl+Z 可撤销。')
            self.loading=True
            for field in (self.channel_a,self.channel_b,self.mask_channel):field.addItem(f'{derived.n_channels} · Coloc · 0/1',derived.n_channels-1)
            self.loading=False
        self.job('创建共定位结果通道',work,accepted,valid=lambda:self.result_valid(result,binding))

    def restore_parameters(self,p):
        for key in ('channel_a','channel_b','threshold_mode','frames','mask_kind','mask_channel'):
            field=getattr(self,key);field.setCurrentIndex(max(0,field.findData(p[key])))
        self.time.setValue((p.get('frame') or 0)+1)
        for key in ('threshold_a','threshold_b','mask_threshold'):getattr(self,key).setValue(p[key])
        self.use_roi.setChecked(p.get('roi') is not None)
        if p.get('roi') is not None:
            for fields,pair in zip(self.roi_fields,p['roi']):
                for field,value in zip(fields,pair):field.setValue(value)
        self.mask_object.setCurrentIndex(max(0,self.mask_object.findData(p.get('mask_object_id'))));self.randomize.setChecked(bool(p.get('randomizations')))
        self.randomizations.setValue(p.get('randomizations') or 100);self.seed.setText(str(p.get('seed',0)));self.quick.setChecked(p.get('max_samples') is not None)
        for field,value in zip(self.blocks,p.get('block_xyz',(3,3,3))):field.setValue(value)
    def save_parameters(self):
        from weiview.colocalization.coloc_workflow import save_parameters, source_context
        try:p=self.parameters()
        except (ValueError,TypeError) as exc:self.message(str(exc));return
        context=source_context(self.dataset,p);revision=self.revision
        path=save_paths.choose_save_path(self,'保存共定位参数',self.host.save_destination('共定位参数.json'),
                                        'JSON (*.json)','.json',('.json',))
        if not path or self.closed:return
        def valid():return self.source_valid() and self.revision==revision and self.parameters_match(p)
        if not valid():self.message('选择文件期间参数已改变，请重新保存。');return
        self.job('保存共定位参数',lambda event:save_parameters(path,p,context),lambda _:self.message('参数已保存。'),
                 writes=True,valid=valid)
    def load_parameters(self):
        from weiview.colocalization.coloc_workflow import load_parameters, resolve_parameters
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,'载入共定位参数','','JSON (*.json)')
        if not path:return
        def accepted(p):
            self.loading=True;self.restore_parameters(p);self.loading=False;self.changed()
        dataset=self.dataset;frame=self.time.value()-1
        self.job('载入共定位参数',lambda event:resolve_parameters(dataset,load_parameters(path),frame=frame),accepted)
    def export_dialog(self):
        from weiview.colocalization.coloc_workflow import export_results
        result=self.result or self.record
        if not result:return
        binding=self.mask_binding;revision=self.revision;live=self.result is result
        def valid():
            return self.result_valid(result,binding) if live else (self.source_valid() and self.record is result and self.revision==revision)
        if not valid():self.clear_stale_result();return
        path=save_paths.choose_save_path(self,'导出共定位统计',self.host.save_destination('共定位.json'),'JSON (*.json)','.json',('.json',))
        if not path or self.closed:return
        if not valid():self.clear_stale_result();return
        self.job('导出共定位统计',lambda event:export_results(path,result),lambda _:self.message('已导出 JSON 和逐帧 CSV。'),
                 writes=True,valid=valid)
    def set_task_enabled(self,enabled):
        idle=enabled and not self.running and not self.closed
        self.controls.setEnabled(idle);self.views.setEnabled(idle);self.table.setEnabled(idle)
        self.compute_button.setEnabled(idle);self.create_button.setEnabled(idle and self.result is not None);self.export_button.setEnabled(idle and (self.result is not None or self.record is not None));self.cancel_button.setEnabled(self.running);self.cancel_button.setVisible(self.running)
        self.plane.setEnabled(idle);self.index.setEnabled(idle);self.fit_button.setEnabled(idle)
    def reject(self):
        if self.running:self.close_after=True;self.cancel_event.set();self.message('正在取消，当前计算阶段结束后关闭。');return
        self.discard()
    def discard(self):self.cancel_event.set();self.closed=True;super().done(QtWidgets.QDialog.Rejected)
    def closeEvent(self,event):
        if self.running:self.reject();event.ignore();return
        self.closed=True;super().closeEvent(event)
