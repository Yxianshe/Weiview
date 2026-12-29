"""Explicit, cached multicomponent cell workflow with physical slice previews."""
import copy
import time
import numpy as np
from PyQt5 import QtCore,QtGui,QtWidgets
from weiview.cells.cell_recipe import default_cell_recipe, validate_cell_recipe, resolve_cell_recipe, save_cell_recipe, load_cell_recipe
from weiview.cells.cell_scene import compute_cell_model, component_specs, export_cell_model_bundle
from weiview.measurements.statistics_model import StatisticsModel
from weiview.app.widgets import SliceCanvas, composite_slice, heading, note, NoWheelEdits
from weiview.app.screen_layout import fit_dialog_size


def _combo(items):
    field=QtWidgets.QComboBox()
    for text,value in items:field.addItem(text,value)
    return field


def _integer(value):
    field=QtWidgets.QSpinBox();field.setRange(0,2147483647);field.setValue(value);field.setKeyboardTracking(False)
    return field


class ParameterNumber(QtWidgets.QDoubleSpinBox):
    """Keep input precision while showing short, readable decimal values."""
    def textFromValue(self,value):
        text=super().textFromValue(value)
        return text.rstrip('0').rstrip(self.locale().decimalPoint()) if self.decimals() else text


def _number(value,low=0,high=1e12):
    field=ParameterNumber();field.setDecimals(9);field.setRange(low,high)
    field.setKeyboardTracking(False);field.setValue(value);return field


def _physical(value=0,positive=False):return _number(value,1e-9 if positive else 0)


def _form(parent):
    form=QtWidgets.QFormLayout(parent);form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
    return form


class VesicleSettings(QtWidgets.QGroupBox):
    def __init__(self,dialog,number,spec=None):
        super().__init__('囊泡类型');self.dialog=dialog
        form=_form(self)
        self.name=QtWidgets.QLineEdit(f'Type {number}')
        self.channel=dialog.channel_field();self.channel.setCurrentIndex(dialog.dataset.n_channels-1)
        self.source=dialog.import_field('spots')
        self.diameter=_physical(3*min(dialog.dataset.spacing),True)
        self.threshold=_number(dialog.body_threshold.value(),-1e18,1e18)
        self.background_sigma=_physical()
        for label,field in [('名称',self.name),('来源',self.source),('原始通道',self.channel),
            ('球直径',self.diameter),('强度阈值 >',self.threshold),('背景尺度',self.background_sigma)]:form.addRow(label,field)
        remove=QtWidgets.QPushButton('移除此类型');remove.setAutoDefault(False);remove.clicked.connect(lambda:dialog.remove_vesicle(self));form.addRow(remove)
        self.source.currentIndexChanged.connect(self.source_changed)
        dialog.watch(self.name,self.channel,self.source,self.diameter,self.threshold,self.background_sigma)
        if spec:
            inactive=dialog.mode.currentData() not in ('body_vesicles','all')
            self.name.setText(spec['name']);dialog.set_channel(self.channel,spec['channel'],allow_missing=inactive)
            for key in ('diameter','threshold','background_sigma'):getattr(self,key).setValue(spec[key])
            dialog.set_import(self.source,spec['import_object'],allow_missing=inactive)
        self.source_changed()

    def source_changed(self,*_):
        obj=self.source.currentData();imported=obj is not None
        if imported and '_missing_import' not in obj:self.channel.setCurrentIndex(obj['channel'])
        for field in (self.channel,self.diameter,self.threshold,self.background_sigma):field.setEnabled(not imported)

    def spec(self):
        obj=self.source.currentData()
        return dict(name=self.name.text(),channel=self.dialog.channel_spec(self.channel),
            diameter=self.diameter.value(),threshold=self.threshold.value(),background_sigma=self.background_sigma.value(),
            import_object=self.dialog.import_reference(self.source))


class CellWorkflow(QtWidgets.QDialog):
    def __init__(self,host,recipe=None):
        super().__init__(host);self.host=host;self.dataset=host.dataset;self.frame=host.current_frame
        self.prepared=None;self.running=False;self.closed=False;self.loading=True;self.revision=0;self.cached_revision=-1
        self.vesicle_widgets=[];self.roi_recorded=False;self.nucleus_recorded=False
        self._input_binding=None;self._body_imported=False;self._body_detection_channel=None
        self._wheel=NoWheelEdits(self)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose);self.setWindowModality(QtCore.Qt.WindowModal)
        self.setWindowTitle('细胞组合 · Cells');self.resize(1160,810);self.setMinimumSize(740,480)
        outer=QtWidgets.QVBoxLayout(self);outer.setSpacing(8)
        outer.addWidget(heading('细胞组合 · 胞体 / 细胞核 / 多类囊泡'))
        self.context=note(f'{self.dataset.name or "Volume"} · T {self.frame+1} · 参数长度单位 {self.dataset.unit}；强度阈值使用原始数值。')
        outer.addWidget(self.context)
        split=QtWidgets.QSplitter();outer.addWidget(split,1)
        scroll=QtWidgets.QScrollArea();scroll.setWidgetResizable(True);scroll.setMinimumWidth(270)
        self.settings=QtWidgets.QWidget();left=QtWidgets.QVBoxLayout(self.settings);left.setContentsMargins(2,0,8,5);left.setSpacing(10)
        scroll.setWidget(self.settings)
        self.mode=_combo([('仅胞体','body'),('胞体 + 细胞核','body_nuclei'),('胞体 + 囊泡','body_vesicles'),('胞体 + 细胞核 + 囊泡','all')])
        left.addWidget(self.mode)
        body=QtWidgets.QGroupBox('01 · 胞体');form=_form(body);left.addWidget(body)
        self.body_source=self.import_field('labels');self.body_source.installEventFilter(self._wheel)
        self.body_source.setToolTip('选择已有Surface或Cells时保留胞体分割和ID，重新测量当前原始通道及组件归属。手工编辑可先在独立Surface中完成。')
        self.body_channel=self.channel_field();self.body_mode=_combo([('胞质强度','cytoplasm'),('细胞膜边界','membrane')])
        self.body_threshold=_number(0,-1e18,1e18);self.body_sigma=_physical();self.body_background_sigma=_physical()
        self.body_seed_distance=_physical(5*min(self.dataset.spacing),True);self.body_min_voxels=_integer(20)
        for label,field in [('来源',self.body_source),('原始通道',self.body_channel),('输入类型',self.body_mode),('强度阈值 >',self.body_threshold),
            ('平滑尺度',self.body_sigma),('背景尺度',self.body_background_sigma),('无核种子间距',self.body_seed_distance),('最小体素数',self.body_min_voxels)]:form.addRow(label,field)
        self.nucleus_group=QtWidgets.QGroupBox('02 · 细胞核');form=_form(self.nucleus_group);left.addWidget(self.nucleus_group)
        self.nucleus_channel=self.channel_field();self.nucleus_source=self.import_field('labels')
        self.nucleus_threshold=_number(0,-1e18,1e18);self.nucleus_sigma=_physical();self.nucleus_background_sigma=_physical()
        self.nucleus_split_distance=_physical();self.nucleus_min_voxels=_integer(20)
        for label,field in [('来源',self.nucleus_source),('原始通道',self.nucleus_channel),('强度阈值 >',self.nucleus_threshold),
            ('平滑尺度',self.nucleus_sigma),('背景尺度',self.nucleus_background_sigma),('拆分间距（0 关闭）',self.nucleus_split_distance),('最小体素数',self.nucleus_min_voxels)]:form.addRow(label,field)
        self.vesicle_group=QtWidgets.QGroupBox('03 · 囊泡类型');self.vesicle_layout=QtWidgets.QVBoxLayout(self.vesicle_group)
        self.add_type=QtWidgets.QPushButton('＋ 添加一种囊泡');self.add_type.clicked.connect(lambda:self.add_vesicle())
        self.vesicle_layout.addWidget(self.add_type);left.addWidget(self.vesicle_group)
        roi=QtWidgets.QGroupBox('分析范围');form=_form(roi);left.addWidget(roi)
        self.use_roi=QtWidgets.QCheckBox('仅计算以下 ROI（不修改原图）');form.addRow(self.use_roi);self.roi_fields=[]
        bounds=host.roi_bounds()
        for axis,n,pair in zip('XYZ',self.dataset.shape[-3:][::-1],bounds):
            a=_integer(pair[0]);b=_integer(pair[1]);a.setMaximum(n-1);b.setMaximum(n-1)
            row=QtWidgets.QHBoxLayout();row.addWidget(a);row.addWidget(QtWidgets.QLabel('至'));row.addWidget(b)
            form.addRow(axis,row);self.roi_fields.append((a,b))
            a.valueChanged.connect(self.roi_changed);b.valueChanged.connect(self.roi_changed)
        files=QtWidgets.QHBoxLayout();load=QtWidgets.QPushButton('载入参数…');save=QtWidgets.QPushButton('保存参数…')
        load.clicked.connect(self.load_parameters);save.clicked.connect(self.save_parameters);files.addWidget(load);files.addWidget(save);left.addLayout(files)
        left.addWidget(note('膜模式依赖边界证据；开放的膜可能与背景连通。核按最大重叠归属，囊泡按中心体素归属；无归属保留为 0，不推测最近细胞。'))
        left.addStretch()
        from weiview.app.workbench_ui import section_navigation
        section_navigation(split, scroll, ('胞体', '细胞核', '囊泡', '范围'))
        right=QtWidgets.QWidget();panel=QtWidgets.QVBoxLayout(right);panel.setContentsMargins(8,0,0,0);split.addWidget(right)
        controls=QtWidgets.QHBoxLayout();self.plane=_combo([(p,p) for p in ('XY','XZ','YZ')]);self.index=_integer(0);self.index.setPrefix('层 ')
        self.source_channel=self.channel_field();self.source_channel.setToolTip('预览原始通道；不影响检测参数')
        for w in (self.plane,self.index,self.source_channel):controls.addWidget(w)
        fit=QtWidgets.QPushButton('适应');fit.clicked.connect(lambda:self.canvas.fit());controls.addWidget(fit);panel.addLayout(controls)
        self.canvas=SliceCanvas('XY');self.canvas.setMinimumHeight(150);panel.addWidget(self.canvas,3)
        self.markers=self.canvas.scene_.addPath(QtGui.QPainterPath());self.markers.setZValue(5)
        self.slider=QtWidgets.QSlider(QtCore.Qt.Horizontal);panel.addWidget(self.slider)
        visibility=QtWidgets.QHBoxLayout();self.show_body=QtWidgets.QCheckBox('胞体 · 青绿');self.show_nuclei=QtWidgets.QCheckBox('细胞核 · 紫')
        self.show_vesicles=QtWidgets.QCheckBox('囊泡 · 橙色截面')
        for w in (self.show_body,self.show_nuclei,self.show_vesicles):w.setChecked(True);visibility.addWidget(w);w.toggled.connect(self.refresh)
        panel.addLayout(visibility)
        self.component=QtWidgets.QComboBox();panel.addWidget(self.component)
        self.table=QtWidgets.QTableView();self.table_model=StatisticsModel(self);self.table.setModel(self.table_model)
        self.table.setAlternatingRowColors(True);self.table.setMinimumHeight(90);self.table.horizontalHeader().setDefaultSectionSize(115)
        panel.addWidget(self.table,2)
        split.setStretchFactor(0,0);split.setStretchFactor(1,1);split.setSizes([335,800])
        self.status=note('调整参数后点击“计算预览”。创建将复用此结果。');outer.addWidget(self.status)
        footer=QtWidgets.QHBoxLayout();self.compute_button=QtWidgets.QPushButton('计算预览');self.compute_button.setProperty('role','primary')
        self.compute_button.clicked.connect(self.compute);footer.addWidget(self.compute_button)
        self.export_button=QtWidgets.QPushButton('导出组合结果…');self.export_button.clicked.connect(self.export);footer.addWidget(self.export_button);footer.addStretch()
        self.create_button=QtWidgets.QPushButton('创建细胞组合');self.create_button.setProperty('role','run');self.create_button.clicked.connect(self.create);footer.addWidget(self.create_button)
        self.close_button=QtWidgets.QPushButton('关闭');self.close_button.clicked.connect(self.reject);footer.addWidget(self.close_button);outer.addLayout(footer)
        self.watch(self.mode,self.body_source,self.body_channel,self.body_mode,self.body_threshold,self.body_sigma,self.body_background_sigma,self.body_seed_distance,self.body_min_voxels,
            self.nucleus_channel,self.nucleus_source,self.nucleus_threshold,self.nucleus_sigma,self.nucleus_background_sigma,self.nucleus_split_distance,self.nucleus_min_voxels)
        self.use_roi.toggled.connect(self.roi_changed)
        self.mode.currentIndexChanged.connect(self.mode_changed);self.nucleus_source.currentIndexChanged.connect(self.nucleus_source_changed)
        self.body_source.currentIndexChanged.connect(self.body_source_changed)
        self.plane.currentIndexChanged.connect(self.plane_changed);self.index.valueChanged.connect(self.slider.setValue)
        self.slider.valueChanged.connect(self.index.setValue);self.index.valueChanged.connect(self.refresh);self.source_channel.currentIndexChanged.connect(self.refresh)
        self.component.currentIndexChanged.connect(self.table_changed)
        for button in self.findChildren(QtWidgets.QPushButton):button.setAutoDefault(False)
        self.apply_recipe(recipe or default_cell_recipe(self.dataset,max(0,host.channel_combo.currentIndex())))
        self.loading=False;self.mode_changed();self.plane_changed();self.refresh();fit_dialog_size(self)

    def channel_field(self):
        names=self.dataset.channel_names or ['未命名通道']*self.dataset.n_channels
        return _combo([(f'{i+1} · {name or "未命名通道"}',i) for i,name in enumerate(names)])

    def channel_spec(self,field):
        index=field.currentIndex()
        value=field.currentData()
        if isinstance(value,dict) and '_missing_channel' in value:return copy.deepcopy(value['_missing_channel'])
        return dict(index=index,name=(self.dataset.channel_names[index] or None) if self.dataset.channel_names else None)

    def set_channel(self,field,spec,allow_missing=False):
        for i in range(field.count()-1,-1,-1):
            if isinstance(field.itemData(i),dict):field.removeItem(i)
        if spec['name']:
            matches=[i for i,name in enumerate(self.dataset.channel_names) if name==spec['name']]
            index=matches[0] if len(matches)==1 else -1
        else:index=spec['index']
        if not 0<=index<self.dataset.n_channels:
            if not allow_missing:raise ValueError(f'通道缺失、不唯一或超出范围：{spec["name"] or spec["index"]+1}')
            field.addItem('不可用 · '+str(spec['name'] or spec['index']+1),{'_missing_channel':copy.deepcopy(spec)})
            field.setCurrentIndex(field.count()-1);return
        field.setCurrentIndex(index)

    def import_field(self,kind):
        field=QtWidgets.QComboBox();field.addItem('从原始图像检测',None)
        field.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon);field.setMinimumContentsLength(12);field.setMinimumWidth(0)
        for obj in self.host.objects:
            result=obj['result'];eligible=('labels' in result and obj['kind'] in ('surface','cells')) if kind=='labels' else obj['kind']=='spots'
            if eligible and obj['frame']==self.frame:
                field.addItem(f'{obj["name"]} · #{obj["id"]}',obj)
        return field

    def import_reference(self,field):
        obj=field.currentData()
        if obj is None:return None
        return copy.deepcopy(obj['_missing_import']) if '_missing_import' in obj else dict(name=obj['name'],kind=obj['kind'])

    def set_import(self,field,reference,allow_missing=False):
        for i in range(field.count()-1,0,-1):
            if '_missing_import' in field.itemData(i):field.removeItem(i)
        if reference is None:field.setCurrentIndex(0);return
        matches=[i for i in range(1,field.count()) if all(field.itemData(i)[key]==reference[key] for key in ('name','kind'))]
        if len(matches)!=1:
            if not allow_missing:raise ValueError(f'组件来源缺失或不唯一：{reference["name"]}')
            field.addItem('不可用 · '+reference['name'],{'_missing_import':copy.deepcopy(reference)})
            field.setCurrentIndex(field.count()-1);return
        field.setCurrentIndex(matches[0])

    def watch(self,*fields):
        for field in fields:
            if isinstance(field,QtWidgets.QComboBox):field.currentIndexChanged.connect(self.changed)
            elif isinstance(field,QtWidgets.QLineEdit):field.textChanged.connect(self.changed)
            elif isinstance(field,QtWidgets.QCheckBox):field.toggled.connect(self.changed)
            else:field.valueChanged.connect(self.changed)

    def changed(self,*_):
        if self.loading:return
        self.revision+=1
        if self.prepared is not None:self.status.setText('参数已变化，请重新计算。画面保留上次结果。')
        self.update_actions()

    def roi_changed(self,*_):
        if not self.loading:self.roi_recorded=True
        self.changed()

    def mode_changed(self,*_):
        mode=self.mode.currentData();self.nucleus_group.setEnabled(mode in ('body_nuclei','all'))
        self.nucleus_group.setVisible(mode in ('body_nuclei','all'));self.vesicle_group.setVisible(mode in ('body_vesicles','all'))
        if not self.loading and mode in ('body_nuclei','all'):self.nucleus_recorded=True
        self.vesicle_group.setEnabled(mode in ('body_vesicles','all'));self.nucleus_source_changed()

    def nucleus_source_changed(self,*_):
        obj=self.nucleus_source.currentData()
        if obj is not None and '_missing_import' not in obj:self.nucleus_channel.setCurrentIndex(obj['channel'])
        for field in (self.nucleus_channel,self.nucleus_threshold,self.nucleus_sigma,self.nucleus_background_sigma,self.nucleus_split_distance,self.nucleus_min_voxels):field.setEnabled(obj is None)

    def body_source_changed(self,*_):
        obj=self.body_source.currentData();imported=obj is not None
        if imported:
            if not self._body_imported:self._body_detection_channel=self.body_channel.currentIndex()
            if '_missing_import' not in obj:self.body_channel.setCurrentIndex(obj['channel'])
        elif self._body_imported and self._body_detection_channel is not None:
            self.body_channel.setCurrentIndex(self._body_detection_channel)
        self._body_imported=imported
        for field in (self.body_channel,self.body_mode,self.body_threshold,self.body_sigma,self.body_background_sigma,self.body_seed_distance,self.body_min_voxels):field.setEnabled(not imported)

    def add_vesicle(self,spec=None):
        widget=VesicleSettings(self,len(self.vesicle_widgets)+1,spec);self.vesicle_widgets.append(widget)
        self.vesicle_layout.insertWidget(self.vesicle_layout.count()-1,widget);self.changed();return widget

    def remove_vesicle(self,widget):
        self.vesicle_widgets.remove(widget);self.vesicle_layout.removeWidget(widget);widget.deleteLater();self.changed()

    def recipe(self):
        obj=self.nucleus_source.currentData()
        body=dict(channel=self.channel_spec(self.body_channel),mode=self.body_mode.currentData(),threshold=self.body_threshold.value(),
            sigma=self.body_sigma.value(),background_sigma=self.body_background_sigma.value(),seed_distance=self.body_seed_distance.value(),min_voxels=self.body_min_voxels.value())
        reference=self.import_reference(self.body_source)
        if reference is not None:body['import_object']=reference
        nuclei=dict(channel=self.channel_spec(self.nucleus_channel),threshold=self.nucleus_threshold.value(),sigma=self.nucleus_sigma.value(),
            background_sigma=self.nucleus_background_sigma.value(),split_distance=self.nucleus_split_distance.value(),min_voxels=self.nucleus_min_voxels.value(),
            import_object=self.import_reference(self.nucleus_source))
        roi=dict(bounds=[[a.value(),b.value()] for a,b in self.roi_fields],apply=False) if self.roi_recorded or self.use_roi.isChecked() else None
        return validate_cell_recipe(dict(version=1,unit=self.dataset.unit,mode=self.mode.currentData(),body=body,
            nuclei=nuclei if self.nucleus_recorded or self.mode.currentData() in ('body_nuclei','all') else None,
            vesicles=[w.spec() for w in self.vesicle_widgets],roi=roi))

    def apply_recipe(self,recipe):
        recipe=validate_cell_recipe(recipe);resolve_cell_recipe(recipe,self.dataset,objects=self.host.objects,frame=self.frame)
        previous=self.loading;self.loading=True
        try:
            self._body_imported=False;self._body_detection_channel=None
            self.nucleus_recorded=recipe['nuclei'] is not None;self.roi_recorded=recipe['roi'] is not None
            self.mode.setCurrentIndex(self.mode.findData(recipe['mode']));body=recipe['body'];self.set_channel(self.body_channel,body['channel'])
            self.body_mode.setCurrentIndex(self.body_mode.findData(body['mode']))
            for key in ('threshold','sigma','background_sigma','seed_distance','min_voxels'):getattr(self,'body_'+key).setValue(body[key])
            self.set_import(self.body_source,body.get('import_object'));self.body_source_changed()
            nuclei=recipe['nuclei'] or dict(channel=body['channel'],threshold=body['threshold'],sigma=0,background_sigma=0,split_distance=0,min_voxels=20,import_object=None)
            inactive_nuclei=recipe['mode'] not in ('body_nuclei','all')
            self.set_channel(self.nucleus_channel,nuclei['channel'],allow_missing=inactive_nuclei)
            for key in ('threshold','sigma','background_sigma','split_distance','min_voxels'):getattr(self,'nucleus_'+key).setValue(nuclei[key])
            self.set_import(self.nucleus_source,nuclei['import_object'],allow_missing=inactive_nuclei)
            for widget in self.vesicle_widgets[:]:self.remove_vesicle(widget)
            for spec in recipe['vesicles']:self.add_vesicle(spec)
            if recipe['roi']:
                for (a,b),(lo,hi) in zip(self.roi_fields,recipe['roi']['bounds']):a.setValue(lo);b.setValue(hi)
            self.use_roi.setChecked(False);self.source_channel.setCurrentIndex(self.body_channel.currentIndex());self.mode_changed()
        finally:
            self.loading=previous
            self.changed()

    def save_parameters(self):
        try:
            recipe=self.recipe();path,_=QtWidgets.QFileDialog.getSaveFileName(self,'保存细胞组合参数','','JSON (*.json)')
            if path:save_cell_recipe(path,recipe)
        except (ValueError,OSError) as exc:self.status.setText(str(exc))

    def load_parameters(self):
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,'载入细胞组合参数','','JSON (*.json)')
        if path:
            try:self.apply_recipe(load_cell_recipe(path))
            except (ValueError,OSError) as exc:self.status.setText(str(exc))

    def inputs_current(self,binding=None):
        binding=self._input_binding if binding is None else binding
        if self.dataset is not self.host.dataset:return False
        if binding is None:return True
        data,spacing,unit,names,sources=binding
        if self.dataset.data is not data or tuple(self.dataset.spacing)!=spacing or self.dataset.unit!=unit or tuple(self.dataset.channel_names)!=names:return False
        if not sources:return True
        owners={id(obj):obj for obj in self.host.objects};counts={}
        for obj in self.host.objects:
            key=tuple(obj.get(k) for k in ('name','kind','frame'));counts[key]=counts.get(key,0)+1
        for obj,result,metadata in sources:
            if id(obj) not in owners or obj['result'] is not result or tuple(obj.get(k) for k in ('name','kind','frame','channel'))!=metadata or counts.get(metadata[:3])!=1:return False
        return True

    def update_actions(self):
        valid_inputs=self.inputs_current()
        current=self.prepared is not None and self.cached_revision==self.revision and valid_inputs
        if self.prepared is not None and not valid_inputs:self.status.setText('组件来源或原始数据已改变，请重新计算。画面保留上次结果。')
        idle=not self.running and not self.host.busy
        self.compute_button.setEnabled(idle);self.close_button.setEnabled(idle)
        self.create_button.setEnabled(current and idle);self.export_button.setEnabled(current and idle)

    def compute(self):
        if self.running or self.host.busy:return
        try:
            recipe=self.recipe();resolved=resolve_cell_recipe(recipe,self.dataset,objects=self.host.objects,frame=self.frame)
        except ValueError as exc:self.status.setText(str(exc));return
        sources=[resolved.get('body_object'),resolved.get('nucleus_object'),*(v['object'] for v in resolved['vesicles'])]
        refs=tuple((obj,obj['result'],tuple(obj.get(k) for k in ('name','kind','frame','channel'))) for obj in sources if obj is not None)
        binding=(self.dataset.data,tuple(self.dataset.spacing),self.dataset.unit,tuple(self.dataset.channel_names),refs)
        revision=self.revision;use_roi=self.use_roi.isChecked();objects=tuple(dict(obj) for obj in self.host.objects)
        self.running=True;self.settings.setEnabled(False);self.status.setText('正在计算完整分辨率模型…');self.update_actions()
        def calculate():
            started=time.perf_counter()
            try:return compute_cell_model(self.dataset,recipe,frame=self.frame,use_roi=use_roi,objects=objects),None,time.perf_counter()-started
            except Exception as exc:return None,str(exc),time.perf_counter()-started
        def accept(payload):
            self.running=False;self.settings.setEnabled(True)
            value,error,seconds=payload
            if self.closed or self.dataset is not self.host.dataset:return
            if error:self.status.setText('计算未完成：'+error);self.update_actions();return
            if revision!=self.revision:self.status.setText('参数已变化，请重新计算。');self.update_actions();return
            if not self.inputs_current(binding):self.status.setText('组件来源或原始数据已改变，本次结果未应用。');self.update_actions();return
            self._input_binding=binding
            self.prepared=value;self.cached_revision=revision;self.seconds=seconds
            self.component.blockSignals(True);self.component.clear()
            for spec in component_specs(value):self.component.addItem(spec['name'],spec['role'])
            self.component.blockSignals(False);self.table_changed();self.refresh()
            counts=[f'{spec["name"]} {len(spec["result"]["rows"])}' for spec in component_specs(value)]
            orphan=sum(row.get('cell_id',0)==0 for spec in component_specs(value)[1:] for row in spec['result']['rows'])
            scope='完整图像' if value['bounds'] is None else f'ROI {value["bounds"]}'
            self.status.setText(' · '.join(counts)+f' · 无归属组件 {orphan} · {scope} · {seconds*1000:.1f} ms')
            self.update_actions()
        self.host.run_job('计算细胞组合',calculate,accept)

    def plane_changed(self,*_):
        axis={'XY':0,'XZ':1,'YZ':2}[self.plane.currentText()];n=self.dataset.shape[-3:][axis]
        for field in (self.slider,self.index):field.blockSignals(True);field.setRange(0,n-1);field.setValue(n//2);field.blockSignals(False)
        self.refresh();self.canvas.fit()

    def table_changed(self,*_):
        specs=component_specs(self.prepared) if self.prepared else []
        index=self.component.currentIndex();self.table_model.set_rows(specs[index]['result']['rows'] if 0<=index<len(specs) else [])

    def refresh(self,*_):
        if self.closed:return
        plane=self.plane.currentText();axis={'XY':0,'XZ':1,'YZ':2}[plane];index=self.index.value();channel=self.source_channel.currentIndex()
        state=dict(self.host.channels[channel],visible=True)
        image=composite_slice([np.take(self.dataset.volume(self.frame,channel),index,axis=axis)],[state])
        model=self.prepared['model'] if self.prepared else None
        if model:
            for result,enabled,color in ((model['cells'],self.show_body.isChecked(),np.array([35,191,157])),
                (model.get('nuclei'),self.show_nuclei.isChecked(),np.array([179,117,236]))):
                if result is None or not enabled:continue
                labels=np.take(result['labels'],index,axis=axis);mask=labels>0
                colors=color*(.72+.28*(labels[mask]%5)/4)[:,None]
                image[mask]=(image[mask]*.52+colors*.48).astype(np.uint8)
        a,b,normal={'XY':(0,1,2),'XZ':(0,2,1),'YZ':(1,2,0)}[plane];spacing=self.dataset.spacing
        self.canvas.set_image(image,(spacing[a],spacing[b]),(-100,-100),self.dataset.unit)
        for item in self.canvas.crosshair:item.hide()
        path=QtGui.QPainterPath()
        if model and self.show_vesicles.isChecked():
            for spec in model['vesicles']:
                if 'radii_xyz' in spec['result']:
                    from weiview.spots.spot_geometry import axes_for_spots
                    points=np.asarray(spec['result']['points']);axes=np.asarray(axes_for_spots(spec['result']),dtype=float)
                    distance=np.abs(points[:,normal]-index*spacing[normal]);present=distance<=axes[:,normal]
                    selected=axes[present];depth=distance[present]
                    fraction=np.divide(depth,selected[:,normal],out=np.zeros_like(depth),where=selected[:,normal]!=0)
                    cross=selected[:,[a,b]]*np.sqrt(np.maximum(0,1-fraction**2))[:,None]
                    for point,half in zip(points[present],cross):
                        path.addEllipse(QtCore.QPointF(point[a]+spacing[a]*.5,point[b]+spacing[b]*.5),float(half[0]),float(half[1]))
                    continue
                points=spec['result']['points'];radii=spec['result']['radii'];distance=np.abs(points[:,normal]-index*spacing[normal]);present=distance<=radii
                for point,radius,delta in zip(points[present],radii[present],distance[present]):
                    r=max(float(np.sqrt(max(0,radius**2-delta**2))),min(spacing[a],spacing[b])*.15)
                    path.addEllipse(QtCore.QPointF(point[a]+spacing[a]*.5,point[b]+spacing[b]*.5),r,r)
        self.markers.setPen(QtGui.QPen(QtGui.QColor('#e6952a'),0));self.markers.setPath(path);self.update_actions()

    def create(self):
        self.update_actions()
        if not self.create_button.isEnabled():return
        prepared=self.prepared;self.accept();self.host.accept_cell_model(prepared)

    def export(self):
        self.update_actions()
        if not self.export_button.isEnabled():return
        path,_=QtWidgets.QFileDialog.getSaveFileName(self,'导出细胞组合','','Cells 组合 (*.npz)')
        self.update_actions()
        if path and self.export_button.isEnabled():
            prepared=self.prepared
            self.host.run_job('导出细胞组合',lambda:export_cell_model_bundle(path,prepared),lambda paths:self.status.setText(f'已导出 {len(paths)} 个数据、元数据与统计文件。'))

    def done(self,value):
        if self.running or self.host.busy:return
        self.closed=True;super().done(value)

    def closeEvent(self,event):
        if self.running or self.host.busy:event.ignore()
        else:self.done(QtWidgets.QDialog.Rejected);event.accept()
