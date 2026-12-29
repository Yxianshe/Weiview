"""Calibrated filament graph drafts, guided paths and explicit graph edits."""
import copy
import threading
import time
import numpy as np
from PyQt5 import QtCore,QtGui,QtWidgets
from weiview.analysis import analysis
from weiview.data_io.data import sample_range
from weiview.filaments.filament_io import load_filament, save_filament
from weiview.filaments.filament_slice import AXES, clipped_edges, nearest_edge
from weiview.measurements.statistics_model import StatisticsModel
from weiview.app.widgets import SliceCanvas, composite_slice, heading, note, NoWheelEdits
from weiview.app.screen_layout import fit_dialog_size


NUMBER_MAX=float(np.finfo(float).max)
POSITIVE_MIN=float(np.finfo(float).tiny)


class Number(QtWidgets.QDoubleSpinBox):
    """Compact scientific display; native values retain full double precision."""
    def __init__(self,value=0,low=0,high=NUMBER_MAX):
        super().__init__();self.setDecimals(323)
        locale=QtCore.QLocale.c();locale.setNumberOptions(QtCore.QLocale.RejectGroupSeparator);self.setLocale(locale)
        self._validator=QtGui.QDoubleValidator(self);self._validator.setNotation(QtGui.QDoubleValidator.ScientificNotation);self._validator.setLocale(locale)
        self.setRange(low,high);self.setValue(value);self.setKeyboardTracking(False)
        self.setStepType(QtWidgets.QAbstractSpinBox.AdaptiveDecimalStepType)
        self.lineEdit().textEdited.connect(self._begin_edit)
        self.editingFinished.connect(self._finish_edit)
        self.valueChanged.connect(self._update_tooltip);self._update_tooltip()
        self._wheel_filter=NoWheelEdits(self);self.installEventFilter(self._wheel_filter);self.lineEdit().installEventFilter(self._wheel_filter)
    def textFromValue(self,value):
        if not getattr(self,'_editing',False):return format(float(value),'.4g')
        text=repr(float(value));return text[:-2] if text.endswith('.0') else text
    def valueFromText(self,text):
        if not getattr(self,'_editing',False) and text.strip()==format(self.value(),'.4g'):return self.value()
        value,ok=self.locale().toDouble(text.strip())
        return value if ok and np.isfinite(value) else self.value()
    def validate(self,text,position):
        if not hasattr(self,'_validator'):return super().validate(text,position)
        if not getattr(self,'_editing',False) and text.strip()==format(self.value(),'.4g'):return QtGui.QValidator.Acceptable,text,position
        self._validator.setRange(self.minimum(),self.maximum(),323)
        return self._validator.validate(text,position)
    def _begin_edit(self,*_):self._editing=True
    def _finish_edit(self):
        self.interpretText();self._editing=False
        with QtCore.QSignalBlocker(self.lineEdit()):self.lineEdit().setText(self.textFromValue(self.value()))
    def focusInEvent(self,event):
        self._editing=True
        with QtCore.QSignalBlocker(self.lineEdit()):self.lineEdit().setText(self.textFromValue(self.value()))
        super().focusInEvent(event)
    def _update_tooltip(self,*_):
        self.setToolTip('完整数值：'+repr(self.value())+'\n显示4位有效数字；点入可编辑完整值，支持科学计数法。')
    def minimumSizeHint(self):
        size=super().minimumSizeHint();size.setWidth(110);return size
    def sizeHint(self):
        size=self.minimumSizeHint();size.setWidth(140);return size


def integer(value,minimum=0,maximum=2147483647):
    field=QtWidgets.QSpinBox();field.setRange(minimum,maximum);field.setValue(value);field.setKeyboardTracking(False);return field


def combo(items):
    field=QtWidgets.QComboBox()
    for text,value in items:field.addItem(text,value)
    return field


def group(title,parent):
    box=QtWidgets.QGroupBox(title);form=QtWidgets.QFormLayout(box)
    form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows);parent.addWidget(box);return form


class GraphStatus(QtWidgets.QLabel):
    """Keep the footer reachable; retain the complete worker/error message."""
    def __init__(self,text):
        super().__init__();self.setWordWrap(True);self.setProperty('muted',True)
        self.setMaximumHeight(self.fontMetrics().height()*3+8);self.setText(text)
    def setText(self,text):
        super().setText(text);self.setToolTip(text);self.setAccessibleDescription(text)


def prepare_graph_dialog(dialog):
    # Long translated labels must wrap within the parameter column. Full-row
    # explanations retain height-for-width, without enlarging the field column.
    for form in dialog.findChildren(QtWidgets.QFormLayout):
        form.setFormAlignment(QtCore.Qt.AlignTop)
        for row in range(form.rowCount()):
            item=form.itemAt(row,QtWidgets.QFormLayout.LabelRole)
            if item and isinstance(item.widget(),QtWidgets.QLabel):
                label=item.widget();label.setWordWrap(True);label.setFixedWidth(120)
    for button in dialog.findChildren(QtWidgets.QPushButton):
        button.setAutoDefault(False);button.setDefault(False)
    for label in dialog.findChildren(QtWidgets.QLabel):
        if label.property('heading'):label.setWordWrap(True)
    dialog.canvas.setAccessibleName('科学图像预览')


def enable_form_field(field,enabled):
    field.setEnabled(enabled);label=field.parentWidget().layout().labelForField(field)
    if label is not None:label.setEnabled(enabled)


class _SlicePaths:
    """One current slice: cached unselected chunks, exact selected strokes."""
    def __init__(self,lines,ids,types):
        self.lines=lines;self.ids=ids;self.types=types;self.blocks=[]
        for start in range(0,len(lines),64):
            stop=min(start+64,len(lines));paths=[QtGui.QPainterPath(),QtGui.QPainterPath()]
            for line,kind in zip(lines[start:stop],types[start:stop]):self.stroke(paths[int(kind)],line)
            self.blocks.append((start,stop,paths))

    @staticmethod
    def stroke(path,line):
        p,q=line;path.moveTo(float(p[0]),float(p[1]));path.lineTo(float(q[0]),float(q[1]))

    def paths(self,selected):
        mask=np.isin(self.ids,list(selected));paths=[QtGui.QPainterPath() for _ in range(3)]
        for start,stop,cached in self.blocks:
            if not mask[start:stop].any():
                for path,block in zip(paths,cached):
                    if block.isEmpty() and block.elementCount():path.moveTo(block.currentPosition())
                    else:path.addPath(block)
            else:
                for line,kind,chosen in zip(self.lines[start:stop],self.types[start:stop],mask[start:stop]):
                    self.stroke(paths[2 if chosen else int(kind)],line)
        return paths


def empty_graph():
    return dict(points=np.empty((0,3)),edges=np.empty((0,2),np.int64),radii=np.empty(0),node_ids=np.empty(0,np.int64),
        edge_ids=np.empty(0,np.int64),edge_types=np.empty(0,np.uint8),segment_ids=np.empty(0,np.int64),
        node_degrees=np.empty(0,np.int64),node_component_ids=np.empty(0,np.int64),rows=[],branches=[],
        filament_meta=dict(version=1,next_node_id=1,next_edge_id=1))


class NodeModel(QtCore.QAbstractTableModel):
    columns=('节点 ID','X','Y','Z','半径')
    def __init__(self,parent=None):super().__init__(parent);self.graph=empty_graph()
    def set_graph(self,graph):self.beginResetModel();self.graph=graph;self.endResetModel()
    def rowCount(self,parent=QtCore.QModelIndex()):return 0 if parent.isValid() else len(self.graph['points'])
    def columnCount(self,parent=QtCore.QModelIndex()):return 0 if parent.isValid() else 5
    def data(self,index,role=QtCore.Qt.DisplayRole):
        if not index.isValid() or role not in (QtCore.Qt.DisplayRole,QtCore.Qt.UserRole):return None
        row,column=index.row(),index.column()
        value=int(self.graph['node_ids'][row]) if column==0 else float(self.graph['radii'][row]) if column==4 else float(self.graph['points'][row,column-1])
        return value if role==QtCore.Qt.UserRole else str(value) if column==0 else f'{value:.6g}'
    def headerData(self,section,orientation,role=QtCore.Qt.DisplayRole):
        if role!=QtCore.Qt.DisplayRole:return None
        return self.columns[section] if orientation==QtCore.Qt.Horizontal else str(section+1)


class GraphStatisticsModel(StatisticsModel):
    labels=dict(id='ID',length='长度',edge_type='类型',is_terminal='末端',mean_radius='平均半径',
        min_radius='最小半径',max_radius='最大半径',node_count='节点数',edge_count='边数',component_id='分量 ID',
        branch_count='分支数',endpoint_count='末端节点数',junction_count='连接节点数',cycle_rank='独立环数',
        tube_volume='管段体积估计',centerline_mean_intensity='中心线原始均值',centerline_min_intensity='中心线原始最小值',
        centerline_max_intensity='中心线原始最大值',centerline_sum_intensity='中心线原始总和',centerline_sample_count='有效采样数',
        start_node_id='起始节点 ID',end_node_id='终止节点 ID',is_cycle='闭环',node_ids='节点 ID 列表',edge_ids='边 ID 列表',
        terminal_node_ids='末端节点列表',x='中心 X',y='中心 Y',z='中心 Z',voxel_count='体素数',volume='体积',
        mean_intensity='原始强度均值',min_intensity='原始强度最小值',max_intensity='原始强度最大值',
        sum_intensity='原始强度总和',radius='半径',equivalent_diameter='等效直径',soma_id='胞体 ID',associated_node_count='关联节点数',
        label='分类标注',prediction='Keep 评分',keep_score='Keep 评分',score='种子响应',manual='手动添加',raw_intensity='原始强度',response='响应',
        diameter='尺度直径',local_mean='局部均值',local_std='局部标准差',gradient_magnitude='物理梯度',straightness='端点直距 / 长度')

    def headerData(self,section,orientation,role=QtCore.Qt.DisplayRole):
        if orientation==QtCore.Qt.Horizontal and 0<=section<len(self.columns):
            key=self.columns[section]
            if role==QtCore.Qt.DisplayRole:return self.labels.get(key,key)
            if role==QtCore.Qt.ToolTipRole:return key
        return super().headerData(section,orientation,role)

    def data(self,index,role=QtCore.Qt.DisplayRole):
        if role==QtCore.Qt.DisplayRole:
            value=super().data(index,QtCore.Qt.UserRole)
            if value is None:return super().data(index,role)
            key=self.columns[index.column()]
            if key=='edge_type':return {0:'Segment',1:'Spine'}.get(value,'—')
            if key=='label' and isinstance(value,(int,np.integer)):return {0:'未标注',1:'Keep',2:'Discard'}.get(value,str(value))
            if key in ('prediction','keep_score') and value<0:return '未预测'
            if key in ('is_terminal','is_cycle'):return '是' if value else '否'
        return super().data(index,role)


class FilamentEditor(QtWidgets.QDialog):
    def __init__(self,host,obj=None,parameters=None):
        super().__init__(host);self.host=host;self.obj=obj;self.dataset=host.dataset
        self.frame=obj['frame'] if obj else host.current_frame;self.channel=obj['channel'] if obj else max(0,host.channel_combo.currentIndex())
        self.volume=self.dataset.volume(self.frame,self.channel);self.spacing=np.asarray(self.dataset.spacing)
        self._source_data=self.dataset.data;self._source_metadata=(tuple(self.dataset.shape),tuple(self.dataset.spacing),self.dataset.unit,tuple(self.dataset.channel_names))
        self._preview_image_state=None;self._preview_image_data=None;self._preview_image_soma=None
        self._preview_geometry_state=None;self._preview_geometry_arrays=None;self._preview_paths=None
        from weiview.filaments.manual_soma import SomaCandidateCache
        self.manual_soma_cache=SomaCandidateCache()
        self.base_result=obj['result'] if obj else None;self.draft=empty_graph();self.history=[];self.seed_dialog=None;self.seed_tool_parameters={};self.reusable_seed_models={}
        self.spine_dialog=None;self.spine_tool_parameters={};self.reusable_spine_model=None
        self.depth_dialog=None;self.depth_tool_parameters={}
        self.running=False;self.closed=False;self.dirty=False;self.loading=True;self.cancel_event=threading.Event()
        self.scene_selection_level=None;self.scene_selection_ids=();self.selected_node_ids=()
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose);self.setWindowModality(QtCore.Qt.WindowModal)
        self.setWindowTitle('丝状结构 · 胞体、路径与分支编辑');self.resize(1200,820);self.setMinimumSize(730,510)
        outer=QtWidgets.QVBoxLayout(self);outer.setSpacing(8);outer.addWidget(heading('Filaments · 胞体 / 路径 / 分支 / 直径'))
        name=obj['name'] if obj else '新建丝状结构'
        outer.addWidget(note(f'{name} · T {self.frame+1} · 通道 {self.channel+1} · {self.dataset.unit}。操作先进入草稿，点击应用后更新场景。'))
        split=QtWidgets.QSplitter();outer.addWidget(split,1)
        scroll=QtWidgets.QScrollArea();scroll.setWidgetResizable(True);scroll.setMinimumWidth(260)
        self.settings=QtWidgets.QWidget();left=QtWidgets.QVBoxLayout(self.settings);left.setContentsMargins(2,0,8,5);left.setSpacing(9)
        scroll.setWidget(self.settings)
        form=group('01 · 原图与自动骨架',left)
        low,high=sample_range(self.volume);params=obj.get('params',{}) if obj else {}
        self.threshold=Number(params.get('threshold',low*.5+high*.5),-NUMBER_MAX)
        self.min_voxels=integer(params.get('min_voxels',20));self.auto_radius=QtWidgets.QCheckBox('骨架生成后拟合体素边界半径');self.auto_radius.setChecked(True)
        form.addRow('原始强度阈值 >',self.threshold);form.addRow('最小体素数',self.min_voxels);form.addRow(self.auto_radius)
        self.allow_loops = QtWidgets.QCheckBox('允许骨架成环')
        self.allow_loops.setChecked(params.get('allow_loops', host.allow_loops.isChecked()))
        self.allow_loops.setToolTip('取消后按物理边长保留最小生成树。仅用于生成骨架，不修改已有手绘路径。')
        form.addRow(self.allow_loops)
        skeleton=QtWidgets.QPushButton('从阈值生成骨架草稿');skeleton.clicked.connect(self.skeleton);form.addRow(skeleton)
        form.addRow(note('此操作替换整个草稿，可撤销。骨架采用 Lee 细化，分支是图路径，不等同于专有自动追踪。'))
        self.seed_button=QtWidgets.QPushButton('种子 / Keep-Discard 分类…');self.seed_button.clicked.connect(self.open_seed_editor);form.addRow(self.seed_button)
        self.spine_button=QtWidgets.QPushButton('棘突来源 / 头部与连接…');self.spine_button.clicked.connect(self.open_spine_editor);form.addRow(self.spine_button)
        self.depth_button=QtWidgets.QPushButton('投影描画 / 自动寻深…');self.depth_button.clicked.connect(self.open_depth_editor);form.addRow(self.depth_button)
        form=group('02 · 胞体 / Soma',left)
        self.soma_channel=combo([(f'{c+1} · {self.dataset.channel_names[c] if self.dataset.channel_names else "通道"}',c) for c in range(self.dataset.n_channels)])
        self.soma_channel.setCurrentIndex(self.channel)
        self.soma_threshold=Number(low*.5+high*.5,-NUMBER_MAX)
        self.soma_diameter=Number(10*min(self.spacing),POSITIVE_MIN);self.soma_min_diameter=Number(0)
        self.soma_min_voxels=integer(20,1);self.soma_smoothing=Number(0)
        self.soma_split=QtWidgets.QCheckBox('按物理距离峰拆分相连胞体');self.soma_split.setChecked(True)
        self.soma_distance=Number(0);self.soma_source_preview=QtWidgets.QCheckBox('切片显示胞体源通道')
        for title,field in (('胞体源通道',self.soma_channel),('原始强度阈值 >',self.soma_threshold),
            ('估计胞体直径',self.soma_diameter),('最小等效直径',self.soma_min_diameter),
            ('最小体素数',self.soma_min_voxels),('平滑 σ（物理单位）',self.soma_smoothing),('最大关联距离',self.soma_distance)):form.addRow(title,field)
        form.addRow(self.soma_split);form.addRow(self.soma_source_preview)
        self.measure_diameter=QtWidgets.QCheckBox('画布直径测量 · 胞体');form.addRow(self.measure_diameter)
        self.soma_detect_button=QtWidgets.QPushButton('检测胞体并关联草稿');self.soma_detect_button.clicked.connect(self.detect_somas);form.addRow(self.soma_detect_button)
        self.soma_add_button=QtWidgets.QPushButton('切片点选补加胞体');self.soma_add_button.clicked.connect(lambda:self.pick_mode.setCurrentIndex(self.pick_mode.findData('add_soma')));form.addRow(self.soma_add_button)
        form.addRow(note('点选模式在当前切片点击胞体内部，仅加入该完整候选；已有胞体和丝状图保留，重叠时不覆盖。源通道和阈值使用本组设置；按应用才写入场景。'))
        clear=QtWidgets.QPushButton('移除胞体（可撤销）');clear.clicked.connect(self.clear_somas);form.addRow(clear)
        form.addRow(note('直径控制拆分峰间距，不强制胞体尺寸。关联按最近前景体素中心距离，不自动连线；表格选胞体可设为路径起点。'))
        form=group('03 · 路径起点 / 终点',left);self.coordinate_fields={}
        self.start_id=QtWidgets.QLineEdit();self.start_id.setPlaceholderText('可选已有节点 ID')
        self.end_id=QtWidgets.QLineEdit();self.end_id.setPlaceholderText('可选已有节点 ID')
        for key,title,id_field in (('start','起点',self.start_id),('end','终点',self.end_id)):
            row=QtWidgets.QHBoxLayout();row.addWidget(id_field);pick=QtWidgets.QPushButton('选定');pick.clicked.connect(lambda _=False,k=key:self.select_endpoint(k));row.addWidget(pick)
            form.addRow(title+' ID',row);fields=[]
            for axis,size,spacing in zip('XYZ',self.volume.shape[::-1],self.spacing):
                field=Number((size//2)*spacing,0,(size-1)*spacing);fields.append(field)
                field.valueChanged.connect(lambda _value,k=key:self.coordinate_changed(k));form.addRow(title+' '+axis,field)
            self.coordinate_fields[key]=fields
        form.addRow(note('预览中 Shift＋右键设起点，Shift＋左键设终点；再点击“寻路并加入草稿”。胞体模式 Shift＋左键补胞体。'))
        self.radius=Number(min(self.spacing)*.5,POSITIVE_MIN);form.addRow('新增节点半径',self.radius)
        self.new_type=combo([('Segment · 线段',0),('Spine · 手工注释',1)]);form.addRow('新增边类型',self.new_type)
        connect=QtWidgets.QPushButton('已有节点直线重连');connect.clicked.connect(self.connect);form.addRow(connect)
        form=group('04 · 强度引导最短路径',left)
        self.weight=Number(8);self.strict=QtWidgets.QCheckBox('仅允许严格超过强度阈值的体素')
        self.max_expansions=integer(2000000,1,100000000);form.addRow('强度代价权重',self.weight);form.addRow('搜索节点上限',self.max_expansions);form.addRow(self.strict)
        self.use_roi=QtWidgets.QCheckBox('只在以下 ROI 内寻路');form.addRow(self.use_roi);self.roi_fields=[]
        for axis,size,(lo,hi) in zip('XYZ',self.volume.shape[::-1],host.roi_bounds()):
            a=integer(lo,0,size-1);b=integer(hi,0,size-1);row=QtWidgets.QHBoxLayout();row.addWidget(a);row.addWidget(QtWidgets.QLabel('至'));row.addWidget(b)
            form.addRow(axis,row);self.roi_fields.append((a,b))
        trace=QtWidgets.QPushButton('寻路并加入草稿');trace.setProperty('role','primary');trace.clicked.connect(self.trace);form.addRow(trace)
        form.addRow(note('26 邻接强度加权 A*；优先明亮信号，仍需人工检查。不是专有 AutoPath，也不进行隐藏降采样。'))
        form=group('05 · 选择与编辑',left)
        self.edge_ids=QtWidgets.QLineEdit();self.edge_ids.setPlaceholderText('稳定边 ID，逗号或空格分隔');form.addRow('已选边 ID',self.edge_ids)
        remove=QtWidgets.QPushButton('断开 / 删除所选边');remove.clicked.connect(self.delete);form.addRow(remove)
        form.addRow(note('预览中按住 X＋左键：在光标处分开连接，保留两侧几何；可撤销，应用后才更新场景。'))
        types=QtWidgets.QHBoxLayout()
        for text,value in (('设为 Segment',0),('标注为 Spine',1)):
            button=QtWidgets.QPushButton(text);button.clicked.connect(lambda _=False,v=value:self.retype(v));types.addWidget(button)
        form.addRow(types)
        self.terminal_length=Number(3*min(self.spacing));form.addRow('末端长度 <',self.terminal_length)
        prune=QtWidgets.QPushButton('一次删除短末端分支');prune.clicked.connect(self.prune);form.addRow(prune)
        refit=QtWidgets.QPushButton('按阈值掩膜重拟合节点半径');refit.clicked.connect(self.refit);form.addRow(refit)
        form.addRow(note('此处改类型是手工注释；自动候选在棘突窗口准备并记录来源。半径拟合来自阈值距离变换，不保证真实亚体素管径。'))
        form=group('06 · 显示',left)
        self.show_segments=QtWidgets.QCheckBox('显示 Segment');self.show_segments.setChecked(True)
        self.show_spines=QtWidgets.QCheckBox('显示 Spine');self.show_spines.setChecked(True)
        self.show_somas=QtWidgets.QCheckBox('显示胞体');self.show_somas.setChecked(True)
        self.show_seeds=QtWidgets.QCheckBox('显示种子点');self.show_seeds.setChecked(True)
        self.show_spine_heads=QtWidgets.QCheckBox('显示棘突头部候选');self.show_spine_heads.setChecked(True)
        self.soma_mode=combo([('胞体表面','surface'),('起始点 · 等体积球','points')])
        self.tubes=QtWidgets.QCheckBox('场景使用物理半径管状显示')
        self.color_by=combo([('统一颜色','uniform'),('按类型','type'),('按分支 ID','branch'),('按局部直径','diameter')])
        for field in (self.show_segments,self.show_spines,self.show_somas,self.show_seeds,self.show_spine_heads,self.tubes):form.addRow(field);field.toggled.connect(self.style_changed)
        form.addRow('胞体表示',self.soma_mode);self.soma_mode.currentIndexChanged.connect(self.style_changed)
        form.addRow('场景颜色',self.color_by);self.color_by.currentIndexChanged.connect(self.style_changed)
        files=QtWidgets.QHBoxLayout();load=QtWidgets.QPushButton('导入图…');load.clicked.connect(self.import_graph);files.addWidget(load)
        export=QtWidgets.QPushButton('导出图与统计…');export.clicked.connect(self.export_graph);files.addWidget(export);left.addLayout(files);left.addStretch()
        from weiview.app.workbench_ui import section_navigation
        section_navigation(split, scroll, ('骨架', '胞体', '端点', '寻路', '编辑', '显示'))
        panel=QtWidgets.QWidget();self.preview_panel=panel;right=QtWidgets.QVBoxLayout(panel);right.setContentsMargins(8,0,0,0);split.addWidget(panel)
        row=QtWidgets.QHBoxLayout();self.plane=combo([(p,p) for p in AXES]);self.index=integer(0)
        self.pick_mode=combo([('选一条边','edge'),('选整个分支','branch'),('设置起点','start'),('设置终点','end'),('胞体中心作起点','soma'),('点选补加胞体','add_soma')])
        self.pick_mode.currentIndexChanged.connect(lambda _:self.soma_source_preview.setChecked(True) if self.pick_mode.currentData()=='add_soma' else None)
        for field in (self.plane,self.index,self.pick_mode):row.addWidget(field)
        fit=QtWidgets.QPushButton('适应');fit.clicked.connect(lambda:self.canvas.fit());row.addWidget(fit);right.addLayout(row)
        self.canvas=SliceCanvas('XY');right.addWidget(self.canvas,3);self.canvas.clicked.connect(self.pick)
        self.lines=[self.canvas.scene_.addPath(QtGui.QPainterPath()) for _ in range(3)]
        for i,item in enumerate(self.lines):item.setZValue(3+i)
        self.soma_item=self.canvas.scene_.addPath(QtGui.QPainterPath());self.soma_item.setZValue(2)
        self.endpoint_items=[]
        self.slider=QtWidgets.QSlider(QtCore.Qt.Horizontal);right.addWidget(self.slider)
        right.addWidget(note('只显示与当前切片厚度相交的中心线；黄红点为起点/终点。长度按物理中心线，tube_volume 为管段近似。表格选分支，或在图上选边。'))
        self.table_kind=combo([('分支统计','branches'),('连通分量统计','rows'),('节点 / 物理半径','nodes'),('胞体统计 · 点击设起点','somas')]);right.addWidget(self.table_kind)
        self.table=QtWidgets.QTableView();self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection);self.table.setAlternatingRowColors(True)
        self.stats_model=GraphStatisticsModel(self);self.node_model=NodeModel(self);self.table.setModel(self.stats_model)
        self.table.setMinimumHeight(100);self.table.horizontalHeader().setDefaultSectionSize(112);right.addWidget(self.table,2)
        self.table.clicked.connect(self.table_clicked)
        self.table.selectionModel().currentRowChanged.connect(lambda index,_:self.table_clicked(index))
        split.setSizes([335,830]);split.setStretchFactor(0,0);split.setStretchFactor(1,1)
        self.status=GraphStatus('草稿尚未修改。可生成骨架，或在切片上设置起点和终点。');outer.addWidget(self.status)
        footer=QtWidgets.QHBoxLayout();self.undo_button=QtWidgets.QPushButton('撤销草稿');self.undo_button.clicked.connect(self.undo);footer.addWidget(self.undo_button)
        self.cancel_button=QtWidgets.QPushButton('取消计算');self.cancel_button.clicked.connect(self.cancel);footer.addWidget(self.cancel_button);footer.addStretch()
        self.apply_button=QtWidgets.QPushButton('应用到场景' if obj else '创建丝状对象');self.apply_button.setProperty('role','run');self.apply_button.clicked.connect(self.apply);footer.addWidget(self.apply_button)
        self.close_button=QtWidgets.QPushButton('关闭');self.close_button.clicked.connect(self.reject);footer.addWidget(self.close_button);outer.addLayout(footer)
        self.plane.currentTextChanged.connect(self.plane_changed);self.index.valueChanged.connect(self.slider.setValue)
        self.slider.valueChanged.connect(self.index.setValue);self.index.valueChanged.connect(self.refresh_image)
        self.edge_ids.textChanged.connect(self.refresh_image);self.table_kind.currentIndexChanged.connect(self.refresh_table)
        for field in (self.threshold,self.min_voxels,self.weight,self.max_expansions,self.radius,self.terminal_length):field.valueChanged.connect(self.settings_changed)
        self.allow_loops.toggled.connect(self.settings_changed)
        for field in (self.strict,self.use_roi,self.auto_radius):field.toggled.connect(self.settings_changed)
        self.new_type.currentIndexChanged.connect(self.settings_changed)
        self.soma_channel.currentIndexChanged.connect(self.soma_channel_changed)
        for field in (self.soma_threshold,self.soma_diameter,self.soma_min_diameter,self.soma_min_voxels,self.soma_smoothing,self.soma_distance):field.valueChanged.connect(self.settings_changed)
        self.soma_split.toggled.connect(self.settings_changed);self.soma_source_preview.toggled.connect(self.refresh_image)
        for a,b in self.roi_fields:a.valueChanged.connect(self.settings_changed);b.valueChanged.connect(self.settings_changed)
        if obj and 'filament_meta' in obj['result']:
            self.draft=copy.deepcopy(obj['result']);self.restore_settings()
        elif parameters is not None:
            self.draft['filament_meta']['parameters']=copy.deepcopy(parameters);self.restore_settings()
        self._pointer_viewport=self.canvas.viewport();self._pointer_release=False
        self._pointer_viewport.installEventFilter(self)
        self.canvas.setToolTip('路径模式：Shift＋右键起点／Shift＋左键终点；胞体模式：Shift＋左键补胞体；X＋左键切割。')
        from weiview.filaments.filament_cut_gesture import FilamentCutGesture
        self.cut_gesture=FilamentCutGesture(self)
        from weiview.filaments.filament_diameter_measure import DiameterMeasure
        self.diameter_measure=DiameterMeasure(self,self.measure_diameter,[(self.soma_diameter,'胞体直径')])
        prepare_graph_dialog(self);self.plane.setAccessibleName('切片平面');self.index.setAccessibleName('切片索引')
        self.loading=False;self.plane_changed();self.refresh();fit_dialog_size(self)
        if obj and 'filament_meta' not in obj['result']:
            source=obj['result'];volume=self.volume;spacing=self.spacing.copy()
            def upgrade():
                from weiview.filaments.filament_graph import build_graph
                return build_graph(source['points'],source['edges'],volume=volume,spacing=spacing)
            self.run_task('准备可编辑图',upgrade,changed=False)

    def axes(self):return AXES[self.plane.currentText()]

    def context(self):
        names=self.dataset.channel_names
        return dict(shape=list(self.volume.shape),spacing=list(map(float,self.spacing)),unit=self.dataset.unit,frame=self.frame,
            channel=dict(index=self.channel,name=names[self.channel] if names else None),source=self.dataset.source,
            name=self.obj['name'] if self.obj else '丝状结构')

    def display(self):
        return dict(tubes=self.tubes.isChecked(),show_segments=self.show_segments.isChecked(),
            show_spines=self.show_spines.isChecked(),color_by=self.color_by.currentData(),
            show_somas=self.show_somas.isChecked(),soma_mode=self.soma_mode.currentData(),show_seeds=self.show_seeds.isChecked(),
            seed_response_cutoff=self.seed_tool_parameters.get('response',0),seed_probability_cutoff=self.seed_tool_parameters.get('probability',.5),
            seed_only_kept=self.seed_tool_parameters.get('only_kept',False),show_spine_heads=self.show_spine_heads.isChecked(),
            spine_response_cutoff=self.spine_tool_parameters.get('response',0),spine_probability_cutoff=self.spine_tool_parameters.get('probability',.5),
            spine_only_kept=self.spine_tool_parameters.get('only_kept',False))

    def restore_display(self):
        style=self.draft['filament_meta'].get('display',{})
        for key in ('tubes','show_segments','show_spines','show_somas','show_seeds','show_spine_heads'):
            if key in style:getattr(self,key).setChecked(style[key])
        self.color_by.setCurrentIndex(max(0,self.color_by.findData(style.get('color_by','uniform'))))
        self.soma_mode.setCurrentIndex(max(0,self.soma_mode.findData(style.get('soma_mode','surface'))))

    def restore_settings(self):
        self.restore_display();meta=self.draft['filament_meta'];params=meta.get('editor_parameters',meta.get('parameters',{}))
        self.seed_tool_parameters=copy.deepcopy(params.get('seeds',{}))
        self.reusable_seed_models=copy.deepcopy(params.get('seed_models',{}))
        self.spine_tool_parameters=copy.deepcopy(params.get('spines',{}));self.reusable_spine_model=copy.deepcopy(params.get('spine_model'))
        self.depth_tool_parameters=copy.deepcopy(params.get('depth',{}))
        for key,field in (('threshold',self.threshold),('min_voxels',self.min_voxels),('intensity_weight',self.weight),
            ('max_expansions',self.max_expansions),('radius',self.radius),('terminal_length',self.terminal_length)):
            if key in params:field.setValue(params[key])
        for key,field in (('strict_threshold',self.strict),('auto_radius',self.auto_radius),('allow_loops',self.allow_loops)):
            if key in params:field.setChecked(params[key])
        if 'edge_type' in params:self.new_type.setCurrentIndex(self.new_type.findData(params['edge_type']))
        bounds=params.get('roi_bounds') or params.get('roi')
        if bounds:
            for (a,b),(lo,hi) in zip(self.roi_fields,bounds):a.setValue(lo);b.setValue(hi)
        self.use_roi.setChecked(False)
        soma=params.get('soma',{})
        if soma:
            name=soma.get('channel_name');names=self.dataset.channel_names
            index=names.index(name) if name is not None and names.count(name)==1 else soma.get('channel_index',self.channel)
            if not isinstance(index,int) or not 0<=index<self.dataset.n_channels or (name is not None and (not names or names[index]!=name)):
                self.soma_channel.addItem(f'不可用 · {name or "原胞体通道"}',None);index=None
            self.soma_channel.setCurrentIndex(self.soma_channel.findData(index))
            for key,field in (('threshold',self.soma_threshold),('expected_diameter',self.soma_diameter),
                ('min_diameter',self.soma_min_diameter),('min_voxels',self.soma_min_voxels),('smoothing',self.soma_smoothing),('max_distance',self.soma_distance)):
                if key in soma:field.setValue(soma[key])
            if 'split' in soma:self.soma_split.setChecked(soma['split'])
        if self.seed_dialog:self.seed_dialog.restore_tools()
        if self.spine_dialog:self.spine_dialog.restore_tools()
        if self.depth_dialog:self.depth_dialog.restore_tools()

    def soma_channel_changed(self,*_):
        if self.loading:return
        index=self.soma_channel.currentData()
        if index is not None:
            low,high=sample_range(self.dataset.volume(self.frame,index));self.soma_threshold.setValue(low*.5+high*.5)
        self.settings_changed();self.refresh_image()

    def style_changed(self,*_):
        if self.loading:return
        self.history=(self.history+[self.draft])[-2:];self.draft=dict(self.draft,filament_meta=copy.deepcopy(self.draft['filament_meta']))
        self.draft['filament_meta']['display']=self.display();self.dirty=True;self.refresh_image();self.set_task_enabled(True)

    def settings_changed(self,*_):
        if self.loading:return
        self.dirty=True;self.set_task_enabled(not self.host.busy)
        self.status.setText('工具设置已修改，图几何尚未重算；应用/导出可保存设置，寻路或生成骨架才更新几何。')

    def persisted_graph(self):
        result=dict(self.draft,filament_meta=copy.deepcopy(self.draft['filament_meta']))
        result['filament_meta']['editor_parameters']=self.parameters()
        result['filament_meta']['display']=self.display()
        return result

    def coordinate_changed(self,key):
        if self.loading:return
        getattr(self,key+'_id').clear();self.refresh_image()

    def endpoint(self,key):
        text=getattr(self,key+'_id').text().strip()
        if text:
            try:identity=int(text)
            except ValueError as exc:raise ValueError('节点 ID 必须为整数。') from exc
            match=np.flatnonzero(self.draft['node_ids']==identity)
            if len(match)!=1:raise ValueError(f'未找到节点 ID {identity}。')
            return self.draft['points'][match[0]].copy()
        return np.array([field.value() for field in self.coordinate_fields[key]])

    def endpoint_id(self,key):
        self.endpoint(key);text=getattr(self,key+'_id').text().strip();return int(text) if text else None

    def select_endpoint(self,key):
        try:point=self.endpoint(key)
        except ValueError as exc:self.status.setText(str(exc));return
        self.loading=True
        for field,value in zip(self.coordinate_fields[key],point):field.setValue(float(value))
        self.loading=False;self.index.setValue(int(np.clip(np.floor(point[self.axes()[2]]/self.spacing[self.axes()[2]]+.5),0,self.index.maximum())))
        self.refresh_image()

    def selected_edges(self):
        values=self.edge_ids.text().replace(',',' ').replace('，',' ').split()
        try:ids=list(dict.fromkeys(int(value) for value in values))
        except ValueError as exc:raise ValueError('边 ID 需用逗号或空格分隔的整数。') from exc
        if any(value<=0 for value in ids):raise ValueError('边 ID 必须为正整数。')
        return ids

    def select_from_scene(self,level,ids):
        """Locate stable IDs in the current draft; never apply or replace it."""
        if self.closed or self.running or self.host.busy:
            self.status.setText('编辑器已关闭或正在计算，无法接收场景选择。');return False
        if (self.obj is None or self.dataset is not self.host.dataset
                or not any(item is self.obj for item in self.host.objects)
                or self.obj['result'] is not self.base_result):
            self.status.setText('源数据或原对象已改变，请重新打开编辑器。');return False
        from weiview.scene.graph_selection import GraphSelectionIndex
        index=getattr(self,'_scene_selection_index',None)
        if index is None or index.result is not self.draft:
            index=GraphSelectionIndex('filaments',self.draft);self._scene_selection_index=index
        try:
            requested=tuple(ids)
            if not requested:raise ValueError('场景选择为空。')
            members=index.members(level,requested)
        except (TypeError,ValueError) as exc:
            self.status.setText(f'无法定位场景选择：{exc}');return False
        identities=tuple(dict.fromkeys(map(int,requested)))
        if level in ('soma','seed','spine_head'):
            return self.select_accessories_from_scene(level,identities,index)
        nodes=identities if level=='node' else members['node_ids']
        self.scene_selection_level=level;self.scene_selection_ids=identities;self.selected_node_ids=nodes
        self.edge_ids.setText(','.join(map(str,members['edge_ids'])))
        mode={'node':'nodes','edge':'nodes','branch':'branches','filament':'rows'}[level]
        self.table_kind.setCurrentIndex(self.table_kind.findData(mode))
        model=self.table.model();selection=self.table.selectionModel();chosen=QtCore.QItemSelection()
        selected=set(nodes if mode=='nodes' else identities);first=None
        for row in range(model.rowCount()):
            identity=int(self.draft['node_ids'][row]) if mode=='nodes' else model.row_record(row)['id']
            if identity in selected:
                cell=model.index(row,0);chosen.select(cell,cell)
                if first is None:first=cell
        with QtCore.QSignalBlocker(selection):
            selection.select(chosen,QtCore.QItemSelectionModel.ClearAndSelect|QtCore.QItemSelectionModel.Rows)
            if first is not None:selection.setCurrentIndex(first,QtCore.QItemSelectionModel.NoUpdate)
        if first is not None:self.table.scrollTo(first)
        # QLineEdit IDs remain exact; setting coordinates is navigation only.
        self.start_id.setText(str(nodes[0]))
        self.end_id.setText(str(nodes[-1]));self.select_endpoint('end')
        self.select_endpoint('start')
        self.refresh_image()
        label={'node':'节点','edge':'单边','branch':'分支','filament':'丝状体'}[level]
        self.status.setText(f'场景选择 · {label} ID {", ".join(map(str,identities))} · {len(nodes)} 节点 / {len(members["edge_ids"])} 边；草稿未修改。')
        return True

    def select_accessories_from_scene(self,level,identities,index):
        """Navigate existing accessory editors without changing graph or endpoints."""
        geometry=index.accessory_geometry(level,identities)
        if level=='soma':
            target=self;self.table_kind.setCurrentIndex(self.table_kind.findData('somas'))
        else:
            if level=='seed':
                self.open_seed_editor();target=self.seed_dialog
                if target.closed:return False
                target.mode.setCurrentIndex(target.mode.findData('seeds'))
            else:
                self.open_spine_editor();target=self.spine_dialog
                if target.closed:return False
        model=target.table.model();selection=target.table.selectionModel()
        chosen=QtCore.QItemSelection();wanted=set(identities);first=None
        for row in range(model.rowCount()):
            identity=model.row_record(row)['id'] if level=='soma' else model.data(model.index(row,0),QtCore.Qt.UserRole)
            if identity in wanted:
                cell=model.index(row,0);chosen.select(cell,cell)
                if first is None:first=cell
        # Soma table currentRowChanged normally sets a tracing start. Scene
        # navigation blocks that action and preserves the user's existing path.
        with QtCore.QSignalBlocker(selection):
            selection.select(chosen,QtCore.QItemSelectionModel.ClearAndSelect|QtCore.QItemSelectionModel.Rows)
            if first is not None:selection.setCurrentIndex(first,QtCore.QItemSelectionModel.NoUpdate)
        if first is not None:target.table.scrollTo(first)
        if level!='soma':target.ids.setText(','.join(map(str,identities)))
        normal=AXES[target.plane.currentText()][2]
        target.index.setValue(int(np.clip(np.floor(geometry['points'][0,normal]/self.spacing[normal]+.5),0,target.index.maximum())))
        if level=='soma':self.refresh_image()
        else:target.render_image();target.show()
        self.scene_selection_level=level;self.scene_selection_ids=identities
        label={'soma':'胞体','seed':'种子候选','spine_head':'棘突头候选'}[level]
        target.status.setText(f'场景定位 · {label} ID {", ".join(map(str,identities))}；草稿与追踪起点未修改。')
        return True

    def pick(self,x,y):
        if self.running:return
        a,b,normal=self.axes();mode=self.pick_mode.currentData()
        point=np.zeros(3);point[a]=(x-.5)*self.spacing[a];point[b]=(y-.5)*self.spacing[b];point[normal]=self.index.value()*self.spacing[normal]
        if mode=='add_soma':
            point[a]=np.floor(x)*self.spacing[a];point[b]=np.floor(y)*self.spacing[b]
            self.add_soma_at(point);return
        point=np.clip(point,0,(np.asarray(self.volume.shape[::-1])-1)*self.spacing)
        if mode=='soma':
            if 'soma_labels' not in self.draft:self.status.setText('请先检测胞体。');return
            voxel=np.floor(point/self.spacing+.5).astype(int);identity=int(self.draft['soma_labels'][tuple(voxel[::-1])])
            if not identity:self.status.setText('点击位置没有胞体；也可从胞体统计表选择。');return
            self.set_soma_start(identity);return
        if mode in ('start','end'):
            self.set_pointer_endpoint(mode,point);return
        lines,indices=clipped_edges(self.draft['points'],self.draft['edges'],self.plane.currentText(),self.index.value(),self.spacing)
        types=self.draft['edge_types'][indices]
        visible=((types==0)&self.show_segments.isChecked())|((types==1)&self.show_spines.isChecked())
        lines,indices=lines[visible],indices[visible]
        tolerance=8/max(abs(self.canvas.transform().m11()),1e-12)
        index=nearest_edge(lines,indices,point[[a,b]],tolerance)
        if index is None:self.status.setText('点击位置附近没有与当前切片相交的边。');return
        selected=(self.draft['segment_ids']==self.draft['segment_ids'][index]) if mode=='branch' else np.arange(len(self.draft['edges']))==index
        self.edge_ids.setText(','.join(map(str,self.draft['edge_ids'][selected])))

    def set_pointer_endpoint(self,key,point):
        prior=self.loading;self.loading=True
        try:
            getattr(self,key+'_id').clear()
            for field,value in zip(self.coordinate_fields[key],point):field.setValue(float(value))
        finally:self.loading=prior
        self.refresh_image()

    def eventFilter(self,obj,event):
        if obj is not getattr(self,'_pointer_viewport',None):return super().eventFilter(obj,event)
        kind=event.type()
        if kind in (QtCore.QEvent.FocusOut,QtCore.QEvent.Hide):self._pointer_release=False
        if self._pointer_release and kind in (QtCore.QEvent.MouseMove,QtCore.QEvent.MouseButtonRelease):
            if kind==QtCore.QEvent.MouseButtonRelease:self._pointer_release=False
            return True
        if (kind==QtCore.QEvent.MouseButtonPress and event.button() in (QtCore.Qt.LeftButton,QtCore.Qt.RightButton)
                and event.modifiers()&QtCore.Qt.ShiftModifier and not self.canvas.measuring):
            self._pointer_release=True
            if event.modifiers()!=QtCore.Qt.ShiftModifier or self.closed or self.running or self.host.busy or not self.source_current():return True
            scene=self.canvas.mapToScene(event.pos())
            if self.canvas.pixmap is None or not self.canvas.pixmap.sceneBoundingRect().contains(scene):return True
            a,b,normal=self.axes();voxel=np.zeros(3);voxel[a]=scene.x()/self.spacing[a];voxel[b]=scene.y()/self.spacing[b];voxel[normal]=self.index.value()
            mode=self.pick_mode.currentData()
            if mode in ('soma','add_soma'):
                if event.button()==QtCore.Qt.LeftButton:self.add_soma_at(np.floor(voxel)*self.spacing)
            elif mode in ('start','end','edge','branch'):
                point=voxel*self.spacing;point[[a,b]]-=self.spacing[[a,b]]*.5
                point=np.clip(point,0,(np.asarray(self.volume.shape[::-1])-1)*self.spacing)
                key='start' if event.button()==QtCore.Qt.RightButton else 'end';self.set_pointer_endpoint(key,point)
                self.status.setText(f'已设置路径{"起点" if key=="start" else "终点"}；点击“寻路并加入草稿”计算。')
            return True
        return super().eventFilter(obj,event)

    def cut_candidates(self):
        lines,indices=clipped_edges(self.draft['points'],self.draft['edges'],self.plane.currentText(),self.index.value(),self.spacing)
        types=self.draft['edge_types'][indices]
        visible=((types==0)&self.show_segments.isChecked())|((types==1)&self.show_spines.isChecked())
        return lines[visible],indices[visible]

    def cut_edge(self,edge_id,fraction):
        graph=self.draft;volume=self.volume;spacing=self.spacing.copy()
        def calculate():
            from weiview.filaments.filament_graph import cut_edge_at
            return cut_edge_at(graph,edge_id,fraction,volume=volume,spacing=spacing)
        self.run_task('光标处切割分支',calculate)

    def plane_changed(self,*_):
        normal=self.axes()[2];size=self.volume.shape[2-normal]
        center=int(np.clip(np.floor(np.median(self.draft['points'][:,normal])/self.spacing[normal]+.5),0,size-1)) if len(self.draft['points']) else size//2
        for field in (self.index,self.slider):field.blockSignals(True);field.setRange(0,size-1);field.setValue(center);field.blockSignals(False)
        self.refresh_image();self.canvas.fit()

    def refresh_image(self,*_):
        if self.closed or not hasattr(self,'canvas'):return
        a,b,normal=self.axes();axis=2-normal;channel=self.channel
        if self.soma_source_preview.isChecked() and self.soma_channel.currentData() is not None:channel=self.soma_channel.currentData()
        state=dict(self.host.channels[channel],visible=True)
        surface=(self.show_somas.isChecked() and self.soma_mode.currentData()=='surface')
        labels=self.draft.get('soma_labels') if surface else None
        image_state=(self.frame,channel,self.plane.currentText(),self.index.value(),tuple(self.spacing),self.dataset.unit,state)
        if (self._preview_image_data is not self.dataset.data or self._preview_image_state!=image_state
                or self._preview_image_soma is not labels):
            volume=self.dataset.volume(self.frame,channel)
            image=composite_slice([np.take(volume,self.index.value(),axis=axis)],[state])
            if labels is not None:
                mask=np.take(labels,self.index.value(),axis=axis)>0
                image[mask]=(image[mask].astype(float)*.65+np.array([147,137,231])*.35).astype(np.uint8)
            self.canvas.set_image(image,(self.spacing[a],self.spacing[b]),(-100,-100),self.dataset.unit)
            self._preview_image_data=self.dataset.data;self._preview_image_state=copy.deepcopy(image_state);self._preview_image_soma=labels
        soma_path=QtGui.QPainterPath()
        if self.show_somas.isChecked() and 'soma_labels' in self.draft and not surface:
            for center,radius in zip(self.draft['soma_points'],self.draft['soma_radii']):
                distance=abs(center[normal]-self.index.value()*self.spacing[normal])
                if distance>radius:continue
                r=float(np.sqrt(max(0,radius*radius-distance*distance)));x,y=center[[a,b]]+self.spacing[[a,b]]*.5
                soma_path.addEllipse(QtCore.QPointF(float(x),float(y)),r,r)
        pen=QtGui.QPen(QtGui.QColor('#a39aec'),1.5);pen.setCosmetic(True);self.soma_item.setPen(pen)
        self.soma_item.setBrush(QtGui.QBrush(QtGui.QColor(147,137,231,50)));self.soma_item.setPath(soma_path)
        for item in self.canvas.crosshair:item.hide()
        try:selected=set(self.selected_edges())
        except ValueError:selected=set()
        offset=self.spacing[[a,b]]*.5
        geometry_state=(self.plane.currentText(),self.index.value(),tuple(self.spacing),self.show_segments.isChecked(),self.show_spines.isChecked())
        arrays=tuple(self.draft[key] for key in ('points','edges','edge_ids','edge_types'))
        if (self._preview_geometry_state!=geometry_state or self._preview_geometry_arrays is None
                or any(old is not new for old,new in zip(self._preview_geometry_arrays,arrays))):
            lines,indices=clipped_edges(self.draft['points'],self.draft['edges'],self.plane.currentText(),self.index.value(),self.spacing)
            kinds=self.draft['edge_types'][indices]
            visible=((kinds==0)&self.show_segments.isChecked())|((kinds==1)&self.show_spines.isChecked())
            self._preview_paths=_SlicePaths(lines[visible]+offset,self.draft['edge_ids'][indices[visible]],kinds[visible])
            self._preview_geometry_state=geometry_state;self._preview_geometry_arrays=arrays
        paths=self._preview_paths.paths(selected)
        for item,path,color in zip(self.lines,paths,('#23bf9d','#e6952a','#ed4fa3')):
            pen=QtGui.QPen(QtGui.QColor(color),2 if item is not self.lines[2] else 3);pen.setCosmetic(True)
            item.setPath(path);item.setPen(pen)
        for item in self.endpoint_items:self.canvas.scene_.removeItem(item)
        self.endpoint_items=[]
        for key,color in (('start','#ffcd43'),('end','#f05d66')):
            try:point=self.endpoint(key)
            except ValueError:continue
            if abs(point[normal]-self.index.value()*self.spacing[normal])>self.spacing[normal]*.5:continue
            radius=3/max(abs(self.canvas.transform().m11()),1e-12);x,y=point[[a,b]]+offset
            item=self.canvas.scene_.addEllipse(x-radius,y-radius,2*radius,2*radius,QtGui.QPen(QtGui.QColor(color),0),QtGui.QBrush(QtGui.QColor(color)))
            item.setZValue(7);self.endpoint_items.append(item)

    def refresh_table(self,*_):
        mode=self.table_kind.currentData();previous=self.table.model()
        if mode=='nodes':
            self.node_model.set_graph(self.draft);self.table.setModel(self.node_model)
            header=self.table.horizontalHeader()
            for column in range(5):header.moveSection(header.visualIndex(column),column)
        else:
            self.stats_model.set_rows(self.draft.get(mode,[]));self.table.setModel(self.stats_model)
            preferred=('id','length','edge_type','is_terminal','mean_radius','node_count','edge_count','component_id',
                'branch_count','endpoint_count','junction_count','cycle_rank','tube_volume','centerline_mean_intensity')
            order=[key for key in preferred if key in self.stats_model.columns]
            order += [key for key in self.stats_model.columns if key not in order and key not in ('node_ids','edge_ids','terminal_node_ids')]
            order += [key for key in ('node_ids','edge_ids','terminal_node_ids') if key in self.stats_model.columns]
            header=self.table.horizontalHeader()
            for visual,key in enumerate(order):header.moveSection(header.visualIndex(self.stats_model.columns.index(key)),visual)
        if self.table.model() is not previous:
            self.table.selectionModel().currentRowChanged.connect(lambda index,_:self.table_clicked(index))

    def table_clicked(self,index):
        if not index.isValid():return
        if self.table_kind.currentData()=='somas':
            self.set_soma_start(self.draft['somas'][index.row()]['id']);return
        if self.table_kind.currentData()=='branches':
            identity=self.draft['branches'][index.row()]['id'];self.edge_ids.setText(','.join(map(str,self.draft['edge_ids'][self.draft['segment_ids']==identity])))
            edge=self.draft['edges'][np.flatnonzero(self.draft['segment_ids']==identity)[0]]
            normal=self.axes()[2];center=float(self.draft['points'][edge,normal].mean())
            self.index.setValue(int(np.clip(np.floor(center/self.spacing[normal]+.5),0,self.index.maximum())))
        elif self.table_kind.currentData()=='nodes' and self.pick_mode.currentData() in ('start','end'):
            key=self.pick_mode.currentData();getattr(self,key+'_id').setText(str(self.draft['node_ids'][index.row()]));self.select_endpoint(key)

    def refresh(self):
        if self.closed:return
        self.refresh_image();self.refresh_table();self.set_task_enabled(not self.host.busy)
        if self.seed_dialog:self.seed_dialog.refresh()
        if self.spine_dialog:self.spine_dialog.refresh()
        if self.depth_dialog:self.depth_dialog.refresh()

    def set_task_enabled(self,enabled):
        idle=enabled and not self.running and self.dataset is self.host.dataset
        self.cut_gesture.set_preview_enabled(idle)
        self.settings.setEnabled(idle);self.apply_button.setEnabled(idle and self.dirty and (self.obj is not None or len(self.draft['points'])>0 or bool(self.draft.get('somas')) or len(self.draft.get('seed_ids',[]))>0 or len(self.draft.get('spine_seed_ids',[]))>0))
        self.undo_button.setEnabled(idle and bool(self.history));self.close_button.setEnabled(idle)
        self.cancel_button.setEnabled(self.running and not self.cancel_event.is_set())
        if self.seed_dialog:self.seed_dialog.set_task_enabled(enabled)
        if self.spine_dialog:self.spine_dialog.set_task_enabled(enabled)
        if self.depth_dialog:self.depth_dialog.set_task_enabled(enabled)

    def parameters(self):
        return dict(threshold=self.threshold.value(),min_voxels=self.min_voxels.value(),
            allow_loops=self.allow_loops.isChecked(),
            intensity_weight=self.weight.value(),strict_threshold=self.strict.isChecked(),max_expansions=self.max_expansions.value(),
            radius=self.radius.value(),edge_type=self.new_type.currentData(),terminal_length=self.terminal_length.value(),auto_radius=self.auto_radius.isChecked(),
            soma=self.soma_parameters(),seeds=copy.deepcopy(self.seed_tool_parameters),seed_models=copy.deepcopy(self.reusable_seed_models),
            spines=copy.deepcopy(self.spine_tool_parameters),spine_model=copy.deepcopy(self.reusable_spine_model),
            depth=copy.deepcopy(self.depth_tool_parameters),
            roi_bounds=[[a.value(),b.value()] for a,b in self.roi_fields],roi=[[a.value(),b.value()] for a,b in self.roi_fields] if self.use_roi.isChecked() else None)

    def soma_parameters(self):
        index=self.soma_channel.currentData();names=self.dataset.channel_names
        return dict(channel_index=index,channel_name=names[index] if index is not None and names else None,
            threshold=self.soma_threshold.value(),expected_diameter=self.soma_diameter.value(),min_diameter=self.soma_min_diameter.value(),
            min_voxels=self.soma_min_voxels.value(),smoothing=self.soma_smoothing.value(),split=self.soma_split.isChecked(),max_distance=self.soma_distance.value())

    def set_soma_start(self,identity):
        match=np.flatnonzero(self.draft.get('soma_ids',np.empty(0))==identity)
        if not len(match):return
        point=self.draft['soma_points'][match[0]];self.loading=True;self.start_id.clear()
        for field,value in zip(self.coordinate_fields['start'],point):field.setValue(float(value))
        self.loading=False;self.pick_mode.setCurrentIndex(self.pick_mode.findData('start'));self.select_endpoint('start')
        self.status.setText(f'胞体 {identity} 的体素质心已设为路径起点；未自动连线，起点仍需满足寻路阈值。')

    def add_soma_at(self,point):
        if self.running or self.host.busy or self.closed:return
        if not self.source_current():self.status.setText('源数据或原对象已改变，请重新打开编辑器。');return
        params=self.soma_parameters();channel=params['channel_index']
        if channel is None:self.status.setText('胞体源通道不可用，请选择有效通道。');return
        graph=self.draft;volume=self.dataset.volume(self.frame,channel);spacing=self.spacing.copy();point=np.array(point,copy=True);event=self.cancel_event
        source=dict(channel=dict(index=channel,name=params['channel_name']),frame=self.frame,unit=self.dataset.unit,source=self.dataset.source)
        token=(id(self.dataset.data),self.frame,channel)
        requested={key:value for key,value in params.items() if key!='max_distance'}
        detector={key:params[key] for key in ('threshold','expected_diameter','min_diameter','min_voxels','smoothing','split')}
        def calculate():
            from weiview.filaments.manual_soma import add_soma_at
            candidates=self.manual_soma_cache.get(volume,source_token=token,spacing=spacing,parameters=detector,cancel=event.is_set)
            return add_soma_at(graph,candidates,point,spacing,source=source,max_distance=params['max_distance'],requested=requested,cancel=event.is_set)
        self.run_task('点选补加完整胞体',calculate)

    def detect_somas(self):
        params=self.soma_parameters();channel=params['channel_index']
        if channel is None:self.status.setText('胞体源通道不可用，请选择有效通道。');return
        volume=self.dataset.volume(self.frame,channel);graph=self.draft;spacing=self.spacing.copy();event=self.cancel_event
        source=dict(channel=dict(index=channel,name=params['channel_name']),frame=self.frame,unit=self.dataset.unit,source=self.dataset.source)
        # Association distance does not change the detected geometry.
        requested={k:v for k,v in params.items() if k!='max_distance'}
        # Only an accepted detection in this editor may supply a cache. Imported
        # files can share calibration/settings while containing different pixels.
        cached=('soma_labels' in graph and getattr(self,'soma_cache_labels',None) is graph['soma_labels']
            and graph['filament_meta'].get('soma',{}).get('requested')==requested
            and graph['filament_meta'].get('soma',{}).get('source')==source)
        def calculate():
            from weiview.filaments.filament_soma import detect_somas, attach_somas
            somas=graph if cached else detect_somas(volume,params['threshold'],spacing=spacing,
                expected_diameter=params['expected_diameter'],min_diameter=params['min_diameter'],min_voxels=params['min_voxels'],
                smoothing=params['smoothing'],split=params['split'],cancel=event.is_set)
            result=attach_somas(graph,somas,spacing=spacing,max_distance=params['max_distance'],source=source)
            if not cached:result['filament_meta']['soma'].pop('manual_selections',None)
            result['filament_meta']['soma']['requested']=requested;return result
        self.run_task('复用胞体并重新关联' if cached else '检测胞体并关联',calculate,
            on_accept=lambda value:setattr(self,'soma_cache_labels',value['soma_labels']))

    def clear_somas(self):
        if self.running or self.host.busy or 'soma_labels' not in self.draft:return
        from weiview.filaments.filament_soma import clear_somas
        from weiview.filaments.manual_soma import soma_id_floor
        maximum=soma_id_floor(self.draft)
        self.history=(self.history+[self.draft])[-2:];self.draft=clear_somas(self.draft)
        if maximum:self.draft['filament_meta']['max_soma_id']=maximum
        self.dirty=True;self.refresh()
        self.status.setText('已从草稿移除胞体；可撤销。丝状图保留。')

    def source_current(self):
        d=self.dataset
        return (d is self.host.dataset and d.data is self._source_data
            and (tuple(d.shape),tuple(d.spacing),d.unit,tuple(d.channel_names))==self._source_metadata
            and (self.obj is None or (any(item is self.obj for item in self.host.objects) and self.obj['result'] is self.base_result
                and self.obj['frame']==self.frame and self.obj['channel']==self.channel)))

    def run_task(self,title,calculate,changed=True,preserve_settings=False,on_accept=None,on_preview=None):
        if self.running or self.host.busy:return
        if not self.source_current():self.status.setText('源数据或原对象已改变，请重新打开编辑器。');return
        self.running=True;self.cancel_event.clear();self.set_task_enabled(False);self.status.setText(title+'…')
        prior=self.draft;style=self.display();parameters=self.parameters();event=self.cancel_event
        def work():
            started=time.perf_counter()
            try:
                if event.is_set():return None,'已取消计算。',0
                result=calculate()
                if on_preview is None:
                    from weiview.filaments.manual_soma import soma_id_floor
                    maximum=max(soma_id_floor(prior),soma_id_floor(result))
                    if maximum:
                        result=dict(result,filament_meta=copy.deepcopy(result['filament_meta']));result['filament_meta']['max_soma_id']=maximum
                return (None,'已取消计算。',time.perf_counter()-started) if event.is_set() else (result,None,time.perf_counter()-started)
            except Exception as exc:return None,str(exc),time.perf_counter()-started
        def accept(payload):
            self.running=False;value,error,seconds=payload
            if self.closed:return
            if event.is_set():self.status.setText('已取消计算，结果已丢弃。');self.set_task_enabled(True);return
            if error:self.status.setText(error);self.set_task_enabled(True);return
            if not self.source_current() or self.draft is not prior:self.status.setText('源数据或草稿已改变，结果已丢弃。');self.set_task_enabled(True);return
            if on_preview is not None:
                self.status.setText(f'{title} · {seconds*1000:.1f} ms · 预览，尚未加入草稿')
                on_preview(value);self.set_task_enabled(True);return
            if changed:self.history=(self.history+[prior])[-2:]
            if not preserve_settings:value['filament_meta']['display']=style;value['filament_meta']['parameters']=parameters
            self.draft=value;self.dirty=changed or self.dirty
            if on_accept:on_accept(value)
            if preserve_settings:
                self.loading=True
                try:self.restore_settings()
                finally:self.loading=False
            self.refresh()
            self.status.setText(f'{title} · 节点 {len(value["points"])} · 边 {len(value["edges"])} · 分支 {len(value["branches"])} · {seconds*1000:.1f} ms · 草稿')
            if self.seed_dialog:self.seed_dialog.status.setText(self.status.text())
            if self.spine_dialog:self.spine_dialog.status.setText(self.status.text())
            if self.depth_dialog:self.depth_dialog.status.setText(self.status.text())
        if not self.host.run_job(title,work,accept):
            self.running=False
            self.set_task_enabled(not self.host.busy)
            self.status.setText('当前任务尚未结束，稍后可重试。')

    def skeleton(self):
        volume=self.volume;spacing=self.spacing.copy();threshold=self.threshold.value();minimum=self.min_voxels.value();fit=self.auto_radius.isChecked()
        allow_loops = self.allow_loops.isChecked()
        def calculate():
            from weiview.filaments.filament_graph import build_graph, refit_radii
            result=analysis.trace_filaments(volume,threshold,minimum,spacing,allow_loops=allow_loops)
            graph=build_graph(result['points'],result['edges'],volume=volume,spacing=spacing)
            graph=refit_radii(graph,volume,threshold,spacing) if fit and not self.cancel_event.is_set() else graph
            graph['filament_meta']['skeleton_parameters']=dict(method='Lee',threshold=threshold,min_voxels=minimum,
                spacing=list(map(float,spacing)),fit_radius=fit,allow_loops=allow_loops)
            if 'soma_labels' in self.draft:
                from weiview.filaments.filament_soma import attach_somas
                meta=self.draft['filament_meta']['soma']
                graph=attach_somas(graph,self.draft,spacing=spacing,max_distance=meta.get('max_distance',0),source=meta.get('source'))
            if 'seed_ids' in self.draft:
                from weiview.filaments.filament_seeds import attach_seeds
                graph=attach_seeds(graph,self.draft)
            if 'spine_seed_ids' in self.draft:
                from weiview.filaments.filament_spines import attach_spines, invalidate_spines
                graph=invalidate_spines(attach_spines(graph,self.draft))
            return graph
        self.run_task('生成骨架',calculate)

    def trace(self):
        try:
            start=self.endpoint('start');end=self.endpoint('end');start_id=self.endpoint_id('start');end_id=self.endpoint_id('end')
        except ValueError as exc:self.status.setText(str(exc));return
        graph=self.draft;params=self.parameters();volume=self.volume;spacing=self.spacing.copy();radius=self.radius.value();kind=self.new_type.currentData();event=self.cancel_event
        def calculate():
            from weiview.filaments.filament_path import trace_path
            from weiview.filaments.filament_graph import append_path
            route=trace_path(volume,start,end,spacing=spacing,threshold=params['threshold'] if params['strict_threshold'] else None,
                intensity_weight=params['intensity_weight'],bounds=np.asarray(params['roi']).T if params['roi'] is not None else None,
                max_expansions=params['max_expansions'],cancel=event.is_set)
            points=route['points'].copy()
            if start_id is not None:points[0]=start
            if end_id is not None:points[-1]=end
            result=append_path(graph,points,start_id=start_id,end_id=end_id,radius=radius,edge_type=kind,volume=volume,spacing=spacing)
            result['filament_meta']['last_path']={k:v for k,v in route.items() if k!='points'}
            result['filament_meta']['last_path'].update(intensity_weight=params['intensity_weight'],
                threshold=params['threshold'] if params['strict_threshold'] else None)
            return result
        self.run_task('强度引导寻路',calculate)

    def connect(self):
        try:start=self.endpoint_id('start');end=self.endpoint_id('end')
        except ValueError as exc:self.status.setText(str(exc));return
        if start is None or end is None:self.status.setText('直线重连需明确选择两个已有节点 ID。');return
        graph=self.draft;kind=self.new_type.currentData();volume=self.volume;spacing=self.spacing.copy()
        def calculate():
            from weiview.filaments.filament_graph import connect_nodes
            return connect_nodes(graph,start,end,edge_type=kind,volume=volume,spacing=spacing)
        self.run_task('直线重连',calculate)

    def edge_operation(self,title,operation,*extra):
        try:ids=self.selected_edges()
        except ValueError as exc:self.status.setText(str(exc));return
        if not ids:self.status.setText('请先选择边或输入稳定边 ID。');return
        graph=self.draft;volume=self.volume;spacing=self.spacing.copy()
        def calculate():
            from weiview.filaments import filament_graph
            return getattr(filament_graph,operation)(graph,ids,*extra,volume=volume,spacing=spacing)
        self.run_task(title,calculate)

    def delete(self):self.edge_operation('删除所选边','delete_edges')
    def retype(self,value):self.edge_operation('修改手工类型','set_edge_type',value)

    def prune(self):
        graph=self.draft;minimum=self.terminal_length.value();volume=self.volume;spacing=self.spacing.copy()
        def calculate():
            from weiview.filaments.filament_graph import prune_terminal_branches
            return prune_terminal_branches(graph,minimum,volume=volume,spacing=spacing)
        self.run_task('一次筛除短末端',calculate)

    def refit(self):
        graph=self.draft;volume=self.volume;threshold=self.threshold.value();spacing=self.spacing.copy()
        def calculate():
            from weiview.filaments.filament_graph import refit_radii
            return refit_radii(graph,volume,threshold,spacing)
        self.run_task('重拟合节点半径',calculate)

    def cancel(self):
        self.cancel_event.set();self.cancel_button.setEnabled(False)
        self.status.setText('已请求取消；当前阶段结束后丢弃结果。')

    def open_seed_editor(self):
        if self.seed_dialog:return
        from weiview.filaments.filament_seed_editor import FilamentSeedEditor
        dialog=FilamentSeedEditor(self);self.seed_dialog=dialog
        dialog.destroyed.connect(lambda:setattr(self,'seed_dialog',None));dialog.show()

    def open_spine_editor(self):
        if self.spine_dialog:return
        from weiview.filaments.filament_spine_editor import FilamentSpineEditor
        dialog=FilamentSpineEditor(self);self.spine_dialog=dialog
        dialog.destroyed.connect(lambda:setattr(self,'spine_dialog',None));dialog.show()

    def open_depth_editor(self):
        if self.depth_dialog:return
        from weiview.filaments.filament_depth_editor import FilamentDepthEditor
        dialog=FilamentDepthEditor(self);self.depth_dialog=dialog
        dialog.destroyed.connect(lambda:setattr(self,'depth_dialog',None));dialog.show()

    def undo(self):
        if self.running or self.host.busy or not self.history:return
        from weiview.filaments.manual_soma import soma_id_floor
        maximum=soma_id_floor(self.draft);self.draft=self.history.pop()
        if maximum>self.draft['filament_meta'].get('max_soma_id',0):
            self.draft=dict(self.draft,filament_meta=copy.deepcopy(self.draft['filament_meta']));self.draft['filament_meta']['max_soma_id']=maximum
        self.loading=True;self.restore_display();self.loading=False
        self.dirty=True;self.refresh();self.status.setText('已撤销上一步草稿操作；场景尚未改变。')

    def apply(self):
        if self.running or self.host.busy or not self.dirty:return
        if not self.source_current():
            self.status.setText('源数据或原对象已改变，请重新打开编辑器。');return
        result=self.persisted_graph();params={'threshold':self.threshold.value(),'min_voxels':self.min_voxels.value()}
        def accepted():
            self.base_result=self.obj['result'];self.draft=copy.deepcopy(self.base_result);self.history=[];self.dirty=False;self.refresh();self.status.setText('已应用到场景；源图像未修改。')
        if self.obj is None:
            self.obj=self.host.accept_result('filaments',result,self.channel,self.frame,params,name='丝状结构 · 图编辑',allow_empty=True);accepted()
        elif not self.host.run_object_operation(self.obj,'应用丝状图草稿',lambda:result,parameters=params,on_done=accepted):
            self.status.setText('当前任务尚未结束，稍后可重试。')

    def import_graph(self):
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,'导入丝状图','','丝状图 (*.npz)')
        if not path:return
        current=self.context()
        def calculate():
            bundle=load_filament(path);context=bundle['context'];aliases={'um':'µm','μm':'µm','pixels':'px','pixel':'px'}
            if tuple(context['shape'])!=tuple(current['shape']) or not np.allclose(context['spacing'],current['spacing'],rtol=1e-9,atol=0):raise ValueError('丝状图尺寸/体素间距与当前数据不一致。')
            if aliases.get(context['unit'],context['unit'])!=aliases.get(current['unit'],current['unit']) or context['frame']!=current['frame']:raise ValueError('丝状图单位/时间帧与当前数据不一致。')
            channel=context['channel'];expected=current['channel']
            if (channel['name'] is not None and channel['name']!=expected['name']) or (channel['name'] is None and channel['index']!=expected['index']):raise ValueError('请在丝状图所记录的源通道中导入。')
            result=bundle['result'];result['filament_meta']['imported_context']=context;return result
        self.run_task('导入丝状图（原统计保留，编辑后重测当前通道）',calculate,preserve_settings=True)

    def export_graph(self):
        if self.running or self.host.busy:return
        path,_=QtWidgets.QFileDialog.getSaveFileName(self,'导出丝状图与统计','','丝状图 (*.npz)')
        if path:
            result=self.persisted_graph();context=self.context()
            self.host.run_job('导出丝状图',lambda:save_filament(path,result,context),lambda paths:self.status.setText(f'已导出 {len(paths)} 个图数据、元数据与统计文件。'))

    def done(self,value):
        if self.running or self.host.busy:return
        if self.seed_dialog:self.seed_dialog.discard();self.seed_dialog=None
        if self.spine_dialog:self.spine_dialog.discard();self.spine_dialog=None
        if self.depth_dialog:self.depth_dialog.discard();self.depth_dialog=None
        self.manual_soma_cache.clear();self.closed=True;super().done(value)

    def discard(self):
        """Detach a replaced source; any live CPU result will be discarded."""
        self.cancel_event.set();self.closed=True
        self.manual_soma_cache.clear()
        if self.seed_dialog:self.seed_dialog.discard();self.seed_dialog=None
        if self.spine_dialog:self.spine_dialog.discard();self.spine_dialog=None
        if self.depth_dialog:self.depth_dialog.discard();self.depth_dialog=None
        QtWidgets.QDialog.done(self,QtWidgets.QDialog.Rejected)

    def closeEvent(self,event):
        if self.running:self.cancel();event.ignore()
        elif self.host.busy:event.ignore()
        else:self.done(QtWidgets.QDialog.Rejected);event.accept()
