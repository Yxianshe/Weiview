"""Projection gesture, actual depth inference, inspection and explicit graph append."""
import numpy as np
from PyQt5 import QtCore,QtGui,QtWidgets
from weiview.filaments.filament_editor import Number, NUMBER_MAX, POSITIVE_MIN, integer, combo, group, GraphStatus, prepare_graph_dialog, enable_form_field
from weiview.filaments.filament_depth_canvas import DepthStrokeCanvas
from weiview.filaments.filament_slice import AXES
from weiview.app.widgets import composite_slice, heading, note
from weiview.app.screen_layout import fit_dialog_size
from weiview.app.theme import TOKENS


class DepthProfile(QtWidgets.QWidget):
    def __init__(self,parent=None):super().__init__(parent);self.setMinimumHeight(108);self.values=None;self.axis='Z';self.unit='px'
    def set_path(self,points,normal,unit):
        self.axis='XYZ'[normal];self.unit=unit
        if points is None:self.values=None
        else:self.values=(np.r_[0,np.cumsum(np.linalg.norm(np.diff(points,axis=0),axis=1))],points[:,normal])
        self.update()
    def paintEvent(self,event):
        painter=QtGui.QPainter(self);painter.setRenderHint(QtGui.QPainter.Antialiasing);painter.fillRect(self.rect(),QtGui.QColor(TOKENS['image_well']));painter.setPen(QtGui.QColor('#bdcddd'))
        if self.values is None:painter.drawText(self.rect(),QtCore.Qt.AlignCenter,'计算后显示深度曲线');return
        distance,depth=self.values;rect=QtCore.QRectF(70,18,max(1,self.width()-94),max(1,self.height()-46));low=float(depth.min());high=float(depth.max())
        painter.drawText(8,20,f'{self.axis} / {self.unit}');painter.drawText(8,40,f'{high:.5g}');painter.drawText(8,self.height()-25,f'{low:.5g}')
        painter.drawText(QtCore.QRectF(rect.left(),rect.bottom()+4,rect.width(),20),QtCore.Qt.AlignRight,f'累计距离 {float(distance[-1]):.5g} {self.unit}')
        painter.setPen(QtGui.QColor('#52667c'));painter.drawRect(rect);path=QtGui.QPainterPath()
        for i,(x,y) in enumerate(zip(distance,depth)):
            px=rect.left()+float(x)/max(float(distance[-1]),1e-12)*rect.width();py=rect.center().y() if high==low else rect.bottom()-(float(y)-low)/(high-low)*rect.height()
            if i:path.lineTo(px,py)
            else:path.moveTo(px,py)
        painter.setPen(QtGui.QPen(QtGui.QColor(TOKENS['science_interaction']),2));painter.drawPath(path)


class DepthTableModel(QtCore.QAbstractTableModel):
    columns=('样本','X','Y','Z','深度体素','原始强度')
    def __init__(self,parent=None):super().__init__(parent);self.points=np.empty((0,3));self.depths=np.empty(0,np.int64);self.raw=np.empty(0)
    def set_result(self,result,volume,spacing):
        self.beginResetModel()
        if result is None:self.points=np.empty((0,3));self.depths=np.empty(0,np.int64);self.raw=np.empty(0)
        else:
            self.points=result['points'];self.depths=result['depths'];indices=np.floor(np.nextafter(self.points/spacing+.5,np.inf)).astype(np.intp)
            indices=np.clip(indices,0,np.array(volume.shape[::-1])-1);self.raw=volume[tuple(indices[:,::-1].T)]
        self.endResetModel()
    def rowCount(self,parent=QtCore.QModelIndex()):return 0 if parent.isValid() else len(self.points)
    def columnCount(self,parent=QtCore.QModelIndex()):return 0 if parent.isValid() else 6
    def data(self,index,role=QtCore.Qt.DisplayRole):
        if not index.isValid() or role not in (QtCore.Qt.DisplayRole,QtCore.Qt.UserRole):return None
        row,column=index.row(),index.column()
        value=row+1 if column==0 else self.points[row,column-1].item() if column<4 else self.depths[row].item() if column==4 else self.raw[row].item()
        return value if role==QtCore.Qt.UserRole else f'{value:.8g}' if isinstance(value,float) else str(value)
    def headerData(self,section,orientation,role=QtCore.Qt.DisplayRole):
        if role!=QtCore.Qt.DisplayRole:return None
        return self.columns[section] if orientation==QtCore.Qt.Horizontal else str(section+1)


class FilamentDepthEditor(QtWidgets.QDialog):
    def __init__(self,owner):
        super().__init__(owner);self.owner=owner;self.loading=True;self.closed=False;self.preview=None;self.preview_graph=None;self.preview_parameters=None
        self.projection_key=None;self.projection=None
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose);self.setWindowModality(QtCore.Qt.WindowModal);self.setWindowTitle('Filaments · 投影描画与自动寻深');self.resize(1160,850);self.setMinimumSize(730,520)
        outer=QtWidgets.QVBoxLayout(self);outer.addWidget(heading('Depth · 描画投影 → 推断深度 → 检查 → 加入草稿'))
        outer.addWidget(note(f'T {owner.frame+1} · 通道 {owner.channel+1} · {owner.dataset.unit}。Shift+左键拖动描画；普通拖动平移，滚轮缩放。'))
        split=QtWidgets.QSplitter();outer.addWidget(split,1);scroll=QtWidgets.QScrollArea();scroll.setWidgetResizable(True);scroll.setMinimumWidth(270)
        self.controls=QtWidgets.QWidget();left=QtWidgets.QVBoxLayout(self.controls);left.setContentsMargins(2,0,8,4);left.setSpacing(8);scroll.setWidget(self.controls);split.addWidget(scroll)
        form=group('01 · 描画投影与深度范围',left);self.plane=combo([(p,p) for p in AXES]);self.depth_low=integer(0);self.depth_high=integer(0)
        form.addRow('投影平面',self.plane);self.normal_label=QtWidgets.QLabel();form.addRow(self.normal_label)
        form.addRow('最小深度体素',self.depth_low);form.addRow('最大深度体素',self.depth_high)
        self.projection_button=QtWidgets.QPushButton('更新投影');self.projection_button.clicked.connect(self.refresh_projection);form.addRow(self.projection_button)
        self.auto=QtWidgets.QCheckBox('松手后自动计算深度');self.auto.setChecked(True);form.addRow(self.auto)
        form.addRow(note('投影只显示所选深度范围内的有限最大值。真实路径会在深度方向变化，不是沿单张切片画线。离开图像或 Esc 取消整条描画。'))
        form=group('02 · 信号与连续性',left);self.weight=Number(8);self.smoothness=Number(1);self.jump=integer(2,0,100000)
        self.strict=QtWidgets.QCheckBox('只允许严格高于原始阈值的体素');self.threshold=Number(owner.threshold.value(),-NUMBER_MAX)
        self.anchor=QtWidgets.QCheckBox('锚定首点物理深度');self.start_depth=Number(0)
        for title,field in (('强度代价权重',self.weight),('深度变化惩罚',self.smoothness),('每样本最大深度跳跃',self.jump)):form.addRow(title,field)
        form.addRow(self.strict);form.addRow('原始阈值 >',self.threshold);form.addRow(self.anchor);form.addRow('首点深度',self.start_depth)
        form.addRow(note('全局动态规划同时考虑强度和物理连续性；跳跃单位是深度体素。固定起点并不固定后续深度。无可行路径会报错，不返回部分曲线。'))
        form=group('03 · 连接与工作量',left);self.start_id=QtWidgets.QLineEdit();self.end_id=QtWidgets.QLineEdit()
        for title,field in (('起点节点 ID（可选）',self.start_id),('终点节点 ID（可选）',self.end_id)):form.addRow(title,field)
        read=QtWidgets.QPushButton('读取主编辑器起终点 ID');read.clicked.connect(self.read_endpoints);form.addRow(read)
        self.max_samples=integer(20000,2,1000000);self.max_states=integer(10000000,2,2000000000)
        self.radius=Number(owner.radius.value(),POSITIVE_MIN);self.edge_type=combo([('Segment',0),('Spine · 手工类型',1)])
        for title,field in (('描画样本上限',self.max_samples),('样本 × 深度上限',self.max_states),('新增节点半径',self.radius),('新增边类型',self.edge_type)):form.addRow(title,field)
        form.addRow(note('粗鼠标事件之间按投影体素补样，保留转弯/回访。超上限明确报错；不会隐藏降采样。命名端点须匹配手势投影，原坐标与半径保留。'))
        self.compute_button=QtWidgets.QPushButton('计算 / 更新深度预览');self.compute_button.setProperty('role','run');self.compute_button.clicked.connect(self.compute);left.addWidget(self.compute_button)
        clear=QtWidgets.QPushButton('清除当前描画');clear.clicked.connect(self.clear_stroke);left.addWidget(clear)
        replay=QtWidgets.QPushButton('载入最后一次描画');replay.clicked.connect(self.load_last);left.addWidget(replay);left.addStretch()
        panel=QtWidgets.QWidget();self.preview_panel=panel;right=QtWidgets.QVBoxLayout(panel);right.setContentsMargins(6,0,0,0);split.addWidget(panel)
        row=QtWidgets.QHBoxLayout();self.hint=note('正在准备投影…');row.addWidget(self.hint,1);fit=QtWidgets.QPushButton('适应');fit.clicked.connect(lambda:self.canvas.fit());row.addWidget(fit);right.addLayout(row)
        self.canvas=DepthStrokeCanvas('XY');right.addWidget(self.canvas,3)
        self.predicted=self.canvas.scene_.addPath(QtGui.QPainterPath());self.predicted.setZValue(8)
        self.markers=[];self.profile=DepthProfile(self);right.addWidget(self.profile,1)
        self.summary=note('尚未计算。');right.addWidget(self.summary)
        self.table=QtWidgets.QTableView();self.model=DepthTableModel(self);self.table.setModel(self.model);self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows);self.table.setAlternatingRowColors(True);self.table.horizontalHeader().setDefaultSectionSize(100)
        right.addWidget(self.table,2);self.table.clicked.connect(self.locate_sample)
        split.setSizes([330,810]);split.setStretchFactor(1,1);self.status=GraphStatus('预览不会改变图；确认后加入草稿。');outer.addWidget(self.status)
        footer=QtWidgets.QHBoxLayout();self.undo_button=QtWidgets.QPushButton('撤销图草稿');self.undo_button.clicked.connect(owner.undo);footer.addWidget(self.undo_button)
        self.cancel_button=QtWidgets.QPushButton('取消计算');self.cancel_button.clicked.connect(owner.cancel);footer.addWidget(self.cancel_button);footer.addStretch()
        self.append_button=QtWidgets.QPushButton('预览路径加入草稿');self.append_button.setProperty('role','primary');self.append_button.clicked.connect(self.append_preview);footer.addWidget(self.append_button)
        self.close_button=QtWidgets.QPushButton('返回路径编辑');self.close_button.clicked.connect(self.close);footer.addWidget(self.close_button);outer.addLayout(footer)
        self.projection_timer=QtCore.QTimer(self);self.projection_timer.setSingleShot(True);self.projection_timer.setInterval(80);self.projection_timer.timeout.connect(self.refresh_projection)
        self.plane.currentTextChanged.connect(self.plane_changed)
        for field in (self.depth_low,self.depth_high):field.valueChanged.connect(self.projection_changed)
        for field in (self.weight,self.smoothness,self.jump,self.threshold,self.start_depth,self.max_samples,self.max_states,self.radius):field.valueChanged.connect(self.tools_changed)
        for field in (self.strict,self.anchor,self.auto):field.toggled.connect(self.tools_changed)
        self.edge_type.currentIndexChanged.connect(self.tools_changed);self.start_id.textChanged.connect(self.inputs_changed);self.end_id.textChanged.connect(self.inputs_changed)
        self.canvas.strokeStarted.connect(self.stroke_started);self.canvas.strokeChanged.connect(self.stroke_changed);self.canvas.strokeFinished.connect(self.stroke_finished);self.canvas.strokeCanceled.connect(self.stroke_canceled)
        prepare_graph_dialog(self)
        self.defaults=self.parameters();self.restore_tools();self.loading=False;self.update_method_fields();fit_dialog_size(self);self.refresh_projection();self.set_task_enabled(not owner.host.busy)

    def parameters(self):
        return dict(plane=self.plane.currentText(),depth_low=self.depth_low.value(),depth_high=self.depth_high.value(),weight=self.weight.value(),
            smoothness=self.smoothness.value(),jump=self.jump.value(),strict=self.strict.isChecked(),threshold=self.threshold.value(),anchor=self.anchor.isChecked(),
            start_depth=self.start_depth.value(),max_samples=self.max_samples.value(),max_states=self.max_states.value(),radius=self.radius.value(),edge_type=self.edge_type.currentData(),auto=self.auto.isChecked())

    def restore_tools(self):
        prior=self.loading;self.loading=True;p=self.owner.depth_tool_parameters;self.plane.setCurrentText(p.get('plane','XY'));self.configure_depth()
        for name in ('weight','smoothness','jump','threshold','start_depth','max_samples','max_states','radius'):
            getattr(self,name).setValue(p.get(name,self.defaults[name]))
        for name in ('depth_low','depth_high'):
            if name in p:getattr(self,name).setValue(p[name])
        for name in ('strict','anchor','auto'):getattr(self,name).setChecked(p.get(name,self.defaults[name]))
        self.edge_type.setCurrentIndex(max(0,self.edge_type.findData(p.get('edge_type',0))));self.loading=prior;self.update_method_fields()
        if not self.owner.depth_tool_parameters:self.owner.depth_tool_parameters=self.parameters()
        self.invalidate_preview()
        if not self.loading:self.projection_timer.start()

    def configure_depth(self):
        normal=AXES[self.plane.currentText()][2];size=self.owner.volume.shape[2-normal];spacing=self.owner.spacing[normal]
        self.normal_label.setText(f'深度轴 {"XYZ"[normal]} · 间距 {spacing:.6g} {self.owner.dataset.unit}')
        for field,value in ((self.depth_low,0),(self.depth_high,size-1)):
            field.blockSignals(True);field.setRange(0,size-1);field.setValue(value);field.blockSignals(False)
        self.start_depth.setRange(0,(size-1)*spacing);self.start_depth.setValue((size//2)*spacing)
        self.canvas.configure(self.plane.currentText(),self.owner.volume.shape,self.owner.spacing,enabled=False,max_samples=self.max_samples.value())

    def plane_changed(self,*_):
        if self.loading:return
        self.loading=True;self.configure_depth();self.canvas.clear_stroke();self.loading=False;self.projection_changed()

    def projection_changed(self,*_):
        if self.loading:return
        self.tools_changed();self.canvas.set_drawing_enabled(False);self.projection_timer.start()

    def tools_changed(self,*_):
        if self.loading:return
        self.update_method_fields()
        if self.sender() is self.max_samples:
            stroke=self.canvas.stroke_points();limit=self.max_samples.value()
            self.canvas.configure(self.plane.currentText(),self.owner.volume.shape,self.owner.spacing,
                enabled=self.projection_key==self.projection_identity(),max_samples=limit)
            if len(stroke)<=limit:self.canvas.set_stroke(stroke)
            else:self.status.setText('描画事件数已超过新上限；已清除描画，请缩短手势或提高上限。')
        self.owner.depth_tool_parameters=self.parameters();self.invalidate_preview();self.owner.settings_changed();self.draw_anchors()

    def update_method_fields(self):
        enable_form_field(self.threshold,self.strict.isChecked());enable_form_field(self.start_depth,self.anchor.isChecked())

    def inputs_changed(self,*_):
        if not self.loading:self.invalidate_preview();self.draw_anchors()

    def invalidate_preview(self):
        self.preview=None;self.preview_graph=None;self.preview_parameters=None
        if hasattr(self,'append_button'):self.append_button.setEnabled(False)
        if hasattr(self,'predicted'):self.predicted.setPath(QtGui.QPainterPath())
        if hasattr(self,'model'):self.model.set_result(None,self.owner.volume,self.owner.spacing);self.profile.set_path(None,AXES[self.plane.currentText()][2],self.owner.dataset.unit)
        if hasattr(self,'summary'):self.summary.setText('预览无效或尚未计算；图保持不变。')

    def projection_identity(self):return (self.plane.currentText(),self.depth_low.value(),self.depth_high.value())

    def refresh_projection(self):
        if self.closed or self.owner.running or self.owner.host.busy:return
        key=self.projection_identity();low,high=key[1:]
        if low>high:self.hint.setText('最小深度不能大于最大深度。');self.canvas.set_drawing_enabled(False);return
        if self.projection_key==key and self.projection is not None:self.set_task_enabled(True);return
        from weiview.filaments.filament_depth_workflow import project_volume
        volume=self.owner.volume;event=self.owner.cancel_event;plane=key[0]
        self.canvas.set_drawing_enabled(False)
        def calculate():return project_volume(volume,plane=plane,depth_bounds=(low,high),cancel=event.is_set)
        def accepted(image):
            if self.closed or self.projection_identity()!=key:return
            stroke=self.canvas.stroke_points()
            self.projection=image;self.projection_key=key;axes=AXES[plane];state=dict(self.owner.host.channels[self.owner.channel],visible=True)
            self.canvas.set_image(composite_slice([image],[state]),self.owner.spacing[list(axes[:2])],(-100,-100),self.owner.dataset.unit)
            for item in self.canvas.crosshair:item.hide()
            self.canvas.configure(plane,self.owner.volume.shape,self.owner.spacing,enabled=True,max_samples=self.max_samples.value());self.canvas.set_stroke(stroke);self.draw_anchors()
            self.hint.setText(f'{plane} 投影 · Shift+左键描画 · 深度体素 {low}–{high}')
        self.owner.run_task('准备深度描画投影',calculate,on_preview=accepted)

    def stroke_started(self):self.invalidate_preview();self.status.setText('正在描画投影轮廓；Esc 或移出图像取消。')
    def stroke_changed(self,point):self.summary.setText('描画中；松手后推断深度，原图与图草稿不变。')
    def stroke_finished(self,points):
        if self.closed or self.owner.running:return
        self.invalidate_preview();self.canvas.set_stroke(points)
        if self.auto.isChecked():self.compute()
        else:self.status.setText('描画完成，点击计算深度预览。')
    def stroke_canceled(self,reason):self.invalidate_preview();self.status.setText('描画已取消：'+str(reason))

    def endpoint_id(self,field):
        text=field.text().strip()
        if not text:return None
        try:value=int(text)
        except ValueError:raise ValueError('命名端点 ID 必须为正整数。')
        if value<=0:raise ValueError('命名端点 ID 必须为正整数。')
        return value

    def compute(self):
        if self.closed or self.owner.running or self.owner.host.busy:return
        self.invalidate_preview();stroke=self.canvas.stroke_points()
        if len(stroke)<2:self.status.setText('请至少描画两个不同的投影体素位置。');return
        try:start_id=self.endpoint_id(self.start_id);end_id=self.endpoint_id(self.end_id)
        except ValueError as exc:self.status.setText(str(exc));return
        from weiview.filaments.filament_depth_workflow import solve_stroke
        graph=self.owner.draft;volume=self.owner.volume;spacing=self.owner.spacing.copy();p=self.parameters();event=self.owner.cancel_event
        endpoint_text=(self.start_id.text().strip(),self.end_id.text().strip())
        def calculate():return solve_stroke(graph,volume,stroke,plane=p['plane'],spacing=spacing,start_id=start_id,end_id=end_id,
            start_depth=p['start_depth'] if p['anchor'] else None,depth_bounds=(p['depth_low'],p['depth_high']),max_depth_step=p['jump'],
            intensity_weight=p['weight'],smoothness=p['smoothness'],threshold=p['threshold'] if p['strict'] else None,
            max_states=p['max_states'],max_samples=p['max_samples'],cancel=event.is_set)
        def accepted(result):
            if (self.closed or self.parameters()!=p or self.owner.draft is not graph
                    or (self.start_id.text().strip(),self.end_id.text().strip())!=endpoint_text):return
            self.preview=result;self.preview_graph=graph;self.preview_parameters=p;self.model.set_result(result,volume,spacing)
            normal=AXES[p['plane']][2];points=result['points'];depths=result['depths'];length=float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum())
            self.profile.set_path(points,normal,self.owner.dataset.unit);self.render_preview()
            self.summary.setText(f'{len(points)} 样本 · 深度体素 {int(depths.min())}–{int(depths.max())} · 实际长度 {length:.6g} {self.owner.dataset.unit} · DP 代价 {result["cost"]:.6g}')
        self.owner.run_task('自动寻深',calculate,on_preview=accepted)

    def source(self):
        d=self.owner;names=d.dataset.channel_names
        return dict(frame=d.frame,channel=dict(index=d.channel,name=names[d.channel] if names else None),unit=d.dataset.unit,
            shape=list(d.volume.shape),spacing=list(map(float,d.spacing)),source=d.dataset.source)

    def append_preview(self):
        if self.preview is None:self.status.setText('需要当前参数的有效深度预览。');return
        if self.preview_graph is not self.owner.draft or self.preview_parameters!=self.parameters():self.invalidate_preview();self.status.setText('图或参数已改变，请重新计算深度。');return
        from weiview.filaments.filament_depth_workflow import append_depth_path
        graph=self.owner.draft;bundle=self.preview;spacing=self.owner.spacing.copy();volume=self.owner.volume;p=self.parameters();source=self.source();event=self.owner.cancel_event
        def calculate():return append_depth_path(graph,bundle,radius=p['radius'],edge_type=p['edge_type'],spacing=spacing,volume=volume,source=source,cancel=event.is_set)
        self.owner.run_task('深度路径加入草稿',calculate,on_accept=lambda _:self.invalidate_preview())

    def render_preview(self):
        path=QtGui.QPainterPath()
        if self.preview is not None:
            axes=AXES[self.preview['plane']];points=self.preview['points'][:,list(axes[:2])]+self.owner.spacing[list(axes[:2])]*.5
            for i,point in enumerate(points):
                if i:path.lineTo(float(point[0]),float(point[1]))
                else:path.moveTo(float(point[0]),float(point[1]))
        pen=QtGui.QPen(QtGui.QColor('#f2b34a'),2.5);pen.setCosmetic(True);self.predicted.setPen(pen);self.predicted.setPath(path)

    def draw_anchors(self):
        if not hasattr(self,'canvas'):return
        for item in self.markers:self.canvas.scene_.removeItem(item)
        self.markers=[];axes=AXES[self.plane.currentText()];graph=self.owner.draft
        for field,color in ((self.start_id,'#f3cb4d'),(self.end_id,'#ef777b')):
            try:identity=self.endpoint_id(field)
            except ValueError:continue
            match=np.flatnonzero(graph['node_ids']==identity)
            if len(match)!=1:continue
            point=graph['points'][match[0],list(axes[:2])]+self.owner.spacing[list(axes[:2])]*.5;radius=4/max(abs(self.canvas.transform().m11()),1e-12)
            item=self.canvas.scene_.addEllipse(float(point[0]-radius),float(point[1]-radius),2*radius,2*radius,QtGui.QPen(QtGui.QColor(color),0),QtGui.QBrush(QtGui.QColor(color)));item.setZValue(9);self.markers.append(item)

    def read_endpoints(self):self.start_id.setText(self.owner.start_id.text());self.end_id.setText(self.owner.end_id.text())

    def locate_sample(self,index):
        if self.preview is None or not index.isValid():return
        point=self.preview['points'][index.row()];normal=AXES[self.plane.currentText()][2];self.owner.plane.setCurrentText(self.plane.currentText());self.owner.index.setValue(int(np.floor(np.nextafter(point[normal]/self.owner.spacing[normal]+.5,np.inf))))
        self.status.setText(f'样本 {index.row()+1} · XYZ ({point[0]:.6g}, {point[1]:.6g}, {point[2]:.6g}) {self.owner.dataset.unit}')

    def clear_stroke(self):
        if self.owner.running:return
        self.canvas.clear_stroke();self.invalidate_preview()

    def load_last(self):
        if self.owner.running:return
        last=self.owner.draft['filament_meta'].get('last_depth_path')
        if not last:self.status.setText('当前图没有已加入的深度描画记录。');return
        source=last.get('source',{})
        if any(source.get(k,self.source()[k])!=self.source()[k] for k in ('frame','channel','unit','shape','spacing','source')):
            self.status.setText('最后描画的原始来源不同，请在原数据中重算。');return
        bindings=last.get('bindings',{});saved_ids={}
        for name in ('start','end'):
            binding=bindings.get(name);saved_ids[name]='' if binding is None else str(binding['node_id'])
            if binding is not None:
                rows=np.flatnonzero(self.owner.draft['node_ids']==binding['node_id'])
                if (len(rows)!=1 or not np.array_equal(self.owner.draft['points'][rows[0]],binding['point'])
                        or self.owner.draft['radii'][rows[0]]!=binding['radius']):
                    self.invalidate_preview();self.status.setText('最后描画绑定的节点已变化；请重新描画并明确选择当前端点。');return
        p=last.get('parameters',{});self.loading=True;self.plane.setCurrentText(p.get('plane','XY'));self.configure_depth()
        for name,key in (('depth_low','depth_low'),('depth_high','depth_high'),('weight','intensity_weight'),('smoothness','smoothness'),('jump','max_depth_step')):
            if key in p:getattr(self,name).setValue(p[key])
        if 'depth_bounds' in p:self.depth_low.setValue(p['depth_bounds'][0]);self.depth_high.setValue(p['depth_bounds'][1])
        for name in ('max_samples','max_states'):
            if name in p:getattr(self,name).setValue(p[name])
        self.anchor.setChecked(p.get('start_depth') is not None)
        if p.get('start_depth') is not None:self.start_depth.setValue(p['start_depth'])
        self.start_id.setText(saved_ids['start']);self.end_id.setText(saved_ids['end'])
        self.radius.setValue(last.get('radius',self.radius.value()));self.edge_type.setCurrentIndex(max(0,self.edge_type.findData(last.get('edge_type',0))))
        if p.get('threshold') is not None:self.strict.setChecked(True);self.threshold.setValue(p['threshold'])
        else:self.strict.setChecked(False)
        self.loading=False;self.owner.depth_tool_parameters=self.parameters();self.owner.settings_changed();self.invalidate_preview();self.refresh_projection()
        raw=last.get('stroke',last.get('original_stroke',[]));self.canvas.set_stroke(np.asarray(raw,float));self.status.setText('已载入原始描画；需要按当前原图重新计算，未复用旧路径。')

    def refresh(self):
        if self.closed:return
        if self.preview is not None and self.preview_graph is not self.owner.draft:self.invalidate_preview()
        self.draw_anchors();self.set_task_enabled(not self.owner.host.busy)

    def set_task_enabled(self,enabled):
        idle=enabled and not self.owner.running and not self.owner.closed
        self.preview_panel.setEnabled(idle)
        self.controls.setEnabled(idle);self.close_button.setEnabled(idle);self.undo_button.setEnabled(idle and bool(self.owner.history));self.cancel_button.setEnabled(self.owner.running)
        valid=self.preview is not None and self.preview_graph is self.owner.draft and self.preview_parameters==self.parameters()
        self.append_button.setEnabled(idle and valid)
        self.canvas.set_drawing_enabled(idle and self.projection_key==self.projection_identity() and self.projection is not None)
        self.status.setText(self.owner.status.text())
    def done(self,value):
        if self.owner.running or self.owner.host.busy:return
        self.closed=True;self.projection_timer.stop();super().done(value)
    def closeEvent(self,event):
        if self.owner.running:self.owner.cancel();event.ignore()
        elif self.owner.host.busy:event.ignore()
        else:self.done(QtWidgets.QDialog.Rejected);event.accept()
    def discard(self):self.closed=True;self.projection_timer.stop();QtWidgets.QDialog.done(self,QtWidgets.QDialog.Rejected)
