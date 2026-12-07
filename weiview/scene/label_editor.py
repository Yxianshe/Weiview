"""Direct slice drawing and background magic-wand editing of scene labels."""
from copy import deepcopy
from threading import Event
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from weiview.analysis import analysis; from weiview.scene import object_ops
from weiview.scene.label_drawing import plane_selection, voxel_seed, stroke_plane, contour_plane, interpolate_labels
from weiview.app.widgets import SliceCanvas, composite_slice, note, spin
from weiview.rendering.rendering import INSTANCE_COLORS
from weiview.surfaces.surface_box_controls import SurfaceBoxControls, BoxSelectionAdapter
from weiview.contours.contour_autofit_ui import ContourAutofitMixin
from weiview.contours.contour_drawing_ui import ContourDrawingCanvasMixin, ContourDrawingEditorMixin
from weiview.contours.contour_image_ui import ImageContourController


class DrawingCanvas(ContourDrawingCanvasMixin,SliceCanvas):
    started = QtCore.pyqtSignal(object)
    moved = QtCore.pyqtSignal(object)
    ended = QtCore.pyqtSignal()
    picked_id = QtCore.pyqtSignal(object)
    contour_ready = QtCore.pyqtSignal(object)
    brushSizeRequested = QtCore.pyqtSignal(int)
    circleRadiusRequested = QtCore.pyqtSignal(int)
    contourError = QtCore.pyqtSignal(str)
    imageContourHovered = QtCore.pyqtSignal(object)
    imageContourClicked = QtCore.pyqtSignal(object)
    imageContourCancelled = QtCore.pyqtSignal()

    def __init__(self):
        super().__init__('XY')
        self.mode = 'brush'
        self.drawing = False
        self.vertices = []
        self.contour_item = None
        self.hover_point = None
        self.brush_radius = 4.
        self.init_contour_drawing()
        self.image_contour_active=False
        self.setMouseTracking(True)
        self.setToolTip('左键绘制；右键拾取实例 ID；滚轮缩放；画笔 / 橡皮模式 Ctrl+滚轮调整半径。轮廓可逐点、按时间/距离采点或画物理圆；Esc / Backspace 取消未完成轮廓。')

    def wheelEvent(self, event):
        if self.isEnabled() and self.contour_wheel(event):return
        if self.isEnabled() and self.mode in ('brush','erase') and event.modifiers()==QtCore.Qt.ControlModifier:
            delta=event.angleDelta().y() or event.pixelDelta().y()
            if delta:
                steps=max(1,abs(event.angleDelta().y())//120)
                self.brushSizeRequested.emit(steps if delta>0 else -steps)
            event.accept();return
        super().wheelEvent(event)

    def point(self, event):
        if hasattr(event,'plane_point'):return event.plane_point
        p = self.mapToScene(event.pos())
        if self.pixmap is None or not self.pixmap.sceneBoundingRect().contains(p):
            return None
        # Image pixels occupy [i,i+1); voxel centers are displayed at i+0.5.
        return (p.x()/self.pixel_spacing[0]-.5, p.y()/self.pixel_spacing[1]-.5)

    def clear_contour(self):
        self.reset_contour_drawing()
        self.vertices = []
        if self.contour_item is not None:
            self.scene_.removeItem(self.contour_item)
            self.contour_item = None

    def mousePressEvent(self, event):
        p = self.point(event)
        if event.button() == QtCore.Qt.RightButton:
            if p is not None:self.picked_id.emit(p)
            event.accept();return
        if self.mode == 'pan':
            super().mousePressEvent(event);return
        if event.button() == QtCore.Qt.LeftButton and p is not None:
            if self.mode == 'contour':
                self.contour_press(p)
            else:
                self.drawing = self.mode in ('brush','erase')
                self.started.emit(p)
            event.accept();return
        super().mousePressEvent(event)

    def mouseMoveEvent(self,event):
        self.hover_point=self.point(event);self.viewport().update()
        if self.mode=='contour':self.contour_move(self.hover_point);event.accept();return
        if self.drawing:
            p=self.hover_point
            self.moved.emit(p)  # Leaving the image breaks the stroke connection.
            event.accept();return
        super().mouseMoveEvent(event)

    def leaveEvent(self,event):
        if self.mode=='contour':self.contour_move(None)
        self.hover_point=None;self.viewport().update();super().leaveEvent(event)

    def drawForeground(self,painter,rect):
        super().drawForeground(painter,rect)
        if self.hover_point is not None and self.mode in ('brush','erase'):
            sx,sy=self.pixel_spacing;x,y=self.hover_point;r=self.brush_radius
            painter.setPen(QtGui.QPen(QtGui.QColor('#21b8ca'),0))
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.drawEllipse(QtCore.QRectF((x+.5-r)*sx,(y+.5-r)*sy,2*r*sx,2*r*sy))

    def mouseReleaseEvent(self,event):
        if event.button()==QtCore.Qt.LeftButton and self.drawing:
            p=self.point(event)
            if p is not None:self.moved.emit(p)
            self.drawing=False;self.ended.emit();event.accept();return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self,event):
        if self.mode=='contour' and event.button()==QtCore.Qt.LeftButton:
            self.contour_close(self.point(event))
            event.accept();return
        super().mouseDoubleClickEvent(event)

    def keyPressEvent(self,event):
        preview=self.mode=='contour' and (self.image_contour_active or self._circle_preview is not None and self._circle_preview.isVisible())
        if event.key() in (QtCore.Qt.Key_Escape,QtCore.Qt.Key_Backspace) and (self.vertices or preview):
            self.clear_contour();self.imageContourCancelled.emit();self.hover_point=None;event.accept();return
        super().keyPressEvent(event)


class LabelEditor(ContourDrawingEditorMixin,ContourAutofitMixin,QtWidgets.QDialog):
    def __init__(self,host,obj=None):
        super().__init__(host)
        self.host,self.obj=host,obj
        self.setWindowTitle('表面绘制 · 框选 / 魔棒 / 轮廓 · '+(obj['name'] if obj else '新建表面'))
        self.setWindowModality(QtCore.Qt.WindowModal)
        self.resize(1100,760);self.setMinimumSize(720,520)
        self.dataset=host.dataset
        self.data_source=self.dataset.data;self.base_result=obj['result'] if obj else None
        self.source_spacing=tuple(self.dataset.spacing);self.source_unit=self.dataset.unit
        self._closed=False;self.running=False;self.cancel_event=Event();self._generation=0;self._box_revision=0
        self._background_for_contour=False
        self.box_preview=None;self.box_patch=None;self._box_context=None;self.box_operations=[]
        self.finished.connect(self._finished)
        self.frame=obj['frame'] if obj else host.current_frame
        self.channel=obj['channel'] if obj else host.channel_combo.currentIndex()
        self.volume=self.dataset.volume(self.frame,self.channel)
        source=obj['result']['labels'] if obj else np.zeros(self.volume.shape,np.uint32)
        self.labels=source.copy() if obj else source
        self.history=[];self.changes=0;self.before=None;self.last_point=None
        self.contour_board_operations=[];self.contour_boundary_operations=[];self.contour_boundary=None
        self.maximum=max(int(source.max(initial=0)),int(obj['params'].get('surface_box_max_id',0)) if obj else 0,
                         int(obj['params'].get('surface_cut_max_id',0)) if obj else 0) if obj else 0
        layout=QtWidgets.QVBoxLayout(self)
        layout.addWidget(note(f'时间帧 {self.frame+1} · 通道 {self.channel+1} · 原始像素不改写。应用后重建表面和统计；放弃则丢弃草稿。'))
        split=QtWidgets.QSplitter();layout.addWidget(split,1)
        image_body=QtWidgets.QWidget();image_layout=QtWidgets.QVBoxLayout(image_body)
        image_layout.setContentsMargins(0,0,0,0)
        self.canvas=DrawingCanvas();image_layout.addWidget(self.canvas,1)
        self.box_adapter=BoxSelectionAdapter(self.canvas)
        navigation=QtWidgets.QHBoxLayout();image_layout.addLayout(navigation)
        self.plane=QtWidgets.QComboBox();self.plane.addItems(['XY','XZ','YZ']);navigation.addWidget(self.plane)
        self.slice=QtWidgets.QSlider(QtCore.Qt.Horizontal);navigation.addWidget(self.slice,1)
        self.index=QtWidgets.QSpinBox();navigation.addWidget(self.index)
        fit=QtWidgets.QPushButton('适合窗口');fit.clicked.connect(self.canvas.fit);navigation.addWidget(fit)
        split.addWidget(image_body)
        body=QtWidgets.QWidget();form=QtWidgets.QVBoxLayout(body)
        self.mode=QtWidgets.QComboBox()
        for text,key in [('画笔 · 添加','brush'),('橡皮 · 当前 ID','erase'),('魔棒 · 三维连通域','wand'),('框内信号 · 三维范围','box'),('闭合轮廓 · 当前切片','contour'),('浏览 / 平移','pan')]:
            self.mode.addItem(text,key)
        form.addWidget(QtWidgets.QLabel('工具'));form.addWidget(self.mode)
        self.instance=QtWidgets.QLineEdit(str(self.maximum or 1))
        self.instance.setValidator(QtGui.QRegularExpressionValidator(QtCore.QRegularExpression('[1-9][0-9]{0,19}'),self))
        self.instance.setToolTip('绘制和框选“合入当前ID”使用此值；框选新实例按预览报告自动分配ID。')
        self.instance_label=QtWidgets.QLabel('实例 ID（右键图像可拾取）');form.addWidget(self.instance_label);form.addWidget(self.instance)
        new_id=QtWidgets.QPushButton('分配新 ID');new_id.clicked.connect(self.new_id);form.addWidget(new_id);self.new_id_button=new_id
        self.radius=spin(4,1,100,1);self.radius_label=QtWidgets.QLabel('画笔半径 · 体素');form.addWidget(self.radius_label);form.addWidget(self.radius)
        self.protect=QtWidgets.QCheckBox('保护其他实例（添加时）');self.protect.setChecked(True);form.addWidget(self.protect)
        interpolation=QtWidgets.QGroupBox('跨层轮廓 · 当前实例 ID');interpolation_layout=QtWidgets.QVBoxLayout(interpolation)
        endpoints=QtWidgets.QFormLayout();interpolation_layout.addLayout(endpoints)
        self.start_slice=QtWidgets.QSpinBox();self.end_slice=QtWidgets.QSpinBox()
        for control in (self.start_slice,self.end_slice):control.setKeyboardTracking(False)
        endpoints.addRow('起始切片（从 0）',self.start_slice)
        endpoints.addRow('结束切片（从 0）',self.end_slice)
        self.interpolate_button=QtWidgets.QPushButton('跨层插值 · Interpolate')
        self.interpolate_button.clicked.connect(self.interpolate);interpolation_layout.addWidget(self.interpolate_button)
        form.addWidget(interpolation);self.interpolation_group=interpolation
        self.build_contour_drawing(form)
        self.build_autofit_controls(form)
        names=self.dataset.channel_names or [f'通道 {index+1}' for index in range(self.dataset.n_channels)]
        self.contour_drawing.image.set_channels(names,self.channel)
        self.image_contour=ImageContourController(self,self.contour_drawing.image)
        self.overlay=QtWidgets.QCheckBox('显示标签叠加');self.overlay.setChecked(True);form.addWidget(self.overlay)
        lo,hi=host.channels[self.channel]['low'],host.channels[self.channel]['high']
        self.low=spin(lo,-1e30,1e30,6);self.high=spin(hi,-1e30,1e30,6)
        self.low_label=QtWidgets.QLabel('魔棒原始强度下限 ≥');form.addWidget(self.low_label);form.addWidget(self.low)
        self.high_label=QtWidgets.QLabel('魔棒原始强度上限 ≤');form.addWidget(self.high_label);form.addWidget(self.high)
        self.box_controls=SurfaceBoxControls(self.labels.shape,self.dataset.spacing,lo,hi)
        self.box_controls.set_embedded(True)
        form.addWidget(self.box_controls)
        self.box_controls.cancel_button.hide()  # 整个窗口的取消固定在页脚。
        self.drawing_hint=note('魔棒：点击种子，按三维 26 邻接生长，仅进入背景或当前 ID。\n画笔半径按体素计；非等距体素在屏幕上显示为椭圆。\n轮廓：逐点点击、双击闭合，只填当前切片。\n跨层插值：先在两个端点绘制同一 ID，再明确起止切片并点击插值；仅替换中间切片的该 ID，端点保留。换层检查草稿后应用。')
        self._drawing_hint_text=self.drawing_hint.text();form.addWidget(self.drawing_hint)
        form.addStretch()
        scroll=QtWidgets.QScrollArea();scroll.setWidgetResizable(True);scroll.setWidget(body)
        scroll.setMinimumWidth(max(310,self.protect.sizeHint().width()+form.contentsMargins().left()+form.contentsMargins().right()+24))
        split.addWidget(scroll);split.setSizes([800,280])
        footer=QtWidgets.QHBoxLayout();layout.addLayout(footer)
        self.status=QtWidgets.QLabel('草稿尚未修改');self.status.setWordWrap(True)
        self.status.setSizePolicy(QtWidgets.QSizePolicy.Ignored,QtWidgets.QSizePolicy.Preferred);footer.addWidget(self.status,1)
        self.cancel_button=QtWidgets.QPushButton('取消任务');self.cancel_button.clicked.connect(self.cancel_job);self.cancel_button.setEnabled(False);footer.addWidget(self.cancel_button)
        self.undo_button=QtWidgets.QPushButton('撤销一步');self.undo_button.clicked.connect(self.undo);footer.addWidget(self.undo_button)
        self.apply_button=QtWidgets.QPushButton('应用到三维对象');self.apply_button.clicked.connect(self.apply);footer.addWidget(self.apply_button)
        discard=QtWidgets.QPushButton('放弃并关闭');discard.clicked.connect(self.reject);footer.addWidget(discard);self.discard_button=discard
        self.plane.currentTextChanged.connect(self.change_plane)
        self.slice.valueChanged.connect(self.index.setValue);self.index.valueChanged.connect(self.slice.setValue)
        self.index.valueChanged.connect(self.refresh_image)
        self.mode.currentIndexChanged.connect(self.change_mode)
        self.radius.valueChanged.connect(self.change_radius)
        self.canvas.brushSizeRequested.connect(self.radius.stepBy)
        self.overlay.toggled.connect(self.refresh_overlay)
        self.canvas.started.connect(self.begin_stroke);self.canvas.moved.connect(self.move_stroke)
        self.canvas.ended.connect(self.end_stroke);self.canvas.picked_id.connect(self.pick_id)
        self.canvas.contour_ready.connect(self.contour)
        self.box_adapter.boxDrawn.connect(self.box_drawn)
        self.box_controls.parametersChanged.connect(self.invalidate_box)
        self.box_controls.mode.currentIndexChanged.connect(self.change_mode)
        self.box_controls.previewRequested.connect(self.preview_box);self.box_controls.editRequested.connect(self.commit_box)
        self.box_controls.cancelRequested.connect(self.cancel_job)
        self.instance.textChanged.connect(self.invalidate_box);self.protect.toggled.connect(self.invalidate_box)
        for button in self.findChildren(QtWidgets.QPushButton):button.setAutoDefault(False)
        from weiview.contours.contour_board_ui import ContourBoardController
        self.contour_board=ContourBoardController(self)
        form.insertWidget(form.indexOf(self.contour_drawing)+1,self.contour_board.controls)
        from weiview.surfaces.surface_construction_ui import SurfaceConstructionControls
        from weiview.surfaces.surface_construction import normalize_settings
        initial=obj['result'].get('surface_construction',{}).get('settings') if obj else normalize_settings({})
        self.construction=SurfaceConstructionControls(initial)
        self._construction_initial=deepcopy(self.construction.settings())
        form.insertWidget(form.indexOf(self.contour_board.controls)+1,self.construction)
        self.construction.changed.connect(self.update_state)
        from weiview.contours.contour_boundary_ui import ContourBoundaryController
        self.contour_boundary=ContourBoundaryController(self)
        self.drawing_plane=None
        if hasattr(host,'view'):
            from weiview.contours.drawing_plane_ui import DrawingPlaneController
            self.drawing_plane=DrawingPlaneController(self);image_layout.addWidget(self.drawing_plane.controls)
        self.change_plane();self.change_mode();self.update_state()
        from weiview.app.screen_layout import fit_dialog_size
        fit_dialog_size(self)

    def target_id(self):
        value=int(self.instance.text())
        if not 1<=value<=np.iinfo(self.labels.dtype).max:raise ValueError('实例 ID 超出标签数据类型的范围')
        return value

    def new_id(self):
        if self.contour_boundary is not None and self.contour_boundary.active:return
        if self.contour_board.records:
            self.maximum=max(self.maximum,max(record['label_id'] for record in self.contour_board.records))
        if self.maximum>=np.iinfo(self.labels.dtype).max:
            self.status.setText('标签 ID 容量已用完');return
        self.maximum+=1;self.instance.setText(str(self.maximum))

    def _finished(self,*_):
        self._closed=True;self.cancel_event.set()
        self.contour_boundary.finish()
        if self.drawing_plane is not None:self.drawing_plane.close()
        self.image_contour.close()
        self.cancel_autofit()
        self.contour_board.close()

    def source_valid(self):
        return (not self._closed and self.dataset is self.host.dataset and self.dataset.data is self.data_source
                and tuple(self.dataset.spacing)==self.source_spacing and self.dataset.unit==self.source_unit
                and (self.obj is None or (any(o is self.obj for o in self.host.objects)
                    and self.obj['result'] is self.base_result and self.obj['frame']==self.frame and self.obj['channel']==self.channel)))

    def _ready(self):
        if self._closed:return False
        if self.host.busy or self.running:return False
        if not self.source_valid():self.status.setText('源数据或原对象已改变，请关闭后重新打开绘制窗口。');return False
        return True

    def set_task_enabled(self,enabled):
        if self._closed:return
        idle=bool(enabled and not self.running)
        for field in (self.mode,self.instance,self.new_id_button,self.protect,self.start_slice,self.end_slice,
                      self.interpolate_button,self.overlay,self.plane,self.slice,self.index):field.setEnabled(idle)
        self.canvas.setEnabled(idle)
        self.radius.setEnabled(idle and self.mode.currentData() in ('brush','erase'))
        for field in (self.low,self.high):field.setEnabled(idle and self.mode.currentData()=='wand')
        self.box_controls.set_busy(not idle,cancel_enabled=self.running and not self.cancel_event.is_set())
        self.cancel_button.setEnabled(self.running and not self.cancel_event.is_set())
        self.undo_button.setEnabled(idle and bool(self.history));self.apply_button.setEnabled(idle and self._has_apply_changes())
        self.discard_button.setEnabled(idle)
        self.contour_drawing.setEnabled(idle)
        self.update_autofit_controls()
        self.contour_board.controls.setEnabled(idle)
        self.construction.setEnabled(idle)
        if self.contour_boundary is not None:self.contour_boundary.sync()
        if self.drawing_plane is not None:self.drawing_plane.sync()

    def cancel_job(self):
        if self.running:
            self.cancel_event.set();self.status.setText('正在取消；计算结束后丢弃结果，草稿和场景保持。')
            self.invalidate_box()
            self.cancel_button.setEnabled(False);self.box_controls.set_busy(True,cancel_enabled=False)

    def _task_finished(self):
        if self._closed:return
        self.running=False;self.set_task_enabled(not self.host.busy)

    def _run_draft_job(self,title,calculate,done):
        if not self._ready():return
        generation=self._generation;labels=self.labels
        self.running=True;self.cancel_event=Event();event=self.cancel_event;self.set_task_enabled(False)
        def work():
            try:
                if event.is_set():raise InterruptedError()
                value=calculate(event)
                return dict(cancelled=event.is_set(),value=value)
            except InterruptedError:return dict(cancelled=True)
        def accepted(payload):
            if self._closed:return
            if event.is_set() or payload['cancelled']:self.status.setText('已取消，草稿和场景未改变。');return
            if not self.source_valid() or self._generation!=generation or self.labels is not labels:
                self.status.setText('来源或草稿已改变，迟到结果已丢弃。');return
            done(payload['value'])
        if not self.host.run_job(title,work,accepted,on_finished=self._task_finished):
            self._task_finished()
            self.status.setText('当前任务尚未结束，稍后可重试。')

    def invalidate_box(self,*_):
        if self._closed:return
        self._box_revision+=1;self.box_preview=None;self.box_patch=None;self._box_context=None
        self.box_controls.set_preview(None)
        if hasattr(self,'background'):self.refresh_overlay()

    def box_drawn(self,uv):
        if self.host.busy or self.running:return
        bounds=list(self.box_controls.bounds());u,v={'XY':(0,1),'XZ':(0,2),'YZ':(1,2)}[self.plane.currentText()]
        bounds[2*u:2*u+2]=uv[:2];bounds[2*v:2*v+2]=uv[2:]
        self.box_controls.set_bounds(tuple(bounds),emit=True)

    def preview_box(self):
        if not self._ready():return
        self.invalidate_box()
        try:
            parameters=self.box_controls.parameters();target=self.target_id() if parameters['mode']=='current' else None
        except (TypeError,ValueError) as exc:self.status.setText(str(exc));return
        from weiview.surfaces import surface_box
        volume=self.volume;labels=self.labels;protect=self.protect.isChecked();maximum=self.maximum
        revision=self._box_revision;generation=self._generation;spacing=self.source_spacing;unit=self.source_unit
        def calculate(event):
            preview=surface_box.detect_surface_box(volume,parameters['bounds'],parameters['low'],parameters['high'],
                min_voxels=parameters['min_voxels'],connectivity=parameters['connectivity'],labels=labels,
                mode=parameters['mode'],label_id=target,protect=protect,spacing=spacing,unit=unit,cancel=event.is_set)
            patch=surface_box.prepare_surface_box_patch(labels,preview,first_id=maximum+1 if parameters['mode']=='new' else None,
                                                       label_id=target,cancel=event.is_set)
            return preview,patch
        def done(payload):
            if self._box_revision!=revision or self.maximum!=maximum or not self._box_parameters_match(parameters,target,protect):
                self.status.setText('框参数或ID分配已改变，请重新预览。');return
            self.box_preview,self.box_patch=payload;self._box_context=(generation,labels,revision,maximum,parameters,target,protect)
            self.box_controls.set_preview(self.box_preview,report=self.box_patch['report']);self.refresh_overlay()
            self.status.setText(f'框内预览完成：待修改 {self.box_patch["report"]["changed_voxels"]} 体素；尚未加入草稿。')
        self._run_draft_job('预览框内原始信号',calculate,done)

    def _box_parameters_match(self,parameters,target,protect):
        try:
            current=self.box_controls.parameters()
            current_id=self.target_id() if current['mode']=='current' else None
        except (TypeError,ValueError):return False
        return current==parameters and current_id==target and self.protect.isChecked()==protect

    def commit_box(self):
        if not self._ready():return
        context=self._box_context
        if context is None:return
        if (self._generation!=context[0] or self.labels is not context[1] or self._box_revision!=context[2] or self.maximum!=context[3]
                or not self._box_parameters_match(*context[4:])):
            self.invalidate_box();self.status.setText('预览已失效，请重新预览。');return
        patch=self.box_patch
        if not len(patch['indices']):return
        from weiview.surfaces.surface_box import apply_surface_box_patch
        try:apply_surface_box_patch(self.labels,patch,inplace=True)
        except ValueError as exc:self.invalidate_box();self.status.setText(str(exc));return
        record=dict(parameters=deepcopy(self.box_preview['parameters']),report=deepcopy(patch['report']))
        self.history.append(patch);del self.history[:-2];self.box_operations.append(record)
        self.maximum=max(self.maximum,int(patch['report'].get('max_assigned_id') or 0))
        self.changes+=1;self._generation+=1;self.invalidate_box();self.update_state();self.refresh_overlay()

    def selection(self):return plane_selection(self.plane.currentText(),self.index.value())

    def change_plane(self,*_):
        self.canvas.clear_contour()
        axis={'XY':0,'XZ':1,'YZ':2}[self.plane.currentText()]
        for control in (self.slice,self.index):
            control.blockSignals(True);control.setRange(0,self.labels.shape[axis]-1)
            control.setValue(self.labels.shape[axis]//2);control.blockSignals(False)
        for control,value in ((self.start_slice,0),(self.end_slice,self.labels.shape[axis]-1)):
            control.setRange(0,self.labels.shape[axis]-1);control.setValue(value)
        self.refresh_image(fit=True)

    def change_mode(self,*_):
        self.image_contour.invalidate()
        self.cancel_autofit()
        self.canvas.clear_contour();self.canvas.mode=self.mode.currentData()
        self.contour_drawing.setVisible(self.canvas.mode=='contour')
        self.canvas.setCursor(QtCore.Qt.OpenHandCursor if self.canvas.mode=='pan' else QtCore.Qt.CrossCursor)
        self.radius.setEnabled(self.canvas.mode in ('brush','erase'))
        self.low.setEnabled(self.canvas.mode=='wand');self.high.setEnabled(self.canvas.mode=='wand')
        for widget in (self.radius_label,self.radius):widget.setVisible(self.canvas.mode in ('brush','erase'))
        for widget in (self.low_label,self.low,self.high_label,self.high):widget.setVisible(self.canvas.mode=='wand')
        self.box_controls.setVisible(self.canvas.mode=='box');self.box_adapter.set_active(self.canvas.mode=='box')
        self.interpolation_group.setVisible(self.canvas.mode!='box')
        target_visible=self.canvas.mode!='box' or self.box_controls.mode.currentData()=='current'
        for field in (self.instance_label,self.instance,self.new_id_button):field.setVisible(target_visible)
        self.protect.setVisible(self.canvas.mode!='box' or self.box_controls.mode.currentData()!='delete')
        self.drawing_hint.setText('Shift+左键拖框改变当前平面两维；第三维用XYZ范围设置。\n预览 → 加入草稿 → 应用到三维对象。删除操作会移除命中的完整实例，框外改动见预览报告。'
                                 if self.canvas.mode=='box' else self._drawing_hint_text)
        self.set_task_enabled(not self.host.busy)
        self.contour_board.context_changed()
        if (self.canvas.mode=='contour')!=self._background_for_contour:self.refresh_image()
        self.canvas.viewport().update()

    def change_radius(self,value):
        self.canvas.brush_radius=value;self.canvas.viewport().update()

    def refresh_image(self,*_,fit=False):
        self.contour_board.context_changed()
        self.image_contour.invalidate(release_source=True)
        self.cancel_autofit()
        self.canvas.clear_contour()
        self._background_for_contour=self.mode.currentData()=='contour'
        if self._background_for_contour:
            try:self.background=self.image_contour.source_background()
            except ValueError as exc:
                self.background=np.zeros((*self.labels[self.selection()].shape,3),np.uint8)
                self.image_contour.controls.status.setText(str(exc))
                self.image_contour.controls.status.setVisible(True)
        else:
            state={**self.host.channels[self.channel],'visible':True,'opacity':1.0}
            self.background=composite_slice([self.volume[self.selection()]],[state])
        self.refresh_overlay(fit=fit)

    def refresh_overlay(self,*_,fit=False):
        rgb=self.background.copy();labels=self.labels[self.selection()]
        if self.overlay.isChecked():
            occupied=labels!=0
            rgb[occupied]=(rgb[occupied]*.45+INSTANCE_COLORS[labels[occupied]%len(INSTANCE_COLORS)]*.55).astype(np.uint8)
        if self.box_preview is not None and self.mode.currentData()=='box':
            bounds=self.box_preview['bounds'];plane=self.plane.currentText();axis={'XY':2,'XZ':1,'YZ':0}[plane]
            if bounds[2*axis]<=self.index.value()<=bounds[2*axis+1]:
                local=self.box_preview['components'][plane_selection(plane,self.index.value()-bounds[2*axis])]>0
                u,v={'XY':(0,1),'XZ':(0,2),'YZ':(1,2)}[plane]
                region=rgb[bounds[2*v]:bounds[2*v+1]+1,bounds[2*u]:bounds[2*u+1]+1]
                region[local]=(region[local]*.3+np.array([33,184,202])*.7).astype(np.uint8)
        sx,sy,sz=self.dataset.spacing
        spacing={'XY':(sx,sy),'XZ':(sx,sz),'YZ':(sy,sz)}[self.plane.currentText()]
        self.canvas.set_image(rgb,spacing,(-10,-10),self.dataset.unit,fit)
        self._slice_rgb=rgb
        if self.drawing_plane is not None:self.drawing_plane.sync()
        for item in self.canvas.crosshair:item.hide()
        bounds=self.box_controls.bounds();valid=all(bounds[2*i]<=bounds[2*i+1] for i in range(3))
        self.box_adapter.set_active(self.mode.currentData()=='box' and valid)
        if valid:self.box_adapter.set_context(bounds,self.plane.currentText(),self.index.value())
        self.paint_autofit()
        self.contour_board.paint()

    def update_autofit_controls(self):
        super().update_autofit_controls()
        if hasattr(self,'contour_board'):
            self.contour_board.update_controls()
            if self.contour_board.records:self.apply_button.setEnabled(False)

    def update_state(self):
        idle=not self.host.busy and not self.running
        self.undo_button.setEnabled(idle and bool(self.history))
        self.apply_button.setEnabled(idle and self._has_apply_changes())
        self.status.setText(f'草稿修改 {self.changes} 步 · 保留最近两步撤销' if self.changes else '草稿尚未修改')
        self.update_autofit_controls()
        if self.drawing_plane is not None:self.drawing_plane.sync()

    def _has_apply_changes(self):
        return self.changes>0 or (self.obj is not None and hasattr(self,'construction') and self.construction.settings()!=self._construction_initial)

    def record(self,selection,before):
        self.image_contour.invalidate()
        self.cancel_autofit()
        self.history.append((selection,before));del self.history[:-2]
        self.changes+=1;self._generation+=1;self.invalidate_box();self.update_state()

    def begin_stroke(self,p):
        if self.host.busy:return
        if self.mode.currentData()=='box':return
        if self.mode.currentData()=='wand':self.wand(p);return
        try:self.stroke_id=self.target_id()
        except ValueError as exc:self.status.setText(str(exc));self.canvas.drawing=False;return
        self.stroke_selection=self.selection();self.before=self.labels[self.stroke_selection].copy()
        self.last_point=None;self.move_stroke(p)

    def move_stroke(self,p):
        if self.before is None:return
        if p is None:self.last_point=None;return
        points=[p] if self.last_point is None else [self.last_point,p]
        self.labels[self.stroke_selection]=stroke_plane(self.labels[self.stroke_selection],points,
            self.radius.value(),self.stroke_id,self.mode.currentData()=='erase',self.protect.isChecked())
        self.last_point=p;self.refresh_overlay()

    def end_stroke(self):
        if self.before is None:return
        if not np.array_equal(self.before,self.labels[self.stroke_selection]):
            self.record(self.stroke_selection,self.before);self.maximum=max(self.maximum,self.stroke_id)
        self.before=None;self.last_point=None

    def contour(self,points):
        if not self._ready():return
        if self.autofit_enabled.isChecked():self.queue_autofit(points);return
        self._apply_contour(points)

    def _apply_contour(self,points):
        if self.contour_board.capture_enabled():
            self.contour_board.add_contour(points);return
        try:
            target=self.target_id();selection=self.selection();before=self.labels[selection].copy()
            after=contour_plane(before,points,target,protect=self.protect.isChecked())
        except ValueError as exc:self.status.setText(str(exc));return
        if np.array_equal(before,after):return
        self.labels[selection]=after;self.record(selection,before)
        self.maximum=max(self.maximum,target);self.refresh_overlay()

    def commit_contour_board(self):
        if self.contour_boundary.active:self.contour_boundary.commit();return
        if not self._ready() or not self.contour_board.records:return
        if self._autofit_pending is not None or self.image_contour.pinned is not None:
            self.status.setText('请先使用或取消待处理轮廓，再提交轮廓板。');return
        records=deepcopy(self.contour_board.records);labels=self.labels;protect=self.protect.isChecked()
        def calculate(event):
            from weiview.contours.contour_board import prepare_patch
            try:return prepare_patch(labels,records,protect=protect,cancel=event.is_set)
            except (TypeError,ValueError,OverflowError) as exc:return dict(error=str(exc))
        def done(patch):
            if self.contour_board.records!=records or self.protect.isChecked()!=protect:
                self.status.setText('轮廓板或保护选项已改变，请重新提交。');return
            if 'error' in patch:self.status.setText(patch['error']);return
            if not len(patch['indices']):
                self.status.setText('轮廓板未新增标签体素；曲线保留，可继续编辑。');return
            from weiview.surfaces.surface_box import apply_surface_box_patch
            try:apply_surface_box_patch(self.labels,patch,inplace=True)
            except ValueError as exc:self.status.setText(str(exc));return
            self.record_board_patch(patch,records,protect)
        self._run_draft_job('轮廓板加入标签草稿',calculate,done)

    def record_board_patch(self,patch,records,protect,*,boundary_scope=None):
        self.image_contour.invalidate();self.cancel_autofit()
        entry=dict(kind='contour_board' if boundary_scope is None else 'contour_boundary',patch=patch,records=records)
        if boundary_scope is not None:entry['scope']=deepcopy(boundary_scope)
        self.history.append(entry);del self.history[:-2]
        self.changes+=1;self._generation+=1
        operation=dict(records=deepcopy(records),protect=protect,
            spacing=self.source_spacing,unit=self.source_unit,frame=self.frame,channel=self.channel,_step=self.changes)
        if boundary_scope is not None:operation['scope']=deepcopy(boundary_scope);self.contour_boundary_operations.append(operation)
        else:self.contour_board_operations.append(operation)
        self.maximum=max([self.maximum,*[record['label_id'] for record in records]])
        self.contour_board.reset_pending();self.invalidate_box();self.update_state();self.refresh_overlay()

    def pick_id(self,p):
        if self.contour_boundary.active:return
        a,b=(int(np.floor(v+.5)) for v in p)
        value=int(self.labels[self.selection()][b,a])
        if value:self.instance.setText(str(value))
        else:self.status.setText('该位置是背景；可分配新 ID 后绘制')

    def interpolate(self):
        if self.host.busy:return
        try:target=self.target_id()
        except ValueError as exc:self.status.setText(str(exc));return
        plane=self.plane.currentText();start,end=self.start_slice.value(),self.end_slice.value()
        spacing=tuple(self.dataset.spacing);protect=self.protect.isChecked();before=self.labels
        def calculate():
            return interpolate_labels(before,plane,start,end,target,spacing,protect)
        def done(after):
            if np.array_equal(before,after):
                self.status.setText('插值未改变草稿；请检查起止切片与当前 ID');return
            self.labels=after;self.record(None,before);self.refresh_overlay()
        self._run_draft_job('跨层轮廓插值',lambda event:calculate(),done)

    def wand(self,p):
        try:
            target=self.target_id();low,high=self.low.value(),self.high.value()
            if low>high:raise ValueError('魔棒下限不能大于上限')
        except ValueError as exc:self.status.setText(str(exc));return
        seed=voxel_seed(self.plane.currentText(),self.index.value(),np.asarray(p)+.5)
        before=self.labels
        def calculate(event):
            mask=object_ops.grow_region(self.volume,seed,low,high,before,target,cancel=event.is_set)
            if event.is_set():raise InterruptedError()
            flat_mask=mask.reshape(-1)
            values=before.reshape(-1) if before.flags.c_contiguous else before.flat
            for start in range(0,mask.size,object_ops._BLOCK):
                if event.is_set():raise InterruptedError()
                stop=min(start+object_ops._BLOCK,mask.size)
                flat_mask[start:stop] &= values[start:stop]!=target
            if not np.any(mask):return None
            if event.is_set():raise InterruptedError()
            after=before.copy();after[mask]=target;return after
        def done(after):
            if after is None:self.status.setText('种子不在强度范围内、被其他实例占据，或区域没有新增体素');return
            self.labels=after;self.record(None,before);self.maximum=max(self.maximum,target);self.refresh_overlay()
        self._run_draft_job('魔棒区域生长',calculate,done)

    def undo(self):
        if self.host.busy or not self.history:return
        if self.contour_boundary.active:self.status.setText('请先替换或取消当前边界编辑，再撤销标签。');return
        self.cancel_autofit()
        entry=self.history[-1]
        if isinstance(entry,dict) and entry.get('kind') in ('contour_board','contour_boundary'):
            if self.contour_board.records:
                self.status.setText('请先加入或清空当前轮廓板，避免撤销覆盖未提交曲线。');return
            from weiview.surfaces.surface_box import apply_surface_box_patch
            try:apply_surface_box_patch(self.labels,entry['patch'],reverse=True,inplace=True)
            except ValueError as exc:self.status.setText(str(exc));return
            if entry['kind']=='contour_boundary':self.contour_boundary.resume(entry['scope'],entry['records'])
            else:self.contour_board.restore_records(entry['records'])
        elif isinstance(entry,dict):
            from weiview.surfaces.surface_box import apply_surface_box_patch
            try:apply_surface_box_patch(self.labels,entry,reverse=True,inplace=True)
            except ValueError as exc:self.status.setText(str(exc));return
            self.box_operations.pop()
        else:
            selection,before=entry
            if selection is None:self.labels=before
            else:self.labels[selection]=before
        self.history.pop();self.changes-=1;self._generation+=1;self.invalidate_box();self.update_state();self.refresh_overlay()
        self.image_contour.invalidate();self.image_contour.trim_operations()
        self.contour_board_operations[:]=[r for r in self.contour_board_operations if r['_step']<=self.changes]
        self.contour_boundary_operations[:]=[r for r in self.contour_boundary_operations if r['_step']<=self.changes]

    def apply(self):
        if not self._ready():return
        if self.contour_boundary.active:self.status.setText('请先替换或取消当前切片边界，再应用到三维对象。');return
        if self.contour_board.records:
            self.status.setText('轮廓板还有未提交曲线，请先加入标签草稿或清空，再应用到三维对象。');return
        if not self._has_apply_changes():return
        if self.image_contour.pinned is not None:
            self.status.setText('请先加入或取消固定的二维轮廓，再应用到三维对象。');return
        if self._autofit_pending is not None:
            self.status.setText('请先使用或取消待贴合轮廓，再应用到三维对象。');return
        labels=self.labels;construction=deepcopy(self.construction.settings());steps=self.changes
        previous={row['id']:row.get('label','') for row in self.obj['result']['rows']} if self.obj else {}
        def calculate():
            if steps or self.obj is None:
                result=analysis.measure_labels(labels,self.volume,self.source_spacing,cancel=self.cancel_event.is_set)
                for row in result['rows']:row['label']=previous.get(row['id'],'')
            else:result=dict(self.base_result,labels=labels)
            from weiview.surfaces.surface_construction import construct_surface, ARRAY_KEYS
            if construction is not None:
                result=construct_surface(result,self.source_spacing,construction,contour_step=contour_step,cancel=self.cancel_event.is_set)
            else:result={k:v for k,v in result.items() if k not in (*ARRAY_KEYS,'surface_construction')}
            return result
        prior=self.obj['params'].get('surface_box_edits',[]) if self.obj else []
        parameters={'surface_box_max_id':self.maximum,'surface_construction':construction}
        if prior or self.box_operations:parameters['surface_box_edits']=deepcopy([*prior,*self.box_operations])
        contour_prior=self.obj['params'].get('contour_image_edits',[]) if self.obj else []
        if contour_prior or self.image_contour.operations:parameters['contour_image_edits']=deepcopy([*contour_prior,*self.image_contour.saved_operations()])
        board_prior=self.obj['params'].get('contour_board_edits',[]) if self.obj else []
        if board_prior or self.contour_board_operations:
            parameters['contour_board_edits']=deepcopy([*board_prior,*[{k:v for k,v in r.items() if k!='_step'} for r in self.contour_board_operations]])
        boundary_prior=self.obj['params'].get('contour_boundary_edits',[]) if self.obj else []
        if boundary_prior or self.contour_boundary_operations:
            parameters['contour_boundary_edits']=deepcopy([*boundary_prior,*[{k:v for k,v in r.items() if k!='_step'} for r in self.contour_boundary_operations]])
        from weiview.surfaces.surface_construction import contour_spacing
        records=[record for edit in parameters.get('contour_board_edits',[]) for record in edit['records']]
        contour_step=contour_spacing(records,self.source_spacing)
        if contour_step is None and self.base_result is not None:
            contour_step=self.base_result.get('surface_construction',{}).get('contour_step')
        if self.obj:
            self.running=True;self.cancel_event=Event();self.set_task_enabled(False)
            if not self.host.run_object_operation(self.obj,'应用切片绘制',calculate,{'edit':'slice_drawing',**parameters},
                    on_done=self.accept,cancel_event=self.cancel_event,on_finished=self._task_finished):
                self._task_finished()
                self.status.setText('当前任务尚未结束，稍后可重试。')
        else:
            def done(result):
                self.host.accept_result('surface',result,self.channel,self.frame,{'method':'slice_drawing',**parameters},name='手绘表面',allow_empty=True)
                self.accept()
            self._run_draft_job('创建手绘表面',lambda event:calculate(),done)

    def reject(self):
        if not self.host.busy:super().reject()

    def keyPressEvent(self,event):
        if (event.key()==QtCore.Qt.Key_Escape and self.image_contour.image_mode()
                and (self.image_contour.pinned is not None or self.canvas.image_contour_active)):
            self.image_contour.invalidate();self.canvas.hover_point=None;event.accept();return
        super().keyPressEvent(event)

    def closeEvent(self,event):
        if self.host.busy:event.ignore()
        else:super().closeEvent(event)
