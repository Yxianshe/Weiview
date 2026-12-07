"""Reference drawing gestures; labels and Autofit stay with LabelEditor."""
import math
import time
import numpy as np
from PyQt5 import QtCore,QtGui,QtWidgets
from weiview.app.widgets import NoWheelEdits, ParameterNumber, note
from weiview.app.theme import TOKENS, theme_events
from weiview.contours.contour_image_ui import ContourImageControls, IMAGE_STYLES


class ContourDrawingControls(QtWidgets.QGroupBox):
    changed=QtCore.pyqtSignal()

    def __init__(self,spacing,unit,parent=None):
        super().__init__('轮廓绘制方式',parent)
        self.style=QtWidgets.QComboBox()
        for text,key in [('逐点 · Click','click'),('按时间 · Time','time'),('按物理距离 · Distance','distance'),('圆形 · Circle','circle'),('等值线 · Isoline','isoline'),('二维轮廓魔棒','wand2d')]:self.style.addItem(text,key)
        layout=QtWidgets.QVBoxLayout(self);layout.addWidget(self.style)
        form=QtWidgets.QFormLayout();form.setRowWrapPolicy(form.WrapLongRows);layout.addLayout(form)
        self.interval=QtWidgets.QSpinBox();self.interval.setRange(1,60000);self.interval.setValue(50);self.interval.setKeyboardTracking(False)
        self.distance=ParameterNumber(min(spacing));self.radius=ParameterNumber(4*min(spacing))
        self.count=QtWidgets.QSpinBox();self.count.setRange(3,4096);self.count.setValue(64);self.count.setKeyboardTracking(False)
        self._rows={}
        for title,field,style in [('采点间隔 · ms',self.interval,'time'),('顶点间距 · '+unit,self.distance,'distance'),('圆半径 · '+unit,self.radius,'circle'),('圆顶点数',self.count,'circle')]:
            label=QtWidgets.QLabel(title);form.addRow(label,field);self._rows[field]=(label,style)
            (field.valueChanged if isinstance(field,QtWidgets.QAbstractSpinBox) else field.textChanged).connect(lambda *_:self.changed.emit())
        self.wheel_radius=QtWidgets.QCheckBox('允许 Ctrl+滚轮调整圆半径');layout.addWidget(self.wheel_radius)
        self.wheel_radius.setToolTip('默认关闭；关闭时画布滚轮继续缩放。参数输入框始终不接受滚轮改值。')
        self.hint=note('');layout.addWidget(self.hint)
        self.image=ContourImageControls();layout.addWidget(self.image);self.image.changed.connect(lambda *_:self.changed.emit())
        self.image.heightChanged.connect(self._fit_height)
        self.style.currentIndexChanged.connect(self._style_changed);self.wheel_radius.toggled.connect(lambda *_:self.changed.emit())
        self._wheel=NoWheelEdits(self)
        for field in self.findChildren(QtWidgets.QWidget):
            field.installEventFilter(self)
            if isinstance(field,(QtWidgets.QAbstractSpinBox,QtWidgets.QLineEdit,QtWidgets.QComboBox)):field.installEventFilter(self._wheel)
        self._style_changed()

    def event(self,event):
        result=super().event(event)
        if event.type() in (QtCore.QEvent.Resize,QtCore.QEvent.Show):self._fit_height()
        return result

    def _fit_height(self):
        layout=self.layout()
        if layout is None:return
        layout.invalidate()
        height=max(layout.minimumSize().height(),layout.totalHeightForWidth(max(1,self.width())))
        if self.minimumHeight()!=height:self.setMinimumHeight(height)

    def _style_changed(self,*_):
        style=self.style.currentData()
        for field,(label,owner) in self._rows.items():label.setVisible(style==owner);field.setVisible(style==owner)
        self.wheel_radius.setVisible(style=='circle')
        self.image.setVisible(True);self.image.set_style(style)
        self.hint.setText({'click':'左键逐点放置；双击闭合。Esc / Backspace 取消未完成轮廓。',
            'time':'单击开始，移动鼠标自动采点，无需按住；双击闭合。间隔按毫秒计。',
            'distance':'单击开始，沿目标边缘移动；按物理弧长采点，双击闭合。',
            'circle':'移动查看圆形预览；单击放置。半径按物理单位，非等距体素下像素轮廓为椭圆。',
            'isoline':'按下方图像来源，悬停查看种子以上的连通区域；单击固定，再确认加入草稿。',
            'wand2d':'二维4邻接魔棒；指定通道按原始体范围计容差，全部可见通道按显示亮度0–255计。'}[style])
        self._fit_height();self.changed.emit()

    def parameters(self):
        style=self.style.currentData();result=dict(style=style,wheel_radius=self.wheel_radius.isChecked())
        if style in IMAGE_STYLES:result.update(self.image.parameters(style))
        if style=='time':self.interval.interpretText();result['interval_ms']=self.interval.value()
        if style in ('distance','circle'):
            field=self.distance if style=='distance' else self.radius
            try:value=field.value()
            except ValueError:raise ValueError('请输入有效的物理距离。') from None
            if not math.isfinite(value) or value<=0:raise ValueError('物理距离必须为有限正数。')
            result['vertex_spacing' if style=='distance' else 'radius']=value
        if style=='circle':self.count.interpretText();result['count']=self.count.value()
        return result

    def step_radius(self,steps):
        try:
            params=self.parameters()
            if params['style']!='circle' or not params['wheel_radius']:return
            value=params['radius']*1.1**steps
            if math.isfinite(value) and value>0:self.radius.setValue(value)
        except (ValueError,OverflowError):return

    def eventFilter(self,obj,event):
        if event.type()==QtCore.QEvent.KeyPress and event.key() in (QtCore.Qt.Key_Return,QtCore.Qt.Key_Enter):
            if isinstance(obj,QtWidgets.QAbstractSpinBox):obj.interpretText()
            return True
        return False


class ContourDrawingCanvasMixin:
    """Only coordinates and vector items are touched by pointer motion."""
    def init_contour_drawing(self):
        self._contour_sampler=None;self._circle_preview=None;self._circle_preview_key=None;self._contour_path=None
        self.contour_parameters_provider=lambda:dict(style='click',wheel_radius=False)
        theme_events().changed.connect(self._contour_theme)

    def _contour_now(self):return time.monotonic()*1000

    def _contour_theme(self,*_):
        pen=QtGui.QPen(QtGui.QColor(TOKENS['science_interaction']),0)
        for item in (self.contour_item,self._circle_preview):
            if item is not None:item.setPen(pen)

    def reset_contour_drawing(self):
        self._contour_sampler=None;self._contour_path=None
        if self._circle_preview is not None:self._circle_preview.hide()

    def _contour_error(self,exc):self.contourError.emit(str(exc))

    def _append_contour(self,point,*,force=False):
        from weiview.contours.contour_drawing import TraceSampler
        params=self.contour_parameters_provider()
        if self._contour_sampler is None:
            self._contour_sampler=TraceSampler(params['style'],spacing=self.pixel_spacing,
                interval_ms=params.get('interval_ms',50),vertex_spacing=params.get('vertex_spacing',1))
        added=self._contour_sampler.add(point,self._contour_now(),force=force)
        if not added:return
        self.vertices.extend(added)
        sx,sy=self.pixel_spacing
        if self._contour_path is None:
            self._contour_path=QtGui.QPainterPath();x,y=added[0]
            self._contour_path.moveTo((x+.5)*sx,(y+.5)*sy);added=added[1:]
        path=self._contour_path
        for x,y in added:path.lineTo((x+.5)*sx,(y+.5)*sy)
        if self.contour_item is None:
            self.contour_item=self.scene_.addPath(path,QtGui.QPen(QtGui.QColor(TOKENS['science_interaction']),0))
            self.contour_item.setZValue(20)
        else:self.contour_item.setPath(path)

    def contour_press(self,point):
        try:
            params=self.contour_parameters_provider()
            if params['style'] in IMAGE_STYLES:self.imageContourClicked.emit(point)
            elif params['style']=='circle':
                from weiview.contours.contour_drawing import circle_points
                points=circle_points(point,params['radius'],params['count'],spacing=self.pixel_spacing)
                self.clear_contour();self.contour_ready.emit(points)
            else:self._append_contour(point,force=True)
        except ValueError as exc:self._contour_error(exc)

    def contour_move(self,point):
        try:
            params=self.contour_parameters_provider()
            if params['style'] in IMAGE_STYLES:self.imageContourHovered.emit(point)
            elif params['style']=='circle':
                if point is None:
                    if self._circle_preview is not None:self._circle_preview.hide()
                    return
                sx,sy=self.pixel_spacing;x=(point[0]+.5)*sx;y=(point[1]+.5)*sy
                key=(params['radius'],params['count'])
                if key!=self._circle_preview_key:
                    from weiview.contours.contour_drawing import circle_points
                    points=circle_points((0,0),*key);path=QtGui.QPainterPath()
                    for index,(u,v) in enumerate(points):
                        if index:path.lineTo(u,v)
                        else:path.moveTo(u,v)
                    path.closeSubpath()
                    if self._circle_preview is None:
                        self._circle_preview=self.scene_.addPath(path,QtGui.QPen(QtGui.QColor(TOKENS['science_interaction']),0))
                        self._circle_preview.setZValue(20)
                    else:self._circle_preview.setPath(path)
                    self._circle_preview_key=key
                self._circle_preview.setPos(x,y);self._circle_preview.show()
            elif point is not None and self._contour_sampler is not None and params['style'] in ('time','distance'):
                self._append_contour(point)
        except ValueError as exc:
            self.clear_contour();self._contour_error(exc)

    def contour_close(self,point):
        try:
            if self.contour_parameters_provider()['style'] in ('circle',*IMAGE_STYLES):return
            if point is not None:self._append_contour(point,force=True)
            vertices=self.vertices.copy();self.clear_contour()
            if len(vertices)>=3:self.contour_ready.emit(vertices)
        except ValueError as exc:self._contour_error(exc)

    def contour_wheel(self,event):
        if self.mode!='contour' or event.modifiers()!=QtCore.Qt.ControlModifier:return False
        try:params=self.contour_parameters_provider()
        except ValueError:return False
        if params['style']!='circle' or not params['wheel_radius']:return False
        delta=event.angleDelta().y() or event.pixelDelta().y()
        if delta:self.circleRadiusRequested.emit((max(1,abs(event.angleDelta().y())//120))*(1 if delta>0 else -1))
        event.accept();return True


class ContourDrawingEditorMixin:
    def build_contour_drawing(self,layout):
        self.contour_drawing=ContourDrawingControls(self.source_spacing[:2],self.source_unit)
        layout.addWidget(self.contour_drawing)
        self.canvas.contour_parameters_provider=self.contour_drawing.parameters
        self.canvas.contourError.connect(self.status_contour_error)
        self.canvas.circleRadiusRequested.connect(self.contour_drawing.step_radius)
        self.contour_drawing.changed.connect(self.change_contour_drawing)

    def status_contour_error(self,message):self.status.setText(message)

    def change_contour_drawing(self):
        self.canvas.clear_contour();self.cancel_autofit()
        try:
            params=self.contour_drawing.parameters()
            if self.canvas.mode=='contour' and params['style']=='circle':self.canvas.contour_move(self.canvas.hover_point)
        except ValueError as exc:self.status.setText(str(exc))
        if hasattr(self,'image_contour'):self.image_contour.parameters_changed();self.update_autofit_controls()

