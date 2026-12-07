"""Optional Autofit controls and preview over the existing label draft owner."""
import numpy as np
from PyQt5 import QtCore,QtGui,QtWidgets
from weiview.app.widgets import NoWheelEdits, note, ParameterNumber


class AutofitControls(QtWidgets.QGroupBox):
    parametersChanged=QtCore.pyqtSignal()

    def __init__(self,spacing,unit,parent=None):
        super().__init__('Autofit · 轮廓自动贴合',parent)
        self.spacing=tuple(spacing);self.unit=unit
        from weiview.contours.contour_autofit import normalize_parameters
        defaults=normalize_parameters({});defaults.update(reach_distance=min(spacing)*2,gauss=min(spacing))
        layout=QtWidgets.QVBoxLayout(self)
        self.preset=QtWidgets.QCheckBox('使用预设');self.preset.setChecked(True);layout.addWidget(self.preset)
        self.shape=QtWidgets.QSlider(QtCore.Qt.Horizontal);self.shape.setRange(0,100);self.shape.setValue(50)
        self.impact=QtWidgets.QSlider(QtCore.Qt.Horizontal);self.impact.setRange(0,100);self.impact.setValue(35)
        for title,field in [('形状：平滑 → 贴合细节',self.shape),('作用：弱 → 强',self.impact)]:layout.addWidget(note(title));layout.addWidget(field)
        self.advanced=QtWidgets.QWidget();form=QtWidgets.QFormLayout(self.advanced);form.setContentsMargins(0,0,0,0);form.setRowWrapPolicy(form.WrapLongRows)
        self.fields={}
        for key,title in [('continuity','连续性'),('curvature','曲率'),('image_energy','图像能量'),('reach_distance','单轮距离 · '+unit),('iterations','最大迭代'),('ssc_iterations','SSC 阶段数'),('gauss','Gauss σ · '+unit)]:
            integer=key in ('iterations','ssc_iterations')
            field=QtWidgets.QSpinBox() if integer else ParameterNumber(defaults[key])
            if integer:field.setRange(1,10000 if key=='iterations' else 100);field.setValue(defaults[key]);field.setKeyboardTracking(False)
            self.fields[key]=field;form.addRow(title,field)
            signal=field.valueChanged if integer else field.textChanged
            signal.connect(lambda *_:self.parametersChanged.emit())
        layout.addWidget(self.advanced);self.advanced.hide()
        layout.addWidget(note('先闭合一条粗轮廓，再计算预览；青色为原轮廓，黄色为贴合结果。使用后只加入标签草稿。'))
        self.preview_button=QtWidgets.QPushButton('Perform Autofit · 计算贴合预览')
        self.use_button=QtWidgets.QPushButton('使用此轮廓');self.use_button.setProperty('role','primary')
        self.cancel_button=QtWidgets.QPushButton('取消待贴合轮廓')
        for button in (self.preview_button,self.use_button,self.cancel_button):button.setAutoDefault(False);button.setDefault(False);layout.addWidget(button)
        self.preset.toggled.connect(self._preset_changed)
        for field in (self.shape,self.impact):field.valueChanged.connect(lambda *_:self.parametersChanged.emit())
        self._wheel=NoWheelEdits(self)
        for field in self.findChildren(QtWidgets.QWidget):
            field.installEventFilter(self)
            if isinstance(field,(QtWidgets.QAbstractSpinBox,QtWidgets.QLineEdit,QtWidgets.QSlider)):field.installEventFilter(self._wheel)
        self.set_task_enabled(True)

    def _preset_changed(self):
        preset=self.preset.isChecked();self.advanced.setVisible(not preset)
        self.shape.setEnabled(preset);self.impact.setEnabled(preset);self.parametersChanged.emit()

    def parameters(self):
        from weiview.contours.contour_autofit import normalize_parameters
        if self.preset.isChecked():
            shape=self.shape.value()/100;impact=self.impact.value()/100;spacing=min(self.spacing)
            return normalize_parameters(dict(continuity=.2,curvature=2*(1-shape)+.05*shape,image_energy=.5+2.5*shape,
                reach_distance=spacing*(.5+3.5*impact),iterations=20+round(80*impact),ssc_iterations=3,gauss=spacing*(1.5-shape)))
        for field in self.fields.values():
            if isinstance(field,QtWidgets.QAbstractSpinBox):field.interpretText()
        return normalize_parameters({key:field.value() for key,field in self.fields.items()})

    def set_task_enabled(self,enabled,*,pending=False,ready=False):
        for field in (self.preset,self.shape,self.impact,self.advanced):field.setEnabled(enabled)
        if enabled:self.shape.setEnabled(self.preset.isChecked());self.impact.setEnabled(self.preset.isChecked())
        self.preview_button.setEnabled(enabled and pending);self.use_button.setEnabled(enabled and ready);self.cancel_button.setEnabled(enabled and pending)

    def eventFilter(self,obj,event):
        if event.type()==QtCore.QEvent.KeyPress and event.key() in (QtCore.Qt.Key_Return,QtCore.Qt.Key_Enter):
            if isinstance(obj,QtWidgets.QAbstractSpinBox):obj.interpretText()
            return True
        return False


class ContourAutofitMixin:
    def build_autofit_controls(self,layout):
        self._autofit_pending=None;self._autofit_paths=[];self._autofit_revision=0
        self.autofit_enabled=QtWidgets.QCheckBox('轮廓使用自动贴合预览');layout.addWidget(self.autofit_enabled)
        self.autofit=AutofitControls(self.source_spacing[:2],self.source_unit);layout.addWidget(self.autofit)
        self.autofit.preview_button.clicked.connect(self.preview_autofit)
        self.autofit.use_button.clicked.connect(self.use_autofit);self.autofit.cancel_button.clicked.connect(self.cancel_autofit)
        self.autofit.parametersChanged.connect(self.invalidate_autofit_result)
        self.autofit_enabled.toggled.connect(self._autofit_toggled)
        self.instance.textChanged.connect(self.cancel_autofit);self.protect.toggled.connect(self.cancel_autofit)

    def _autofit_toggled(self,*_):
        self.cancel_autofit();self.update_autofit_controls()

    def _autofit_context(self):return (self._generation,self.plane.currentText(),self.index.value(),self.target_id(),self.protect.isChecked())

    def update_autofit_controls(self):
        pending=self._autofit_pending;visible=self.mode.currentData()=='contour' and self.contour_drawing.style.currentData() not in ('isoline','wand2d')
        self.autofit_enabled.setVisible(visible);self.autofit.setVisible(visible and self.autofit_enabled.isChecked())
        self.autofit.spacing=tuple({'XY':self.source_spacing[:2],'XZ':(self.source_spacing[0],self.source_spacing[2]),'YZ':self.source_spacing[1:]}[self.plane.currentText()])
        idle=not self.host.busy and not self.running
        self.autofit_enabled.setEnabled(idle)
        self.autofit.set_task_enabled(idle,pending=pending is not None,ready=bool(pending and pending['result'] is not None))
        self.apply_button.setEnabled(idle and self._has_apply_changes() and pending is None)
        if hasattr(self,'image_contour'):self.image_contour.update_controls()

    def cancel_autofit(self,*_):
        if self.running and self._autofit_pending is not None:self.cancel_event.set()
        self._autofit_revision+=1;self._autofit_pending=None;self.paint_autofit();self.update_autofit_controls()

    def invalidate_autofit_result(self,*_):
        if self._autofit_pending is not None:
            if self.running:self.cancel_event.set()
            self._autofit_revision+=1;self._autofit_pending['result']=None
            self.paint_autofit();self.update_autofit_controls()

    def queue_autofit(self,points):
        self.cancel_autofit()
        try:
            points=np.asarray(points,dtype=float)
            if points.ndim!=2 or points.shape[1]!=2 or len(points)<3 or not np.isfinite(points).all():raise ValueError('请先绘制至少三个有限轮廓点。')
            context=self._autofit_context()
        except ValueError as exc:self.status.setText(str(exc));return
        shape=self.volume[self.selection()].shape;clipped=np.clip(points,0,np.asarray(shape[::-1])-1)
        self._autofit_pending=dict(initial=clipped,context=context,result=None,clipped=not np.array_equal(points,clipped))
        self.paint_autofit();self.update_autofit_controls();self.status.setText('初始轮廓尚未加入标签；点击计算预览，再确认使用。')

    def preview_autofit(self):
        if not self._ready() or self._autofit_pending is None:return
        try:parameters=self.autofit.parameters();context=self._autofit_context()
        except ValueError as exc:self.status.setText(str(exc));return
        pending=self._autofit_pending
        if context!=pending['context']:self.cancel_autofit();return
        self.invalidate_autofit_result();revision=self._autofit_revision
        image=self.volume[self.selection()];points=pending['initial'].copy();spacing=self.autofit.spacing
        def calculate(event):
            from weiview.contours.contour_autofit import refine_contour
            try:return refine_contour(image,points,spacing=spacing,parameters=parameters,cancel=event.is_set)
            except ValueError as exc:return dict(error=str(exc))
        def done(result):
            if self._autofit_pending is not pending or revision!=self._autofit_revision or self._autofit_context()!=context:return
            if 'error' in result:self.status.setText(result['error']);return
            pending['result']=result;self.paint_autofit();self.update_autofit_controls()
            capped=result.get('resampling',{}).get('capped',False)
            warning='轮廓点数已限制，细节为近似；' if capped else ''
            self.status.setText(f'贴合预览 · {result["iterations_completed"]} 次迭代，最大位移 {result["max_displacement"]:.3g} {self.source_unit}；{warning}检查后点击“使用此轮廓”。')
        self._run_draft_job('轮廓自动贴合',calculate,done)

    def use_autofit(self):
        pending=self._autofit_pending
        if not self._ready() or pending is None or pending['result'] is None:return
        try:parameters=self.autofit.parameters()
        except ValueError as exc:self.invalidate_autofit_result();self.status.setText(str(exc));return
        if pending['result'] is None or pending['result']['parameters']!=parameters:self.invalidate_autofit_result();return
        if pending['context']!=self._autofit_context():self.cancel_autofit();return
        self._apply_contour(pending['result']['points']);self.cancel_autofit()

    def paint_autofit(self):
        for item in self._autofit_paths:self.canvas.scene_.removeItem(item)
        self._autofit_paths=[];pending=self._autofit_pending
        if pending is None:return
        from weiview.app.theme import TOKENS
        curves=[(pending['initial'],QtGui.QColor(TOKENS['science_interaction']),QtCore.Qt.DashLine)]
        if pending['result'] is not None:curves.append((pending['result']['points'],QtGui.QColor('#f4ca61'),QtCore.Qt.SolidLine))
        for points,color,style in curves:
            path=QtGui.QPainterPath()
            for index,point in enumerate(points):
                x,y=(np.asarray(point)+.5)*self.canvas.pixel_spacing
                if index:path.lineTo(x,y)
                else:path.moveTo(x,y)
            path.closeSubpath();pen=QtGui.QPen(color,0,style)
            item=self.canvas.scene_.addPath(path,pen);item.setZValue(20);self._autofit_paths.append(item)
