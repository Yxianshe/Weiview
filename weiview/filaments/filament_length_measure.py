"""Spine parameter adapter for the shared calibrated slice ruler."""
import math
from PyQt5 import QtCore


class SpineLengthMeasure(QtCore.QObject):
    def __init__(self,editor):
        super().__init__(editor);self.editor=editor;self.owner=editor.owner;self.canvas=editor.canvas
        self.longest=0.;self.latest=0.;self._stamp=None;self._graph=None;self._enabled=True;self._release=False
        editor.measure_length.toggled.connect(self.mode_changed)
        editor.measure_diameter.toggled.connect(self.diameter_changed)
        editor.use_measured_length.clicked.connect(self.apply);self.canvas.measured.connect(self.complete)
        editor.finished.connect(self.invalidate)
        editor.plane.currentIndexChanged.connect(self.invalidate);editor.index.valueChanged.connect(self.invalidate);editor.channel.currentIndexChanged.connect(self.invalidate)
        for widget in (editor,editor.measure_length,editor.use_measured_length,self.canvas,self.canvas.viewport()):widget.installEventFilter(self)
        self.invalidate()

    def binding(self):
        d=self.owner;s=self.editor
        return (id(d.dataset),id(d.dataset.data),d.frame,s.channel.currentData(),s.plane.currentText(),s.index.value(),tuple(d.spacing),d.dataset.unit)

    def idle(self):
        d=self.owner;s=self.editor
        return self._enabled and not (s.closed or d.closed or d.running or d.host.busy) and d.source_current()

    def current(self):
        return self.editor.measure_length.isChecked() and self.idle() and self._stamp==self.binding() and self._graph is self.owner.draft

    def invalidate(self,*_):
        self.longest=0.;self.latest=0.;self._stamp=None;self._graph=None;self.canvas.clear_pending_measurement()
        self.editor.use_measured_length.setEnabled(False)
        self.editor.measured_length.setText('点棘突头，再点主干中心线；可重复量取。本切片直线距离，三维弯曲路径可能更长。')
        self.editor.measured_length.setToolTip('')

    def mode_changed(self,enabled):
        self.invalidate();self.canvas.measuring=enabled;self.canvas._pan_start=None
        if enabled:
            self.editor.measure_diameter.setChecked(False);self.editor.classification_gestures.cancel()

    def diameter_changed(self,enabled):
        if enabled:self.editor.measure_length.setChecked(False)

    def set_task_enabled(self,enabled):
        self._enabled=bool(enabled)
        if not enabled or (self._stamp is not None and not self.current()):self.invalidate();return
        self.editor.use_measured_length.setEnabled(self.longest>0 and self.current())

    def complete(self,value):
        if not self.current():self.invalidate();return
        if not math.isfinite(value) or value<=0:
            self.editor.measured_length.setText('两点重合或距离无效，请重新量取。');return
        self.latest=value;self.longest=max(self.longest,value);unit=self.owner.dataset.unit
        self.editor.measured_length.setText(f'当前 {value:.4g} {unit} · 本切片最长 {self.longest:.4g} {unit}\n直线距离；采用后仍需明确更新连接。')
        self.editor.measured_length.setToolTip(f'当前完整值：{value!r} {unit}\n最长完整值：{self.longest!r} {unit}')
        self.editor.use_measured_length.setEnabled(True)

    def apply(self):
        if not self.current() or self.longest<=0:self.invalidate();return
        field=self.editor.max_length
        if not field.minimum()<=self.longest<=field.maximum():
            self.editor.measured_length.setText('量取长度超出参数范围，请重新量取。');self.editor.use_measured_length.setEnabled(False);return
        field.setValue(self.longest)

    def eventFilter(self,obj,event):
        kind=event.type()
        # In particular, never inspect child controls during parent destruction.
        if kind not in (QtCore.QEvent.KeyPress,QtCore.QEvent.MouseButtonPress,QtCore.QEvent.MouseButtonRelease):return False
        if kind==QtCore.QEvent.MouseButtonRelease and self._release and event.button()==QtCore.Qt.LeftButton:
            self._release=False;return True
        if not self.editor.measure_length.isChecked():return False
        if kind==QtCore.QEvent.KeyPress:
            if event.key()==QtCore.Qt.Key_Escape:self.editor.measure_length.setChecked(False);return True
            if obj is self.editor.use_measured_length and event.key() in (QtCore.Qt.Key_Return,QtCore.Qt.Key_Enter):return True
        if obj is self.canvas.viewport() and kind==QtCore.QEvent.MouseButtonPress and event.button()==QtCore.Qt.LeftButton:
            self._release=True
            if not self.idle():self.invalidate();return True
            if event.modifiers()!=QtCore.Qt.NoModifier:return True
            if self.canvas.pixmap is None or not self.canvas.pixmap.sceneBoundingRect().contains(self.canvas.mapToScene(event.pos())):return True
            if self.canvas.first_point is None:
                if not self.current():self.invalidate()
                self._stamp=self.binding();self._graph=self.owner.draft
            elif not self.current():self.invalidate();return True
        return False
