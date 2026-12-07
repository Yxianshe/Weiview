"""Latest-frame telemetry publication, independent of render/adaptive timing."""
import math
from time import perf_counter
from PyQt5 import QtCore,QtWidgets


class RenderTimeLabel(QtWidgets.QLabel):
    """Keep native render callbacks free of synchronous text/layout mutations."""
    def __init__(self,parent=None):
        super().__init__('渲染 — ms',parent)
        self._pending=None;self._last_update=None
        self.timer=QtCore.QTimer(self);self.timer.setSingleShot(True)
        self.timer.setTimerType(QtCore.Qt.PreciseTimer);self.timer.timeout.connect(self._flush)
        self.setTextFormat(QtCore.Qt.PlainText)
        self.setToolTip('最近完成的一帧实际耗时，显示最多每250毫秒合并更新；不是GPU利用率。\n约1000/毫秒可估算连续绘制时的帧率，界面显示频率不等于渲染帧率。')
        self._reserve_width()

    def _reserve_width(self):
        self.setMinimumWidth(self.fontMetrics().horizontalAdvance('渲染 9999.9 ms')+4)

    @QtCore.pyqtSlot(float)
    def submit(self,milliseconds):
        if not math.isfinite(milliseconds) or milliseconds<0:return
        text=f'渲染 {milliseconds:.1f} ms'
        if text==self.text():
            self._pending=None;self.timer.stop();return
        self._pending=text
        self._schedule()

    def _schedule(self):
        if self._pending is None or self.timer.isActive() or not self.isVisible():return
        remaining=0 if self._last_update is None else max(0,math.ceil(250-(perf_counter()-self._last_update)*1000))
        self.timer.start(remaining)

    def _flush(self):
        if self._pending is None or not self.isVisible():return
        text,self._pending=self._pending,None
        if text!=self.text():
            self._last_update=perf_counter();self.setText(text)

    def hideEvent(self,event):
        self.timer.stop();super().hideEvent(event)

    def showEvent(self,event):
        super().showEvent(event);self._schedule()

    def changeEvent(self,event):
        super().changeEvent(event)
        if event.type() in (QtCore.QEvent.FontChange,QtCore.QEvent.StyleChange):self._reserve_width()
