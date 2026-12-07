"""Coalesce time-slider drags without changing explicit frame navigation."""
from PyQt5 import QtCore,QtWidgets


class FrameSlider(QtWidgets.QSlider):
    frameRequested=QtCore.pyqtSignal(int)
    previewRequested=QtCore.pyqtSignal(int)

    def __init__(self,parent=None):
        super().__init__(QtCore.Qt.Horizontal,parent)
        self._pending=None
        self._timer=QtCore.QTimer(self);self._timer.setSingleShot(True)
        self._timer.setTimerType(QtCore.Qt.PreciseTimer);self._timer.setInterval(16)
        self._timer.timeout.connect(self._flush)
        self.valueChanged.connect(self._request)
        self.sliderReleased.connect(self._flush)

    def _request(self,frame):
        if self.isSliderDown():
            self._pending=frame
            # Start only once, so continuous input cannot postpone previews.
            if not self._timer.isActive():self._timer.start()
        else:
            self.cancel_pending();self.frameRequested.emit(frame)

    def _flush(self):
        frame=self._pending;self.cancel_pending()
        if frame is not None:self.previewRequested.emit(frame)

    def cancel_pending(self,frame=None):
        self._timer.stop();self._pending=None
        if frame is not None:
            with QtCore.QSignalBlocker(self):self.setValue(frame)
