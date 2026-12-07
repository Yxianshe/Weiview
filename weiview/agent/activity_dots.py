"""One short animation clock for the Agent status and latest-message button."""
from math import sin
from time import monotonic

from PyQt5 import QtCore, QtGui, QtWidgets


class ActivityDots(QtWidgets.QLabel):
    def __init__(self, latest_button, parent):
        super().__init__(parent)
        self.latest_button = latest_button
        self.setFixedSize(22, 14)
        self.latest_button.setIconSize(self.size())
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(85)
        self.timer.timeout.connect(self._refresh)
        self.hide()

    def set_running(self, running):
        self.setVisible(running)
        if running:
            self._refresh()
        else:
            self.timer.stop()
            self.latest_button.setIcon(QtGui.QIcon())

    def showEvent(self, event):
        super().showEvent(event)
        if QtWidgets.QApplication.isEffectEnabled(QtCore.Qt.UI_General):
            self.timer.start()
        self._refresh()

    def hideEvent(self, event):
        self.timer.stop()
        super().hideEvent(event)

    def _refresh(self):
        ratio = self.devicePixelRatioF()
        pixmap = QtGui.QPixmap(round(self.width() * ratio), round(self.height() * ratio))
        pixmap.setDevicePixelRatio(ratio)
        pixmap.fill(QtCore.Qt.transparent)
        painter = QtGui.QPainter(pixmap)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(self.palette().color(QtGui.QPalette.Link))
        phase = monotonic() * 7
        for dot in range(3):
            offset = 2 * sin(phase - dot * 1.2) if self.timer.isActive() else 0
            painter.drawEllipse(QtCore.QPointF(4 + dot * 7, 7 + offset), 1.65, 1.65)
        painter.end()
        self.setPixmap(pixmap)
        self.latest_button.setIcon(QtGui.QIcon(pixmap))
