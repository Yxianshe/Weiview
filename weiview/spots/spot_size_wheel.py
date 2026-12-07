"""Scoped physical-size gesture; existing owners keep values and edit policy."""
from PyQt5 import QtCore


class SpotSizeWheel(QtCore.QObject):
    def __init__(self,canvas,adjust,enabled):
        super().__init__(canvas)
        self.adjust,self.enabled=adjust,enabled
        canvas.installEventFilter(self)

    def eventFilter(self,canvas,event):
        if (event.type()!=QtCore.QEvent.Wheel or event.modifiers()!=QtCore.Qt.ControlModifier
                or not canvas.isEnabled() or not self.enabled()):return False
        angle=event.angleDelta().y();pixel=event.pixelDelta().y()
        steps=angle/120 if angle else (1 if pixel>0 else -1 if pixel<0 else 0)
        if steps:self.adjust(1.15**max(-100,min(100,steps)))
        event.accept();return True
