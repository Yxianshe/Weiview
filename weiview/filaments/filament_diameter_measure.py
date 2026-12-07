"""Explicit, local physical diameter measurement; no image or geometry scans."""
import math
from PyQt5 import QtCore,QtGui,QtWidgets
from weiview.app.theme import TOKENS, theme_events


class _DiameterCaption(QtWidgets.QGraphicsSimpleTextItem):
    def paint(self,painter,option,widget=None):
        painter.save();painter.setPen(QtCore.Qt.NoPen);painter.setBrush(QtGui.QColor(0,0,0,180))
        painter.drawRect(self.boundingRect());painter.restore();super().paint(painter,option,widget)


class DiameterMeasure(QtCore.QObject):
    """The supplied native fields remain the sole owners of scientific values."""
    def __init__(self,editor,toggle,fields):
        super().__init__(editor);self.editor=editor;self.owner=getattr(editor,'owner',editor)
        self.toggle=toggle;self.fields=fields;self.viewport=editor.canvas.viewport();self._point=None;self._mods=QtCore.Qt.ControlModifier
        self.ellipse=editor.canvas.scene_.addEllipse(QtCore.QRectF());self.label=_DiameterCaption();editor.canvas.scene_.addItem(self.label)
        self.label.setFlag(QtWidgets.QGraphicsItem.ItemIgnoresTransformations)
        for item in (self.ellipse,self.label):item.setZValue(12);item.setAcceptedMouseButtons(QtCore.Qt.NoButton);item.hide()
        self.restyle();theme_events().changed.connect(self.restyle)
        editor.canvas.setMouseTracking(True);self.viewport.setMouseTracking(True)
        for widget in (editor,toggle,editor.canvas,self.viewport):widget.installEventFilter(self)
        toggle.toggled.connect(self.clear);editor.finished.connect(self.clear)
        for field,_ in fields:field.valueChanged.connect(self.redraw)
        for field in (editor.plane,editor.index):field.currentIndexChanged.connect(self.clear) if isinstance(field,QtWidgets.QComboBox) else field.valueChanged.connect(self.clear)
        if editor is not self.owner:
            (editor.mode if hasattr(editor,'mode') else editor.channel).currentIndexChanged.connect(self.clear)
        else:editor.soma_channel.currentIndexChanged.connect(self.clear)
        toggle.setToolTip('开启后在图像内 Ctrl＋滚轮调整直径；种子最大直径用 Ctrl＋Alt＋滚轮。\n每格约10%，只改工具参数；生成／应用仍需明确操作。Esc退出。')

    def restyle(self):
        color=QtGui.QColor(TOKENS['science_interaction']);pen=QtGui.QPen(color,1.5);pen.setCosmetic(True)
        self.ellipse.setPen(pen)
        # Match scientific rulers: readable over data in either shell theme.
        self.label.setPen(QtGui.QPen(QtCore.Qt.NoPen));self.label.setBrush(QtGui.QColor('white'))

    def clear(self,*_):
        self._point=None;self.ellipse.hide();self.label.hide()

    def field(self,mods):
        if mods==QtCore.Qt.ControlModifier:return self.fields[0]
        if mods==QtCore.Qt.ControlModifier|QtCore.Qt.AltModifier and len(self.fields)>1:return self.fields[1]
        return None

    def available(self):
        s=self.editor;d=self.owner
        return (self.toggle.isChecked() and not (s.closed or d.closed or d.running or d.host.busy or s.canvas.measuring)
            and d.source_current() and not getattr(getattr(s,'classification_gestures',None),'active',False)
            and not getattr(getattr(s,'cut_gesture',None),'held',False)
            and (not hasattr(s,'mode') or s.mode.currentData()=='seeds'))

    def show_at(self,point,mods):
        selected=self.field(mods);s=self.editor
        if not self.available() or selected is None or not selected[0].isEnabled() or s.canvas.pixmap is None:
            self.clear();return None
        scene=s.canvas.mapToScene(point);bounds=s.canvas.pixmap.sceneBoundingRect()
        if not bounds.contains(scene):self.clear();return None
        field,title=selected;diameter=field.value();radius=diameter*.5
        self._point=QtCore.QPoint(point);self._mods=mods
        self.ellipse.setRect(scene.x()-radius,scene.y()-radius,diameter,diameter)
        self.label.setText(f'{title} {diameter:.4g} {s.canvas.unit}');self.label.setPos(scene.x()+radius,scene.y()-radius)
        self.ellipse.show();self.label.show();return field

    def redraw(self,*_):
        if self._point is not None:self.show_at(self._point,self._mods)

    def eventFilter(self,obj,event):
        kind=event.type()
        if kind in (QtCore.QEvent.Leave,QtCore.QEvent.FocusOut,QtCore.QEvent.Hide,QtCore.QEvent.EnabledChange):self.clear()
        # Parent ChildRemoved events continue after its checkbox is destroyed.
        # Unrelated lifecycle events must never dereference editor controls.
        if kind not in (QtCore.QEvent.KeyPress,QtCore.QEvent.MouseMove,QtCore.QEvent.Wheel):return False
        if not self.toggle.isChecked():return False
        if kind==QtCore.QEvent.KeyPress and event.key()==QtCore.Qt.Key_Escape:
            gestures=getattr(self.editor,'classification_gestures',None)
            if gestures is not None:gestures.cancel()
            cut=getattr(self.editor,'cut_gesture',None)
            if cut is not None:cut.reset()
            self.toggle.setChecked(False);return True
        if obj is not self.viewport:return False
        if kind==QtCore.QEvent.MouseMove:
            mods=event.modifiers() or QtCore.Qt.ControlModifier;self.show_at(event.pos(),mods)
        if kind==QtCore.QEvent.Wheel and event.modifiers()&QtCore.Qt.ControlModifier:
            field=self.show_at(event.pos(),event.modifiers())
            delta=event.angleDelta().y() or event.pixelDelta().y()
            if field is not None and delta:
                try:value=field.value()*math.pow(1.1,delta/120.)
                except OverflowError:value=field.maximum() if delta>0 else field.minimum()
                field.setValue(min(field.maximum(),max(field.minimum(),value)));self.show_at(event.pos(),event.modifiers())
            event.accept();return True
        return False
