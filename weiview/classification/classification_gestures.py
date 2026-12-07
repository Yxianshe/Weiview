"""Scoped candidate classification keys and finite Ctrl-drag selection."""
import numpy as np
from PyQt5 import QtCore,QtGui,QtWidgets
from weiview.filaments.filament_slice import swept_indices
from weiview.app.theme import TOKENS
from weiview.app.widgets import NoWheelEdits


class _BrushRing(QtWidgets.QWidget):
    def __init__(self,parent):
        super().__init__(parent);self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.setAttribute(QtCore.Qt.WA_NoSystemBackground);self.center=QtCore.QPointF();self.radius=24.;self.hide()
    def paintEvent(self,event):
        painter=QtGui.QPainter(self);painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setPen(QtGui.QPen(QtGui.QColor(TOKENS.get('science_interaction',TOKENS['accent'])),1.5))
        painter.setBrush(QtCore.Qt.NoBrush);painter.drawEllipse(self.center,self.radius,self.radius)


class ClassificationGestures(QtCore.QObject):
    """One short-lived geometry snapshot per drag; no application-wide filter."""
    def __init__(self,editor):
        super().__init__(editor);self.editor=editor;self.owner=editor.owner;self.radius=editor.gesture_radius
        self.active=False;self._suppress_release=False;self._geometry=None;self._ids=None;self._graph=None
        self._hits=set();self._base=();self._stamp=None
        self.viewport=editor.canvas.viewport();self.ring=_BrushRing(self.viewport);self.ring.setGeometry(self.viewport.rect())
        self.timer=QtCore.QTimer(self);self.timer.setSingleShot(True);self.timer.setInterval(16);self.timer.timeout.connect(self.flush)
        self._wheel=NoWheelEdits(self);self.radius.installEventFilter(self._wheel)
        for widget in (editor.canvas,self.viewport,editor.table,editor.table.viewport()):widget.installEventFilter(self)
        editor.finished.connect(lambda *_:self.cancel())

    def idle(self):
        return (not (self.editor.closed or self.owner.closed or self.owner.running or self.owner.host.busy)
                and self.owner.source_current() and self.editor.source_matches())

    def stamp(self):
        d=self.editor;matrix=d.canvas.viewportTransform()
        return (d.plane.currentText(),d.index.value(),d.mode.currentData() if hasattr(d,'mode') else 'heads',
                d.channel.currentData() if hasattr(d,'channel') else self.owner.channel,
                d.response.value(),d.only_kept.isChecked(),d.probability.value(),self.radius.value(),
                matrix.m11(),matrix.m12(),matrix.m21(),matrix.m22(),matrix.dx(),matrix.dy())

    def current(self):
        return self.active and self.idle() and self.owner.draft is self._graph and self.stamp()==self._stamp

    def begin(self,point):
        if not self.idle():return False
        self.editor.canvas.setFocus(QtCore.Qt.MouseFocusReason)
        try:base=self.editor.selected() if self.editor.ids.text().strip() else []
        except ValueError as exc:self.editor.status.setText(str(exc));return False
        geometry,ids=self.editor.gesture_geometry();matrix=self.editor.canvas.viewportTransform()
        transform=np.array([[matrix.m11(),matrix.m12()],[matrix.m21(),matrix.m22()]])
        self._geometry=np.asarray(geometry,dtype=float)@transform+np.array([matrix.dx(),matrix.dy()])
        self._ids=np.asarray(ids);self._graph=self.owner.draft;self._stamp=self.stamp()
        self._base=tuple(base);self._hits=set();self._last=np.array([point.x(),point.y()]);self.active=True
        self.ring.radius=self.radius.value();self.ring.center=point;self.ring.show();self.ring.update()
        self.sweep(point);return True

    def sweep(self,point):
        if not self.current():self.cancel();return
        endpoint=np.array([point.x(),point.y()]);indices=swept_indices(self._geometry,self._last,endpoint,self.radius.value())
        previous=len(self._hits);self._hits.update(map(int,self._ids[indices]));self._last=endpoint
        self.ring.center=point;self.ring.update()
        if len(self._hits)!=previous and not self.timer.isActive():self.timer.start()

    def flush(self):
        self.timer.stop()
        if not self.current():self.cancel();return
        # Keep existing order; new IDs use candidate order, never float sorting.
        values=list(self._base);seen=set(values)
        for identity in self._ids:
            identity=int(identity)
            if identity in self._hits and identity not in seen:values.append(identity);seen.add(identity)
        text=','.join(map(str,values))
        if self.editor.ids.text()!=text:self.editor.ids.setText(text)

    def cancel(self):
        self.timer.stop();self.active=False;self._geometry=None;self._ids=None;self._graph=None;self._stamp=None
        self._hits.clear();self._base=();self.ring.hide()

    def shift_add(self,point):
        if not self.idle():return False
        if hasattr(self.editor,'mode') and self.editor.mode.currentData()!='seeds':return False
        scene=self.editor.canvas.mapToScene(point.toPoint());spacing=self.editor.canvas.pixel_spacing
        self.editor.add_click(scene.x()/spacing[0],scene.y()/spacing[1]);return True

    def eventFilter(self,obj,event):
        kind=event.type()
        if obj is self.viewport and kind==QtCore.QEvent.Resize:self.ring.setGeometry(self.viewport.rect())
        if kind in (QtCore.QEvent.Hide,QtCore.QEvent.FocusOut):self.cancel()
        if kind==QtCore.QEvent.KeyPress:
            if self.active and event.key()==QtCore.Qt.Key_Escape:self.cancel();return True
            if event.key() in (QtCore.Qt.Key_K,QtCore.Qt.Key_D) and event.modifiers()==QtCore.Qt.NoModifier:
                if event.isAutoRepeat():return True
                if not self.idle():return False
                if self.active:self.flush();self.cancel()
                self.editor.label(1 if event.key()==QtCore.Qt.Key_K else 2);return True
        if obj is not self.viewport:return False
        if self._suppress_release and kind in (QtCore.QEvent.MouseMove,QtCore.QEvent.MouseButtonRelease):
            if kind==QtCore.QEvent.MouseButtonRelease:self._suppress_release=False
            return True
        if kind==QtCore.QEvent.MouseButtonPress and event.button()==QtCore.Qt.LeftButton:
            self._suppress_release=False
            if event.modifiers()==QtCore.Qt.ShiftModifier:
                self.shift_add(event.localPos());self._suppress_release=True;return True
            if event.modifiers()==QtCore.Qt.ControlModifier:
                self._suppress_release=not self.begin(event.localPos());return True
        if self.active and kind==QtCore.QEvent.MouseMove:self.sweep(event.localPos());return True
        if self.active and kind==QtCore.QEvent.MouseButtonRelease and event.button()==QtCore.Qt.LeftButton:
            self.sweep(event.localPos())
            if self.active:self.flush()
            self.cancel();return True
        return False
