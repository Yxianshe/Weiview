"""Held-X point cutting scoped to a filament editor's own viewport."""
import numpy as np
from PyQt5 import QtCore,QtWidgets
from weiview.filaments.filament_slice import nearest_edge, AXES


class FilamentCutGesture(QtCore.QObject):
    def __init__(self,editor):
        super().__init__(editor);self.editor=editor;self.owner=getattr(editor,'owner',editor)
        self.viewport=editor.canvas.viewport();self.held=False;self._release=False;self._cursor=None
        for widget in (editor.canvas,self.viewport):widget.installEventFilter(self)
        editor.finished.connect(lambda *_:self.reset())

    def reset(self):
        self.held=False
        if self._cursor is not None:self.viewport.setCursor(self._cursor);self._cursor=None

    def set_preview_enabled(self,enabled):
        # Keep a held-X canvas capable of receiving release/next click. Other
        # preview controls remain disabled; cut() gates every worker operation.
        panel=self.editor.preview_panel;panel.setEnabled(enabled or self.held)
        for widget in panel.findChildren(QtWidgets.QWidget,options=QtCore.Qt.FindDirectChildrenOnly):
            widget.setEnabled(enabled or (self.held and widget is self.editor.canvas))

    def cut(self,position):
        d=self.owner;s=self.editor
        if d.closed or s.closed or d.running or d.host.busy or not d.source_current():return
        if s is not d:
            if s.mode.currentData()!='branches':s.status.setText('X切割仅用于分支；种子补点使用Shift＋左键。');return
            if not s.source_matches():return
        lines,indices=s.cut_candidates();a,b,normal=AXES[s.plane.currentText()]
        matrix=s.canvas.viewportTransform();transform=np.array([[matrix.m11(),matrix.m12()],[matrix.m21(),matrix.m22()]])
        screen=(lines+d.spacing[[a,b]]*.5)@transform+np.array([matrix.dx(),matrix.dy()])
        point=np.array([position.x(),position.y()]);index=nearest_edge(screen,indices,point,8.)
        if index is None:s.status.setText('光标附近没有当前可见切片分支。');return
        local=int(np.flatnonzero(indices==index)[0]);line=screen[local];delta=line[1]-line[0];length=float(delta@delta)
        t=float(np.clip((point-line[0])@delta/length,0,1)) if length else .5
        closest=lines[local,0]*(1-t)+lines[local,1]*t
        ends=d.draft['points'][d.draft['edges'][index]];delta=ends[1]-ends[0];projected=delta[[a,b]];length=float(projected@projected)
        fraction=float(np.clip((closest-ends[0,[a,b]])@projected/length,0,1)) if length else float(np.clip((s.index.value()*d.spacing[normal]-ends[0,normal])/delta[normal],0,1)) if delta[normal] else 0.
        d.cut_edge(int(d.draft['edge_ids'][index]),fraction)

    def eventFilter(self,obj,event):
        kind=event.type()
        if kind in (QtCore.QEvent.FocusOut,QtCore.QEvent.Hide):self.reset()
        if kind==QtCore.QEvent.KeyPress:
            if event.key()==QtCore.Qt.Key_Escape and self.held:self.reset();return True
            if event.key()==QtCore.Qt.Key_X and event.modifiers()==QtCore.Qt.NoModifier:
                if not event.isAutoRepeat():
                    self.held=True;self._cursor=self.viewport.cursor();self.viewport.setCursor(QtCore.Qt.SplitHCursor)
                return True
        if kind==QtCore.QEvent.KeyRelease and event.key()==QtCore.Qt.Key_X:
            if not event.isAutoRepeat():self.reset()
            return True
        if obj is not self.viewport:return False
        if self._release and kind in (QtCore.QEvent.MouseMove,QtCore.QEvent.MouseButtonRelease):
            if kind==QtCore.QEvent.MouseButtonRelease:self._release=False
            return True
        if kind==QtCore.QEvent.MouseButtonPress and event.button()==QtCore.Qt.LeftButton:
            self._release=False
            if self.held:
                self._release=True
                if event.modifiers()==QtCore.Qt.NoModifier:self.cut(event.localPos())
                return True
        return False
