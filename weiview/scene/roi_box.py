"""Transient VTK ROI handles; coordinates belong to roi_box_core."""
from contextlib import contextmanager
from PyQt5 import QtCore, QtGui
import vtk
from weiview.scene.roi_box_core import validate_bounds, world_edges, indices_from_world


class RoiBox(QtCore.QObject):
    interactionStarted=QtCore.pyqtSignal()
    boundsChanged=QtCore.pyqtSignal(object)
    boundsCommitted=QtCore.pyqtSignal(object)
    visibilityChanged=QtCore.pyqtSignal(bool)

    def __init__(self,view):
        super().__init__(view)
        self.view=view;self.bounds=None;self.shape=None;self.spacing=None
        self.requested_visible=False;self.task_enabled=True
        self._closed=False;self._hidden=0;self._pending=None;self._render_flag=None
        self._interaction_start=None
        self.timer=QtCore.QTimer(self);self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.flush)
        self.representation=vtk.vtkBoxRepresentation()
        self.representation.SetPlaceFactor(1)
        self.representation.SetHandleSize(.008)
        self.representation.UseBoundsOff()
        self.widget=vtk.vtkBoxWidget2()
        self.widget.SetInteractor(view.interactor)
        self.widget.SetCurrentRenderer(view.renderer)
        self.widget.SetRepresentation(self.representation)
        self.widget.SetPriority(.9)
        self.widget.RotationEnabledOff();self.widget.KeyPressActivationOff()
        self._observers=[self.widget.AddObserver(event,callback) for event,callback in (
            ('StartInteractionEvent',self._start),('InteractionEvent',self._move),
            ('EndInteractionEvent',self._end))]
        from weiview.app.theme import theme_events
        theme_events().changed.connect(self.refresh_colors)
        self.refresh_colors()

    def refresh_colors(self,*_):
        from weiview.app.theme import TOKENS
        c=QtGui.QColor(TOKENS['science_interaction']);rgb=(c.redF(),c.greenF(),c.blueF())
        for prop in (self.representation.GetHandleProperty(),self.representation.GetOutlineProperty(),
                     self.representation.GetSelectedHandleProperty(),self.representation.GetSelectedOutlineProperty(),
                     self.representation.GetSelectedFaceProperty()):
            prop.SetColor(*rgb)
        self.representation.GetOutlineProperty().SetLineWidth(1.5)
        self.representation.GetSelectedOutlineProperty().SetLineWidth(2)
        self.representation.GetSelectedFaceProperty().SetOpacity(.12)
        self.view.request_render()

    def set_grid(self,shape,spacing,bounds=None):
        if bounds is None:bounds=tuple((0,n-1) for n in tuple(shape)[::-1])
        canonical=validate_bounds(bounds,shape)
        edges=world_edges(canonical,shape,spacing)
        self._finish(commit=False)
        self.shape=tuple(shape);self.spacing=tuple(spacing);self.bounds=canonical
        self.representation.PlaceWidget(edges)
        self.set_visible(False)

    def set_bounds(self,bounds):
        canonical=validate_bounds(bounds,self.shape)
        edges=world_edges(canonical,self.shape,self.spacing)
        self._finish(commit=False)
        self.bounds=canonical;self.representation.PlaceWidget(edges)
        self.view.request_render()

    def set_visible(self,visible):
        visible=bool(visible) and self.shape is not None and not self._closed
        if visible:
            self.view.navigation.stop()
            if self.view.distance:self.view.distance.Off()
        else:self._finish()
        changed=self.requested_visible!=visible
        self.requested_visible=visible;self._sync_enabled()
        if changed:self.visibilityChanged.emit(visible)

    def set_task_enabled(self,enabled):
        if not enabled:self._finish()
        self.task_enabled=bool(enabled);self._sync_enabled()

    def _sync_enabled(self):
        enabled=(self.requested_visible and self.task_enabled and not self._closed
                 and not self._hidden and self.view.initialized)
        self.widget.SetEnabled(bool(enabled));self.view.request_render()

    def _start(self,*_):
        if self._closed or not self.widget.GetEnabled():return
        self.view.navigation.stop()
        if self._render_flag is None:
            self._interaction_start=self.bounds
            self.interactionStarted.emit()
            self._render_flag=self.view.interactor.GetEnableRender()
            self.view.interactor.EnableRenderOff()
        self.view._interacting()

    def _move(self,*_):
        if self._closed or not self.widget.GetEnabled():return
        self._pending=tuple(self.representation.GetBounds())
        if not self.timer.isActive():self.timer.start(16)
        self.view.request_render()

    def flush(self):
        self.timer.stop();pending=self._pending;self._pending=None
        if pending is None or self._closed:return
        bounds=indices_from_world(pending,self.shape,self.spacing)
        if bounds!=self.bounds:
            self.bounds=bounds;self.boundsChanged.emit(bounds)

    def _end(self,*_):
        self._finish(native_ended=True)

    def _finish(self,commit=True,native_ended=False):
        if commit:self.flush()
        else:self.timer.stop();self._pending=None;self._interaction_start=None
        # ReleaseFocus/Off alone do not reset vtkBoxWidget2's native Active
        # state. Route its normal end action before hiding or repositioning.
        # The resulting EndInteraction callback performs cleanup once.
        if self._render_flag is not None and not native_ended:
            self.view.interactor.LeftButtonReleaseEvent()
        if self._render_flag is not None:
            self.widget.ReleaseFocus()
            self.view.interactor.SetEnableRender(self._render_flag)
            self._render_flag=None
            if self.bounds is not None and commit:
                self.representation.PlaceWidget(world_edges(self.bounds,self.shape,self.spacing))
            self.view._settled()
        start,self._interaction_start=self._interaction_start,None
        if commit and start is not None and start!=self.bounds:self.boundsCommitted.emit(start)
        self.view.request_render()

    @contextmanager
    def hidden_for_capture(self):
        self._finish();self._hidden+=1;self._sync_enabled()
        try:yield
        finally:self._hidden-=1;self._sync_enabled()

    def close(self):
        if self._closed:return
        self._finish(commit=False);self._closed=True
        self.set_visible(False)
        for tag in self._observers:self.widget.RemoveObserver(tag)
        self._observers.clear()
