"""Time-based, damped camera momentum. Scientific data never enter this module."""
from collections import deque
from time import perf_counter
import numpy as np
from scipy.spatial.transform import Rotation
from PyQt5 import QtCore


class OrbitMomentum:
    """Estimate recent world-space angular velocity; integrate exponential drag."""
    def __init__(self, damping=4.2, threshold=.6, stop_speed=.04, max_speed=8.):
        self.damping,self.threshold,self.stop_speed,self.max_speed=damping,threshold,stop_speed,max_speed
        self.samples=deque()
        self.velocity=np.zeros(3)

    def begin(self, orientation, now):
        self.velocity[:]=0
        self.samples.clear()
        self.samples.append((now,np.array(orientation,copy=True)))

    def sample(self, orientation, now):
        if not self.samples or now<=self.samples[-1][0]:return
        self.samples.append((now,np.array(orientation,copy=True)))
        while len(self.samples)>2 and self.samples[1][0]<now-.10:self.samples.popleft()

    def release(self, now):
        self.velocity[:]=0
        if len(self.samples)<2 or now-self.samples[-1][0]>.12:return False
        start,first=self.samples[0];end,last=self.samples[-1]
        if end-start<.008:return False
        velocity=Rotation.from_matrix(last@first.T).as_rotvec()/(end-start)
        speed=float(np.linalg.norm(velocity))
        if speed<self.threshold:return False
        self.velocity=velocity*min(1.,self.max_speed/speed)
        return True

    def advance(self, dt):
        if dt<=0:return np.zeros(3)
        decay=np.exp(-self.damping*dt)
        angle=self.velocity*((1-decay)/self.damping)
        self.velocity*=decay
        if np.linalg.norm(self.velocity)<self.stop_speed:self.velocity[:]=0
        return angle

    @property
    def active(self):
        return bool(np.any(self.velocity))


def camera_orientation(camera):
    z=np.asarray(camera.GetPosition())-np.asarray(camera.GetFocalPoint())
    z/=np.linalg.norm(z)
    y=np.asarray(camera.GetViewUp(),dtype=float)
    y-=z*np.dot(y,z);y/=np.linalg.norm(y)
    return np.column_stack((np.cross(y,z),y,z))


class InertialOrbit(QtCore.QObject):
    """Sample the native trackball after its mouse event, then coast on release."""
    def __init__(self, view):
        super().__init__(view)
        self.view=view
        self.enabled=True;self.dragging=False;self.coasting=False
        self.interaction_enabled=True
        self._custom_drag=False
        self._last_position=None
        self.clock=perf_counter
        self.motion=OrbitMomentum()
        self.last_move=self.last_tick=0.
        self.sample_timer=QtCore.QTimer(self);self.sample_timer.setSingleShot(True)
        self.sample_timer.timeout.connect(self.sample_camera)
        self.timer=QtCore.QTimer(self);self.timer.setInterval(16)
        self.timer.setTimerType(QtCore.Qt.PreciseTimer);self.timer.timeout.connect(self.tick)
        view.vtk_widget.installEventFilter(self)
        view.vtk_widget.setToolTip('左键拖动旋转；快速拖动后松开可惯性旋转。再次按下或 Esc 停止。\n右键平移，滚轮缩放；Shift+点击添加斑点。')

    def set_enabled(self, enabled):
        self.enabled=bool(enabled)
        if not self.enabled:self.stop()

    def set_interaction_enabled(self,enabled):
        self.interaction_enabled=bool(enabled)
        if not self.interaction_enabled:self.stop()

    def stop(self):
        running=self.coasting or self._custom_drag
        self.coasting=False;self.dragging=False
        self._custom_drag=False;self._last_position=None
        self.motion.velocity[:]=0
        self.timer.stop();self.sample_timer.stop()
        if running:self.view._settled()

    def _input_time(self,event):
        # Native timestamps preserve gesture duration when Qt drains queued
        # input in a burst. Synthetic events without timestamps keep the clock.
        timestamp=event.timestamp()
        return timestamp/1000. if timestamp else self.clock()

    def eventFilter(self, obj, event):
        if not self.interaction_enabled:return False
        kind=event.type()
        if kind in (QtCore.QEvent.MouseButtonPress,QtCore.QEvent.Wheel,
                    QtCore.QEvent.Hide,QtCore.QEvent.FocusOut,QtCore.QEvent.WindowDeactivate):
            self.stop()
        if kind==QtCore.QEvent.KeyPress and event.key()==QtCore.Qt.Key_Escape:
            self.stop()
        roi=getattr(self.view,'roi',None)
        if roi is not None and roi.requested_visible:return False
        if kind==QtCore.QEvent.MouseButtonPress:
            ruler=self.view.distance and self.view.distance.GetEnabled()
            if ((self.enabled or self.view.rotation_center is not None) and self.view.image is not None and event.button()==QtCore.Qt.LeftButton
                    and event.modifiers()==QtCore.Qt.NoModifier and not ruler):
                self.dragging=True;self.last_move=self._input_time(event)
                self.motion.begin(camera_orientation(self.view.renderer.GetActiveCamera()),self.last_move)
                self._custom_drag=self.view.rotation_center is not None
                self._last_position=event.localPos()
                if self._custom_drag:
                    self.view._interacting()
                    return True
        elif kind==QtCore.QEvent.MouseMove and self.dragging:
            # Native VTK handled the preceding move after our filter returned.
            # Save that pose before replacing its timestamp, even if the queued
            # zero timer has not had a chance to run between mouse events.
            if not self._custom_drag:self.sample_camera()
            self.last_move=self._input_time(event)
            if self._custom_drag:
                from weiview.rendering.orbit_core import trackball_rotvec
                position=event.localPos();delta=position-self._last_position;self._last_position=position
                angle=trackball_rotvec(self.view.camera_state(),delta.x(),delta.y(),
                    self.view.vtk_widget.width(),self.view.vtk_widget.height(),self.view.style.GetMotionFactor())
                self.view.orbit_camera(angle)
                self.motion.sample(camera_orientation(self.view.renderer.GetActiveCamera()),self.last_move)
                self.view.request_render()
                return True
            # Owned timer: coalesce queued moves, and never call a deleted canvas.
            self.sample_timer.start(0)
        elif kind==QtCore.QEvent.MouseButtonRelease and event.button()==QtCore.Qt.LeftButton and self.dragging:
            custom=self._custom_drag;self._custom_drag=False;self._last_position=None
            self.sample_timer.stop();self.sample_camera();self.dragging=False
            if self.enabled and self.motion.release(self._input_time(event)):
                self.coasting=True;self.last_tick=self.clock()
                self.view._interacting();self.timer.start()
            elif custom:self.view._settled()
            if custom:return True
        return False  # Native VTK still owns dragging, pan, zoom and picking.

    def sample_camera(self):
        if self.dragging:
            self.motion.sample(camera_orientation(self.view.renderer.GetActiveCamera()),self.last_move)

    def tick(self):
        if not self.coasting:return
        now=self.clock();angle=self.motion.advance(now-self.last_tick);self.last_tick=now
        self.view.orbit_camera(angle)
        # A second 16 ms deferred-render timer would halve the visible frame rate.
        self.view.render_timer.stop()
        self.view.render_now()
        if not self.motion.active:self.stop()
