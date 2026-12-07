"""Projected directional-light tools; only native light metadata is previewed."""
from copy import deepcopy
import math
import numpy as np
from PyQt5 import QtCore,QtGui
from weiview.scene.external_transform import project
from weiview.scene.scene_lights import lights_from_appearance, appearance_with_lights
from weiview.rendering.light_handle_core import camera_basis, handle_geometry, rotate_light, intensity_light
from weiview.rendering.canvas_overlay import NativeOverlay


class _LightOverlay(NativeOverlay):
    def __init__(self,tool):
        super().__init__(tool.view);self.tool=tool

    def draw(self,painter):
        if self.tool is None:return
        g=self.tool.geometry()
        if g is None:return
        from weiview.app.theme import TOKENS
        painter.setRenderHint(painter.Antialiasing)
        accent=QtGui.QColor(TOKENS['science_interaction'])
        painter.setPen(QtGui.QPen(accent,1.4));painter.setBrush(QtCore.Qt.NoBrush)
        painter.drawLine(QtCore.QPointF(*g['center_xy']),QtCore.QPointF(*g['cone_xy']))
        painter.drawLine(QtCore.QPointF(*g['cone_xy']),QtCore.QPointF(*g['cylinder_xy']))
        color=QtGui.QColor.fromRgbF(*g['spec']['color']);color.setAlphaF(.94)
        for center,cylinder in ((g['cone'],False),(g['cylinder'],True)):
            for polygon,shade in self.tool.polygons(g,center,cylinder):
                painter.setBrush(color.lighter(shade));painter.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(*xy) for xy in polygon]))


class LightManipulator(QtCore.QObject):
    """One selected light, one press-relative draft, no image or VTK uploads."""
    def __init__(self,host):
        super().__init__(host);self.host=host;self.view=host.view
        self.enabled=True;self.identity=None;self.dragging=False;self.closed=False
        self._camera=None;self._camera_tag=None;self._draft=None;self._binding=None;self._previewed=False
        self._normal_tip=self.view.vtk_widget.toolTip()
        self._tool_tip='光源：拖锥体／连线改方向，拖圆柱改强度；松开应用，Esc取消。\n适用于光照体渲染／开启光照的表面；MIP不受光源影响。'
        self.overlay=_LightOverlay(self);self.view.vtk_widget.installEventFilter(self)
        self._render_tag=self.view.window.AddObserver('StartEvent',self._render_sync)
        self._signals=[self.view.channelsChanged,self.view.selection.modeChanged,host.pages.currentChanged,self.view.roi.visibilityChanged]
        for signal in self._signals:signal.connect(self.sync)
        from weiview.app.theme import theme_events
        self._theme_signal=theme_events().changed;self._theme_signal.connect(self.sync)
        self._link_camera()

    def _link_camera(self):
        camera=self.view.renderer.GetActiveCamera()
        if camera is self._camera:return
        if self.dragging:self.finish(False)
        if self._camera is not None:self._camera.RemoveObserver(self._camera_tag)
        self._camera=camera;self._camera_tag=camera.AddObserver('ModifiedEvent',self._camera_changed)

    def _camera_changed(self,*_):
        if self.closed:return
        if self.dragging:self.finish(False)
        self.overlay.update()

    def _render_sync(self,*_):
        if self.closed:return
        self._link_camera()

    def _ready(self):
        if self.closed or not self.enabled or self.identity is None:return False
        host,view=self.host,self.view
        plane=getattr(getattr(host,'label_dialog',None),'drawing_plane',None)
        return (not host._window_closed and not host.busy and host.dataset is not None
            and host.pages.currentWidget() is view and view.selection.enabled and view.selection.mode=='point'
            and not view.roi.requested_visible and not (view.distance and view.distance.GetEnabled())
            and not (plane is not None and plane.enabled))

    def _spec(self):
        if not self._ready():return None
        return next((v for v in lights_from_appearance(self.view.scene_appearance) if v['id']==self.identity),None)

    def set_light(self,identity):
        if self.closed:return
        if identity!=self.identity:self.finish(False);self.identity=identity
        self.sync()

    def set_enabled(self,enabled):
        if self.closed:return
        if not enabled:self.finish(False)
        self.enabled=bool(enabled);self.sync()

    def sync(self,*_):
        if self.closed:return
        self._link_camera()
        if self.dragging and not self._valid_gesture():self.finish(False)
        shown=self._spec() is not None;widget=self.view.vtk_widget
        if shown:
            if widget.toolTip()!=self._tool_tip:self._normal_tip=widget.toolTip();widget.setToolTip(self._tool_tip)
        elif widget.toolTip()==self._tool_tip:widget.setToolTip(self._normal_tip)
        self.overlay.setVisible(shown);self.overlay.update()

    def geometry(self):
        if self.closed:return None
        self._link_camera();spec=self._draft if self.dragging else self._spec()
        if spec is None or not self._ready():return None
        widget=self.view.vtk_widget;size=(widget.width(),widget.height())
        if min(size)<=0:return None
        pose=self.view.camera_state();basis=camera_basis(pose)
        center=(np.asarray(self.host.dataset.shape[-3:][::-1])-1)*np.asarray(self.host.dataset.spacing)*.5
        depth=float((center-np.asarray(pose['position']))@(-basis[:,2]))
        if depth<=0:return None
        units=(2*pose['scale'] if pose['parallel'] else 2*depth*math.tan(math.radians(pose['view_angle'])/2))/size[1]
        radius=units*min(size)*.25
        if not pose['parallel']:radius=min(radius,depth*.4)
        raw=self._camera.GetCompositeProjectionTransformMatrix(size[0]/size[1],-1,1)
        projection=np.array([[raw.GetElement(i,j) for j in range(4)] for i in range(4)])
        g=handle_geometry(spec,center,radius,basis)
        xy,_,_=project(np.array([center,g['cone'],g['cylinder'],g['intensity_base'],g['intensity_base']+g['intensity_step']]),projection,size)
        if not np.isfinite(xy).all():return None
        g.update(spec=spec,radius=radius,projection=projection,size=size,basis=basis,center_xy=xy[0],cone_xy=xy[1],cylinder_xy=xy[2],
            intensity_screen_step=xy[4]-xy[3],screen_radius=radius/units)
        return g

    @staticmethod
    def polygons(g,center,cylinder):
        """Small fixed tool tessellation, painter ordered by projected depth."""
        axis=g['direction'];up=g['basis'][:,1]
        if abs(float(up@axis))>.9:up=g['basis'][:,0]
        right=np.cross(up,axis);right/=np.linalg.norm(right);up=np.cross(axis,right)
        angles=np.arange(10)*2*np.pi/10
        radius=g['radius']*(.045 if cylinder else .065);half=g['radius']*.08
        ring=radius*(np.cos(angles[:,None])*right+np.sin(angles[:,None])*up)
        if cylinder:
            vertices=np.vstack((center-axis*half+ring,center+axis*half+ring))
            faces=[list(range(10)),list(range(10,20))]+[[i,(i+1)%10,(i+1)%10+10,i+10] for i in range(10)]
        else:
            vertices=np.vstack((center+axis*half+ring,center-axis*half))
            faces=[list(range(10))]+[[i,(i+1)%10,10] for i in range(10)]
        xy,depth,_=project(vertices,g['projection'],g['size']);ordered=[]
        for index,face in enumerate(faces):
            if np.isfinite(xy[face]).all():ordered.append((float(np.mean(depth[face])),xy[face],85+(index%5)*8))
        return [(polygon,shade) for _,polygon,shade in sorted(ordered,key=lambda v:v[0],reverse=True)]

    def hit(self,point):
        g=self.geometry()
        if g is None:return None
        point=np.asarray(point,dtype=float)
        tolerance=max(11.,g['screen_radius']*.08)
        cylinder_distance=np.linalg.norm(point-g['cylinder_xy']);cone_distance=np.linalg.norm(point-g['cone_xy'])
        if min(cylinder_distance,cone_distance)<=tolerance:
            return 'intensity' if cylinder_distance<cone_distance else 'direction'
        segment=g['cone_xy']-g['center_xy'];square=float(segment@segment)
        if square:
            near=g['center_xy']+segment*np.clip((point-g['center_xy'])@segment/square,0,1)
            if np.linalg.norm(point-near)<=5.:return 'direction'
        return None

    def begin(self,kind,point):
        if kind not in ('direction','intensity') or self.dragging:return False
        g=self.geometry()
        if g is None:return False
        self.view.navigation.stop()
        self._base_state=deepcopy(self.view.scene_appearance);self._base_spec=deepcopy(g['spec']);self._draft=deepcopy(g['spec'])
        self._binding=self.host._creation_binding();self._image=self.view.image;self._pose=deepcopy(self.view.camera_state())
        self._gesture=dict(kind=kind,start=np.array(point,dtype=float,copy=True),geometry=g)
        self._previewed=False;self.dragging=True;self.view._interacting();return True

    def _valid_gesture(self):
        return (self._ready() and self.host._creation_current(self._binding) and self.view.image is self._image
            and self.view.scene_appearance==self._base_state and self.view.camera_state()==self._pose and self._spec() is not None)

    def drag_to(self,point):
        if not self.dragging:return
        if not self._valid_gesture():self.finish(False);return
        point=np.asarray(point,dtype=float);gesture=self._gesture;g=gesture['geometry'];start=gesture['start']
        try:
            if np.array_equal(point,start):draft=deepcopy(self._base_spec)
            elif gesture['kind']=='direction':draft=rotate_light(self._base_spec,start,point,g['center_xy'],g['screen_radius'],g['basis'])
            else:draft=intensity_light(self._base_spec,g['cylinder_xy']+point-start,g['intensity_base'],g['intensity_step'],g['projection'],g['size'])
        except ValueError:return
        if draft==self._draft:return
        self._draft=draft;values=lights_from_appearance(self._base_state)
        values=[draft if v['id']==self.identity else v for v in values]
        self.view._apply_scene_lights(appearance_with_lights(self._base_state,values));self._previewed=True
        self.overlay.update();self.view.request_render()

    def finish(self,commit=True):
        if not self.dragging:return
        valid=self._valid_gesture();draft=self._draft;base=self._base_state
        changed=draft!=self._base_spec;previewed=self._previewed
        self.dragging=False;self._draft=None;self._binding=None;self._image=None;self._gesture=None;self._pose=None
        if previewed:self.view._apply_scene_lights(self.view.scene_appearance)
        if commit and valid and changed:
            values=[draft if v['id']==self.identity else v for v in lights_from_appearance(base)]
            self.host.apply_scene_appearance(appearance_with_lights(base,values))
        self._base_state=None;self._base_spec=None;self._previewed=False
        self.view._settled();self.overlay.update();self.view.request_render()

    def eventFilter(self,obj,event):
        if self.closed:return False
        kind=event.type()
        if kind==QtCore.QEvent.Resize:self.overlay.setGeometry(obj.rect())
        if kind in (QtCore.QEvent.Hide,QtCore.QEvent.FocusOut,QtCore.QEvent.WindowDeactivate,QtCore.QEvent.UngrabMouse):self.finish(False)
        if kind==QtCore.QEvent.KeyPress and event.key()==QtCore.Qt.Key_Escape and self.dragging:
            self.finish(False);return True
        if kind==QtCore.QEvent.Wheel or (kind==QtCore.QEvent.MouseButtonPress and event.button()!=QtCore.Qt.LeftButton):self.finish(False)
        if kind==QtCore.QEvent.MouseButtonPress and event.button()==QtCore.Qt.LeftButton and event.modifiers()==QtCore.Qt.NoModifier:
            point=(event.localPos().x(),event.localPos().y());part=self.hit(point)
            if part:return self.begin(part,point)
        if self.dragging and kind==QtCore.QEvent.MouseMove:
            if not event.buttons()&QtCore.Qt.LeftButton:self.finish(False)
            else:self.drag_to((event.localPos().x(),event.localPos().y()))
            return True
        if self.dragging and kind==QtCore.QEvent.MouseButtonRelease and event.button()==QtCore.Qt.LeftButton:
            self.drag_to((event.localPos().x(),event.localPos().y()));self.finish(True);return True
        return False

    def close(self):
        if self.closed:return
        self.finish(False);self.closed=True
        self.view.vtk_widget.removeEventFilter(self);self.view.window.RemoveObserver(self._render_tag)
        if self.view.vtk_widget.toolTip()==self._tool_tip:self.view.vtk_widget.setToolTip(self._normal_tip)
        self._camera.RemoveObserver(self._camera_tag)
        for signal in [*self._signals,self._theme_signal]:signal.disconnect(self.sync)
        self.overlay.tool=None;self.overlay.hide();self.overlay.deleteLater()
        self._camera=None;self._signals=[];self._theme_signal=None;self.host=None;self.view=None
        self.deleteLater()
