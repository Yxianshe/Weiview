"""External box/arcball gestures; Qt overlay, shared source-relative CPU owners."""
from itertools import product
import numpy as np
from PyQt5 import QtCore,QtGui
from weiview.scene.external_objects import place_external, external_bounds, external_placement_matrix
from weiview.scene.external_rendering import update_external_placement
from weiview.scene.external_transform import scale_placement, translate_placement, rotate_placement, project, unproject, arcball, constrained_arcball, scale_factor, _rotation
from weiview.rendering.canvas_overlay import NativeOverlay


class _Overlay(NativeOverlay):
    def __init__(self,tool):
        super().__init__(tool.view);self.tool=tool

    def draw(self,painter):
        if self.tool is None:return
        g=self.tool.geometry()
        if g is None:return
        painter.setRenderHint(painter.Antialiasing)
        painter.setPen(QtGui.QPen(QtGui.QColor('white'),1.2));painter.setBrush(QtGui.QColor('white'))
        if self.tool.box_enabled:
            for index in range(8):
                for bit in (1,2,4):
                    other=index^bit
                    if other>index and g['visible'][index] and g['visible'][other]:
                        painter.drawLine(QtCore.QPointF(*g['handles'][index]),QtCore.QPointF(*g['handles'][other]))
            for xy,on in zip(g['handles'],g['visible']):
                if on:painter.drawRect(QtCore.QRectF(float(xy[0]-3),float(xy[1]-3),6,6))
            painter.drawEllipse(QtCore.QPointF(*g['center']),4,4)
        if self.tool.trackball_enabled:
            for points in g['rings']:
                path=QtGui.QPainterPath();started=False
                for xy in points:
                    if not np.isfinite(xy).all():started=False;continue
                    if not started:path.moveTo(*xy);started=True
                    else:path.lineTo(*xy)
                painter.setBrush(QtCore.Qt.NoBrush);painter.drawPath(path)


class ExternalManipulator(QtCore.QObject):
    def __init__(self,host,obj):
        super().__init__(host);self.host=host;self.view=host.view;self.obj=obj
        self.actor=self.view.objects[obj['id']];self.binding=host._creation_binding()
        self._closed=False
        self.box_enabled=False;self.trackball_enabled=False;self.dragging=False;self.draft=None
        bounds=external_bounds(place_external(obj['result'],{}))
        self.local_corners=np.array(list(product(*bounds)))
        center=np.mean(bounds,axis=1);faces=[]
        for axis in range(3):
            for side in range(2):
                point=center.copy();point[axis]=bounds[axis,side];faces.append(point)
        self.local_handles=np.vstack((self.local_corners,faces));self.local_center=center;self.bounds=bounds
        self.overlay=_Overlay(self);self.overlay.hide();self.view.vtk_widget.installEventFilter(self)
        self._camera=self.view.renderer.GetActiveCamera();self._tag=self._camera.AddObserver('ModifiedEvent',lambda *_:self.overlay.update())

    @property
    def enabled(self):return self.box_enabled or self.trackball_enabled

    def valid(self):
        if self._closed:return False
        return (not self.host._window_closed and self.host.dataset is not None and self.host._creation_current(self.binding)
                and any(o is self.obj for o in self.host.objects) and self.view.objects.get(self.obj['id']) is self.actor)

    def set_modes(self,box=False,trackball=False):
        self.finish(False);self.box_enabled=bool(box);self.trackball_enabled=bool(trackball)
        self.overlay.setVisible(self.enabled and self.valid() and self.host.pages.currentWidget() is self.view)
        self.overlay.update()

    def geometry(self):
        if not self.enabled or not self.valid() or not self.actor.GetVisibility():return None
        result=self.draft if self.dragging and self.draft is not None else self.obj['result']
        matrix=external_placement_matrix(result);world=self.local_handles@matrix[:3,:3].T+matrix[:3,3]
        center=self.local_center@matrix[:3,:3].T+matrix[:3,3]
        widget=self.view.vtk_widget;size=(widget.width(),widget.height())
        if min(size)<=0:return None
        camera=self.view.renderer.GetActiveCamera();raw=camera.GetCompositeProjectionTransformMatrix(size[0]/size[1],-1,1)
        projection=np.array([[raw.GetElement(i,j) for j in range(4)] for i in range(4)])
        xy,depth,visible=project(np.vstack((world,center)),projection,size)
        if not visible[-1]:return None
        placement=result['external_meta']['placement'];orientation=_rotation(placement['rotation'])
        radius=max(float(np.max(np.ptp(self.bounds,axis=1)*np.abs(placement['scale'])))*.65,1e-9)
        angle=np.linspace(0,2*np.pi,97);rings=[]
        for axis in range(3):
            points=center+radius*(np.cos(angle[:,None])*orientation[:,(axis+1)%3]+np.sin(angle[:,None])*orientation[:,(axis+2)%3])
            ring,_,on=project(points,projection,size);ring[~on]=np.nan;rings.append(ring)
        finite=np.concatenate([r[np.isfinite(r).all(axis=1)] for r in rings])
        screen_radius=float(np.max(np.linalg.norm(finite-xy[-1],axis=1))) if len(finite) else 1.
        return dict(handles=xy[:-1],visible=visible[:-1],center=xy[-1],depth=depth[-1],projection=projection,size=size,
                    rings=rings,radius=max(screen_radius,1.),orientation=orientation)

    def begin(self,kind,index,point,*,ctrl=False,shift=False):
        if self.host.busy or not self.valid():return False
        g=self.geometry()
        if g is None:return False
        self.view.navigation.stop();self.view._interacting()
        self.base=self.obj['result'];self.draft=self.base;self.dragging=True
        self.gesture=dict(kind=kind,index=index,start=np.asarray(point,dtype=float),geometry=g,shift=shift,axis=None)
        if kind=='scale':
            opposite=7-index if index<8 else (index^1)
            anchor=self.local_handles[opposite] if ctrl else self.local_center
            screen=g['handles'][opposite] if ctrl else g['center']
            matrix=external_placement_matrix(self.base)
            world_anchor=anchor@matrix[:3,:3].T+matrix[:3,3]
            world_point=self.local_handles[index]@matrix[:3,:3].T+matrix[:3,3]
            self.gesture.update(anchor=anchor,world_anchor=world_anchor,world_point=world_point)
        return True

    def drag_to(self,point):
        if not self.dragging:return
        if not self.valid() or self.obj['result'] is not self.base or not self.actor.GetVisibility():self.finish(False);return
        point=np.asarray(point,dtype=float);value=self.gesture;g=value['geometry'];start=value['start'];kind=value['kind']
        try:
            if kind=='scale':
                target=g['handles'][value['index']]+point-start
                factor=max(1e-4,scale_factor(value['world_point'],value['world_anchor'],target,g['projection'],g['size']));factors=np.ones(3)
                if value['index']<8:factors[:]=factor
                else:factors[(value['index']-8)//2]=factor
                draft=scale_placement(self.base,factors,value['anchor'])
            elif kind=='translate':
                points=unproject([start,point],[g['depth']]*2,g['projection'],g['size'])
                draft=translate_placement(self.base,points[1]-points[0])
            else:
                camera=self.view.renderer.GetActiveCamera();toward=-np.asarray(camera.GetDirectionOfProjection());up=np.asarray(camera.GetViewUp())
                right=np.cross(up,toward);right/=np.linalg.norm(right);up=np.cross(toward,right);basis=np.column_stack((right,up,toward))
                axis,angle=arcball(start,point,g['center'],g['radius'],basis)
                if value['index'] is not None or value['shift']:
                    if value['axis'] is None and (value['index'] is not None or abs(angle)>1e-12):value['axis']=g['orientation'][:,value['index']] if value['index'] is not None else axis
                    if value['axis'] is not None:
                        axis=value['axis'];angle=constrained_arcball(start,point,g['center'],g['radius'],basis,axis)
                draft=rotate_placement(self.base,axis,angle)
            update_external_placement(self.actor,draft);self.draft=draft
        except (ValueError,FloatingPointError):return
        self.overlay.update();self.view.request_render()

    def finish(self,commit=True):
        if not self.dragging:return
        draft=self.draft;base=self.base;valid=self.valid() and self.obj['result'] is base
        self.dragging=False;self.draft=None
        if valid:update_external_placement(self.actor,base)
        self.view._settled()
        if commit and valid and self.actor.GetVisibility() and draft['external_meta']!=base['external_meta']:self.host.apply_external_result(self.obj,draft)
        self.overlay.update();self.view.request_render()

    def close(self):
        if self._closed:return
        self.set_modes(False,False);self.view.vtk_widget.removeEventFilter(self)
        self._camera.RemoveObserver(self._tag);self.overlay.tool=None;self.overlay.deleteLater();self._closed=True
        self.actor=None;self.obj=None;self.binding=None;self._camera=None;self.host=None;self.view=None
        self.deleteLater()

    def eventFilter(self,obj,event):
        if self._closed:return False
        kind=event.type()
        if kind in (QtCore.QEvent.Hide,QtCore.QEvent.WindowDeactivate,QtCore.QEvent.FocusOut,QtCore.QEvent.UngrabMouse) and self.dragging:self.finish(False)
        if kind==QtCore.QEvent.Resize:self.overlay.setGeometry(obj.rect())
        if not self.enabled:return False
        if kind==QtCore.QEvent.KeyPress and event.key()==QtCore.Qt.Key_Escape and self.dragging:self.finish(False);return True
        if self.dragging:
            if kind==QtCore.QEvent.MouseMove:
                if not (event.buttons()&QtCore.Qt.LeftButton):self.finish(False)
                else:self.drag_to([event.pos().x(),event.pos().y()])
                return True
            if kind==QtCore.QEvent.MouseButtonRelease and event.button()==QtCore.Qt.LeftButton:
                self.drag_to([event.pos().x(),event.pos().y()]);self.finish(True);return True
        if kind!=QtCore.QEvent.MouseButtonPress or event.button()!=QtCore.Qt.LeftButton or self.host.pages.currentWidget() is not self.view:return False
        g=self.geometry()
        if g is None:return False
        point=np.array([event.pos().x(),event.pos().y()],float);ctrl=bool(event.modifiers()&QtCore.Qt.ControlModifier);shift=bool(event.modifiers()&QtCore.Qt.ShiftModifier)
        if self.box_enabled:
            distances=np.linalg.norm(g['handles']-point,axis=1);distances[~g['visible']]=np.inf
            index=int(np.argmin(distances))
            if distances[index]<=9:return self.begin('scale',index,point,ctrl=ctrl)
            if np.linalg.norm(point-g['center'])<=7:return self.begin('translate',None,point)
        if self.trackball_enabled:
            def distance(ring):
                valid=np.isfinite(ring[:-1]).all(axis=1)&np.isfinite(ring[1:]).all(axis=1)
                if not valid.any():return np.inf
                start=ring[:-1][valid];direction=(ring[1:]-ring[:-1])[valid];square=np.einsum('ij,ij->i',direction,direction)
                fraction=np.clip(np.einsum('ij,ij->i',point-start,direction)/np.where(square>0,square,1),0,1)
                return float(np.min(np.linalg.norm(start+fraction[:,None]*direction-point,axis=1)))
            distances=[distance(r) for r in g['rings']]
            index=int(np.argmin(distances))
            if distances[index]<=7:return self.begin('rotate',index,point,shift=shift)
            if np.linalg.norm(point-g['center'])<=g['radius']*.85:return self.begin('rotate',None,point,shift=shift)
        return False
