"""Transient orthogonal drawing on the existing scene; no second volume view."""
import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk
from PyQt5 import QtCore,QtGui,QtWidgets
from weiview.app.widgets import NoWheelEdits
from weiview.app.theme import TOKENS, theme_events
from weiview.scene.external_transform import project


class DrawingPlaneController(QtCore.QObject):
    def __init__(self,owner):
        super().__init__(owner);self.owner=owner;self.host=owner.host;self.view=self.host.view
        self.closed=False;self._enabled=False;self.actors=();self.texture=None
        self._frame=None;self._rgb=None;self._lines=None;self._drag=None;self._board_drag=False
        self._modality=None;self._syncing=False
        self.controls=QtWidgets.QWidget(owner);row=QtWidgets.QHBoxLayout(self.controls);row.setContentsMargins(0,0,0,0)
        self.show_plane=QtWidgets.QCheckBox('三维绘图平面');row.addWidget(self.show_plane)
        self.mode=QtWidgets.QComboBox()
        for title,key in [('导航','navigate'),('绘制 / 编辑','draw'),('移动平面','move')]:self.mode.addItem(title,key)
        self.mode.setMinimumWidth(0);self.mode.setMinimumContentsLength(0)
        self.mode.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.mode.setToolTip('在主窗现有三维视图中导航、绘制/编辑轮廓或拖动绘图平面。')
        row.addWidget(self.mode,1)
        self.lock=QtWidgets.QCheckBox('锁定 L');self.lock.setChecked(True);row.addWidget(self.lock)
        self.lock.setToolTip('锁定只禁止鼠标移动平面；数值框、滑块和↑↓仍可换层。')
        self.show_plane.setToolTip('复用主窗三维视图；开启后绘制窗口暂时允许同时操作主窗，关闭后恢复。')
        self.mode.setEnabled(False);self.lock.setEnabled(False)
        self._wheel=NoWheelEdits(self.controls);self.mode.installEventFilter(self._wheel)
        self.show_plane.toggled.connect(self.set_enabled)
        self.mode.currentIndexChanged.connect(self.cancel_gesture)
        self.lock.toggled.connect(self.cancel_gesture)
        owner.canvas.scene_.changed.connect(self.sync)
        self.host.time_slider.valueChanged.connect(self.sync)
        self.view.channelsChanged.connect(self.display_changed)
        theme_events().changed.connect(self._theme)

    @property
    def enabled(self):return self._enabled

    def _current(self):
        return (not self.closed and self.owner.source_valid() and self.owner.mode.currentData()=='contour'
            and self.host.current_frame==self.owner.frame)

    def _source_available(self):
        try:self.owner.image_contour._channel_source()
        except ValueError:return False
        return True

    def _ready(self):return self._enabled and self._current() and self._source_available() and not self.host.busy and not self.owner.running

    def projection(self):
        widget=self.view.vtk_widget;size=(max(1,widget.width()),max(1,widget.height()))
        value=self.view.renderer.GetActiveCamera().GetCompositeProjectionTransformMatrix(size[0]/size[1],-1,1)
        return np.array([[value.GetElement(i,j) for j in range(4)] for i in range(4)]),size

    def _actors(self):
        if self.actors:return
        self._points=vtk.vtkPoints();self._quad=vtk.vtkPolyData();self._quad.SetPoints(self._points)
        self._quad.SetPolys(self._cells([[0,1,2,3]]))
        uv=numpy_to_vtk(np.array([[0,0],[1,0],[1,1],[0,1]],np.float32),deep=True)
        self._quad.GetPointData().SetTCoords(uv)
        plane=self._actor(self._quad);plane.GetProperty().LightingOff()
        self.texture=vtk.vtkTexture();self.texture.InterpolateOff();plane.SetTexture(self.texture)
        border_poly=vtk.vtkPolyData();border_poly.SetPoints(self._points);border_poly.SetLines(self._cells([[0,1,2,3,0]]))
        border=self._actor(border_poly);border.GetProperty().SetLineWidth(1.5*self.view.vtk_widget.devicePixelRatioF())
        self._curve=vtk.vtkPolyData();curves=self._actor(self._curve)
        curves.GetProperty().SetLineWidth(1.5*self.view.vtk_widget.devicePixelRatioF())
        curves.GetProperty().SetPointSize(6*self.view.vtk_widget.devicePixelRatioF())
        self.actors=(plane,border,curves);self._theme()

    @staticmethod
    def _cells(sequences):
        cells=vtk.vtkCellArray()
        for sequence in sequences:
            cells.InsertNextCell(len(sequence))
            for value in sequence:cells.InsertCellPoint(int(value))
        return cells

    @staticmethod
    def _actor(poly):
        mapper=vtk.vtkPolyDataMapper();mapper.SetInputData(poly);mapper.ScalarVisibilityOff()
        actor=vtk.vtkActor();actor.SetMapper(mapper);actor.PickableOff();actor.UseBoundsOff()
        return actor

    def _theme(self,*_):
        if not self.actors:return
        color=QtGui.QColor(TOKENS['science_interaction']).getRgbF()[:3]
        for actor in self.actors[1:]:actor.GetProperty().SetColor(*color);actor.GetProperty().LightingOff()
        if self._enabled:self.view.request_render()

    def _set_modality(self,value):
        visible=self.owner.isVisible() and not self.owner._closed
        if visible:self.owner.hide()
        self.owner.setWindowModality(value)
        if visible:self.owner.show()

    def set_enabled(self,enabled):
        enabled=bool(enabled)
        if self.closed:return
        if enabled and (not self.owner._ready() or self.owner.mode.currentData()!='contour'):enabled=False
        blocker=QtCore.QSignalBlocker(self.show_plane);self.show_plane.setChecked(enabled);del blocker
        if enabled==self._enabled:return
        self.cancel_gesture();self.view.navigation.stop()
        self._enabled=enabled
        if enabled:
            self._modality=self.owner.windowModality();self._set_modality(QtCore.Qt.NonModal)
            self.host.time_slider.setValue(self.owner.frame);self.host.set_view('3d');self._actors()
            for actor in self.actors:self.view.renderer.AddActor(actor)
            for widget in (self.view.vtk_widget,self.owner.canvas.viewport()):widget.installEventFilter(self)
        else:
            for widget in (self.view.vtk_widget,self.owner.canvas.viewport()):widget.removeEventFilter(self)
            for actor in self.actors:self.view.renderer.RemoveActor(actor)
            self._set_modality(self._modality)
        self.sync();self.view.request_render()

    def sync(self,*_):
        if self.closed or self._syncing:return
        contour=self.owner.mode.currentData()=='contour'
        self.controls.setVisible(contour)
        if not contour and self._enabled:self.set_enabled(False);return
        ready=not self.host.busy and not self.owner.running and self.owner.source_valid()
        self.show_plane.setEnabled(ready);self.mode.setEnabled(ready and self._enabled);self.lock.setEnabled(ready and self._enabled)
        if not self._enabled:return
        self._syncing=True
        try:
            if not self._ready():self.cancel_gesture()
            visible=self._current() and self._source_available()
            for actor in self.actors:actor.SetVisibility(visible)
            if not visible:self.cancel_gesture();self.view.request_render();return
            from weiview.contours.drawing_plane import plane_frame, world_points
            plane=self.owner.plane.currentText();index=self.owner.index.value();spacing=self.owner.source_spacing
            key=(plane,index,tuple(self.owner.labels.shape),spacing)
            dirty=False
            if self._frame!=key:
                self._points.SetData(numpy_to_vtk(plane_frame(key[2],spacing,plane,index)['corners'],deep=True))
                self._frame=key;dirty=True
            rgb=getattr(self.owner,'_slice_rgb',None)
            if rgb is not None and self._rgb is not rgb:
                image=vtk.vtkImageData();image.SetDimensions(rgb.shape[1],rgb.shape[0],1)
                image.GetPointData().SetScalars(numpy_to_vtk(np.ascontiguousarray(rgb).reshape(-1,3),deep=True))
                self.texture.SetInputData(image);self._rgb=rgb;dirty=True
            loops=[];board=self.owner.contour_board
            if board.capture_enabled():
                from weiview.contours.contour_board import visible_indices
                rows=set(visible_indices(board.records,plane,index,board.visibility.currentData()))|set(board._selected())
                for row in sorted(rows):
                    record=board.records[row]
                    for loop in record['loops']:loops.append((record['plane'],record['slice'],True,tuple(map(tuple,loop))))
            canvas=self.owner.canvas
            if canvas.vertices:loops.append((plane,index,False,tuple(map(tuple,canvas.vertices))))
            preview=canvas._circle_preview
            if preview is not None and preview.isVisible() and canvas.hover_point is not None:
                from weiview.contours.contour_drawing import circle_points
                params=self.owner.contour_drawing.parameters()
                points=circle_points(canvas.hover_point,params['radius'],params['count'],spacing=canvas.pixel_spacing)
                loops.append((plane,index,True,tuple(map(tuple,points))))
            if self.owner.image_contour.result is not None:
                for loop in self.owner.image_contour.result['contours']:loops.append((plane,index,True,tuple(map(tuple,loop))))
            line_key=(spacing,tuple(loops))
            if line_key!=self._lines:
                points=[];lines=[];vertices=[]
                for orientation,layer,closed,loop in loops:
                    world=world_points(np.asarray(loop),spacing,orientation,layer);start=len(points);points.extend(world)
                    if len(world)==1:vertices.append([start])
                    elif len(world)>1:lines.append(list(range(start,start+len(world)))+([start] if closed else []))
                data=vtk.vtkPoints();data.SetData(numpy_to_vtk(np.asarray(points,dtype=float).reshape(-1,3),deep=True))
                self._curve.SetPoints(data);self._curve.SetLines(self._cells(lines));self._curve.SetVerts(self._cells(vertices))
                self._lines=line_key;dirty=True
            if dirty:self.view.request_render()
        finally:self._syncing=False

    def display_changed(self,*_):
        if not self._enabled or not self._current():return
        controller=self.owner.image_contour
        if controller.controls.source.currentData()=='visible' and controller.image_mode():controller.invalidate(release_source=True)
        try:self.owner.background=controller.source_background()
        except ValueError as exc:
            controller.invalidate();controller.controls.status.setText(str(exc));self.sync();return
        self.owner.refresh_overlay()

    def _hit(self,point):
        from weiview.contours.drawing_plane import hit_plane
        matrix,size=self.projection()
        return hit_plane((point.x(),point.y()),matrix,size,self.owner.labels.shape,self.owner.source_spacing,
            self.owner.plane.currentText(),self.owner.index.value())

    def _pick_board(self,point):
        """Resolve Board targets in3D screen space without changing ray coordinates."""
        from weiview.contours.drawing_plane import world_points
        board=self.owner.contour_board;matrix,size=self.projection();target=np.array([point.x(),point.y()])
        selected=board._selected();rows=selected+[row for row in sorted(board._shown,reverse=True) if row not in selected]
        for row in rows:
            record=board.records[row]
            if record['plane']!=self.owner.plane.currentText() or record['slice']!=self.owner.index.value():continue
            for ring,loop in enumerate(record['loops']):
                xy,_,on=project(world_points(np.asarray(loop),self.owner.source_spacing,record['plane'],record['slice']),matrix,size)
                distances=np.sum((xy-target)**2,axis=1);distances[~on]=np.inf
                vertex=int(np.argmin(distances))
                if distances[vertex]<=49:return row,ring,vertex,None
                best=None
                for i,start in enumerate(xy):
                    j=(i+1)%len(xy);delta=xy[j]-start;length=float(delta@delta)
                    if not on[i] or not on[j] or not length:continue
                    t=float(np.clip((target-start)@delta/length,0,1));distance=float(np.sum((start+t*delta-target)**2))
                    if distance<=49 and (best is None or distance<best[0]):
                        best=(distance,i+1)
                if best is not None:return row,ring,None,best[1]
        return None

    def _forward(self,event,uv):
        canvas=self.owner.canvas;board=self.owner.contour_board;kind=event.type()
        hit=None
        if kind in (QtCore.QEvent.MouseButtonPress,QtCore.QEvent.MouseButtonDblClick) and board.capture_enabled():
            hit=self._pick_board(event.localPos()) if uv is not None else None
            self._board_drag=hit is not None
            if hit is None and not board.draw.isChecked():board.list.clearSelection();return
        if uv is None:pos=QtCore.QPointF(-1e8,-1e8)
        else:pos=canvas.viewportTransform().map(QtCore.QPointF((uv[0]+.5)*canvas.pixel_spacing[0],(uv[1]+.5)*canvas.pixel_spacing[1]))
        forwarded=QtGui.QMouseEvent(kind,pos,event.button(),event.buttons(),event.modifiers());forwarded.plane_point=uv
        forwarded.board_hit=hit
        handled=board.eventFilter(canvas.viewport(),forwarded) if self._board_drag else False
        if not handled:
            name={QtCore.QEvent.MouseButtonPress:'mousePressEvent',QtCore.QEvent.MouseMove:'mouseMoveEvent',
                QtCore.QEvent.MouseButtonRelease:'mouseReleaseEvent',QtCore.QEvent.MouseButtonDblClick:'mouseDoubleClickEvent'}[kind]
            getattr(canvas,name)(forwarded)
        if kind==QtCore.QEvent.MouseButtonRelease:self._board_drag=False
        self.sync()

    def cancel_gesture(self,*_,restore_plane=True):
        drag,self._drag=self._drag,None
        if drag is not None:
            if restore_plane:self.owner.index.setValue(drag['index'])
            self.view._settled()
        if self._board_drag:self.owner.contour_board._cancel_drag();self._board_drag=False
        self.owner.contour_board._keys.clear()

    def eventFilter(self,obj,event):
        if self.closed or not self._enabled:return False
        kind=event.type()
        if kind in (QtCore.QEvent.FocusOut,QtCore.QEvent.Hide,QtCore.QEvent.UngrabMouse):self.cancel_gesture();return False
        if kind==QtCore.QEvent.Show:self.sync();return False
        if kind==QtCore.QEvent.KeyPress and event.modifiers()==QtCore.Qt.NoModifier:
            key=event.key()
            if key==QtCore.Qt.Key_L:
                if not event.isAutoRepeat():self.lock.toggle()
                return True
            if key in (QtCore.Qt.Key_Up,QtCore.Qt.Key_Down):
                if self._ready() and self.owner.index.isEnabled():self.cancel_gesture(restore_plane=False);self.owner.index.stepBy(1 if key==QtCore.Qt.Key_Up else -1)
                return True
            if key==QtCore.Qt.Key_Escape and self._drag is not None:self.cancel_gesture();return True
        if obj is not self.view.vtk_widget:return False
        mode=self.mode.currentData()
        if mode=='navigate':return False
        if kind in (QtCore.QEvent.KeyPress,QtCore.QEvent.KeyRelease):
            if not self._ready():self.cancel_gesture();return True
            board=self.owner.contour_board
            if board.eventFilter(self.owner.canvas.viewport(),event):return True
            if kind==QtCore.QEvent.KeyPress and event.key() in (QtCore.Qt.Key_Escape,QtCore.Qt.Key_Backspace):
                self.owner.canvas.keyPressEvent(event);self.sync();return True
            return False
        if kind==QtCore.QEvent.Wheel:return self.owner.canvas.contour_wheel(event) if mode=='draw' and self._ready() else False
        mouse=kind in (QtCore.QEvent.MouseButtonPress,QtCore.QEvent.MouseMove,QtCore.QEvent.MouseButtonRelease,QtCore.QEvent.MouseButtonDblClick)
        if not mouse:return False
        if kind!=QtCore.QEvent.MouseMove and event.button()!=QtCore.Qt.LeftButton:self.cancel_gesture();return False
        if not self._ready():
            self.cancel_gesture();return kind!=QtCore.QEvent.MouseMove or bool(event.buttons()&QtCore.Qt.LeftButton)
        if mode=='draw':
            if kind==QtCore.QEvent.MouseButtonPress:self.view.navigation.stop()
            uv=self._hit(event.localPos())
            if uv is not None or kind in (QtCore.QEvent.MouseMove,QtCore.QEvent.MouseButtonRelease):self._forward(event,uv)
            return True
        if self.lock.isChecked() or not self.owner.index.isEnabled():return True
        if kind==QtCore.QEvent.MouseButtonPress:
            if self._hit(event.localPos()) is None:return True
            from weiview.contours.drawing_plane import plane_frame
            frame=plane_frame(self.owner.labels.shape,self.owner.source_spacing,self.owner.plane.currentText(),self.owner.index.value())
            head=frame['center'].copy();head[frame['normal_axis']]+=self.owner.source_spacing[frame['normal_axis']]
            matrix,size=self.projection();xy,_,_=project(np.asarray([frame['center'],head]),matrix,size)
            axis=xy[1]-xy[0];axis=axis if np.isfinite(axis).all() else np.zeros(2)
            self._drag=dict(index=self.owner.index.value(),start=event.localPos(),axis=axis,count=self.owner.index.maximum()+1,height=size[1])
            self.view.navigation.stop();self.view._interacting()
        elif kind==QtCore.QEvent.MouseMove and self._drag is not None:
            from weiview.contours.drawing_plane import drag_index
            delta=event.localPos()-self._drag['start'];d=self._drag
            self.owner.index.setValue(drag_index(d['index'],(delta.x(),delta.y()),d['axis'],d['count'],d['height']))
        elif kind==QtCore.QEvent.MouseButtonRelease and self._drag is not None:
            self._drag=None;self.view._settled()
        return True

    def close(self):
        if self.closed:return
        if self._enabled:self.set_enabled(False)
        self.closed=True
        self.owner.canvas.scene_.changed.disconnect(self.sync)
        self.host.time_slider.valueChanged.disconnect(self.sync)
        self.view.channelsChanged.disconnect(self.display_changed)
        theme_events().changed.disconnect(self._theme)
        self._rgb=None
