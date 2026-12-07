"""Select physical spot cross-sections and edit individual scene spot IDs."""
from copy import deepcopy
import numpy as np
from PyQt5 import QtCore,QtGui,QtWidgets
from weiview.app.widgets import SliceCanvas, composite_slice, ParameterNumber
from weiview.spots.spot_edit import edit_spot, validate_radius, validate_spot_axes
from weiview.spots.spot_geometry import axes_for_spots, ellipsoid_section, distance_to_ellipsoid
from weiview.scene.object_ops import select_result
from weiview.preprocessing.image_processing_ui import ImageProcessWindow, _label


class SpotEditor(ImageProcessWindow):
    def __init__(self,host,obj,instance_id=None):
        super().__init__(host);self.host,self.obj=host,obj
        self.current_id=instance_id
        self.changed_coordinates=set();self.radius_changed=False;self.radius_z_changed=False
        self.ellipsoid='radii_xyz' in obj['result']
        self.spot_axes=axes_for_spots(obj['result']) if self.ellipsoid else None
        self._shell('斑点 · 选择、位置与尺寸',(1030,730))
        self.setWindowModality(QtCore.Qt.WindowModal)
        self.dataset=host.dataset;self.data_source=self.dataset.data
        self.frame,self.channel=obj['frame'],obj['channel'];self.unit=self.dataset.unit
        self.volume=self.dataset.volume(self.frame,self.channel);self.spacing=np.asarray(tuple(self.dataset.spacing),dtype=float)
        self._result_source=obj['result'];self._image_state=None;self._outline_state=None;self._outline_result=None
        layout=self.content
        self.source_description=_label('');layout.addWidget(self.source_description)
        split=QtWidgets.QSplitter();split.setMinimumSize(0,240);layout.addWidget(split,1)
        image=QtWidgets.QWidget();il=QtWidgets.QVBoxLayout(image);il.setContentsMargins(0,0,0,0)
        self.canvas=SliceCanvas('XY');il.addWidget(self.canvas,1)
        row=QtWidgets.QHBoxLayout();il.addLayout(row)
        self.plane=QtWidgets.QComboBox();self.plane.addItems(['XY','XZ','YZ']);row.addWidget(self.plane)
        self.slice=QtWidgets.QSlider(QtCore.Qt.Horizontal);row.addWidget(self.slice,1)
        self.index=QtWidgets.QSpinBox();row.addWidget(self.index)
        fit=QtWidgets.QPushButton('适合窗口');fit.clicked.connect(self.canvas.fit);row.addWidget(fit)
        split.addWidget(image)
        body=QtWidgets.QWidget();form=QtWidgets.QVBoxLayout(body)
        self.mode=QtWidgets.QComboBox();self.mode.addItems(['点击选择斑点','点击设置当前中心','点击添加斑点']);form.addWidget(self.mode)
        form.addWidget(QtWidgets.QLabel('当前实例 ID'))
        self.id_field=QtWidgets.QLineEdit();self.id_field.setValidator(QtGui.QRegularExpressionValidator(QtCore.QRegularExpression('[1-9][0-9]{0,19}'),self));form.addWidget(self.id_field)
        browse=QtWidgets.QHBoxLayout();form.addLayout(browse)
        for title,offset in [('上一个',-1),('下一个',1)]:
            button=QtWidgets.QPushButton(title);button.clicked.connect(lambda _,v=offset:self.browse(v));browse.addWidget(button)
        self.coordinates=[];fields=QtWidgets.QFormLayout();fields.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        for axis,maximum in zip('XYZ',(np.asarray(self.volume.shape)[::-1]-1)*self.spacing):
            field=ParameterNumber(0.);field.setToolTip(f'{axis} 物理坐标：0 至 {float(maximum)!r} {self.unit}；支持科学计数法')
            fields.addRow(axis,field);self.coordinates.append(field)
        self.radius=ParameterNumber(1.);self.radius.setToolTip('正的物理半径；支持科学计数法，平方和球体积须可表示。')
        self.radius_label=QtWidgets.QLabel('半径');fields.addRow(self.radius_label,self.radius)
        self.radius_z=ParameterNumber(1.);self.radius_z.setAccessibleName('Z 半径')
        self.radius_z.setToolTip('独立Z物理半径；改变XY半径不会自动改变Z半径。支持科学计数法。')
        self.radius_z_label=QtWidgets.QLabel('Z 半径');fields.addRow(self.radius_z_label,self.radius_z)
        self.radius_z_label.setVisible(self.ellipsoid);self.radius_z.setVisible(self.ellipsoid)
        form.addLayout(fields)
        self.draft_error=_label('');form.addWidget(self.draft_error)
        self.apply_button=QtWidgets.QPushButton('应用中心 / 半径');self.apply_button.setProperty('role','primary');self.apply_button.clicked.connect(self.apply);form.addWidget(self.apply_button)
        self.remove_button=QtWidgets.QPushButton('删除当前斑点');self.remove_button.clicked.connect(self.remove);form.addWidget(self.remove_button)
        undo=QtWidgets.QPushButton('撤销对象编辑');undo.clicked.connect(lambda:host.undo_object(obj));form.addWidget(undo)
        self.geometry_note=_label('');form.addWidget(self.geometry_note)
        form.addStretch()
        body.setMinimumWidth(0);image.setMinimumWidth(0)
        scroll=QtWidgets.QScrollArea();scroll.setWidgetResizable(True);scroll.setMinimumWidth(0);scroll.setWidget(body);split.addWidget(scroll);split.setSizes([750,280])
        footer=self.footer
        self.status=_label('');footer.addWidget(self.status,1)
        self.close_button=QtWidgets.QPushButton('关闭');self.close_button.clicked.connect(self.reject);footer.addWidget(self.close_button)
        self.path_item=None;self.selection_item=None
        self.plane.currentTextChanged.connect(self.change_plane)
        self.slice.valueChanged.connect(self.index.setValue);self.index.valueChanged.connect(self.slice.setValue)
        self.index.valueChanged.connect(self.refresh_image)
        self.id_field.editingFinished.connect(self.select_typed)
        self.canvas.clicked.connect(self.click)
        from weiview.spots.spot_size_wheel import SpotSizeWheel
        self._size_wheel=SpotSizeWheel(self.canvas.viewport(),self.adjust_add_radius,
            lambda:self.mode.currentIndex()==2 and self.ready())
        self.canvas.setToolTip('滚轮缩放；添加模式 Ctrl+滚轮调整新增斑点的物理半径，椭球独立Z半径保持。')
        for axis,field in enumerate(self.coordinates):
            field.textChanged.connect(lambda _,i=axis:self.coordinate_changed(i))
        self.radius.textChanged.connect(self.change_radius)
        self.radius_z.textChanged.connect(self.change_radius_z)
        self.change_plane();self.refresh()
        self._finish()

    def eventFilter(self,obj,event):
        if obj is self.id_field and event.type()==QtCore.QEvent.KeyPress and event.key() in (QtCore.Qt.Key_Return,QtCore.Qt.Key_Enter):
            self.select_typed();event.accept();return True
        return super().eventFilter(obj,event)

    def axes(self):return {'XY':(0,1,2),'XZ':(0,2,1),'YZ':(1,2,0)}[self.plane.currentText()]

    def change_plane(self,*_):
        normal=self.axes()[2];size=self.volume.shape[2-normal]
        for field in (self.index,self.slice):
            field.blockSignals(True);field.setRange(0,size-1);field.setValue(size//2);field.blockSignals(False)
        self.refresh_image(fit=True)

    def refresh(self):
        result=self.obj['result'];self._result_source=result;self.ids=[row['id'] for row in result['rows']]
        self.ellipsoid='radii_xyz' in result
        self.spot_axes=axes_for_spots(result) if self.ellipsoid else None
        self.radius_label.setText('XY 半径' if self.ellipsoid else '半径')
        self.radius_z_label.setVisible(self.ellipsoid);self.radius_z.setVisible(self.ellipsoid)
        shape='椭球' if self.ellipsoid else '球'
        self.source_description.setText(f'{self.obj["name"]} · T {self.frame+1} · 通道 {self.channel+1} · 单位 {self.unit}。\n选择{shape}与切片的截面；移动/调尺寸后点击应用。按{shape}内原始体素重新统计。')
        self.geometry_note.setText(f'黄色虚线为待应用{shape}。添加模式使用当前半径。\n手动编辑会清除该斑点原检测质量；其他斑点的拟合测量保持。\n最近两次提交可撤销；改数字后直接关闭会丢弃尚未应用的数值。')
        self.radius.setToolTip('独立XY物理半径；Z半径保持原值。支持科学计数法。' if self.ellipsoid else '正的物理半径；支持科学计数法，平方和球体积须可表示。')
        self.id_to_index={value:i for i,value in enumerate(self.ids)}
        if self.current_id not in self.id_to_index:self.current_id=self.ids[0] if self.ids else None
        self.select(self.current_id)

    def select(self,instance_id):
        if instance_id is not None and instance_id not in self.id_to_index:
            self.id_field.setText(str(self.current_id) if self.current_id is not None else '')
            self.status.setText('未找到该实例 ID');return
        self.current_id=instance_id;self.id_field.setText(str(instance_id) if instance_id is not None else '')
        self.changed_coordinates.clear();self.radius_changed=False;self.radius_z_changed=False
        self.apply_button.setEnabled(instance_id is not None);self.remove_button.setEnabled(instance_id is not None)
        if instance_id is not None:
            i=self.id_to_index[instance_id]
            for field,value in zip([*self.coordinates,self.radius],[*self.obj['result']['points'][i],self.obj['result']['radii'][i]]):
                field.blockSignals(True);field.setValue(float(value));field.blockSignals(False)
            z=self.spot_axes[i,2] if self.ellipsoid else self.obj['result']['radii'][i]
            self.radius_z.blockSignals(True);self.radius_z.setValue(float(z));self.radius_z.blockSignals(False)
            normal=self.axes()[2]
            self.index.setValue(int(round(self.obj['result']['points'][i,normal]/self.spacing[normal])))
        for field in (*self.coordinates,self.radius,self.radius_z):
            if not field.hasFocus():field.setCursorPosition(0)
        self.refresh_image()

    def select_typed(self):
        try:self.select(int(self.id_field.text()))
        except ValueError:
            self.id_field.setText(str(self.current_id) if self.current_id is not None else '')
            self.status.setText('请输入有效实例 ID')

    def coordinate_changed(self,axis):
        self.changed_coordinates.add(axis);self.highlight()

    def change_radius(self,*_):
        self.radius_changed=True;self.highlight()

    def change_radius_z(self,*_):
        self.radius_z_changed=True;self.highlight()

    def adjust_add_radius(self,factor):
        try:
            if self.ellipsoid:
                axes=self.draft_axes()
                value=float(validate_spot_axes(float(axes[0])*factor,axes[2])[0])
            else:value=validate_radius(self.draft_radius()*factor)
        except (ValueError,OverflowError) as error:
            self.draft_error.setText(str(error));return
        self.radius.setValue(value)

    def draft_point(self):
        index=getattr(self,'id_to_index',{}).get(self.current_id)
        try:
            point=(np.array([f.value() for f in self.coordinates]) if index is None else
                   np.asarray(self.obj['result']['points'][index],dtype=float).copy())
            for axis in self.changed_coordinates:point[axis]=self.coordinates[axis].value()
        except (ValueError,OverflowError):raise ValueError('请输入完整的有限物理坐标。') from None
        maximum=(np.asarray(self.volume.shape)[::-1]-1)*self.spacing
        if not np.isfinite(point).all() or np.any(point<0) or np.any(point>maximum):
            raise ValueError('坐标必须是原图范围内的有限物理值。')
        return point

    def draft_radius(self):
        if self.ellipsoid:return float(self.draft_axes()[0])
        index=getattr(self,'id_to_index',{}).get(self.current_id)
        return validate_radius(self.radius.text() if index is None or self.radius_changed else self.obj['result']['radii'][index])

    def draft_axes(self):
        if not self.ellipsoid:return np.repeat(self.draft_radius(),3)
        index=getattr(self,'id_to_index',{}).get(self.current_id)
        xy=self.radius.text() if index is None or self.radius_changed else self.obj['result']['radii'][index]
        z=self.radius_z.text() if index is None or self.radius_z_changed else self.spot_axes[index,2]
        return validate_spot_axes(xy,z)

    def validate_draft(self):
        try:self.draft_point();self.draft_radius()
        except (ValueError,OverflowError) as exc:
            self.draft_error.setText(str(exc));self.apply_button.setEnabled(False);return False
        self.draft_error.clear();self.apply_button.setEnabled(self.current_id is not None);return True

    def ready(self):
        if (self.host.busy or self.host.dataset is not self.dataset or self.dataset.data is not self.data_source
                or tuple(self.dataset.spacing)!=tuple(self.spacing) or self.dataset.unit!=self.unit
                or not any(o is self.obj for o in self.host.objects) or self.obj['result'] is not self._result_source
                or (self.obj['frame'],self.obj['channel'])!=(self.frame,self.channel)):
            self.draft_error.setText('来源、标定或对象已改变，或正在计算；请等待或重新打开编辑器。');return False
        return True

    def browse(self,offset):
        if not self.ids:return
        i=self.id_to_index.get(self.current_id,0);self.select(self.ids[(i+offset)%len(self.ids)])

    def refresh_image(self,*_,fit=False):
        a,b,normal=self.axes();selection=[slice(None)]*3;selection[2-normal]=self.index.value()
        state={**self.host.channels[self.channel],'visible':True,'opacity':1.}
        image_state=(self.plane.currentText(),self.index.value(),tuple(self.spacing),self.unit,state)
        if image_state!=self._image_state:
            rgb=composite_slice([self.volume[tuple(selection)]],[state])
            self.canvas.set_image(rgb,(self.spacing[a],self.spacing[b]),(-10,-10),self.unit,fit)
            self._image_state=deepcopy(image_state)
        elif fit:self.canvas.fit()
        for line in self.canvas.crosshair:line.hide()
        points=self.obj['result']['points'];radii=self.obj['result']['radii']
        outline_state=(self.plane.currentText(),self.index.value(),tuple(self.spacing),tuple(self.obj['color']))
        if self._outline_result is not self.obj['result'] or self._outline_state!=outline_state:
            depth=np.abs(points[:,normal]-self.index.value()*self.spacing[normal])
            if self.ellipsoid:
                self.visible=np.flatnonzero(depth<=self.spot_axes[:,normal])
                normal_radius=self.spot_axes[self.visible,normal]
                fraction=np.zeros(len(self.visible));np.divide(depth[self.visible],normal_radius,out=fraction,where=normal_radius>0)
                self.cross_axes=self.spot_axes[self.visible][:,[a,b]]*np.sqrt(np.maximum(0,1-fraction**2))[:,None]
                self.cross_radii=self.cross_axes[:,0]
            else:
                self.visible=np.flatnonzero(depth<=radii)
                self.cross_radii=np.sqrt(np.maximum(0,radii[self.visible]**2-depth[self.visible]**2))
                self.cross_axes=np.repeat(self.cross_radii[:,None],2,axis=1)
            path=QtGui.QPainterPath()
            for i,half in zip(self.visible,self.cross_axes):
                x,y=points[i,[a,b]]+self.spacing[[a,b]]*.5
                path.addEllipse(QtCore.QPointF(float(x),float(y)),float(half[0]),float(half[1]))
            pen=QtGui.QPen(QtGui.QColor.fromRgbF(*self.obj['color']),0)
            if self.path_item is None:self.path_item=self.canvas.scene_.addPath(path,pen)
            else:self.path_item.setPath(path);self.path_item.setPen(pen)
            self._outline_result=self.obj['result'];self._outline_state=outline_state
        self.highlight()

    def highlight(self,*_):
        if self.selection_item is not None:self.canvas.scene_.removeItem(self.selection_item);self.selection_item=None
        if self.validate_draft() and self.current_id is not None:
            a,b,normal=self.axes();point=self.draft_point()
            if self.ellipsoid:
                section=ellipsoid_section(point,self.draft_axes(),normal,self.index.value()*self.spacing[normal])
                half=section[1] if section is not None else None
            else:
                radius=self.draft_radius();depth=abs(point[normal]-self.index.value()*self.spacing[normal])
                half=np.repeat(float(np.sqrt(max(0,radius**2-depth**2))),2) if depth<=radius else None
            if half is not None:
                x,y=point[[a,b]]+self.spacing[[a,b]]*.5
                pen=QtGui.QPen(QtGui.QColor('#fff0a6'),2,QtCore.Qt.DashLine);pen.setCosmetic(True)
                self.selection_item=self.canvas.scene_.addEllipse(x-half[0],y-half[1],2*half[0],2*half[1],pen)
        self.status.setText(f'当前 ID {self.current_id if self.current_id is not None else "无"} · 当前切面 {len(self.visible)} / 全部 {len(self.obj["result"]["rows"])} 个斑点')

    def click(self,x,y):
        if not self.ready():return
        a,b,normal=self.axes();point=np.zeros(3)
        maximum=(np.asarray(self.volume.shape)[::-1]-1)*self.spacing
        point[a]=np.clip((x-.5)*self.spacing[a],0,maximum[a]);point[b]=np.clip((y-.5)*self.spacing[b],0,maximum[b])
        point[normal]=self.index.value()*self.spacing[normal]
        mode=self.mode.currentIndex()
        if mode==0:
            if not len(self.visible):return
            distances=np.linalg.norm(self.obj['result']['points'][self.visible][:,[a,b]]-point[[a,b]],axis=1)
            tolerance=6/max(self.canvas.transform().m11(),1e-12)
            if self.ellipsoid:
                offset=self.obj['result']['points'][self.visible][:,[a,b]]-point[[a,b]]
                candidates=np.flatnonzero(np.all(np.abs(offset)<=self.cross_axes+tolerance,axis=1))
                half=self.cross_axes[candidates];delta=offset[candidates]
                # The expanded box is only a broad phase. Embed the section
                # in its symmetry plane to reuse the exact Euclidean owner.
                distance=np.hypot.reduce(delta-np.clip(delta,-half,half),axis=1)
                positive=np.all(half>0,axis=1)
                if np.any(positive):
                    local=delta[positive];r=half[positive]
                    points3=np.column_stack((local[:,0],np.zeros(len(local)),local[:,1]))
                    axes3=np.column_stack((r[:,0],r[:,0],r[:,1]))
                    distance[positive]=distance_to_ellipsoid(points3,np.zeros(3),axes3)
                eligible=candidates[distance<=tolerance]
            else:eligible=np.flatnonzero(distances<=self.cross_radii+tolerance)
            if len(eligible):self.select(self.ids[int(self.visible[eligible[np.argmin(distances[eligible])]])])
        elif mode==1:
            if self.current_id is None:return
            for field,value in zip(self.coordinates,point):field.setValue(float(value))
        else:
            try:radius=self.draft_radius()
            except (ValueError,OverflowError) as exc:self.draft_error.setText(str(exc));return
            self.commit(None,point,radius)

    def commit(self,instance_id,point,radius):
        if not self.ready():return
        result=self.obj['result'];spacing=tuple(self.spacing)
        geometry=dict(point=point,radius=radius)
        if self.ellipsoid:geometry['radius_z']=float(self.draft_axes()[2])
        if instance_id is None and max(self.ids,default=0)>=2**64-1:
            self.draft_error.setText('uint64 斑点 ID 已用尽，不能追加新斑点。');return
        new_id=int(max(self.ids,default=0))+1 if instance_id is None else instance_id
        def done():self.select(new_id)
        if not self.host.run_object_operation(self.obj,'编辑斑点位置 / 尺寸',
            lambda:edit_spot(result,self.volume,spacing,instance_id,**geometry),
            {'manual_spot_edit':True},on_done=done):
            self.draft_error.setText('当前任务尚未结束，稍后可重试。')

    def apply(self):
        if self.current_id is not None and self.ready() and self.validate_draft():self.commit(self.current_id,self.draft_point(),self.draft_radius())

    def remove(self):
        if self.current_id is None or not self.ready():return
        result=self.obj['result'];instance_id=self.current_id
        if not self.host.run_object_operation(self.obj,'删除斑点',lambda:select_result(result,[instance_id],keep=False)):
            self.draft_error.setText('当前任务尚未结束，稍后可重试。')

    def reject(self):
        if not self.host.busy:super().reject()

    def closeEvent(self,event):
        if self.host.busy:event.ignore()
        else:super().closeEvent(event)
