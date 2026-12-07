"""Coalesced image-contour previews; Qt scene and label publication stay on GUI."""
from copy import deepcopy
from threading import Event
import math
import numpy as np
from PyQt5 import QtCore,QtGui,QtWidgets
from weiview.app.widgets import Job, NoWheelEdits, ParameterNumber, note
from weiview.app.theme import TOKENS, theme_events

IMAGE_STYLES=('isoline','wand2d')


class ContourImageControls(QtWidgets.QWidget):
    changed=QtCore.pyqtSignal()
    heightChanged=QtCore.pyqtSignal()

    def __init__(self,parent=None):
        super().__init__(parent);layout=QtWidgets.QVBoxLayout(self);layout.setContentsMargins(0,0,0,0)
        self.setSizePolicy(QtWidgets.QSizePolicy.Preferred,QtWidgets.QSizePolicy.Minimum)
        form_body=QtWidgets.QWidget();form_body.setSizePolicy(QtWidgets.QSizePolicy.Preferred,QtWidgets.QSizePolicy.Fixed)
        form=QtWidgets.QFormLayout(form_body);form.setContentsMargins(0,0,0,0)
        form.setRowWrapPolicy(form.WrapLongRows);form.setSizeConstraint(QtWidgets.QLayout.SetMinimumSize)
        layout.addWidget(form_body)
        self.source=QtWidgets.QComboBox();self.source.setObjectName('contourImageSource')
        self.source.addItem('当前绑定通道','current');self.source.addItem('全部可见通道','visible')
        self.source.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.source.setMinimumContentsLength(0);self.source.setMinimumWidth(0)
        self.source.setAccessibleName('图像来源')
        self.source.setToolTip('指定通道使用原始强度；全部可见通道使用当前显示RGB的最大分量（0–255），不混合原始强度单位。统计通道仍为对象绑定通道。')
        form.addRow('图像来源',self.source)
        self.density=QtWidgets.QSpinBox();self.density.setRange(1,100);self.density.setValue(100);self.density.setKeyboardTracking(False)
        self.tolerance=ParameterNumber(10);self.tolerance_label=QtWidgets.QLabel('容差 · %')
        form.addRow('顶点密度 · %',self.density);form.addRow(self.tolerance_label,self.tolerance)
        self.holes=QtWidgets.QCheckBox('检测并保留孔洞');layout.addWidget(self.holes)
        self.intensity=note('当前帧/通道的原始强度');layout.addWidget(self.intensity)
        self.status=note('悬停预览；单击固定种子，检查后加入草稿。');layout.addWidget(self.status)
        for field in (self.intensity,self.status):field.setTextFormat(QtCore.Qt.PlainText)
        self.use_button=QtWidgets.QPushButton('加入轮廓草稿');self.use_button.setProperty('role','primary')
        self.cancel_button=QtWidgets.QPushButton('取消轮廓 / 解除固定')
        for button in (self.use_button,self.cancel_button):button.setAutoDefault(False);button.setDefault(False);layout.addWidget(button)
        self.use_button.setEnabled(False);self.cancel_button.setEnabled(False)
        self.density.valueChanged.connect(lambda *_:self.changed.emit());self.tolerance.textChanged.connect(lambda *_:self.changed.emit())
        self.holes.toggled.connect(lambda *_:self.changed.emit());self._wheel=NoWheelEdits(self)
        self._density_label=form.labelForField(self.density)
        self.source.currentIndexChanged.connect(lambda *_:self.changed.emit())
        for field in self.findChildren(QtWidgets.QWidget):
            field.installEventFilter(self)
            if isinstance(field,(QtWidgets.QAbstractSpinBox,QtWidgets.QLineEdit,QtWidgets.QComboBox)):field.installEventFilter(self._wheel)

    def event(self,event):
        result=super().event(event)
        if event.type() in (QtCore.QEvent.LayoutRequest,QtCore.QEvent.Resize,QtCore.QEvent.Show):
            layout=self.layout()
            if layout is not None:
                # Wrapped preview metadata must grow the scrolling inspector,
                # rather than compressing fixed-height form rows into siblings.
                height=max(layout.minimumSize().height(),layout.totalHeightForWidth(max(1,self.width())))
                if self.minimumHeight()!=height:
                    self.setMinimumHeight(height);self.heightChanged.emit()
        return result

    def set_channels(self,names,current):
        blocker=QtCore.QSignalBlocker(self.source)
        self.source.clear();self.source.addItem(f'当前绑定通道 · {current+1}','current')
        for index,name in enumerate(names):self.source.addItem(f'{index+1} · {name}',index)
        self.source.addItem('全部可见通道','visible')
        del blocker

    def set_style(self,style):
        active=style in IMAGE_STYLES
        for field in (self.density,self._density_label,self.holes,self.intensity,self.status,self.use_button,self.cancel_button):field.setVisible(active)
        for field in (self.tolerance_label,self.tolerance):field.setVisible(style=='wand2d')

    def parameters(self,style):
        self.density.interpretText();tolerance=0.
        if style=='wand2d':
            try:tolerance=self.tolerance.value()
            except ValueError:raise ValueError('请输入0–100之间的有限容差。') from None
            if not math.isfinite(tolerance) or not 0<=tolerance<=100:raise ValueError('容差必须为0–100之间的有限数值。')
        return dict(method='isoline' if style=='isoline' else 'wand',tolerance=tolerance,
                    density=self.density.value(),detect_holes=self.holes.isChecked())

    def eventFilter(self,obj,event):
        if event.type()==QtCore.QEvent.KeyPress and event.key() in (QtCore.Qt.Key_Return,QtCore.Qt.Key_Enter):
            if isinstance(obj,QtWidgets.QAbstractSpinBox):obj.interpretText()
            return True
        return False


def _path(contours,spacing,cancel):
    """Build a worker-local value; never access a widget or shared painter."""
    path=QtGui.QPainterPath();path.setFillRule(QtCore.Qt.OddEvenFill)
    for points in contours:
        for index,(x,y) in enumerate((points+.5)*spacing):
            if index%256==0 and cancel.is_set():raise InterruptedError()
            if index:path.lineTo(x,y)
            else:path.moveTo(x,y)
        path.closeSubpath()
    return path


class ImageContourController(QtCore.QObject):
    def __init__(self,owner,controls):
        super().__init__(owner);self.owner=owner;self.controls=controls
        self.result=None;self.pinned=None;self.preview_item=None;self.operations=[]
        self._closed=False;self._active=None;self._wanted=None;self._requested_key=None;self._ready_key=None
        self._revision=0;self._prepared=None;self._range=None;self._style=None
        self._background=None;self._result_source=None
        self.timer=QtCore.QTimer(self);self.timer.setSingleShot(True);self.timer.timeout.connect(self._drain)
        controls.use_button.clicked.connect(self.use);controls.cancel_button.clicked.connect(self.invalidate)
        owner.canvas.imageContourHovered.connect(self.hover);owner.canvas.imageContourClicked.connect(self.pin)
        owner.canvas.imageContourCancelled.connect(self.invalidate)
        owner.instance.textChanged.connect(self.invalidate);owner.protect.toggled.connect(self.invalidate)
        controls.source.currentIndexChanged.connect(self.source_changed)
        theme_events().changed.connect(self._theme)

    @property
    def busy(self):return self._active is not None

    @property
    def idle(self):return self._active is None and self._wanted is None and not self.timer.isActive()

    def image_mode(self):return self.owner.mode.currentData()=='contour' and self.owner.contour_drawing.style.currentData() in IMAGE_STYLES

    def _channel_source(self):
        mode=self.controls.source.currentData()
        if mode=='visible':
            if not any(state.get('visible',True) for state in self.owner.host.channels):
                raise ValueError('没有可见通道；请先显示需要的通道。')
            from weiview.rendering.display_composite import visible_configuration
            return dict(mode='visible',intensity_basis='display_rgb_max_uint8',**visible_configuration(self.owner.host.channels))
        channel=self.owner.channel if mode=='current' else mode
        if type(channel) is not int or not 0<=channel<self.owner.dataset.n_channels:raise ValueError('请选择有效来源通道。')
        return dict(mode='channel',channels=[channel],intensity_basis='raw')

    def _base_key(self):
        source=self._channel_source()
        states=tuple((s['low'],s['high'],s['gamma'],s['opacity'],tuple(s['color'])) for s in source.get('display',[]))
        return (id(self.owner.data_source),self.owner.frame,source['mode'],tuple(source['channels']),states,
            self.owner.source_spacing,self.owner.source_unit)

    def _volume(self,channel):
        return self.owner.volume if channel==self.owner.channel else self.owner.dataset.volume(self.owner.frame,channel)

    def _source_arrays(self,source,selection):
        arrays=[None]*len(self.owner.host.channels)
        for channel in source['channels']:arrays[channel]=self._volume(channel)[selection]
        return arrays

    @staticmethod
    def _background_payload(source,states,arrays,cancel=None):
        if source['mode']=='visible':
            from weiview.rendering.display_composite import visible_source
            payload=visible_source(arrays,states,cancel=cancel)
            return payload['rgb'],payload['intensity']
        from weiview.app.widgets import composite_slice
        channel=source['channels'][0];state=dict(states[channel],visible=True,opacity=1.)
        return composite_slice([arrays[channel]],[state]),None

    def source_background(self):
        source=self._channel_source();key=self._source_key()
        if source['mode']=='visible' and self._background is not None and self._background[0]==key:
            return self._background[1]
        rgb,intensity=self._background_payload(source,deepcopy(self.owner.host.channels),self._source_arrays(source,self.owner.selection()))
        self._background=(key,rgb,intensity)
        return rgb

    def source_changed(self,*_):
        self.invalidate(release_source=True)
        self.controls.set_style(self.owner.contour_drawing.style.currentData())
        if self.owner.mode.currentData()=='contour':self.owner.refresh_image()

    def _source_key(self):return (*self._base_key(),self.owner.plane.currentText(),self.owner.index.value())

    def _context(self):return (*self._source_key(),self.owner._generation,self.owner.target_id(),self.owner.protect.isChecked())

    def _theme(self,*_):
        if self.preview_item is not None:self.preview_item.setPen(QtGui.QPen(QtGui.QColor(TOKENS['science_interaction']),0))

    def update_controls(self):
        if self._closed:return
        o=self.owner;valid=not o.host.busy and not o.running and o.source_valid()
        try:matching=self._ready_key is not None and self._ready_key[0]==self._context()
        except ValueError:matching=False
        self.controls.use_button.setEnabled(valid and self.pinned is not None and self.result is not None and matching)
        self.controls.cancel_button.setEnabled(self.pinned is not None or self.result is not None or self.busy or self._wanted is not None)
        o.canvas.image_contour_active=self.image_mode() and (self.pinned is not None or self.result is not None or self.busy or self._wanted is not None)
        if hasattr(o,'apply_button'):
            board=getattr(o,'contour_board',None)
            o.apply_button.setEnabled(valid and o._has_apply_changes() and self.pinned is None and o._autofit_pending is None and not (board and board.records))

    def invalidate(self,*_,release_source=False,keep_preparation=False):
        self._revision+=1;self.timer.stop();self._wanted=None;self._requested_key=None;self._ready_key=None
        self.result=None;self.pinned=None
        self._result_source=None
        if self._active is not None and not (keep_preparation and self._active['phase']=='prepare'):self._active['cancel'].set()
        if release_source:self._prepared=None
        if self.preview_item is not None:self.preview_item.hide()
        self.controls.status.setText('悬停预览；单击固定种子，检查后加入草稿。')
        self.controls.intensity.setText('全部可见通道 · 显示亮度0–255' if self.controls.source.currentData()=='visible' else '所选帧/通道的原始强度')
        if not self._closed:self.update_controls()

    def close(self):
        self.invalidate(release_source=True);self._closed=True;self._active=None;self._range=None;self._background=None

    def parameters_changed(self):
        style=self.owner.contour_drawing.style.currentData();seed=self.pinned
        if style!=self._style or not self.image_mode():self.invalidate();seed=None
        self._style=style
        if not self.image_mode():return
        try:
            if self._background is None or self._background[0]!=self._source_key():
                self.owner.refresh_image();seed=None
        except ValueError as exc:
            self.invalidate(release_source=True);self.controls.status.setText(str(exc));self.update_controls();return
        self.result=None;self._ready_key=None;self._requested_key=None
        if self.preview_item is not None:self.preview_item.hide()
        if seed is not None:self._request(seed,pin=True,pixel=True)
        elif self.owner.canvas.hover_point is not None:self._request(self.owner.canvas.hover_point)
        self.update_controls()

    def hover(self,point):
        if self.pinned is not None:return
        if point is None:self.invalidate(keep_preparation=True);return
        self._request(point)

    def pin(self,point):self._request(point,pin=True)

    def _request(self,point,*,pin=False,pixel=False):
        if self._closed or not self.image_mode() or not self.owner._ready():return
        try:
            seed=tuple(map(int,point)) if pixel else tuple(int(math.floor(v+.5)) for v in point)
            shape=self.owner.labels[self.owner.selection()].shape
            if not (0<=seed[0]<shape[1] and 0<=seed[1]<shape[0]):return
            params=self.controls.parameters(self.owner.contour_drawing.style.currentData())
            context=self._context();key=(context,tuple(params.items()),seed)
        except ValueError as exc:
            self.result=None;self._ready_key=None;self._revision+=1;self._wanted=None
            if self._active is not None and self._active['phase']=='preview':self._active['cancel'].set()
            self.controls.status.setText(str(exc));self.update_controls();return
        self._style=self.owner.contour_drawing.style.currentData()
        if pin:self.pinned=seed
        if key==self._requested_key and (self.result is not None or self._wanted is not None or self.busy):
            if self.result is not None:self._result_hint()
            self.update_controls();return
        self._revision+=1;self._requested_key=key;self._ready_key=None;self.result=None
        if self.preview_item is not None:self.preview_item.hide()
        self._wanted=dict(seed=seed,parameters=params,context=context,key=key,revision=self._revision,source_key=self._source_key(),
            source=self._channel_source(),display=deepcopy(self.owner.host.channels))
        if self._active is not None and self._active['phase']=='preview':self._active['cancel'].set()
        self.controls.status.setText('种子已固定，正在计算；Esc可取消。' if self.pinned is not None else '正在预览当前切片轮廓…')
        self._schedule();self.update_controls()

    def _schedule(self):
        if not self._closed and self._active is None and self._wanted is not None and not self.timer.isActive():self.timer.start(80)

    def _drain(self):
        if self._closed or self._active is not None or self._wanted is None:return
        request=self._wanted
        try:valid=self.owner.source_valid() and request['context']==self._context() and self.image_mode()
        except ValueError:valid=False
        if not valid:self.invalidate();return
        event=Event();source_key=request['source_key'];base_key=self._base_key()
        if self._prepared is None or self._prepared[0]!=source_key:
            source=request['source'];selection=self.owner.selection();cached_range=self._range[1] if self._range and self._range[0]==base_key else None
            volume=self._volume(source['channels'][0]) if source['mode']=='channel' else None
            background=self._background if self._background and self._background[0]==source_key else None
            arrays=self._source_arrays(source,selection) if background is None else None
            def work():
                from weiview.contours.contour_image import volume_range, PreparedContourImage
                if source['mode']=='visible':
                    rgb,intensity=background[1:] if background else self._background_payload(source,request['display'],arrays,event.is_set)
                    limits=(0,255);image=intensity
                else:
                    limits=cached_range if cached_range is not None else volume_range(volume,cancel=event.is_set)
                    image=volume[selection];intensity=None
                    rgb=background[1] if background else self._background_payload(source,request['display'],arrays)[0]
                return dict(prepared=PreparedContourImage(image,intensity_range=limits,cancel=event.is_set),limits=limits,rgb=rgb,intensity=intensity)
            phase='prepare'
        else:
            prepared=self._prepared[1];params=request['parameters'];seed=request['seed'];spacing=self.owner.canvas.pixel_spacing
            intensity=self._prepared[2]
            def work():
                if intensity is not None and intensity[seed[1],seed[0]]==0:raise ValueError('请在可见信号上选择种子；当前显示亮度为0。')
                result=prepared.preview(seed,**params,cancel=event.is_set)
                return dict(result=result,path=_path(result['contours'],spacing,event))
            phase='preview';self._wanted=None
        def calculate():
            try:return work()
            except InterruptedError:return dict(cancelled=True)
            except ValueError as exc:return dict(error=str(exc))
        job=Job(calculate);self._active=dict(job=job,cancel=event,phase=phase,request=request,source_key=source_key,base_key=base_key)
        job.signals.result.connect(self._accept);job.signals.error.connect(self._error);job.signals.finished.connect(self._finished)
        QtCore.QThreadPool.globalInstance().start(job);self.update_controls()

    def _accept(self,payload):
        if self._closed or self._active is None:return
        active=self._active
        if payload.get('cancelled') or active['cancel'].is_set():return
        if 'error' in payload:
            self._wanted=None;self.controls.status.setText(payload['error']);return
        if not self.owner.source_valid():self.invalidate();return
        if active['phase']=='prepare':
            try:base_key=self._base_key();source_key=self._source_key()
            except ValueError as exc:self.invalidate();self.controls.status.setText(str(exc));return
            if active['request']['source']['mode']=='channel' and active['base_key']==base_key:
                self._range=(active['base_key'],payload['limits'])
            if active['source_key']==source_key:
                self._prepared=(active['source_key'],payload['prepared'],payload['intensity'])
                self._background=(source_key,payload['rgb'],payload['intensity']);self.owner.background=payload['rgb'];self.owner.refresh_overlay()
            return
        request=active['request']
        try:valid=request['revision']==self._revision and request['context']==self._context()
        except ValueError:valid=False
        if not valid:return
        self.result=payload['result'];self._ready_key=request['key'];self._result_source=deepcopy(request['source'])
        if self.preview_item is None:
            self.preview_item=self.owner.canvas.scene_.addPath(payload['path'],QtGui.QPen(QtGui.QColor(TOKENS['science_interaction']),0));self.preview_item.setZValue(21)
        else:self.preview_item.setPath(payload['path'])
        self.preview_item.show();r=self.result
        source=request['source']
        title=('可见通道 '+','.join(str(c+1) for c in source['channels'])+' · 显示亮度（0–255）') if source['mode']=='visible' else f'通道 {source["channels"][0]+1} · 原始强度'
        self.controls.intensity.setText(f'{title} {r["seed_intensity"]} · T {self.owner.frame+1}\n范围 {r["low"]} – {r["high"]}')
        self._result_hint()

    def _result_hint(self):
        r=self.result
        self.controls.status.setText(f'{len(r["contours"])} 条轮廓 · {r["pixel_count"]} 像素；'+('检查后点击“加入轮廓草稿”。' if self.pinned is not None else '单击固定种子，可继续调整参数。'))

    def _error(self,message):
        if not self._closed:
            self._wanted=None;self.controls.status.setText('轮廓预览失败：'+message.strip().splitlines()[-1])

    def _finished(self):
        if self._closed:return
        self._active=None;self.update_controls();self._schedule()

    def use(self):
        if self._closed or self.pinned is None or self.result is None or not self.owner._ready():return
        try:
            params=self.controls.parameters(self.owner.contour_drawing.style.currentData());context=self._context()
        except ValueError:self.parameters_changed();return
        if self._ready_key!=(context,tuple(params.items()),self.pinned):self.parameters_changed();return
        o=self.owner
        if o.contour_board.capture_enabled():
            source={key:deepcopy(self.result[key]) for key in ('seed','seed_intensity','low','high','method','tolerance','density','detect_holes','source_pixel_count','pixel_count','n_vertices')}
            source.update(frame=o.frame,channel=o.channel,unit=o.source_unit)
            if self.controls.source.currentData()!='current':source['channel_source']=deepcopy(self._result_source)
            o.contour_board.add_loops(self.result['contours'],source=source)
            self.invalidate();return
        selection=o.selection();before=o.labels[selection].copy();after=before.copy();target=o.target_id();mask=self.result['mask']
        allowed=mask & ((before==0)|(before==target)) if o.protect.isChecked() else mask
        after[allowed]=target
        if np.array_equal(before,after):self.invalidate();o.status.setText('该轮廓未新增标签体素。');return
        record={key:deepcopy(self.result[key]) for key in ('seed','seed_intensity','low','high','method','tolerance','density','detect_holes','source_pixel_count','pixel_count','n_vertices')}
        record.update(frame=o.frame,channel=o.channel,plane=o.plane.currentText(),slice=o.index.value(),label_id=target,unit=o.source_unit)
        if self.controls.source.currentData()!='current':record['channel_source']=deepcopy(self._result_source)
        o.labels[selection]=after;o.record(selection,before);o.maximum=max(o.maximum,target)
        record['_step']=o.changes;self.operations.append(record);self.invalidate();o.refresh_overlay()

    def trim_operations(self):self.operations[:]=[r for r in self.operations if r['_step']<=self.owner.changes]

    def saved_operations(self):return [{k:deepcopy(v) for k,v in r.items() if k!='_step'} for r in self.operations]
