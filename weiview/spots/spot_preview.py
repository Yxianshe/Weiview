"""Full-resolution spot candidates with cached, inclusive quality filtering."""
import time
import numpy as np
from PyQt5 import QtCore,QtGui,QtWidgets
from weiview.analysis import analysis
from weiview.app.theme import TOKENS, theme_events
from weiview.spots.spot_geometry import axes_for_spots, ellipsoid_section
from weiview.app.widgets import Histogram, Job, SliceCanvas, composite_slice, heading, note, spin, ParameterNumber, NoWheelEdits


from weiview.analysis.analysis_dispatch import spot_arguments, quality_bounds

Z_MODEL_TIP='开启时按 XY/Z 估计尺寸检测、拟合和测量轴对齐椭球；关闭保留原球体行为。这是几何模型，不是实测 PSF 反卷积。'
Z_DIAMETER_TIP='物理单位；0 使用 XY 直径。关闭 Z 椭球模型时仅影响 Z 向检测平滑；开启时也决定椭球 Z/XY 轴比例。'


def spot_fit_choices(ellipsoid):
    return [('nominal','指定 XY/Z 直径' if ellipsoid else '名义直径（不拟合）'),
            ('volume','区域体积 → 等效椭球' if ellipsoid else '区域体积 → 等效球'),
            ('border','区域边界 → 内切椭球' if ellipsoid else '区域边界 → 内切球')]


class QualityLimit(QtWidgets.QDoubleSpinBox):
    def __init__(self,value,upper=False):
        self.unlimited=1e12 if upper else -1e12
        super().__init__();self.setRange(-1e12,1e12);self.setDecimals(6)
        self.setKeyboardTracking(False);self.setValue(value)

    def textFromValue(self,value):
        return '不限' if value==self.unlimited else super().textFromValue(value)

    def valueFromText(self,text):
        return self.unlimited if text.strip()=='不限' else super().valueFromText(text)

    def validate(self,text,position):
        if '不限'.startswith(text.strip()):
            return (QtGui.QValidator.Acceptable if text.strip()=='不限' else QtGui.QValidator.Intermediate),text,position
        return super().validate(text,position)


class QualityHistogram(Histogram):
    """Reuse range gestures, with no brightness curve or Gamma editing."""
    def __init__(self):
        super().__init__();self.setAccessibleName('斑点质量分布与筛选区间')

    def _hit_test(self,pos):
        rect=self._plot_rect()
        if not rect.top()-6<=pos.y()<=rect.bottom()+24:return None
        distance,target=min((abs(pos.x()-self._x(self.low)),'low'),(abs(pos.x()-self._x(self.high)),'high'))
        return target if distance<=9 else None

    def _bounds(self):return float(self.edges[0]),float(self.edges[-1])

    def _x(self,value):return super()._x(float(np.clip(value,self.edges[0],self.edges[-1])))

    def _set_hint(self,target):
        self.setToolTip('拖动左右端点筛选质量区间；双击恢复全部候选。')
        self.setCursor(QtCore.Qt.SizeHorCursor if target else QtCore.Qt.ArrowCursor)

    def paintEvent(self,event):
        p=QtGui.QPainter(self);p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.fillRect(self.rect(),QtGui.QColor(TOKENS['panel']));rect=self._plot_rect()
        p.setPen(QtGui.QColor(TOKENS['border']));p.setBrush(QtGui.QColor(TOKENS['shell']));p.drawRoundedRect(rect,4,4)
        maximum=float(np.max(self.counts,initial=0))
        if maximum:
            fill=QtGui.QColor(self.color);fill.setAlpha(135)
            p.setPen(QtCore.Qt.NoPen);p.setBrush(fill)
            for i,count in enumerate(self.counts):
                x1,x2=self._x(self.edges[i]),self._x(self.edges[i+1]);height=float(count)/maximum*rect.height()
                p.drawRect(QtCore.QRectF(x1,rect.bottom()-height,x2-x1,height))
        shade=QtGui.QColor(TOKENS['panel']);shade.setAlpha(180)
        p.setPen(QtCore.Qt.NoPen);p.setBrush(shade)
        p.drawRect(QtCore.QRectF(rect.left(),rect.top(),self._x(self.low)-rect.left(),rect.height()))
        p.drawRect(QtCore.QRectF(self._x(self.high),rect.top(),rect.right()-self._x(self.high),rect.height()))
        for value in (self.low,self.high):
            x=self._x(value);p.setPen(QtGui.QPen(QtGui.QColor(TOKENS['science_interaction']),1.5))
            p.drawLine(QtCore.QPointF(x,rect.top()),QtCore.QPointF(x,rect.bottom()+5))
            p.setBrush(QtGui.QColor(TOKENS['science_interaction']));p.drawEllipse(QtCore.QPointF(x,rect.bottom()+8),4,4)
        p.setPen(QtGui.QColor(TOKENS['muted']));p.drawText(14,18,'Quality · log(1 + count)')
        lower,upper=self._bounds();labels=QtCore.QRectF(rect.left(),rect.bottom()+15,rect.width(),20)
        p.drawText(labels,QtCore.Qt.AlignLeft,f'{lower:.4g}');p.drawText(labels,QtCore.Qt.AlignRight,f'{upper:.4g}')
        p.end()


class SpotPreview(QtWidgets.QDialog):
    def __init__(self,host):
        super().__init__(host);self.host=host
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self.setWindowTitle('斑点预览 · 检测与质量筛选');self.resize(1010,760);self.setMinimumSize(600,480)
        self.result=None;self.request_key=None;self.cache_key=None;self.payload=None
        self.prepared_response=None;self.preparation_key=None
        self._image_key=None
        self.running=False;self.closed=False;self.job=None;self.selected_ids=[];self.visible_count=0
        self.timer=QtCore.QTimer(self);self.timer.setSingleShot(True);self.timer.timeout.connect(self.start_request)
        outer=QtWidgets.QVBoxLayout(self);outer.setSpacing(8)
        body=QtWidgets.QWidget();layout=QtWidgets.QVBoxLayout(body);layout.setContentsMargins(0,0,0,0);layout.setSpacing(8)
        self.scroll=QtWidgets.QScrollArea();self.scroll.setWidgetResizable(True);self.scroll.setFrameShape(QtWidgets.QFrame.NoFrame);self.scroll.setMinimumSize(0,0);self.scroll.setWidget(body);outer.addWidget(self.scroll,1)
        layout.addWidget(heading('斑点 · 候选预览与质量区间'))
        self.context=note('');layout.addWidget(self.context)
        row=QtWidgets.QHBoxLayout()
        self.plane=QtWidgets.QComboBox();self.plane.addItems(['XY','XZ','YZ']);row.addWidget(self.plane)
        self.index=QtWidgets.QSpinBox();self.index.setPrefix('层 ');row.addWidget(self.index)
        self.mode=QtWidgets.QComboBox();self.mode.addItems(['原图 + 斑点截面','仅原图','仅斑点截面']);row.addWidget(self.mode)
        row.addStretch();fit=QtWidgets.QPushButton('适应窗口');fit.clicked.connect(lambda:self.canvas.fit());row.addWidget(fit)
        layout.addLayout(row)
        fitting=QtWidgets.QHBoxLayout();self.fit_title=QtWidgets.QLabel('球径估计');fitting.addWidget(self.fit_title)
        self.fit_method=QtWidgets.QComboBox()
        for i in range(host.spot_fit_method.count()):self.fit_method.addItem(host.spot_fit_method.itemText(i),host.spot_fit_method.itemData(i))
        self.fit_method.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon);self.fit_method.setMinimumContentsLength(8);fitting.addWidget(self.fit_method,1)
        fitting.addWidget(QtWidgets.QLabel('区域阈值'))
        self.region_threshold=ParameterNumber(host.spot_region_threshold.value());self.region_threshold.setMinimumWidth(65);fitting.addWidget(self.region_threshold,1);layout.addLayout(fitting)
        self.ellipsoid=None;self.diameter_z=None
        if hasattr(host,'spot_ellipsoid'):
            model=QtWidgets.QHBoxLayout();self.ellipsoid=QtWidgets.QCheckBox('Z 椭球模型');self.ellipsoid.setToolTip(Z_MODEL_TIP);model.addWidget(self.ellipsoid)
            model.addWidget(QtWidgets.QLabel('Z 直径（0 使用 XY）'))
            self.diameter_z=ParameterNumber(host.spot_diameter_z.value());self.diameter_z.setMinimumWidth(65);self.diameter_z.setToolTip(Z_DIAMETER_TIP);model.addWidget(self.diameter_z,1);layout.addLayout(model)
        self.fit_error=note('');self.fit_error.setTextFormat(QtCore.Qt.PlainText);self.fit_error.hide();layout.addWidget(self.fit_error)
        self.canvas=SliceCanvas('XY');layout.addWidget(self.canvas,1)
        self.markers=self.canvas.scene_.addPath(QtGui.QPainterPath(),QtGui.QPen(QtGui.QColor(TOKENS['science_interaction']),0))
        self.markers.setZValue(5)
        theme_events().changed.connect(self.model_theme)
        self.slider=QtWidgets.QSlider(QtCore.Qt.Horizontal);self.slider.setToolTip('拖动或用方向键切换切片');layout.addWidget(self.slider)
        self.hist=QualityHistogram();layout.addWidget(self.hist)
        limits=QtWidgets.QHBoxLayout();limits.addWidget(QtWidgets.QLabel('质量 ≥'))
        self.low=QualityLimit(host.spot_quality_min.value());limits.addWidget(self.low)
        limits.addWidget(QtWidgets.QLabel('且 ≤'));self.high=QualityLimit(host.spot_quality_max.value(),upper=True);limits.addWidget(self.high)
        self.all_button=QtWidgets.QPushButton('全部候选');limits.addWidget(self.all_button);layout.addLayout(limits)
        self.status=note('准备候选…');layout.addWidget(self.status)
        layout.addWidget(note('质量为平滑/背景校正后的峰值响应，属于本实现的指标。拟合尺寸是模型近似；预览与创建都使用完整分辨率。'))
        footer=QtWidgets.QHBoxLayout();footer.addStretch()
        self.create_button=QtWidgets.QPushButton('按当前区间创建斑点');self.create_button.setProperty('role','primary')
        self.create_button.clicked.connect(self.create);footer.addWidget(self.create_button)
        close=QtWidgets.QPushButton('关闭');close.clicked.connect(self.reject);footer.addWidget(close);outer.addLayout(footer)
        self.fit_method.currentIndexChanged.connect(self.select_fit_method)
        self.region_threshold.textChanged.connect(self.fit_draft_changed);self.region_threshold.editingFinished.connect(self.commit_region_threshold)
        host.spot_fit_method.currentIndexChanged.connect(self.sync_fit_controls)
        host.spot_region_threshold.valueChanged.connect(self.sync_region_threshold)
        self._wheel_guard=NoWheelEdits(self)
        for control in (self.fit_method,self.region_threshold):control.installEventFilter(self._wheel_guard)
        if self.ellipsoid is not None:
            self.ellipsoid.toggled.connect(host.spot_ellipsoid.setChecked)
            host.spot_ellipsoid.toggled.connect(self.sync_model_controls);host.spot_ellipsoid.toggled.connect(self.schedule)
            host.spot_diameter_z.valueChanged.connect(self.sync_z_control)
            self.diameter_z.textChanged.connect(self.fit_draft_changed);self.diameter_z.editingFinished.connect(self.commit_diameter_z)
            self.diameter_z.installEventFilter(self._wheel_guard);self.diameter_z.installEventFilter(self)
            self.sync_model_controls(sync_z=True)
        self.region_threshold.installEventFilter(self);self.sync_fit_controls();self.reset_defaults()
        self.plane.currentTextChanged.connect(self.plane_changed)
        self.index.valueChanged.connect(self.slider.setValue);self.slider.valueChanged.connect(self.index.setValue)
        self.index.valueChanged.connect(self.refresh);self.mode.currentIndexChanged.connect(self.refresh)
        self.low.valueChanged.connect(host.spot_quality_min.setValue);self.high.valueChanged.connect(host.spot_quality_max.setValue)
        host.spot_quality_min.valueChanged.connect(self.quality_changed);host.spot_quality_max.valueChanged.connect(self.quality_changed)
        self.hist.rangeChanged.connect(self.histogram_changed)
        self.hist.autoRangeRequested.connect(self.select_all);self.all_button.clicked.connect(self.select_all)
        for name in ('diameter','spot_diameter_z','spot_background_sigma','spot_region_threshold','threshold'):
            getattr(host,name).valueChanged.connect(self.schedule)
        host.spot_fit_method.currentIndexChanged.connect(self.schedule)
        if hasattr(host,'auto_threshold'):host.auto_threshold.toggled.connect(self.schedule)
        host.channel_combo.currentIndexChanged.connect(self.schedule);host.kind_combo.currentIndexChanged.connect(self.schedule)
        host.crop_scope.toggled.connect(self.schedule)
        final_control=getattr(host,'creation_full_image_final',None)
        if final_control is not None:final_control.toggled.connect(self.refresh)
        for a,b in host.roi_fields:a.valueChanged.connect(self.schedule);b.valueChanged.connect(self.schedule)
        available=host.screen().availableGeometry()
        self.resize(min(1010,available.width()-32),min(760,available.height()-64))
        self.schedule()

    def reset_defaults(self):
        for button in self.findChildren(QtWidgets.QPushButton):button.setAutoDefault(False);button.setDefault(False)

    def showEvent(self,event):super().showEvent(event);self.reset_defaults()

    def keyPressEvent(self,event):
        if event.key() in (QtCore.Qt.Key_Return,QtCore.Qt.Key_Enter):event.accept();return
        super().keyPressEvent(event)

    def eventFilter(self,obj,event):
        if event.type()==QtCore.QEvent.KeyPress and event.key() in (QtCore.Qt.Key_Return,QtCore.Qt.Key_Enter):
            if obj is self.region_threshold:self.commit_region_threshold();event.accept();return True
            if self.diameter_z is not None and obj is self.diameter_z:self.commit_diameter_z();event.accept();return True
        return super().eventFilter(obj,event)

    def model_theme(self):
        if not self.closed:self.markers.setPen(QtGui.QPen(QtGui.QColor(TOKENS['science_interaction']),0))

    @QtCore.pyqtSlot(bool)
    def sync_model_controls(self,*_,sync_z=False):
        if self.closed or self.ellipsoid is None:return
        with QtCore.QSignalBlocker(self.ellipsoid):self.ellipsoid.setChecked(self.host.spot_ellipsoid.isChecked())
        if sync_z:
            with QtCore.QSignalBlocker(self.diameter_z):self.diameter_z.setValue(self.host.spot_diameter_z.value())
        self.sync_fit_controls()

    @QtCore.pyqtSlot(float)
    def sync_z_control(self,_value):self.sync_model_controls(sync_z=True)

    def z_value(self):
        field=self.host.spot_diameter_z
        try:value=self.diameter_z.value()
        except (ValueError,OverflowError):raise ValueError('请输入有限的 Z 直径。') from None
        if not np.isfinite(value) or not field.minimum()<=value<=field.maximum():raise ValueError('Z 直径须为主面板范围内的非负有限值。')
        return value

    def commit_diameter_z(self):
        if self.closed:return
        try:value=self.z_value()
        except (ValueError,OverflowError):self.fit_draft_changed();return
        self.host.spot_diameter_z.setValue(value);self.sync_model_controls(sync_z=True)

    def select_fit_method(self,*_):
        field=self.host.spot_fit_method;field.setCurrentIndex(field.findData(self.fit_method.currentData()))

    def sync_fit_controls(self,*_):
        model=self.ellipsoid is not None and self.host.spot_ellipsoid.isChecked()
        with QtCore.QSignalBlocker(self.fit_method):
            for key,title in spot_fit_choices(model):self.fit_method.setItemText(self.fit_method.findData(key),title)
            self.fit_method.setCurrentIndex(self.fit_method.findData(self.host.spot_fit_method.currentData()))
        self.fit_title.setText('尺寸估计' if model else '球径估计')
        self.region_threshold.setEnabled(self.host.spot_fit_method.currentData()!='nominal');self.sync_region_threshold()

    def sync_region_threshold(self,*_):
        with QtCore.QSignalBlocker(self.region_threshold):self.region_threshold.setValue(self.host.spot_region_threshold.value())
        self.fit_draft_changed()

    def region_value(self):
        field=self.host.spot_region_threshold
        try:value=self.region_threshold.value()
        except (ValueError,OverflowError):raise ValueError('请输入有限的区域阈值。') from None
        if not np.isfinite(value) or not field.minimum()<=value<=field.maximum():raise ValueError('区域阈值须为主面板范围内的有限数值。')
        return value

    def fit_ready(self):
        try:
            if self.diameter_z is not None and self.z_value()!=self.host.spot_diameter_z.value():raise ValueError('Z 直径尚未提交；按Enter或移开焦点后更新预览。')
            if self.host.spot_fit_method.currentData()!='nominal':
                value=self.region_value()
                if value!=self.host.spot_region_threshold.value():raise ValueError('区域阈值尚未提交；按Enter或移开焦点后更新预览。')
        except (ValueError,OverflowError) as exc:self.fit_error.setText(str(exc));self.fit_error.show();return False
        self.fit_error.clear();self.fit_error.hide();return True

    def fit_draft_changed(self,*_):
        if not self.fit_ready():self.create_button.setEnabled(False)
        else:self.refresh()

    def commit_region_threshold(self):
        if self.closed or self.host.spot_fit_method.currentData()=='nominal':return
        try:value=self.region_value()
        except (ValueError,OverflowError):self.fit_draft_changed();return
        self.host.spot_region_threshold.setValue(value);self.sync_region_threshold()

    @staticmethod
    def response_key(payload):
        key,_,_,channel,frame,bounds,params=payload
        return (key[0],key[1],frame,channel,key[4],params['diameter'],params.get('spot_diameter_z',0),params.get('spot_background_sigma',0),params.get('spot_ellipsoid',False),tuple(bounds) if bounds else None,key[-1])

    def snapshot(self):
        h=self.host;ds=h.dataset
        if ds is None or h.kind_combo.currentData()!='spots':return None
        c=max(0,h.channel_combo.currentIndex());t=h.current_frame;params=h.current_params()
        bounds=h.roi_bounds() if h.crop_scope.isChecked() else None
        if bounds and any(a>b for a,b in bounds):raise ValueError('ROI 上限必须大于等于下限。')
        slices=tuple(slice(a,b+1) for a,b in bounds[::-1]) if bounds else (slice(None),)*3
        args=spot_arguments(params)
        key=(id(ds),id(ds.data),t,c,tuple(ds.spacing),params['diameter'],params['threshold'],
             tuple(args.items()),tuple(bounds) if bounds else None,
             (ds.data.shape,ds.data.dtype.str,ds.data.strides,ds.data.ctypes.data))
        return key,ds,ds.volume(t,c)[slices],c,t,bounds,params

    def cache_current(self):
        if self.closed or self.result is None or self.cache_key!=self.request_key:return False
        try:current=self.snapshot()
        except ValueError:return False
        return current is not None and current[0]==self.cache_key

    @QtCore.pyqtSlot()
    def schedule(self):
        if self.closed:return
        try:payload=self.snapshot()
        except ValueError as e:
            self.request_key=None;self.status.setText(str(e));self.create_button.setEnabled(False);return
        if payload is None:
            self.request_key=None;self.status.setText('请先载入体数据，再预览斑点候选。' if self.host.dataset is None else '请选择斑点分析以继续预览。');self.create_button.setEnabled(False);return
        self.payload=payload;self.request_key=payload[0]
        if self.cache_key==self.request_key:self.timer.stop();self.refresh();return
        self.create_button.setEnabled(False);self.status.setText('正在计算完整分辨率候选… 可继续调整参数。');self.timer.start(140)

    def start_request(self):
        self.timer.stop()
        if self.closed or self.running:return
        try:payload=self.snapshot()
        except ValueError as e:self.status.setText(str(e));return
        if payload is None:return
        self.payload=payload;self.request_key=payload[0];self.started_key=payload[0]
        if self.cache_key==self.request_key:self.refresh();return
        self.running=True
        geometry_key=self.response_key(payload);prepared=self.prepared_response if self.preparation_key==geometry_key else None;spacing=payload[0][4]
        def calculate():
            _,ds,volume,_,_,_,params=payload;started=time.perf_counter()
            response=prepared if prepared is not None else analysis.prepare_spots(volume,params['diameter'],spacing,
                diameter_z=params.get('spot_diameter_z',0) or None,background_sigma=params.get('spot_background_sigma',0),ellipsoid=params.get('spot_ellipsoid',False))
            result=analysis.detect_spots(volume,params['diameter'],params['threshold'],spacing,prepared=response,**spot_arguments(params))
            return payload,result,time.perf_counter()-started,response,geometry_key
        self.job=Job(calculate);self.job.signals.result.connect(self.accept_result)
        self.job.signals.error.connect(self.failed);self.job.signals.finished.connect(self.finished_request)
        self.host.pool.start(self.job)

    @QtCore.pyqtSlot(object)
    def accept_result(self,value):
        payload,result,seconds,response,geometry_key=value
        if self.closed or payload[1] is not self.host.dataset:return
        try:current=self.snapshot()
        except ValueError:return
        if current is None:return
        if geometry_key==self.response_key(current):self.prepared_response=response;self.preparation_key=geometry_key
        if payload[0]!=self.request_key or payload[0]!=current[0]:return
        self.payload=payload;self.cache_key=payload[0];self.result=result;self.compute_seconds=seconds
        self.qualities=np.array([r['quality'] for r in result['rows']],float)
        counts,edges=np.histogram(self.qualities,bins=64)
        self.hist.set_counts(counts,(.15,.6,.8),edges)
        self.plane_changed()

    @QtCore.pyqtSlot(str)
    def failed(self,error):
        if not self.closed:self.status.setText('候选未完成：'+error.strip().splitlines()[-1])

    @QtCore.pyqtSlot()
    def finished_request(self):
        self.running=False;self.job=None
        if not self.closed and self.request_key is not None and self.request_key!=self.started_key:self.timer.start(0)

    def quality_changed(self,*_):
        if self.closed:return
        for field,value in ((self.low,self.host.spot_quality_min.value()),(self.high,self.host.spot_quality_max.value())):
            field.blockSignals(True);field.setValue(value);field.blockSignals(False)
        self.refresh()

    def histogram_changed(self,low,high,_):
        self.host.spot_quality_min.setValue(low);self.host.spot_quality_max.setValue(high)

    def select_all(self):
        if self.result is None:return
        self.host.spot_quality_min.setValue(-1e12);self.host.spot_quality_max.setValue(1e12)

    def plane_changed(self,*_):
        if self.result is None:return
        axis={'XY':0,'XZ':1,'YZ':2}[self.plane.currentText()];n=self.payload[2].shape[axis]
        for field in (self.slider,self.index):
            field.blockSignals(True);field.setRange(0,n-1);field.setValue(n//2);field.blockSignals(False)
        self.refresh();self.canvas.fit()

    def refresh(self,*_):
        if self.closed or self.result is None or self.cache_key!=self.request_key:return
        if not self.cache_current():self.schedule();return
        low,high=self.host.spot_quality_min.value(),self.host.spot_quality_max.value()
        if low>high:
            self.selected_ids=[];self.create_button.setEnabled(False);self.status.setText('质量下限不能大于上限。');return
        self.hist.set_range(low,high,1)
        self.low.blockSignals(True);self.high.blockSignals(True);self.low.setValue(low);self.high.setValue(high)
        self.low.blockSignals(False);self.high.blockSignals(False)
        selected=(np.ones(self.qualities.shape,bool) if low==-1e12 else self.qualities>=low)&(True if high==1e12 else self.qualities<=high)
        self.selected_ids=[r['id'] for r,keep in zip(self.result['rows'],selected) if keep]
        plane=self.plane.currentText();axis={'XY':0,'XZ':1,'YZ':2}[plane];index=self.index.value()
        ds=self.payload[1];c=self.payload[3];volume=self.payload[2]
        state=dict(self.host.channels[c],visible=True)
        axes={'XY':(0,1,2),'XZ':(0,2,1),'YZ':(1,2,0)}[plane];a,b,normal=axes
        display=(state.get('low'),state.get('high'),state.get('gamma'),state.get('opacity'),tuple(state['color']))
        image_key=(id(ds),id(ds.data),self.payload[4],c,volume.shape,volume.dtype.str,volume.strides,volume.ctypes.data,tuple(ds.spacing),ds.unit,plane,index,display,self.mode.currentIndex()==2)
        if image_key!=self._image_key:
            rgb=composite_slice([np.take(volume,index,axis=axis)],[state])
            if self.mode.currentIndex()==2:rgb[:]=0
            self.canvas.set_image(rgb,(ds.spacing[a],ds.spacing[b]),(-100,-100),ds.unit);self._image_key=image_key
        for item in self.canvas.crosshair:item.hide()
        points=self.result['points'][selected];radii=self.result['radii'][selected]
        path=QtGui.QPainterPath()
        if 'radii_xyz' in self.result:
            halves=axes_for_spots(self.result)[selected];self.visible_count=0
            for point,half in zip(points,halves):
                section=ellipsoid_section(point,half,normal,index*ds.spacing[normal])
                if section is None:continue
                self.visible_count+=1
                if self.mode.currentIndex()!=1:
                    center,cut=section;center=center+np.array([ds.spacing[a],ds.spacing[b]])*.5
                    path.addEllipse(QtCore.QPointF(*map(float,center)),float(cut[0]),float(cut[1]))
        else:
            distance=np.abs(points[:,normal]-index*ds.spacing[normal]);present=distance<=radii;self.visible_count=int(np.count_nonzero(present))
            for point,radius,delta in zip(points[present],radii[present],distance[present]):
                if self.mode.currentIndex()==1:continue
                r=max(float(np.sqrt(max(0,radius*radius-delta*delta))),min(ds.spacing[a],ds.spacing[b])*.15)
                # Slice pixels occupy [i,i+1); their centers are i+.5.
                path.addEllipse(QtCore.QPointF(point[a]+ds.spacing[a]*.5,point[b]+ds.spacing[b]*.5),r,r)
        self.markers.setPath(path)
        final=getattr(self.host,'creation_final_enabled',lambda:False)()
        self.context.setText(f'{self.host.channel_combo.currentText()} · T {self.payload[4]+1} · '+
            ('完整图像' if self.payload[5] is None else f'ROI {self.payload[5]}')+f' · {ds.unit}'+
            ('\n完成时检测全图；自动强度阈值按完整帧重新估计。固定阈值请使用手工值。' if final else ''))
        self.status.setText(f'保留 {len(self.selected_ids)} / {len(self.result["rows"])} 个候选 · 本层 {self.visible_count} · 检测 {self.compute_seconds*1000:.1f} ms · 质量筛选复用缓存')
        self.create_button.setText('创建全图斑点' if final else '按当前区间创建斑点')
        self.create_button.setEnabled((bool(self.selected_ids) or final) and not self.host.busy and self.fit_ready())

    def create(self):
        if self.closed:return
        if not self.cache_current():self.schedule();return
        final=getattr(self.host,'creation_final_enabled',lambda:False)()
        if self.result is not None and self.cache_key==self.request_key and (self.selected_ids or final) and self.host.spot_quality_min.value()<=self.host.spot_quality_max.value() and not self.host.busy and self.fit_ready():
            prepared=self.result;self.accept();self.host.run_analysis(prepared_spots=prepared)

    def done(self,result):
        self.closed=True;self.timer.stop();self.result=None;self.payload=None;self.prepared_response=None;self.preparation_key=None;self._image_key=None
        super().done(result)

    def closeEvent(self,event):self.done(QtWidgets.QDialog.Rejected);event.accept()
