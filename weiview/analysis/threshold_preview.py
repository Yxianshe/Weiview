"""Cached full-resolution threshold response with slice-local display updates."""
import time
import numpy as np
from PyQt5 import QtCore, QtWidgets
from weiview.analysis import analysis
from weiview.app.widgets import Job, SliceCanvas, composite_slice, heading, note, spin


def threshold_slice(response, valid, plane, index, threshold):
    axis={'XY':0,'XZ':1,'YZ':2}[plane]
    return np.take(valid,index,axis=axis) & (np.take(response,index,axis=axis)>threshold)


class ThresholdPreview(QtWidgets.QDialog):
    """One active preparation, one latest request, no queued obsolete volumes."""
    def __init__(self, host):
        super().__init__(host)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self.host=host
        self.setWindowTitle('阈值预览 · Surfaces')
        self.resize(940,680);self.setMinimumSize(590,440)
        self.response=None;self.valid=None;self.source=None;self.mask=None
        self.cache_key=None;self.request_key=None;self.running=False;self.closed=False
        self.job=None;self.payload=None;self.preparation_seconds=0
        self.timer=QtCore.QTimer(self);self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.start_request)
        layout=QtWidgets.QVBoxLayout(self);layout.setSpacing(10)
        layout.addWidget(heading('表面阈值 · 完整分辨率预览'))
        self.context=note('');layout.addWidget(self.context)
        row=QtWidgets.QHBoxLayout()
        self.plane=QtWidgets.QComboBox();self.plane.addItems(['XY','XZ','YZ'])
        self.mode=QtWidgets.QComboBox()
        for text,key in [('原图 + 候选掩膜','overlay'),('候选掩膜','mask'),('原图','source')]:self.mode.addItem(text,key)
        self.index=QtWidgets.QSpinBox();self.index.setPrefix('层 ')
        self.threshold=spin(host.threshold.value(),-1e12,1e12)
        for w in (self.plane,self.mode,self.index):row.addWidget(w)
        row.addWidget(QtWidgets.QLabel('阈值 >'));row.addWidget(self.threshold,1)
        layout.addLayout(row)
        self.canvas=SliceCanvas('XY');layout.addWidget(self.canvas,1)
        self.slider=QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.slider.setToolTip('拖动或用方向键切换切片；图像滚轮缩放')
        layout.addWidget(self.slider)
        self.status=note('准备预览…');layout.addWidget(self.status)
        layout.addWidget(note('蓝色是过滤和拆分之前的候选区域；最终对象按最小体素数过滤。切片坐标为所选 ROI 内的体素。'))
        footer=QtWidgets.QHBoxLayout()
        fit=QtWidgets.QPushButton('适应窗口');fit.clicked.connect(self.canvas.fit);footer.addWidget(fit)
        footer.addStretch()
        self.create_button=QtWidgets.QPushButton('创建表面');self.create_button.setProperty('role','primary')
        self.create_button.clicked.connect(self.create);footer.addWidget(self.create_button)
        close=QtWidgets.QPushButton('关闭');close.clicked.connect(self.reject);footer.addWidget(close)
        layout.addLayout(footer)
        self.plane.currentTextChanged.connect(self.plane_changed)
        self.index.valueChanged.connect(self.slider.setValue)
        self.slider.valueChanged.connect(self.index.setValue)
        self.index.valueChanged.connect(self.refresh)
        self.mode.currentIndexChanged.connect(self.refresh)
        self.threshold.valueChanged.connect(host.threshold.setValue)
        for name in ('threshold','sigma','background_sigma','split_distance','min_voxels'):
            getattr(host,name).valueChanged.connect(self.schedule)
        host.crop_scope.toggled.connect(self.schedule)
        final_control=getattr(host,'creation_full_image_final',None)
        if final_control is not None:final_control.toggled.connect(self.refresh)
        host.channel_combo.currentIndexChanged.connect(self.schedule)
        host.kind_combo.currentIndexChanged.connect(self.schedule)
        for low,high in host.roi_fields:
            low.valueChanged.connect(self.schedule);high.valueChanged.connect(self.schedule)
        self.schedule()
        from weiview.app.screen_layout import fit_dialog_size
        fit_dialog_size(self)

    def snapshot(self):
        h=self.host;ds=h.dataset
        if ds is None or h.kind_combo.currentData()!='surface':return None
        c=max(0,h.channel_combo.currentIndex());t=h.current_frame
        bounds=h.roi_bounds() if h.crop_scope.isChecked() else None
        slices=tuple(slice(a,b+1) for a,b in bounds[::-1]) if bounds else (slice(None),)*3
        key=(id(ds),id(ds.data),t,c,tuple(ds.spacing),h.sigma.value(),h.background_sigma.value(),
             tuple(bounds) if bounds else None)
        return key,ds,ds.volume(t,c)[slices],c,t,bounds

    @QtCore.pyqtSlot()
    def schedule(self):
        if self.closed:return
        self.threshold.blockSignals(True);self.threshold.setValue(self.host.threshold.value());self.threshold.blockSignals(False)
        try:payload=self.snapshot()
        except ValueError as e:
            self.request_key=None;self.create_button.setEnabled(False);self.status.setText(str(e));return
        if payload is None:
            self.request_key=None;self.create_button.setEnabled(False)
            self.status.setText('请先载入体数据，再预览表面候选。' if self.host.dataset is None else '请选择表面分析以继续预览。');return
        self.payload=payload;self.request_key=payload[0]
        if self.cache_key==self.request_key:
            self.timer.stop();self.refresh();return
        self.create_button.setEnabled(False)
        self.status.setText('正在准备完整分辨率响应… 可继续调整参数，完成后显示最新设置。')
        self.timer.start(120)

    def start_request(self):
        self.timer.stop()
        if self.closed or self.running:return
        try:payload=self.snapshot()
        except ValueError as e:self.status.setText(str(e));return
        if payload is None:return
        self.payload=payload;self.request_key=payload[0]
        if self.cache_key==self.request_key:self.refresh();return
        key,ds,source,c,t,bounds=payload
        self.started_key=key
        sigma=self.host.sigma.value();background=self.host.background_sigma.value()
        self.running=True
        def prepare():
            started=time.perf_counter()
            response,valid=analysis.surface_response(source,sigma,ds.spacing,background_sigma=background)
            return payload,response,valid,time.perf_counter()-started
        self.job=Job(prepare)
        self.job.signals.result.connect(self.accept_response)
        self.job.signals.error.connect(self.failed)
        self.job.signals.finished.connect(self.finished_request)
        self.host.pool.start(self.job)

    @QtCore.pyqtSlot(object)
    def accept_response(self,result):
        payload,response,valid,seconds=result
        if self.closed or payload[0]!=self.request_key or payload[1] is not self.host.dataset:return
        self.payload=payload;self.cache_key=payload[0]
        self.source=payload[2];self.response=response;self.valid=valid
        self.preparation_seconds=seconds
        self.plane_changed()

    @QtCore.pyqtSlot(str)
    def failed(self,error):
        if not self.closed:self.status.setText('预览未完成：'+error.strip().splitlines()[-1])

    @QtCore.pyqtSlot()
    def finished_request(self):
        self.running=False;self.job=None
        if not self.closed and self.request_key is not None and self.cache_key!=self.request_key:
            # Only a newer request is retried; errors in the same request stay visible.
            if self.payload and self.payload[0]!=self.started_key:self.timer.start(0)

    def plane_changed(self,*_):
        if self.response is None:return
        axis={'XY':0,'XZ':1,'YZ':2}[self.plane.currentText()]
        self.index.blockSignals(True);self.slider.blockSignals(True)
        middle=self.response.shape[axis]//2
        self.index.setRange(0,self.response.shape[axis]-1);self.slider.setRange(0,self.response.shape[axis]-1)
        self.index.setValue(middle);self.slider.setValue(middle)
        self.index.blockSignals(False);self.slider.blockSignals(False)
        self.refresh();self.canvas.fit()

    def refresh(self,*_):
        if self.closed or self.response is None or self.cache_key!=self.request_key:return
        plane=self.plane.currentText();axis={'XY':0,'XZ':1,'YZ':2}[plane];index=self.index.value()
        self.mask=threshold_slice(self.response,self.valid,plane,index,self.threshold.value())
        h=self.host;c=self.payload[3];ds=self.payload[1];state=dict(h.channels[c],visible=True)
        rgb=composite_slice([np.take(self.source,index,axis=axis)],[state])
        if self.mode.currentData()=='mask':
            rgb=np.zeros_like(rgb);rgb[self.mask]=[42,160,231]
        elif self.mode.currentData()=='overlay':
            rgb[self.mask]=(rgb[self.mask]*.5+np.array([42,160,231])*.5).astype(np.uint8)
        spacing={'XY':ds.spacing[:2],'XZ':(ds.spacing[0],ds.spacing[2]),'YZ':ds.spacing[1:]}[plane]
        self.canvas.set_image(rgb,spacing,(-100,-100),ds.unit)
        for item in self.canvas.crosshair:item.hide()
        self.context.setText(f'{h.channel_combo.currentText()}  ·  T {self.payload[4]+1}  ·  '+
            ('完整图像' if self.payload[5] is None else f'ROI {self.payload[5]}')+f'  ·  体素 {ds.spacing} {ds.unit}')
        n=int(np.count_nonzero(self.mask))
        self.status.setText(f'本层候选 {n:,} / {self.mask.size:,}  ·  平滑准备 {self.preparation_seconds*1000:.1f} ms  ·  阈值和切层复用缓存')
        final=getattr(h,'creation_final_enabled',lambda:False)()
        self.create_button.setText('创建全图表面' if final else '创建表面')
        if final:self.context.setText(self.context.text()+'\n完成时对全图分割，平滑与背景使用完整图像。')
        self.create_button.setEnabled(not getattr(h,'busy',False))

    def create(self):
        if self.cache_key==self.request_key and not getattr(self.host,'busy',False):
            self.accept();self.host.run_analysis()

    def done(self,result):
        self.closed=True;self.timer.stop()
        self.response=None;self.valid=None;self.source=None;self.payload=None
        super().done(result)

    def closeEvent(self,event):
        self.done(QtWidgets.QDialog.Rejected);event.accept()
