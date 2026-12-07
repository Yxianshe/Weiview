"""Metadata-only measured-PSF drafts and the shared linked comparison."""
from copy import deepcopy
import math
from PyQt5 import QtCore,QtWidgets
from weiview.preprocessing.image_processing_ui import ImageProcessWindow, ImageComparisonDialog, _label, _metadata
from weiview.preprocessing.measured_psf_workflow import normalize_parameters, _DEFAULTS
from weiview.app.widgets import ParameterNumber


class MeasuredPSFDialog(ImageProcessWindow):
    def __init__(self,dataset,channel,frame,parameters=None,parent=None):
        super().__init__(parent);self._shell('实测 PSF 反卷积 · 配置',(620,740))
        options=deepcopy(_DEFAULTS);options.update(deepcopy(parameters or {}))
        self.content.addWidget(_metadata(dataset))
        self.content.addWidget(_label(f'当前图像 C={channel+1}，T={frame+1}。配置只读取元数据，计算预览后才加载PSF。'))
        form=QtWidgets.QFormLayout();form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        self.psf_path=QtWidgets.QLineEdit(options['psf_path']);self.psf_path.setMinimumWidth(0)
        row=QtWidgets.QWidget();layout=QtWidgets.QHBoxLayout(row);layout.setContentsMargins(0,0,0,0)
        layout.addWidget(self.psf_path,1);self.browse_button=QtWidgets.QPushButton('浏览…');layout.addWidget(self.browse_button)
        self.browse_button.clicked.connect(self._browse);form.addRow('PSF文件',row)
        self.psf_channel=self._spin(options['psf_channel']+1,1);self.psf_frame=self._spin(options['psf_frame']+1,1)
        form.addRow('PSF通道 C（从1开始）',self.psf_channel);form.addRow('PSF时间 T（从1开始）',self.psf_frame)
        self.iterations=self._spin(options['iterations'],0);form.addRow('每体积迭代次数',self.iterations)
        self.content.addLayout(form)
        self.center_origin=QtWidgets.QCheckBox('使用PSF数组中心');self.center_origin.setChecked(options['origin_xyz'] is None)
        self.content.addWidget(self.center_origin)
        origin_form=QtWidgets.QFormLayout();origin_form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        self.origin_fields=[]
        for axis,value in zip('XYZ',options['origin_xyz'] or [0,0,0]):
            field=ParameterNumber(value,integer=True);field.setMinimumWidth(0);self.origin_fields.append(field)
            origin_form.addRow(f'原点 {axis}（从0开始）',field)
        self.content.addLayout(origin_form)
        self.content.addWidget(_label('原点默认取每轴尺寸//2，支持偶数尺寸；不是峰值或质心定位。手工原点必须位于PSF内。PSF不自动裁切、重定位或扣背景，必须有限、非负并有正权重。'))
        self.sampling_override=QtWidgets.QCheckBox('沿用图像采样（已人工确认）');self.sampling_override.setChecked(options['sampling']=='image')
        self.content.addWidget(self.sampling_override)
        self.content.addWidget(_label('默认核对PSF与图像的XYZ间距和单位；已知长度单位可换算。仅当人工确认PSF已经按当前XYZ网格采样时才勾选上述选项：忽略PSF文件标定，但不重采样、不改写文件。所选PSF三维核会复用于本次所选C/T。'))
        scope=QtWidgets.QFormLayout();scope.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        self.channels=QtWidgets.QComboBox();self.frames=QtWidgets.QComboBox()
        for combo,key,title in ((self.channels,'channels','图像处理通道'),(self.frames,'frames','图像处理时间')):
            combo.addItem('当前','current');combo.addItem('全部','all');combo.setCurrentIndex(combo.findData(options[key]));scope.addRow(title,combo)
        self.content.addLayout(scope)
        self.use_roi=QtWidgets.QCheckBox('仅处理当前XYZ ROI');self.use_roi.setChecked(options['use_roi']);self.content.addWidget(self.use_roi)
        self.content.addWidget(_label('采用零外场的有限线性卷积及转置，含边界灵敏度归一化；ROI边缘也视为零外场。非有限观测置0，负观测裁剪为0，结果不裁剪到[0,1]。0次迭代返回上述预处理观测，仍校验PSF。'))
        size=math.prod(dataset.shape)*8
        self.content.addWidget(_label(f'完整TCZYX输出float64需{size}字节，另需原图、PSF频域缓存和逐体积工作缓冲；这不是总内存上限。取消在FFT调用及迭代之间检查，单次FFT不能中途打断。'))
        self.status=_label('');self.content.addWidget(self.status);self.content.addStretch()
        self.compute_button=QtWidgets.QPushButton('计算预览');self.compute_button.setProperty('role','primary')
        self.cancel_button=QtWidgets.QPushButton('取消');self.cancel_button.clicked.connect(self.reject)
        self.compute_button.clicked.connect(self.accept);self.footer.addStretch();self.footer.addWidget(self.compute_button);self.footer.addWidget(self.cancel_button)
        for edit in [self.psf_path,*self.origin_fields]:edit.textChanged.connect(self._validate)
        for control in (self.psf_channel,self.psf_frame,self.iterations):control.valueChanged.connect(self._validate)
        for check in (self.center_origin,self.sampling_override,self.use_roi):check.toggled.connect(self._validate)
        for combo in (self.channels,self.frames):combo.currentIndexChanged.connect(self._validate)
        self._finish();self._validate()

    @staticmethod
    def _spin(value,minimum):
        control=QtWidgets.QSpinBox();control.setRange(minimum,2147483647);control.setValue(value);control.setKeyboardTracking(False)
        return control

    def _browse(self):
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,'选择PSF图像',self.psf_path.text(),'PSF体数据 (*.npy *.npz *.tif *.tiff)')
        if path:self.psf_path.setText(path)

    def parameters(self):
        for control in (self.psf_channel,self.psf_frame,self.iterations):control.interpretText()
        origin=None if self.center_origin.isChecked() else [field.value() for field in self.origin_fields]
        return normalize_parameters(dict(psf_path=self.psf_path.text(),psf_channel=self.psf_channel.value()-1,psf_frame=self.psf_frame.value()-1,
            origin_xyz=origin,sampling='image' if self.sampling_override.isChecked() else 'match',iterations=self.iterations.value(),
            channels=self.channels.currentData(),frames=self.frames.currentData(),use_roi=self.use_roi.isChecked()))

    def _validate(self,*_):
        for field in self.origin_fields:field.setEnabled(not self.center_origin.isChecked())
        try:self.parameters()
        except (ValueError,OverflowError) as exc:self.status.setText(str(exc));self.compute_button.setEnabled(False)
        else:self.status.setText('配置有效；点击后校验PSF并计算。');self.compute_button.setEnabled(True)

    def accept(self):
        self._validate()
        if self.compute_button.isEnabled():super().accept()


class MeasuredPSFPreviewDialog(ImageComparisonDialog):
    def __init__(self,source,derived,summary,channel,frame,parent=None):
        self.summary=deepcopy(summary);psf=summary['psf']
        description=(f'PSF：{psf["source"]}；ZYX尺寸{psf["shape_zyx"]}；C={psf["selected_channel"]+1}，T={psf["selected_frame"]+1}；'
            f'XYZ原点{psf["origin_xyz"]}（从0开始）；采样策略{psf["sampling"]}。最大值缩放后归一化总权重；'
            '零外场线性卷积／转置及边界灵敏度归一化，不是Gaussian反射边界；未选C/T/ROI外保持。')
        counts='；'.join(f'{title}：{summary[key]}' for key,title in (
            ('nonfinite_input','非有限观测置0'),('negative_input','负观测裁剪'),('iterations_completed','累计迭代完成次数'),
            ('unobservable_pixels','灵敏度≤float64 eps的像素（累计）'),('operator_preparations','算子预计算次数')))
        super().__init__(source,derived,summary,channel,frame,parent,title='实测 PSF · 原图与结果',description=description,counts_text=counts)
