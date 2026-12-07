"""Metadata-only processing drafts and detached shared image comparisons."""
import math

from PyQt5 import QtWidgets

from weiview.preprocessing.image_process_core import normalize_parameters
from weiview.preprocessing.image_processing_ui import ImageProcessWindow, ImageComparisonDialog, _label, _metadata
from weiview.app.widgets import ParameterNumber


_METHODS = {
    'gaussian': ('高斯平滑', '标准差',
                 'Gaussian 高斯平滑：XYZ 为各轴标准差；反射边界，截断范围为 4 倍标准差。'),
    'median': ('中值滤波', '半径',
               '中值滤波：XYZ 为各轴半径；换算为 voxel 后窗口为 2*ceil(半径)+1，使用反射边界。'),
    'background': ('背景扣除', '标准差',
                   '背景扣除：XYZ 为背景 Gaussian 高斯标准差；从原信号减去平滑背景，负结果裁剪为 0。'),
    'normalize': ('归一化', '标准差',
                  '按所选体积或 ROI 的有限最小值和最大值归一化到 [0, 1]；常量输入输出为 0。'),
    'deconvolution': ('反卷积（Gaussian PSF）', '标准差',
                      'Gaussian PSF Richardson–Lucy：XYZ 为高斯 PSF 标准差；反射边界。'
                      '负观测值裁剪为 0；输出不裁剪到 [0, 1]。'),
}


class ImageProcessDialog(ImageProcessWindow):
    """Modal configuration using metadata only; host owns computation and IO."""

    def __init__(self, dataset, channel, frame, parameters=None, parent=None):
        super().__init__(parent)
        self.setModal(True)
        self._shell('图像处理 · 配置', (590, 690))
        options = normalize_parameters({})
        options.update(parameters or {})
        self.content.addWidget(_metadata(dataset))
        self.content.addWidget(_label(
            f'当前通道 C = {channel + 1}；当前时间帧 T = {frame + 1}（从 1 开始）'))
        allocation = math.prod(dataset.shape) * 8
        self.content.addWidget(_label(
            f'输出为完整 TCZYX float64：分配 {allocation} 字节（{allocation / 1024**3:.6g} GiB）。'
            '运行时还需保留原图与每体积的滤波缓冲；取消将在滤波调用前后及迭代之间检查，'
            '不能中断一次正在运行的滤波调用。'))

        form = QtWidgets.QFormLayout()
        form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        form.setVerticalSpacing(8)
        self.methodCombo = QtWidgets.QComboBox()
        for method, (title, _, _) in _METHODS.items():
            self.methodCombo.addItem(title, method)
        self.methodCombo.setCurrentIndex(self.methodCombo.findData(options['method']))
        self.methodCombo.setAccessibleName('处理方法')
        form.addRow('处理方法', self.methodCombo)

        self.sigma_fields, self.sigma_labels = [], []
        for axis, value in zip('XYZ', options['sigma_xyz']):
            field = ParameterNumber(value)
            field.setMinimumWidth(0)
            field.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
            field.setAccessibleName(axis + ' 标准差或半径')
            field.setToolTip('有限非负值；支持科学计数法，0 表示该轴不扩展。')
            label = QtWidgets.QLabel()
            self.sigma_fields.append(field)
            self.sigma_labels.append(label)
            form.addRow(label, field)
        self.sigma_unitsCombo = QtWidgets.QComboBox()
        self.sigma_unitsCombo.addItem('体素（voxel）', 'voxel')
        self.sigma_unitsCombo.addItem(f'图像单位（{dataset.unit}）', 'physical')
        self.sigma_unitsCombo.setCurrentIndex(self.sigma_unitsCombo.findData(options['sigma_units']))
        self.sigma_unitsCombo.setAccessibleName('XYZ 参数单位')
        form.addRow('XYZ 参数单位', self.sigma_unitsCombo)
        self.iterationsSpin = QtWidgets.QSpinBox()
        self.iterationsSpin.setRange(0, 2147483647)
        self.iterationsSpin.setValue(options['iterations'])
        self.iterationsSpin.setAccessibleName('每体积迭代次数')
        self.iterationsSpin.setToolTip('仅 Richardson–Lucy 使用；0 次保留预处理后的非负观测。')
        form.addRow('每体积迭代次数', self.iterationsSpin)
        self.channelsCombo, self.framesCombo = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        for combo, key, title in ((self.channelsCombo, 'channels', '处理通道'),
                                  (self.framesCombo, 'frames', '处理时间帧')):
            combo.addItem('当前', 'current')
            combo.addItem('全部', 'all')
            combo.setCurrentIndex(combo.findData(options[key]))
            combo.setAccessibleName(title)
            form.addRow(title, combo)
        self.content.addLayout(form)
        self.use_roiCheck = QtWidgets.QCheckBox('仅处理当前 XYZ ROI')
        self.use_roiCheck.setChecked(options['use_roi'])
        self.content.addWidget(self.use_roiCheck)
        self.method_description = _label('')
        self.content.addWidget(self.method_description)
        self.content.addWidget(_label(
            '图像单位的 XYZ 参数先分别除以 XYZ 间距，换算成体素；voxel 参数直接按各轴使用。'
            'ROI 独立处理，滤波在 ROI 边缘反射；未选通道、时间帧和 ROI 外的原始值精确保留。'
            '非有限输入值在计算中替换为 0，源图保持不变；无法无损表示为 float64 的值将报错。'))
        self.status = _label('配置期间不读取图像；点击“计算预览”后由主窗口计算。')
        self.content.addWidget(self.status)
        self.content.addStretch()
        self.footer.addStretch()
        self.compute_button = QtWidgets.QPushButton('计算预览')
        self.compute_button.setProperty('role', 'primary')
        self.cancel_button = QtWidgets.QPushButton('取消')
        self.footer.addWidget(self.compute_button)
        self.footer.addWidget(self.cancel_button)
        self.compute_button.clicked.connect(self.accept)
        self.cancel_button.clicked.connect(self.reject)
        self.methodCombo.currentIndexChanged.connect(self._method_changed)
        self.sigma_unitsCombo.currentIndexChanged.connect(self._method_changed)
        self._method_changed()
        self._finish()

    def _method_changed(self):
        method = self.methodCombo.currentData()
        _, meaning, description = _METHODS.get(method, ('', '标准差', '请选择处理方法。'))
        enabled = method != 'normalize'
        unit = self.sigma_unitsCombo.currentText()
        for axis, label, field in zip('XYZ', self.sigma_labels, self.sigma_fields):
            label.setText(f'{axis} {meaning}（{unit}）')
            field.setEnabled(enabled)
            field.setAccessibleName(f'{axis} {meaning}（{unit}）')
        self.sigma_unitsCombo.setEnabled(enabled)
        self.iterationsSpin.setEnabled(method == 'deconvolution')
        self.method_description.setText(description)

    def parameters(self):
        """Return the core's normalized seven-key draft without pixel IO."""
        return normalize_parameters(dict(
            method=self.methodCombo.currentData(), sigma_xyz=[field.value() for field in self.sigma_fields],
            sigma_units=self.sigma_unitsCombo.currentData(), iterations=self.iterationsSpin.value(),
            channels=self.channelsCombo.currentData(), frames=self.framesCombo.currentData(),
            use_roi=self.use_roiCheck.isChecked()))

    def accept(self):
        try:
            self.parameters()
        except ValueError as error:
            self.status.setText('图像处理配置无效：' + str(error))
            self.status.setAccessibleName(self.status.text())
            self.scroll.ensureWidgetVisible(self.status)
            return
        self.status.setText('配置有效。')
        super().accept()


class ImageProcessPreviewDialog(ImageComparisonDialog):
    """Processing-specific summary around the authoritative comparison widget."""

    def __init__(self, source, derived, summary, channel, frame, parent=None):
        parameters = summary.get('parameters') or {}
        method = summary.get('method', parameters.get('method'))
        title, _, meaning = _METHODS.get(method, ('未提供', '', '处理方法未提供。'))
        description = f'处理方法：{title}。{meaning} 非有限输入值在计算中替换为 0。'
        if 'sigma_xyz' in parameters and method != 'normalize':
            unit = source.unit if parameters.get('sigma_units') == 'physical' else 'voxel'
            xyz = ' × '.join(format(value, '.12g') for value in parameters['sigma_xyz'])
            description += f' XYZ 参数：{xyz} {unit}。'
        if 'use_roi' in parameters:
            if parameters['use_roi']:
                description += f' 仅处理 XYZ ROI：{summary.get("bounds", "未提供")}；ROI 边缘独立反射。'
            else:
                description += ' 处理完整 XYZ 体积。'
        else:
            description += ' ROI 范围未提供。'
        for key, caption in (('channels', '处理通道 C'), ('frames', '处理时间帧 T')):
            if key in summary:
                description += f' {caption}（从 1 开始）：' + ', '.join(str(i + 1) for i in summary[key]) + '。'
        if method == 'deconvolution':
            requested = summary.get('iterations_per_volume', parameters.get('iterations', '未提供'))
            description += f' 每体积请求迭代：{requested}。'
        counts = '；'.join(f'{caption}：{summary.get(key, "未提供")}' for key, caption in (
            ('nonfinite_input', '非有限输入像素'), ('negative_input', '负输入像素'),
            ('valid_pixels', '有效像素'), ('invalid_pixels', '无效像素'),
            ('negative_pixels', '负结果像素'), ('iterations_completed', '所有处理体积累计完成迭代')))
        super().__init__(source, derived, summary, channel, frame, parent,
                         title='图像处理 · 结果对比', description=description, counts_text=counts)
