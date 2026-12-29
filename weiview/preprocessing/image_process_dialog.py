"""Metadata-only processing drafts and detached shared image comparisons."""
import math

from PyQt5 import QtWidgets

from weiview.preprocessing.image_process_core import normalize_parameters
from weiview.preprocessing.image_processing_ui import ImageProcessWindow, ImageComparisonDialog, _label, _metadata
from weiview.app.widgets import ParameterNumber, action_button, icon


_METHOD_ICONS = {'gaussian': 'chart-spline', 'median': 'filter', 'background': 'eraser',
                 'normalize': 'scaling', 'deconvolution': 'focus'}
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
        self._shell('图像处理 · 配置', (600, 682))
        options = normalize_parameters({})
        options.update(parameters or {})
        scope = QtWidgets.QGroupBox('处理范围')
        selection = QtWidgets.QGridLayout(scope)
        selection.setHorizontalSpacing(6)
        selection.addWidget(_metadata(dataset), 0, 0, 1, 2)
        self.content.addWidget(scope)
        allocation = math.prod(dataset.shape) * 8
        parameters_group = QtWidgets.QGroupBox('处理参数')
        self.content.addWidget(parameters_group)
        form = QtWidgets.QFormLayout(parameters_group)
        form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        form.setVerticalSpacing(8)
        self.methodCombo = QtWidgets.QComboBox()
        self.methodCombo.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        for method, (title, _, _) in _METHODS.items():
            self.methodCombo.addItem(icon(_METHOD_ICONS[method]), title, method)
        self.methodCombo.setCurrentIndex(self.methodCombo.findData(options['method']))
        self.methodCombo.setAccessibleName('处理方法')
        form.addRow('处理方法', self.methodCombo)

        self.sigma_row = QtWidgets.QWidget()
        self.sigma_row.setObjectName('AxisParameters')
        self.sigma_row.setStyleSheet('#AxisParameters {background: transparent;}')
        axes = QtWidgets.QGridLayout(self.sigma_row)
        axes.setContentsMargins(0, 0, 0, 0)
        axes.setHorizontalSpacing(6)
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
            column = len(self.sigma_fields) - 1
            axes.addWidget(label, 0, column)
            axes.addWidget(field, 1, column)
            axes.setColumnStretch(column, 1)
        self.sigma_unitsCombo = QtWidgets.QComboBox()
        self.sigma_unitsCombo.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        self.sigma_unitsCombo.addItem('体素（voxel）', 'voxel')
        self.sigma_unitsCombo.addItem(f'图像单位（{dataset.unit}）', 'physical')
        self.sigma_unitsCombo.setCurrentIndex(self.sigma_unitsCombo.findData(options['sigma_units']))
        self.sigma_unitsCombo.setAccessibleName('XYZ 参数单位')
        self.units_label = QtWidgets.QLabel('参数单位')
        form.addRow(self.units_label, self.sigma_unitsCombo)
        form.addRow(self.sigma_row)
        self.iterationsSpin = QtWidgets.QSpinBox()
        self.iterationsSpin.setRange(0, 2147483647)
        self.iterationsSpin.setValue(options['iterations'])
        self.iterationsSpin.setAccessibleName('每体积迭代次数')
        self.iterationsSpin.setToolTip('仅 Richardson–Lucy 使用；0 次保留预处理后的非负观测。')
        self.iterations_label = QtWidgets.QLabel('迭代次数')
        form.addRow(self.iterations_label, self.iterationsSpin)
        self.channelsCombo, self.framesCombo = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        for column, combo, key, title, current in (
                (0, self.channelsCombo, 'channels', '通道', f'C {channel + 1}'),
                (1, self.framesCombo, 'frames', '时间帧', f'T {frame + 1}')):
            combo.addItem(f'当前 · {current}', 'current')
            combo.addItem('全部', 'all')
            combo.setCurrentIndex(combo.findData(options[key]))
            combo.setAccessibleName(title)
            combo.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
            selection.addWidget(QtWidgets.QLabel(title), 1, column)
            selection.addWidget(combo, 2, column)
            selection.setColumnStretch(column, 1)
        self.use_roiCheck = QtWidgets.QCheckBox('仅处理当前 XYZ ROI')
        self.use_roiCheck.setChecked(options['use_roi'])
        selection.addWidget(self.use_roiCheck, 3, 0, 1, 2)
        self.method_description = _label('')
        form.addRow(self.method_description)
        memory = QtWidgets.QHBoxLayout()
        memory.addWidget(_label(f'输出 {allocation / 1024**2:.4g} MiB · float64\n另需原图与滤波缓冲空间。'), 1)
        self.details_toggle = action_button('计算说明', 'circle-help')
        self.details_toggle.setCheckable(True)
        memory.addWidget(self.details_toggle)
        self.content.addLayout(memory)
        self.details = _label(
            f'输出完整 TCZYX 数据，分配 {allocation} 字节。单次滤波结束或迭代间可以取消。\n'
            '图像单位按各轴间距换算成体素。ROI 独立处理，边缘采用反射边界。'
            '未选通道、时间帧和 ROI 外的原值保留。\n'
            '计算时非有限输入按 0 处理。无法无损表示为 float64 的值会报错。')
        self.details.hide()
        self.details_toggle.toggled.connect(self.details.setVisible)
        self.content.addWidget(self.details)
        self.status = _label('点击“计算预览”后读取图像，可在对比窗口决定是否应用。')
        self.content.addWidget(self.status)
        self.content.addStretch()
        self.footer.addStretch()
        self.compute_button = action_button('计算预览', 'eye', role='primary')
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
            label.setText(f'{axis} {meaning}')
            field.setEnabled(enabled)
            field.setAccessibleName(f'{axis} {meaning}（{unit}）')
        self.sigma_unitsCombo.setEnabled(enabled)
        for widget in (self.sigma_row, self.units_label, self.sigma_unitsCombo):
            widget.setVisible(enabled)
        self.iterationsSpin.setEnabled(method == 'deconvolution')
        self.iterations_label.setVisible(method == 'deconvolution')
        self.iterationsSpin.setVisible(method == 'deconvolution')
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
            message = str(error)
            if self.methodCombo.currentData() == 'normalize':
                message += '。切换到高斯平滑可检查保留的 XYZ 参数。'
            self.status.setText('图像处理配置无效：' + message)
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
