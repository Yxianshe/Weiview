"""Flat-field drafts and detached comparisons; the host owns IO and commits."""
import math

from PyQt5 import QtWidgets

from weiview.preprocessing.flatfield_workflow import normalize_parameters
from weiview.preprocessing.image_processing_ui import ImageProcessWindow, ImageComparisonDialog, _label, _metadata
from weiview.app.widgets import ParameterNumber


_REFERENCE_FILTER = '参考图像 (*.tif *.tiff *.npy *.npz *.ims)'
_FlatFieldWindow = ImageProcessWindow


class FlatFieldDialog(_FlatFieldWindow):
    """Modal metadata-only configuration; parameters() validates a fresh draft."""

    def __init__(self, dataset, channel, frame, parameters=None, parent=None):
        super().__init__(parent)
        self.setModal(True)
        self._shell('平场校正 · 配置', (570, 680))
        options = dict(flat_path='', dark_path='', dark_offset=0., channels='current',
                       frames='current', broadcast=False, minimum_reference=0., use_roi=False)
        options.update(parameters or {})

        self.content.addWidget(_metadata(dataset))
        self.content.addWidget(_label(f'当前通道 C = {channel + 1}；当前时间帧 T = {frame + 1}（从 1 开始）'))
        allocation = math.prod(dataset.shape) * 8
        self.content.addWidget(_label(
            f'输出为完整 TCZYX float64：分配 {allocation} 字节（{allocation / 1024**3:.6g} GiB）。'
            '这是派生图像的分配量；运行时还需保留原图、参考图和计算缓冲。'))
        self.content.addWidget(_label(
            '参考图按像素索引对应：XY 尺寸须一致，T/C/Z 须相等；明确启用单维重复后才允许参考维度为 1。'
            '不按通道名称匹配，不配准或重采样；参考图的间距和单位不参与匹配。'))

        form = QtWidgets.QFormLayout()
        form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        form.setVerticalSpacing(8)
        self.flat_path = QtWidgets.QLineEdit(options['flat_path'])
        self.dark_path = QtWidgets.QLineEdit(options['dark_path'])
        for name, editor in (('平场参考图', self.flat_path), ('暗场参考图（可选）', self.dark_path)):
            editor.setMinimumWidth(0)
            editor.setAccessibleName(name)
            editor.setToolTip('TIFF、NPY、NPZ 或 IMS；此窗口仅保存路径，计算时由主窗口读取。')
            row = QtWidgets.QWidget()
            row_layout = QtWidgets.QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(6)
            row_layout.addWidget(editor, 1)
            browse = QtWidgets.QPushButton('浏览…')
            browse.setAccessibleName('浏览' + name)
            browse.clicked.connect(lambda checked=False, field=editor: self._browse(field))
            row_layout.addWidget(browse)
            form.addRow(name, row)

        self.dark_offset = ParameterNumber(options['dark_offset'])
        self.dark_offset.setAccessibleName('常量暗场偏置')
        self.dark_offset.setToolTip('未选择暗场文件时使用此有限常量；默认 0。支持科学计数法，例如 1e-16；选择文件时忽略此值。')
        form.addRow('常量暗场偏置', self.dark_offset)
        self.channels = QtWidgets.QComboBox()
        self.frames = QtWidgets.QComboBox()
        for combo, key, title in ((self.channels, 'channels', '处理通道'), (self.frames, 'frames', '处理时间帧')):
            combo.addItem('当前', 'current')
            combo.addItem('全部', 'all')
            combo.setCurrentIndex(combo.findData(options[key]))
            combo.setAccessibleName(title)
            form.addRow(title, combo)
        self.minimum_reference = ParameterNumber(options['minimum_reference'])
        self.minimum_reference.setAccessibleName('最小参考响应')
        self.minimum_reference.setToolTip('有限非负阈值，支持科学计数法。flat-dark 必须有限、为正且严格大于此值；单位为参考图强度。')
        form.addRow('最小参考响应 >', self.minimum_reference)
        for control in (self.dark_offset, self.minimum_reference):
            control.setMinimumWidth(0)
            control.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        self.content.addLayout(form)
        self.broadcast = QtWidgets.QCheckBox('允许单维重复（T/C/Z）')
        self.broadcast.setToolTip('仅参考维度为 1 时可重复到对应目标维度；XY 不允许重复。')
        self.broadcast.setChecked(options['broadcast'])
        self.use_roi = QtWidgets.QCheckBox('仅校正当前 XYZ ROI')
        self.use_roi.setChecked(options['use_roi'])
        self.content.addWidget(self.broadcast)
        self.content.addWidget(self.use_roi)
        self.content.addWidget(_label(
            'corrected = (raw-dark)*mu/(flat-dark)。mu 在完整参考场内计算，ROI 不改变归一化。'
            '无效像素为 NaN，负值保留，计算结果不裁剪。'))
        self.status = _label('配置期间不读取图像。点击“计算预览”后由主窗口加载参考并计算。')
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
        self._finish()

    def _browse(self, editor):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, editor.accessibleName(), editor.text(), _REFERENCE_FILTER)
        if path:
            editor.setText(path)

    def parameters(self):
        """Return only the workflow's normalized parameters, without any image IO."""
        return normalize_parameters(dict(
            flat_path=self.flat_path.text(), dark_path=self.dark_path.text(),
            dark_offset=self.dark_offset.value(), channels=self.channels.currentData(),
            frames=self.frames.currentData(), broadcast=self.broadcast.isChecked(),
            minimum_reference=self.minimum_reference.value(), use_roi=self.use_roi.isChecked()))

    def accept(self):
        invalid = not bool(self.flat_path.text().strip())
        self.flat_path.setProperty('invalid', invalid)
        self.flat_path.style().unpolish(self.flat_path)
        self.flat_path.style().polish(self.flat_path)
        try:
            self.parameters()
        except ValueError as error:
            self.status.setText('平场配置无效：' + str(error))
            self.status.setAccessibleName(self.status.text())
            self.scroll.ensureWidgetVisible(self.flat_path if invalid else self.status)
            if invalid:
                self.flat_path.setFocus()
            return
        self.status.setText('配置有效。')
        super().accept()


class FlatFieldPreviewDialog(ImageComparisonDialog):
    """Preserve the FlatField API through the shared comparison owner."""

    def __init__(self, source, derived, summary, channel, frame, parent=None):
        description = (
            'corrected = (raw-dark)*mu/(flat-dark)；mu 为完整参考场中有限、为正且超过最小响应的'
            ' flat-dark 均值，按实际参考 T/C 分别计算。无效结果为 NaN，负值保留。')
        counts = '；'.join(f'{title}：{summary[key] if key in summary else "未提供"}'
                          for key, title in (
                              ('valid_pixels', '有效像素'), ('invalid_pixels', '无效像素'),
                              ('negative_pixels', '负值像素')))
        if 'scale' in summary:
            counts += '；mu = ' + str(summary['scale'])
        super().__init__(source, derived, summary, channel, frame, parent,
                         title='平场校正 · 结果对比', description=description, counts_text=counts)
