"""Metadata-only Resample3D draft; the host owns sampling and result actions."""
import math

from PyQt5 import QtCore, QtWidgets
from weiview.app.widgets import action_button

from weiview.preprocessing.image_processing_ui import ImageProcessWindow, _label, _metadata


class Resample3DDialog(ImageProcessWindow):
    """Configure all-T/C resampling without reading or allocating image values."""

    def __init__(self, dataset, parent=None):
        super().__init__(parent)
        self.setModal(True)
        self._shape = tuple(dataset.shape)
        self._source_xyz = self._shape[-3:][::-1]
        self._spacing = tuple(dataset.spacing)
        self._frames, self._channels = dataset.n_frames, dataset.n_channels
        self._unit = dataset.unit
        self._source_dtype = dataset.data.dtype
        self._linear_antialias = True
        self._shell('三维重采样 · 配置', (580, 690))
        self.content.addWidget(_metadata(dataset, '原图：' + dataset.name + '\n'))
        self.content.addWidget(_label(
            f'处理全部时间帧 T = {self._frames} 和全部通道 C = {self._channels}。'))

        form = QtWidgets.QFormLayout()
        form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        form.setVerticalSpacing(8)
        self.size_fields = []
        for axis, count in zip('XYZ', self._source_xyz):
            field = QtWidgets.QSpinBox()
            field.setRange(1 if count == 1 else 2, 1 if count == 1 else 2147483647)
            field.setValue(count)
            field.setEnabled(count != 1)
            field.setMinimumWidth(0)
            field.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
            field.setAccessibleName(axis + ' 输出尺寸（voxel）')
            field.setToolTip('原图单层轴保持 1；其它轴至少 2，以保留首末体素中心的物理范围。')
            self.size_fields.append(field)
            form.addRow(axis + ' 输出尺寸（voxel）', field)

        self.ratio = self._combo([
            ('独立调整', 'none'), ('固定 XY 比例', 'xy'), ('固定 XYZ 比例', 'xyz')])
        self.ratio.setAccessibleName('尺寸比例')
        self.ratio.setToolTip(
            '按原图体素数量比例联动；每次编辑作为新的比例基准，0.5 向上取整。'
            'XY 模式下 Z 独立；选择模式保留当前尺寸，约束后续编辑。')
        form.addRow('尺寸比例', self.ratio)
        self.interpolation = self._combo([('线性 · float64', 'linear'), ('最近邻 · 保留 dtype', 'nearest')])
        self.interpolation.setAccessibleName('插值方法')
        form.addRow('插值方法', self.interpolation)
        self.content.addLayout(form)

        self.antialias = QtWidgets.QCheckBox('降采样前 Gaussian 低通')
        self.antialias.setChecked(True)
        self.antialias.setToolTip(
            '线性模式默认开启，只平滑降采样轴；单层轴不滤波。最近邻关闭低通并保留原始采样值。\n'
            'sigma = max((原尺寸 − 1) / (输出尺寸 − 1) − 1, 0) / 2（原图 voxel），使用反射边界。')
        self.content.addWidget(self.antialias)
        self.output_summary = _label('')
        self.content.addWidget(self.output_summary)
        self.content.addWidget(_label(
            '保持首末体素中心的物理范围；放大只增加插值采样，不增加实测细节。'
            '线性 float64；无法无损转换的整数可改用最近邻。'))
        self.content.addWidget(_label(
            '计算后先对比，可导出结果或应用到当前体积。应用保留取景与选区。旧分析和测量需重新计算。'
            'Ctrl+Z 恢复原图与取景。'))
        self.status = _label('')
        self.content.addWidget(self.status)
        self.content.addStretch()

        self.footer.addStretch()
        self.apply_button = action_button('计算预览', 'eye', role='primary')
        self.cancel_button = QtWidgets.QPushButton('取消')
        self.footer.addWidget(self.apply_button)
        self.footer.addWidget(self.cancel_button)
        self.apply_button.clicked.connect(self.accept)
        self.cancel_button.clicked.connect(self.reject)
        for index, field in enumerate(self.size_fields):
            field.valueChanged.connect(lambda value, axis=index: self._size_changed(axis, value))
        self.interpolation.currentIndexChanged.connect(self._interpolation_changed)
        self.antialias.toggled.connect(self._antialias_changed)
        self._refresh()
        self._finish()

    @staticmethod
    def _combo(items):
        combo = QtWidgets.QComboBox()
        combo.setMinimumWidth(0)
        combo.setMinimumContentsLength(6)
        combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        for title, value in items:
            combo.addItem(title, value)
        return combo

    def _size_changed(self, axis, value):
        mode = self.ratio.currentData()
        linked = range(3) if mode == 'xyz' else range(2) if mode == 'xy' else ()
        if axis in linked and self._source_xyz[axis] != 1:
            denominator = self._source_xyz[axis]
            for index in linked:
                if index == axis or self._source_xyz[index] == 1:
                    continue
                # Exact rational rounding half-up; never compound rounded drafts.
                count = (2 * self._source_xyz[index] * value + denominator) // (2 * denominator)
                field = self.size_fields[index]
                blocker = QtCore.QSignalBlocker(field)
                field.setValue(min(field.maximum(), max(2, count)))
                del blocker
        self._refresh()

    def _interpolation_changed(self, *_):
        linear = self.interpolation.currentData() == 'linear'
        self.antialias.setEnabled(linear)
        blocker = QtCore.QSignalBlocker(self.antialias)
        self.antialias.setChecked(self._linear_antialias if linear else False)
        del blocker
        self._refresh()

    def _antialias_changed(self, checked):
        if self.interpolation.currentData() == 'linear':
            self._linear_antialias = checked
        self._refresh()

    def _geometry(self):
        # Keep the configuration import independent of the separately owned core.
        from weiview.preprocessing.resample_3d import resample_geometry
        return resample_geometry(self._shape[-3:], self._spacing,
                                 tuple(field.value() for field in self.size_fields))

    def parameters(self):
        """Return a fresh three-key, geometry-validated host request."""
        geometry = self._geometry()
        method = self.interpolation.currentData()
        return dict(size_xyz=tuple(geometry['size_xyz']), interpolation=method,
                    antialias=self.antialias.isChecked() if method == 'linear' else False)

    def _refresh(self):
        try:
            geometry = self._geometry()
        except (ValueError, TypeError, OverflowError) as error:
            self.output_summary.setText('输出几何无效，无法估算输出数组。')
            self.output_summary.setToolTip('')
            self.status.setText('三维重采样配置无效：' + str(error))
            self.apply_button.setEnabled(False)
        else:
            linear = self.interpolation.currentData() == 'linear'
            dtype = 'float64' if linear else str(self._source_dtype)
            itemsize = 8 if linear else self._source_dtype.itemsize
            shape = (self._frames, self._channels) + tuple(geometry['shape_zyx'])
            allocation = math.prod(shape) * itemsize
            size_text = ' × '.join(str(value) for value in geometry['size_xyz'])
            spacing_text = ' × '.join(format(value, '.4g') for value in geometry['spacing'])
            self.output_summary.setText(
                f'结果 XYZ：{size_text}\n间距 XYZ：{spacing_text} {self._unit}\n'
                f'输出：{allocation / 1024**3:.4g} GiB · {dtype}（非总内存峰值）')
            exact = ' × '.join(format(value, '.17g') for value in geometry['spacing'])
            self.output_summary.setToolTip(
                f'结果 XYZ 间距（完整精度）：{exact} {self._unit}\n'
                f'输出数组：{allocation} 字节；仅输出大小，非总内存峰值。')
            changed = tuple(geometry['size_xyz']) != self._source_xyz
            self.apply_button.setEnabled(changed)
            self.status.setText(
                '点击“计算预览”查看结果。' if changed else '尺寸未变，请调整输出尺寸。')
        self.status.setAccessibleName(self.status.text())

    def accept(self):
        self._refresh()
        if self.apply_button.isEnabled():
            super().accept()
