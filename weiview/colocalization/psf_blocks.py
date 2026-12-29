"""Optional mapping of measured PSF widths to the existing permutation grid."""
from decimal import Decimal
from math import ceil, isfinite

from PyQt5 import QtCore, QtWidgets

from weiview.app.widgets import note
from weiview.data_io.data import calibration_metadata
from weiview.measurements.calibration_core import can_convert_units, validate_spacing


def psf_blocks(spacing_xyz, widths):
    """Cover one measured FWHM per sampled axis. A single plane has depth one."""
    spacing = validate_spacing(spacing_xyz)
    if len(widths) not in (2, 3) or not all(isfinite(w) and w > 0 for w in widths):
        raise ValueError('需要各轴正的半高全宽。')
    # Keep exact decimal multiples from crossing an integer voxel boundary.
    blocks = tuple(ceil(Decimal(str(width)) / Decimal(str(step)))
                   for width, step in zip(widths, spacing))
    return blocks if len(blocks) == 3 else (*blocks, 1)


class PsfBlocksDialog(QtWidgets.QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self.setWindowTitle('由 PSF 换算置换块宽')
        self.setMinimumWidth(370)
        layout = QtWidgets.QVBoxLayout(self)
        ds = parent.dataset
        axes = 'XY' if ds.shape[-3] == 1 else 'XYZ'
        layout.addWidget(note('请输入实测的点扩散函数半高全宽（FWHM）。每轴除以对应体素间距后向上取整，仅用于随机块置换。'))
        form = QtWidgets.QFormLayout()
        self.widths = []
        for axis, step in zip(axes, ds.spacing):
            field = QtWidgets.QLineEdit()
            field.setPlaceholderText(f'体素间距 {step:g} {ds.unit}')
            form.addRow(f'{axis} 半高全宽 / {ds.unit}', field)
            self.widths.append(field)
            field.textChanged.connect(self.update_blocks)
        layout.addLayout(form)
        if axes == 'XY':
            layout.addWidget(note('单层数据固定使用 1 层，不需要 Z 方向的 PSF。'))
        self.result_label = QtWidgets.QLabel()
        self.result_label.setWordWrap(True)
        layout.addWidget(self.result_label)
        buttons = QtWidgets.QHBoxLayout()
        buttons.addStretch()
        cancel = QtWidgets.QPushButton('取消')
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        self.apply_button = QtWidgets.QPushButton('填入置换块宽')
        self.apply_button.setProperty('role', 'primary')
        self.apply_button.clicked.connect(self.apply_blocks)
        buttons.addWidget(self.apply_button)
        layout.addLayout(buttons)
        calibrated = calibration_metadata(ds)['calibrated_axes']
        self.calibrated = can_convert_units(ds.unit, 'm') and set(axes).issubset(calibrated)
        self.update_blocks()

    def update_blocks(self):
        self.apply_button.setEnabled(False)
        if not self.calibrated:
            self.result_label.setText('请先在“体素尺寸与单位”中标定各采样轴。')
            return
        parent = self.parent()
        try:
            widths = tuple(float(field.text()) for field in self.widths)
            self.blocks = psf_blocks(parent.dataset.spacing, widths)
        except ValueError:
            self.result_label.setText('各轴半高全宽均须大于 0。')
            return
        if any(n > field.maximum() for n, field in zip(self.blocks, parent.blocks)):
            self.result_label.setText('换算结果超出块宽范围，请核对单位与体素间距。')
            return
        size = ' × '.join(map(str, self.blocks))
        self.result_label.setText(f'置换块宽 XYZ　{size} 体素')
        self.apply_button.setEnabled(True)

    def apply_blocks(self):
        parent = self.parent()
        if not parent.source_valid() or not parent.randomize.isChecked():
            self.reject()
            return
        if tuple(field.value() for field in parent.blocks) != self.blocks:
            for field, n in zip(parent.blocks, self.blocks):
                with QtCore.QSignalBlocker(field):
                    field.setValue(n)
            parent.changed()
        self.accept()
