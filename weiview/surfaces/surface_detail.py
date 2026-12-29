"""Suggest a detail scale, separately offering an explicit Gaussian interpretation."""
from math import isfinite, log, sqrt

from PyQt5 import QtCore, QtWidgets

from weiview.app.widgets import note
from weiview.data_io.data import calibration_metadata
from weiview.measurements.calibration_core import can_convert_units, validate_spacing


def surface_detail(spacing_xyz, diameter):
    """Use the finer lateral spacing if X and Y sampling differ."""
    x, y, _ = validate_spacing(spacing_xyz)
    if not isfinite(diameter) or diameter <= 0:
        raise ValueError('请输入正的短轴长度。')
    return min(2 * min(x, y), diameter / 10)


class SurfaceDetailDialog(QtWidgets.QDialog):
    def __init__(self, host):
        super().__init__(host)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        self.setWindowTitle('表面细节建议')
        self.setMinimumWidth(390)
        layout = QtWidgets.QVBoxLayout(self)
        self.dataset = host.dataset
        self.result_label = QtWidgets.QLabel()
        self.result_label.setWordWrap(True)
        self.diameter = QtWidgets.QLineEdit()
        self.diameter.setPlaceholderText('在 XY 切片上测量最大目标的短轴')
        self.apply_button = QtWidgets.QPushButton('按半高全宽换算并填入 σ')
        self.apply_button.setProperty('role', 'primary')
        self.apply_button.setEnabled(False)
        self.apply_button.clicked.connect(self.apply_sigma)
        cancel = QtWidgets.QPushButton('取消')
        cancel.clicked.connect(self.reject)
        if self.dataset is not None:
            x, y, _ = self.dataset.spacing
            unit = self.dataset.unit
            layout.addWidget(note(f'体素间距　X {x:g}　Y {y:g} {unit}'))
            form = QtWidgets.QFormLayout()
            form.addRow(f'最大目标短轴 / {unit}', self.diameter)
            layout.addLayout(form)
            layout.addWidget(note('建议细节取 XY 较小间距的 2 倍与短轴长度的 1/10 中较小值。'))
        layout.addWidget(self.result_label)
        layout.addWidget(note('可选换算将建议细节视为高斯半高全宽，σ ≈ 细节 ÷ 2.355。只更改平滑 σ，背景扣除保持原值。'))
        buttons = QtWidgets.QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(cancel)
        buttons.addWidget(self.apply_button)
        layout.addLayout(buttons)
        self.diameter.textChanged.connect(self.update_suggestion)
        self.update_suggestion()

    def update_suggestion(self):
        self.apply_button.setEnabled(False)
        ds = self.dataset
        if ds is None:
            self.result_label.setText('请先打开图像。')
            return
        calibrated = calibration_metadata(ds)['calibrated_axes']
        if not can_convert_units(ds.unit, 'm') or not set('XY').issubset(calibrated):
            self.result_label.setText('请先在“体素尺寸与单位”中标定 XY 间距。')
            return
        try:
            detail = surface_detail(ds.spacing, float(self.diameter.text()))
        except ValueError:
            self.result_label.setText('输入大于 0 的短轴长度后显示建议。')
            return
        field = self.parent().sigma
        sigma = detail / sqrt(8 * log(2))
        self.sigma_value = round(sigma, field.decimals())
        summary = f'建议细节　{detail:.6g} {ds.unit}'
        if ds.shape[-3] > 1 and 'Z' not in calibrated:
            self.result_label.setText(summary + '　应用三维平滑前还需标定 Z。')
        elif self.sigma_value <= 0 or sigma > field.maximum():
            self.result_label.setText(summary + '　换算值超出当前 σ 的精度或范围。')
        else:
            self.result_label.setText(summary + f'　平滑 σ　{field.value():g} → {self.sigma_value:g} {ds.unit}')
            self.apply_button.setEnabled(True)

    def apply_sigma(self):
        host = self.parent()
        if host.dataset is self.dataset and host.kind_combo.currentData() == 'surface':
            host.sigma.setValue(self.sigma_value)
            self.accept()
        else:
            self.reject()


def install_detail_button(host):
    button = QtWidgets.QPushButton('按体素与目标短轴建议表面细节…')
    host.params.insertRow(host.params.getWidgetPosition(host.sigma)[0] + 1, button)
    button.clicked.connect(lambda: SurfaceDetailDialog(host).open())
    def update_visibility():
        button.setVisible(host.kind_combo.currentData() == 'surface')
    host.kind_combo.currentIndexChanged.connect(update_visibility)
    update_visibility()
    return button
