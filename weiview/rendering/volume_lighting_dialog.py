"""Choose an ordinary volume preset, tune its lighting and preview the draft."""
from PyQt5 import QtCore, QtWidgets
from weiview.app.widgets import spin
from weiview.preprocessing.image_processing_ui import ImageProcessWindow, _label
from weiview.rendering.render_modes import RENDER_MODES, RENDER_MODE_LABELS
from weiview.rendering.volume_lighting import (LIGHTING_FIELDS, LIT_VOLUME_MODES, VOLUME_PRESETS,
                                               default_volume_lighting)


class VolumeLightingDialog(ImageProcessWindow):
    previewRequested = QtCore.pyqtSignal(object)

    def __init__(self, mode, appearance, *, parent=None):
        super().__init__(parent)
        self.original_mode = mode
        self.original_lighting = appearance.get('volume_lighting') or default_volume_lighting(appearance['volume_quality'])
        self.mode = mode
        self._shell('体渲染预设与参数', (510, 570))
        setup = QtWidgets.QFormLayout()
        self.preset = QtWidgets.QComboBox()
        self.preset.addItem('当前设置', 'current')
        for key, (title, _, _) in VOLUME_PRESETS.items():
            self.preset.addItem(title, key)
        self.preset.setAccessibleName('体渲染预设')
        setup.addRow('渲染预设', self.preset)
        self.mode_label = _label('')
        setup.addRow('渲染方式', self.mode_label)
        self.content.addLayout(setup)
        self.content.addWidget(_label('各通道的色阶、Gamma 和不透明度在「显示」页调节。'))

        self.lighting = QtWidgets.QGroupBox('体光照')
        lighting = QtWidgets.QFormLayout(self.lighting)
        self.camera_light = QtWidgets.QCheckBox('采用随相机单灯')
        self.camera_light.setToolTip('应用后以一盏相机灯替换当前场景光源。取消勾选会沿用场景光源。')
        lighting.addRow(self.camera_light)
        self.shadow = QtWidgets.QGroupBox('体内阴影')
        shadow = QtWidgets.QFormLayout(self.shadow)
        self.fields = {}
        for key, title, low, high in LIGHTING_FIELDS:
            control = spin(low, low, high, decimals=3)
            control.setSingleStep(.025 if high == 1 else 1.)
            control.setAccessibleName(title)
            form = shadow if key.startswith('shadow_') else lighting
            form.addRow(title, control)
            self.fields[key] = control
        self.fields['ambient'].setToolTip('提亮没有直接照亮的细节。')
        self.fields['shadow_reach'].setToolTip('长距离阴影会增加渲染开销。')
        self.content.addWidget(self.lighting)
        self.content.addWidget(self.shadow)
        self.content.addStretch()
        self.preview_button = QtWidgets.QPushButton('预览')
        self.preview_button.clicked.connect(lambda: self.previewRequested.emit(self.parameters()))
        cancel = QtWidgets.QPushButton('取消')
        cancel.clicked.connect(self.reject)
        self.apply_button = QtWidgets.QPushButton('应用')
        self.apply_button.setProperty('role', 'primary')
        self.apply_button.clicked.connect(self.accept)
        self.footer.addWidget(self.preview_button)
        self.footer.addStretch()
        self.footer.addWidget(cancel)
        self.footer.addWidget(self.apply_button)
        self.preset.currentIndexChanged.connect(self._choose)
        self._choose()
        self._finish()

    def _choose(self):
        key = self.preset.currentData()
        _, self.mode, values = VOLUME_PRESETS.get(key, ('', self.original_mode, self.original_lighting))
        lit = self.mode in LIT_VOLUME_MODES
        self.mode_label.setText(RENDER_MODE_LABELS[RENDER_MODES.index(self.mode)])
        self.lighting.setVisible(lit)
        self.shadow.setVisible(self.mode == 'shadow')
        self.camera_light.setChecked(key in ('cells', 'shadow'))
        if values is not None:
            for field, value in values.items():
                self.fields[field].setValue(value)
        height = 640 if self.mode == 'shadow' else (540 if lit else 305)
        available = self.screen().availableGeometry().height() - 80
        self.resize(self.width(), min(height, available))

    def parameters(self):
        lit = self.mode in LIT_VOLUME_MODES
        lighting = {key: control.value() for key, control in self.fields.items()} if lit else None
        return self.mode, lighting, lit and self.camera_light.isChecked()
