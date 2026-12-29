"""Live material drafts for scene objects, with explicit commit and reset."""
from PyQt5 import QtCore, QtWidgets

from weiview.app.widgets import ParameterNumber, action_button, add_slider_field, icon
from weiview.preprocessing.image_processing_ui import ImageProcessWindow, _label
from weiview.scene.object_materials import MATERIAL_PRESETS, material_preset, validate_style


_FIELDS = (('ambient', '环境光'), ('diffuse', '漫反射'), ('specular', '高光强度'), ('specular_power', '高光集中度'))


class ObjectMaterialDialog(ImageProcessWindow):
    previewRequested = QtCore.pyqtSignal(object)

    def __init__(self, style, kind, *, name='', parent=None):
        super().__init__(parent)
        self.kind = kind
        self.original = validate_style(style)
        self._loading = True
        self._shell('对象材质与光照', (462, 664))
        if parent is not None and parent.isVisible():
            self.move(parent.mapToGlobal(QtCore.QPoint(12, 72)))
        self.content.addWidget(_label('对象 · ' + name))
        surface = QtWidgets.QGroupBox('外观')
        form = QtWidgets.QFormLayout(surface)
        self.content.addWidget(surface)
        self.preset = QtWidgets.QComboBox()
        self.preset.setAccessibleName('材质预设')
        self.preset.addItem(icon('sliders-horizontal'), '当前设置', None)
        for key, title in MATERIAL_PRESETS:
            if key in ('subject', 'context'):
                self.preset.addItem(icon('sun' if key == 'subject' else 'blend'), title, key)
            else:
                self.preset.addItem(title, key)
        self.preset.setSizeAdjustPolicy(self.preset.AdjustToMinimumContentsLengthWithIcon)
        self.preset.setMinimumContentsLength(8)
        form.addRow('材质预设', self.preset)
        self.numbers = {'opacity': ParameterNumber(style['opacity'])}
        add_slider_field(form, '不透明度', self.numbers['opacity'], 0., 1.)
        self.representation = QtWidgets.QComboBox()
        for title, key in [('实体', 'surface'), ('线框', 'wireframe'), ('顶点', 'points')]:
            self.representation.addItem(title, key)
        form.addRow('几何显示', self.representation)

        self.light_group = QtWidgets.QGroupBox('明暗与高光')
        self.light_group.setCheckable(True)
        self.light_group.setObjectName('MaterialLighting')
        self.content.addWidget(self.light_group)
        light = QtWidgets.QFormLayout(self.light_group)
        for key, title in _FIELDS:
            self.numbers[key] = ParameterNumber(style['material'][key])
            add_slider_field(light, title, self.numbers[key], 0., 128. if key == 'specular_power' else 1.)
        self.interpolation = QtWidgets.QComboBox()
        for title, key in [('平面 · Flat', 'flat'), ('平滑 · Gouraud', 'gouraud'), ('逐像素 · Phong', 'phong')]:
            self.interpolation.addItem(title, key)
        light.addRow('着色插值', self.interpolation)
        self.description = _label('')
        self.content.addWidget(self.description)
        self.error = _label('')
        self.content.addWidget(self.error)
        self.content.addStretch()

        self.live = QtWidgets.QCheckBox('即时预览')
        self.live.setChecked(kind != 'external')
        self.live.setVisible(kind != 'external')
        self.live.setToolTip('取消勾选对照原材质。应用后可随项目保存或记录关键帧。')
        self.reset_button = action_button('还原', 'rotate-ccw')
        self.reset_button.setToolTip('恢复打开窗口时的材质。')
        self.reset_button.clicked.connect(lambda: self._set(self.original, None))
        self.cancel_button = QtWidgets.QPushButton('取消')
        self.cancel_button.clicked.connect(self.reject)
        self.apply_button = action_button('应用', 'check', role='primary')
        self.apply_button.clicked.connect(self._apply)
        self.footer.addWidget(self.live)
        self.footer.addWidget(self.reset_button)
        self.footer.addStretch()
        self.footer.addWidget(self.cancel_button)
        self.footer.addWidget(self.apply_button)
        for field in self.numbers.values():
            field.textChanged.connect(self._changed)
        self.light_group.toggled.connect(self._changed)
        self.interpolation.currentIndexChanged.connect(self._changed)
        self.representation.currentIndexChanged.connect(self._changed)
        self.preset.currentIndexChanged.connect(self._preset_changed)
        self.live.toggled.connect(self._validate)
        self._set(self.original, None)
        self._finish()

    def _set(self, style, preset):
        self._loading = True
        for key, control in self.numbers.items():
            control.setValue(style['opacity'] if key == 'opacity' else style['material'][key])
        self.light_group.setChecked(style['material']['lighting'])
        self.interpolation.setCurrentIndex(self.interpolation.findData(style['material']['interpolation']))
        self.representation.setCurrentIndex(self.representation.findData(style['material']['representation']))
        self.preset.setItemText(0, '当前设置')
        self.preset.setCurrentIndex(self.preset.findData(preset))
        self._loading = False
        self._validate()

    def _preset_changed(self):
        if not self._loading:
            key = self.preset.currentData()
            self._set(material_preset(key, self.kind) if key else self.original, key)

    def parameters(self):
        material = {key: self.numbers[key].value() for key, _ in _FIELDS}
        material.update(lighting=self.light_group.isChecked(), interpolation=self.interpolation.currentData(),
                        representation=self.representation.currentData())
        return validate_style(dict(material=material, opacity=self.numbers['opacity'].value()))

    def _changed(self):
        if not self._loading:
            with QtCore.QSignalBlocker(self.preset):
                self.preset.setItemText(0, '自定义')
                self.preset.setCurrentIndex(0)
            self._validate()

    def _validate(self):
        self.description.setText(
            '观察内部结构时，建议在「显示 → 三维渲染」开启「结构增强」，让半透明层按深度叠加。'
            if self.preset.currentData() == 'context' else
            '材质只改变显示。原始图像、几何和测量结果保持不变。')
        try:
            style = self.parameters()
        except (ValueError, TypeError, OverflowError):
            self.error.setText('请填写有效数值。高光集中度范围为 0–128，其他参数为 0–1。')
            self.error.show()
            self.apply_button.setEnabled(False)
            if not self.live.isChecked():
                self.previewRequested.emit(None)
            return
        self.error.hide()
        self.apply_button.setEnabled(True)
        self.previewRequested.emit(style if self.live.isChecked() else None)

    def _apply(self):
        self._validate()
        if self.apply_button.isEnabled():
            self.accept()
