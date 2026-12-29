"""Preview ordinary volume styles on the current camera without editing source pixels."""
from copy import deepcopy

from PyQt5 import QtCore, QtGui, QtWidgets

from weiview.app.screen_layout import fit_dialog_size
from weiview.app.widgets import action_button, icon, spin
from weiview.preprocessing.image_processing_ui import ImageProcessWindow, _label
from weiview.rendering.volume_lighting import (LIGHTING_FIELDS, LIT_VOLUME_MODES, VOLUME_PRESETS,
                                               default_volume_lighting)
from weiview.rendering.volume_style import STYLE_FIELDS, preset_style
from weiview.scene.scene_lights import appearance_with_lights


# Only explicit palette choices change the visible channels' display colors.
PALETTES = (
    ('青绿 / 琥珀', ((.18, .92, .89), (1., .51, .25), (.76, .53, 1.), (.9, .92, .35))),
    ('薄荷 / 紫罗兰', ((.21, .94, .75), (.85, .41, 1.), (1., .69, .26), (.28, .68, 1.))),
    ('金色 / 天蓝', ((1., .73, .24), (.24, .69, 1.), (.88, .37, .65), (.35, .96, .62))),
)
_MODE_HINTS = {
    'mip': '先沿视线取最大强度，再映射亮度。此模式不使用平滑。',
    'blend': '沿视线累积半透明信号。降低体密度可看到更深的结构。',
    'shaded': '用局部强度梯度表现形状。平滑过大会掩盖细小结构。',
    'shadow': '增加体内遮挡。旋转时暂时关闭阴影，松开后恢复。',
}
_SYMBOLS = {'mip': 'scan-line', 'blend': 'blend', 'shaded': 'sun', 'shadow': 'volume'}
_MODES = {'mip': 'MIP', 'blend': 'Blend', 'shaded': '光照', 'shadow': '阴影'}


def _swatch(colors):
    pixmap = QtGui.QPixmap(40, 24)
    painter = QtGui.QPainter(pixmap)
    for index, rgb in enumerate(colors[:2]):
        painter.fillRect(20 * index, 0, 20, 24, QtGui.QColor.fromRgbF(*rgb))
    painter.end()
    return QtGui.QIcon(pixmap)


class VolumeLightingDialog(ImageProcessWindow):
    previewRequested = QtCore.pyqtSignal(object)
    compareRequested = QtCore.pyqtSignal()

    def __init__(self, mode, appearance, *, parent=None):
        super().__init__(parent)
        self.original_mode = mode
        self.original = deepcopy(appearance)
        self.original_lighting = appearance.get('volume_lighting') or default_volume_lighting(appearance['volume_quality'])
        self.mode = mode
        self._loading = True
        self._shell('三维渲染 · 预设与打光', (460, 635))
        if parent is not None:
            # Leave the 3D canvas visible alongside the controls.
            self.move(parent.mapToGlobal(QtCore.QPoint(12, 72)))
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(130)
        self._timer.timeout.connect(self.preview)
        self.finished.connect(lambda *_: self._timer.stop())

        selector = QtWidgets.QHBoxLayout()
        self.preset = QtWidgets.QComboBox()
        self.preset.addItem(icon('sliders-horizontal'), '当前设置 · ' + _MODES[mode], 'current')
        for key, (title, render_mode, _) in VOLUME_PRESETS.items():
            self.preset.addItem(icon(_SYMBOLS[render_mode]), title, key)
        self.preset.setAccessibleName('体渲染预设')
        self.preset.setSizeAdjustPolicy(self.preset.AdjustToMinimumContentsLengthWithIcon)
        selector.addWidget(self.preset, 1)
        self.compare = action_button('四图对比', 'layout-grid')
        self.compare.setToolTip('在相同视角、时间和裁剪范围下渲染四种预设。')
        self.compare.clicked.connect(self._compare)
        selector.addWidget(self.compare)
        self.content.addLayout(selector)
        self.mode_label = _label('')
        self.content.addWidget(self.mode_label)
        self.tabs = QtWidgets.QTabBar()
        self.tabs.setExpanding(False)
        self.tabs.setDrawBase(False)
        self.tabs.addTab(icon('sliders-horizontal'), '画面')
        self.tabs.addTab(icon('sun'), '光照与阴影')
        self.tabs.setAccessibleName('渲染参数')
        self.content.addWidget(self.tabs)

        self.style_box = QtWidgets.QGroupBox('信号与细节')
        self.style_box.setObjectName('VolumeStyle')
        self.style_box.setCheckable(True)
        self.style_box.setToolTip('取消勾选可恢复传统亮度与透明度映射，停用显示平滑。')
        self.content.addWidget(self.style_box)
        style_form = QtWidgets.QFormLayout(self.style_box)
        self.style_fields = {}
        self._rows = {}
        for name, title, low, high in STYLE_FIELDS:
            self.style_fields[name] = self._slider(style_form, name, title, low, high)
        self.style_fields['cutoff'].setToolTip('按各通道 Gamma 后的相对亮度抑制背景，0 表示不抑制。')
        self.style_fields['gain'].setToolTip('1 为线性，增大时提亮中间调，保留黑白端点。')
        self.style_fields['density'].setToolTip('乘以通道不透明度。已手动设置透明度曲线的通道保持原曲线。')
        self.style_fields['depth'].setToolTip('随视角压暗后方信号，增强空间层次。设为 0 时各深度等亮。不会改变不透明度。')
        self.style_fields['sigma'].setToolTip(
            '高斯标准差，以原图最小体素间距为单位。各轴按实际间距换算，0 关闭。仅用于三维显示。')
        self.curve_hint = _label('手动设置的通道透明度曲线优先。')
        style_form.addRow(self.curve_hint)

        self.scene = QtWidgets.QGroupBox('通道和背景')
        self.content.addWidget(self.scene)
        scene_form = QtWidgets.QFormLayout(self.scene)
        self.palette_combo = QtWidgets.QComboBox()
        self.palette_combo.setIconSize(QtCore.QSize(20, 12))
        self.palette_combo.addItem('保留通道原色', None)
        for title, colors in PALETTES:
            self.palette_combo.addItem(_swatch(colors), title, colors)
        self.palette_combo.setToolTip('按可见通道顺序分配颜色。应用后切片同步，原始像素和定量结果不变。')
        scene_form.addRow('通道配色', self.palette_combo)
        self.background = QtWidgets.QComboBox()
        self.background.addItem('保留当前背景与外框', None)
        self.background.addItem('纯黑 · 隐藏外框', 'clean')
        self.background.addItem('纯黑 · 保留外框', 'black')
        self.background.addItem('深色渐变 · 保留外框', 'gradient')
        scene_form.addRow('画面', self.background)

        self.lighting = QtWidgets.QGroupBox('体光照')
        lighting = QtWidgets.QFormLayout(self.lighting)
        self.light_rig = QtWidgets.QComboBox()
        self.light_rig.addItem('保留当前光源', 'current')
        self.light_rig.addItem('相机正面柔光', 'front')
        self.light_rig.addItem('侧上主光 + 补光', 'studio')
        self.light_rig.setToolTip('选择新的布光会替换场景光源。可在「光源设置」里分别调节方向、颜色和强度。')
        lighting.addRow('布光', self.light_rig)
        self.shadow = QtWidgets.QGroupBox('体内阴影')
        shadow = QtWidgets.QFormLayout(self.shadow)
        self.fields = {}
        for name, title, low, high in LIGHTING_FIELDS:
            form = shadow if name.startswith('shadow_') else lighting
            self.fields[name] = self._slider(form, name, title, low, high)
        self.fields['ambient'].setToolTip('提亮没有直接照亮的细节。')
        self.fields['shadow_reach'].setToolTip('长距离阴影会增加渲染开销。')
        self.content.addWidget(self.lighting)
        self.content.addWidget(self.shadow)
        self.content.addStretch()
        self.live = QtWidgets.QCheckBox('即时预览')
        self.live.setChecked(True)
        self.preview_button = action_button('预览', 'eye')
        self.preview_button.clicked.connect(self.preview)
        self.restore_button = action_button('还原', 'rotate-ccw')
        self.restore_button.setToolTip('还原打开窗口时的模式、通道与光源。')
        self.restore_button.clicked.connect(self.restore)
        cancel = QtWidgets.QPushButton('取消')
        cancel.clicked.connect(self.reject)
        self.apply_button = action_button('应用', 'check', role='primary')
        self.apply_button.clicked.connect(self.accept)
        self.footer.addWidget(self.live)
        self.footer.addWidget(self.preview_button)
        self.footer.addWidget(self.restore_button)
        self.footer.addStretch()
        self.footer.addWidget(cancel)
        self.footer.addWidget(self.apply_button)
        self.preset.currentIndexChanged.connect(self._choose)
        self.tabs.currentChanged.connect(self._show_page)
        self.style_box.toggled.connect(self._changed)
        self.live.toggled.connect(self._changed)
        for field in (self.background, self.light_rig, self.palette_combo):
            field.currentIndexChanged.connect(self._changed)
        self._choose()
        self._finish()

    def _slider(self, form, key, title, low, high):
        label = QtWidgets.QLabel(title)
        row = QtWidgets.QWidget()
        row.setObjectName('VolumeSliderRow')
        layout = QtWidgets.QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        slider.setTracking(False)
        slider.setToolTip('拖动滑块，松开后更新预览。')
        slider.setAccessibleName(title + '滑条')
        factor = 1 if high > 10 else 100
        slider.setRange(round(low * factor), round(high * factor))
        field = spin(low, low, high, decimals=3)
        field.setFixedWidth(86)
        field.setSingleStep(1. if factor == 1 else .05)
        field.setAccessibleName(title)
        label.setBuddy(field)
        layout.addWidget(slider, 1)
        layout.addWidget(field)
        form.addRow(label, row)
        self._rows[key] = (label, row)

        def sync(value):
            with QtCore.QSignalBlocker(slider):
                slider.setValue(round(value * factor))
            self._changed()

        slider.valueChanged.connect(lambda value: field.setValue(value / factor))
        field.valueChanged.connect(sync)
        return field

    def _changed(self):
        if not self._loading:
            self._timer.stop()
            if self.live.isChecked():
                self._timer.start()

    def _compare(self):
        self._timer.stop()
        self.compareRequested.emit()

    def _show_page(self):
        lit = self.mode in LIT_VOLUME_MODES
        lighting = lit and self.tabs.currentIndex() == 1
        self.tabs.setVisible(lit)
        self.tabs.setTabText(1, '光照与阴影' if self.mode == 'shadow' else '光照')
        self.style_box.setVisible(not lighting)
        self.scene.setVisible(not lighting)
        self.lighting.setVisible(lighting)
        self.shadow.setVisible(lighting and self.mode == 'shadow')
        self.scroll.verticalScrollBar().setValue(0)

    def _choose(self):
        initial = self._loading
        self._loading = True
        key = self.preset.currentData()
        _, self.mode, lights = VOLUME_PRESETS.get(key, ('', self.original_mode, self.original_lighting))
        self.mode_label.setText(_MODE_HINTS[self.mode])
        if self.mode not in LIT_VOLUME_MODES:
            self.tabs.setCurrentIndex(0)
        self._show_page()
        if not self.isMaximized() and not self.isFullScreen():
            self.resize(self.width(), {'mip': 526, 'blend': 632}.get(self.mode, 680))
            fit_dialog_size(self)
        self.curve_hint.setVisible(self.mode != 'mip')
        style = (self.original.get('volume_style', {}).get(self.mode)
                 if key == 'current' else preset_style(self.mode))
        self.style_box.setChecked(style is not None)
        values = style or preset_style(self.mode)
        for name, field in self.style_fields.items():
            for widget in self._rows[name]:
                widget.setVisible(name in values)
            if name in values:
                field.setValue(values[name])
        for name, value in (lights or self.original_lighting).items():
            self.fields[name].setValue(value)
        self._loading = False
        if not initial:
            self._changed()

    def preview(self):
        self._timer.stop()
        self.previewRequested.emit(self.parameters())

    def choose_preset(self, key):
        with QtCore.QSignalBlocker(self.preset):
            self.preset.setCurrentIndex(self.preset.findData(key))
        self._choose()
        self.preview()

    def restore(self):
        self._timer.stop()
        self._loading = True
        self.background.setCurrentIndex(0)
        self.light_rig.setCurrentIndex(0)
        self.palette_combo.setCurrentIndex(0)
        with QtCore.QSignalBlocker(self.preset):
            self.preset.setCurrentIndex(0)
        self._choose()
        self.previewRequested.emit((self.original_mode, self.original, None))

    def parameters(self, comparison=None):
        state = deepcopy(self.original)
        if comparison is not None:
            _, mode, lighting = VOLUME_PRESETS[comparison]
            style = preset_style(mode)
        else:
            mode = self.mode
            lighting = {key: field.value() for key, field in self.fields.items()} if mode in LIT_VOLUME_MODES else None
            style = ({name: self.style_fields[name].value() for name in preset_style(mode)}
                     if self.style_box.isChecked() else None)
        if style is not None:
            state.setdefault('volume_style', {})[mode] = style
        elif 'volume_style' in state:
            state['volume_style'].pop(mode, None)
            if not state['volume_style']:
                del state['volume_style']
        if lighting is not None:
            if 'volume_lighting' in state or lighting != self.original_lighting:
                state['volume_lighting'] = lighting
            rig = self.light_rig.currentData()
            if rig == 'front':
                state = appearance_with_lights(state, [dict(id=1, name='相机主光')])
            elif rig == 'studio':
                state = appearance_with_lights(state, [
                    dict(id=1, name='主光', azimuth=-33., elevation=37.),
                    dict(id=2, name='补光', azimuth=46., elevation=-12., intensity=.34)])
        background = self.background.currentData()
        if background:
            state.update(background='black' if background == 'clean' else background,
                         frame_visible=background != 'clean')
        return mode, state, self.palette_combo.currentData()
