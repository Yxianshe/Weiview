"""FLIM inspector layout shared by the 3D workspace and the standalone viewer."""
from PyQt5 import QtCore, QtWidgets

from weiview.app.widgets import action_button, icon, note
from weiview.scalar.scalar_controls import IntensityHistogram, PaletteCombo, RangeBar, ScalarHistogram


def _page(tabs, title, symbol):
    page = QtWidgets.QWidget()
    tabs.addTab(page, icon(symbol), title)
    layout = QtWidgets.QVBoxLayout(page)
    layout.setContentsMargins(8, 8, 8, 8)
    layout.setSpacing(5)
    return layout


def _edit(name, initial):
    field = QtWidgets.QLineEdit(str(initial))
    field.setMinimumWidth(0)
    field.setAccessibleName(name)
    return field


def _combo(name, choices):
    box = QtWidgets.QComboBox()
    box.setAccessibleName(name)
    box.setSizeAdjustPolicy(box.AdjustToMinimumContentsLengthWithIcon)
    box.setMinimumContentsLength(5)
    for label, key in choices:
        box.addItem(label, key)
    return box


def _row(layout, label, *controls):
    row = QtWidgets.QHBoxLayout()
    row.setSpacing(6)
    if label:
        title = QtWidgets.QLabel(label)
        title.setMinimumWidth(title.fontMetrics().horizontalAdvance('强度范围'))
        row.addWidget(title)
        title.setBuddy(controls[0])
    for field in controls:
        expand = isinstance(field, (QtWidgets.QLineEdit, QtWidgets.QAbstractSpinBox, QtWidgets.QComboBox))
        row.addWidget(field, int(expand))
    layout.addLayout(row)


def _details(layout, label):
    toggle = QtWidgets.QToolButton()
    toggle.setText(label)
    toggle.setProperty('disclosure', True)
    toggle.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
    toggle.setCheckable(True)
    toggle.setArrowType(QtCore.Qt.RightArrow)
    layout.addWidget(toggle)
    body = QtWidgets.QWidget()
    body.hide()
    layout.addWidget(body)
    fields = QtWidgets.QVBoxLayout(body)
    fields.setContentsMargins(0, 0, 0, 0)
    toggle.toggled.connect(body.setVisible)
    toggle.toggled.connect(lambda on: toggle.setArrowType(QtCore.Qt.DownArrow if on else QtCore.Qt.RightArrow))
    return fields


def _sources(d, layout):
    d.open_folder = action_button('选择数值切片文件夹…', 'folder-stack')
    d.open_file = action_button('选择数值体文件…', 'volume')
    layout.addWidget(d.open_folder)
    layout.addWidget(d.open_file)
    d.value_name = _edit('数值名称', '数值')
    d.value_unit = _edit('数值单位', '')
    d.value_unit.setPlaceholderText('单位')
    d.value_unit.setMaximumWidth(82)
    _row(layout, '色条标题', d.value_name, d.value_unit)
    axes = _details(layout, '坐标轴标题')
    d.axis_x, d.axis_y, d.axis_z = [_edit(axis+' 轴名称', axis) for axis in 'XYZ']
    _row(axes, 'X / Y / Z', d.axis_x, d.axis_y, d.axis_z)
    axes.addWidget(note('只更改名称，不改变数据顺序。'))


def _colors(d, layout, default_percentiles):
    d.palette = PaletteCombo()
    _row(layout, '伪彩', d.palette)
    d.lifetime_low = _edit('下限', 1)
    d.lifetime_high = _edit('上限', 4)
    d.auto_button = action_button('自动', 'scan-line')
    d.auto_button.setProperty('compact', True)
    d.auto_button.setToolTip('按有效信号百分位设置范围，也可双击色带。')
    _row(layout, '色阶范围', d.lifetime_low, QtWidgets.QLabel('–'), d.lifetime_high, d.auto_button)
    d.scalar_range = ScalarHistogram()
    layout.addWidget(d.scalar_range)
    d.reverse = QtWidgets.QCheckBox('反转色条')
    d.show_colorbar = QtWidgets.QCheckBox('显示色条')
    d.show_colorbar.setChecked(True)
    d.show_colorbar.setToolTip('显示或隐藏三维与投影的数值色条，原始数值不变。')
    _row(layout, '', d.reverse, d.show_colorbar)
    d.color_mode = _combo('映射模式', [('单变量伪彩', 'scalar'), ('数值 × 深度', 'scalar_depth')])
    _row(layout, '映射模式', d.color_mode)
    contrast = _details(layout, '自动范围与百分位')
    d.range_mode = _combo('对比度', [('宽范围 · 2–98%', (2, 98)), ('增强 · 10–90%', (10, 90)),
                                  ('局部 · 20–80%', (20, 80)), ('默认 · 0.3–99.7%', default_percentiles),
                                  ('自定义', None)])
    d.range_mode.setCurrentIndex(3)
    _row(contrast, '对比度', d.range_mode)
    d.percentile_low = _edit('自动范围下百分位', default_percentiles[0])
    d.percentile_high = _edit('自动范围上百分位', default_percentiles[1])
    _row(contrast, '百分位 %', d.percentile_low, QtWidgets.QLabel('–'), d.percentile_high)
    contrast.addWidget(note('自定义上下限后点击“自动”。仅调整显示范围，原始数值不变。'))


def _signal(d, layout, presets, opacity):
    # Show the mode in the next row. Keep the full preset name in the popup tooltip.
    d.render_preset = _combo('FLIM 渲染预设', [('自定义', None)] +
                             [(v[0].split(' · ')[0], k) for k, v in presets.items()])
    for i, values in enumerate(presets.values(), 1):
        d.render_preset.setItemData(i, values[0], QtCore.Qt.ToolTipRole)
    d.render_preset.setToolTip('套用三维方式、Gamma 和不透明度。保留强度范围、寿命色阶、色表和阈值。')
    d.compare_preset = action_button('对比', 'columns-2')
    d.compare_preset.setProperty('compact', True)
    d.compare_preset.setToolTip('切换应用预设前后的显示参数。')
    _row(layout, '渲染预设', d.render_preset, d.compare_preset)
    d.volume_mode = _combo('三维显示', [('最亮信号 · MIP', 'brightest'), ('透明叠加 · Blend', 'composite'),
                                   ('光照体渲染', 'shaded'), ('体内阴影 · 实验', 'shadow')])
    d.volume_mode.setToolTip('MIP 沿视线按原始强度选最亮的有效体素，用同一体素的寿命着色。三维方式与主工作区同步。')
    _row(layout, '三维显示', d.volume_mode)
    d.intensity_low = _edit('强度黑场', 0)
    d.intensity_high = _edit('强度白场', 100)
    _row(layout, '强度范围', d.intensity_low, QtWidgets.QLabel('–'), d.intensity_high)
    d.intensity_range = RangeBar(d.settings_widget)
    d.intensity_range.setAccessibleName('强度范围拖动条')
    d.intensity_range.hide()
    d.intensity_histogram = IntensityHistogram()
    d.threshold = _edit('强度阈值', 0)
    d.gamma = _edit('Gamma', 1)
    d.opacity = _edit('体不透明度', opacity)
    for name, field, limits in (('强度阈值', d.threshold, (0., 100.)), ('Gamma', d.gamma, (.1, 5.)),
                                ('不透明度', d.opacity, (0., 1.))):
        slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        slider.setRange(0, 10000)
        slider.setAccessibleName(name + '拖动条')
        slider._domain = limits
        field.setFixedWidth(72)
        d._sliders[field] = slider
        slider.valueChanged.connect(lambda value, field=field: d._slider_changed(field, value))
        _row(layout, name, slider, field)
    d.threshold_slider, d.gamma_slider, d.opacity_slider = (d._sliders[f] for f in (d.threshold, d.gamma, d.opacity))
    d.brightness_rgb = QtWidgets.QCheckBox('强度同时调亮度')
    d.brightness_rgb.setToolTip('开启后，切片按强度调整颜色亮度，不透明度单独控制。关闭后保留纯伪彩，强度只调透明度。')
    d.positive_only = QtWidgets.QCheckBox('仅显示正值')
    _row(layout, '', d.brightness_rgb, d.positive_only)
    layout.addWidget(d.intensity_histogram)


def _depth(d, layout):
    d.z_first, d.z_last = QtWidgets.QSpinBox(), QtWidgets.QSpinBox()
    for field, name in ((d.z_first, '起始 Z 层'), (d.z_last, '结束 Z 层')):
        field.setRange(1, d.reference.shape[-3])
        field.setKeyboardTracking(False)
        field.setAccessibleName(name)
    d.z_last.setValue(d.reference.shape[-3])
    _row(layout, 'Z 层范围', d.z_first, QtWidgets.QLabel('–'), d.z_last)
    d.projection_method = _combo('XY 投影', [('最亮体素对应数值', 'brightest'), ('强度加权平均数值', 'weighted')])
    _row(layout, 'XY 投影', d.projection_method)
    d.projection_method.setToolTip('最亮法按原始强度选取同一体素的数值。加权平均只统计范围内的有效体素。')
    d.depth_low = _edit('Depth 下限', 0)
    d.depth_high = _edit('Depth 上限', 1)
    _row(layout, '深度色阶', d.depth_low, QtWidgets.QLabel('–'), d.depth_high)
    d.depth_hint = note('在“色阶”中选“数值 × 深度”后可调深度色阶。首层深度为 0，单位与 Z 标定一致。')
    d.depth_hint.setToolTip('深度决定明暗，强度调节透明度，色相由所选色表决定。')
    layout.addWidget(d.depth_hint)


def build_settings(dialog, presets, opacity, percentiles):
    dialog.settings_widget = QtWidgets.QWidget()
    body = QtWidgets.QVBoxLayout(dialog.settings_widget)
    tabs = dialog.settings_tabs = QtWidgets.QTabWidget()
    body.addWidget(tabs)
    tabs.setIconSize(QtCore.QSize(16, 16))
    data = _page(tabs, '配对', 'flim')
    color = _page(tabs, '色阶', 'palette')
    signal = _page(tabs, '强度', 'chart-no-axes-column')
    depth = _page(tabs, '深度', 'layers')
    _sources(dialog, data)
    _colors(dialog, color, percentiles)
    _signal(dialog, signal, presets, opacity)
    _depth(dialog, depth)
    for layout in (data, color, signal, depth):
        layout.addStretch()
    tabs.setCurrentIndex(1)
    return dialog.settings_widget
