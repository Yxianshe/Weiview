"""Compact, linked channel controls. Histogram overlays are display-only."""

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from weiview.app.widgets import Histogram, spin, action_button
from weiview.data_io.data import histogram


class ChannelHistogram(Histogram):
    def __init__(self, host):
        super().__init__()
        self.host = host
        self.setMinimumHeight(116)
        self._curves = []
        self._key = None
        self.compare = QtWidgets.QCheckBox('叠加')
        self.compare.setChecked(True)
        self.compare.setToolTip('叠加其他可见通道的采样分布。横轴共用强度坐标，各通道对数计数独立归一化。')
        self.compare.toggled.connect(self.refresh_curves)

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh_curves()

    def refresh_curves(self):
        host = self.host
        if not self.isVisible():
            return
        ids = [c for c in host.render_ids() if c != host._display_channel
               and host.channels[c]['visible']] if host.dataset is not None and self.compare.isChecked() else []
        key = tuple((host._histogram_key(c), tuple(host.channels[c]['color'])) for c in ids)
        if self._key == key:
            return
        self._key = key
        self._curves = []
        for c in ids:
            counts, edges = histogram(host.dataset.volume(host.current_frame, c))
            values = np.log1p(counts)
            self._curves.append((edges[:-1]*.5 + edges[1:]*.5, values/max(values.max(), 1.),
                                 QtGui.QColor.fromRgbF(*host.channels[c]['color'])))
        self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self._curves:
            return
        painter = QtGui.QPainter(self)
        painter.setRenderHint(painter.Antialiasing)
        area = self._plot_rect()
        painter.setClipRect(area)
        for centers, heights, color in self._curves:
            line = QtGui.QPolygonF([QtCore.QPointF(self._x(x), area.bottom() - y * area.height())
                                    for x, y in zip(centers, heights)])
            painter.setPen(QtGui.QPen(color, 1.5))
            painter.drawPolyline(line)
        painter.end()


def _editor_row(layout, title, field):
    row = QtWidgets.QHBoxLayout()
    label = QtWidgets.QLabel(title)
    label.setFixedWidth(60)
    row.addWidget(label)
    slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
    slider.setAccessibleName(title)
    slider.setRange(round(field.minimum()*100), round(field.maximum()*100))
    field.setAccessibleName(title)
    field.setFixedWidth(76)
    slider.setValue(round(field.value()*100))
    slider.valueChanged.connect(lambda value: field.setValue(value/100))
    row.addWidget(slider, 1)
    row.addWidget(field)
    layout.addLayout(row)

    def sync():
        with QtCore.QSignalBlocker(slider):
            slider.setValue(round(field.value()*100))
    field.valueChanged.connect(sync)
    return sync


def channel_panel(host):
    panel = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(panel)
    layout.setContentsMargins(10, 7, 10, 8)
    layout.setSpacing(6)
    top = QtWidgets.QHBoxLayout()
    host.channel_combo = QtWidgets.QComboBox()
    host.channel_combo.setAccessibleName('当前通道')
    host.channel_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
    host.channel_combo.setMinimumContentsLength(6)
    host.channel_combo.currentIndexChanged.connect(host.channel_selected)
    host.channel_combo.currentTextChanged.connect(host.channel_combo.setToolTip)
    host.channel_on = QtWidgets.QCheckBox('显示')
    host.channel_on.setChecked(True)
    host.hist = ChannelHistogram(host)
    top.addWidget(host.channel_combo, 1)
    top.addWidget(host.channel_on)
    top.addWidget(host.hist.compare)
    layout.addLayout(top)
    layout.addWidget(host.hist)
    host.hist.rangeChanged.connect(host.histogram_range_changed)
    host.hist.autoRangeRequested.connect(host.auto_range)
    levels = QtWidgets.QHBoxLayout()
    host.low = spin(0, -1e12, 1e12)
    host.high = spin(65535, -1e12, 1e12)
    for label, field in [('黑场', host.low), ('白场', host.high)]:
        field.setAccessibleName(label)
        field.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        levels.addWidget(QtWidgets.QLabel(label))
        levels.addWidget(field, 1)
    layout.addLayout(levels)
    host.gamma = spin(1, .1, 5, 2)
    host.opacity = spin(.65, 0, 1, 2)
    host.opacity.setSingleStep(.1)
    host.opacity.setKeyboardTracking(True)
    host.sync_gamma_slider = _editor_row(layout, 'Gamma', host.gamma)
    host.sync_opacity_slider = _editor_row(layout, '不透明度', host.opacity)
    actions = QtWidgets.QHBoxLayout()
    host.color_button = QtWidgets.QPushButton('颜色')
    host.color_button.clicked.connect(host.change_color)
    auto = action_button('自动范围', 'scan-line')
    auto.clicked.connect(host.auto_range)
    host.auto_range_all_button = action_button('全通道自动', 'layers')
    host.auto_range_all_button.setToolTip('按当前帧各通道的 1% 和 99.7% 分位调整黑白场，含隐藏通道。')
    host.auto_range_all_button.setEnabled(False)
    host.auto_range_all_button.clicked.connect(host.auto_range_all)
    for button in (host.color_button, auto, host.auto_range_all_button):
        button.setProperty('compact', True)
        actions.addWidget(button, 1)
    layout.addLayout(actions)
    layout.addStretch()
    return panel
