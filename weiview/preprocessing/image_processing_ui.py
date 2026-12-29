"""Shared processing shell and linked comparison, extracted from FlatField."""
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from weiview.app.theme import TOKENS

from weiview.data_io.data import sample_range
from weiview.app.screen_layout import fit_dialog_size
from weiview.app.widgets import NoWheelEdits, Sections, action_button, heading, icon, note


def _label(text):
    label = note(text)
    label.setTextFormat(QtCore.Qt.PlainText)
    label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
    label.setMinimumWidth(0)
    policy=QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Ignored,QtWidgets.QSizePolicy.Preferred)
    policy.setHeightForWidth(True)
    label.setSizePolicy(policy)
    return label


def _metadata(dataset, title=''):
    t, c, z, y, x = dataset.shape
    spacing = ' × '.join(format(value, '.12g') for value in dataset.spacing)
    label = _label(title + f'TCZYX：{t} × {c} × {z} × {y} × {x}；XYZ 尺寸：{x} × {y} × {z}\n'
                   f'XYZ 间距：{spacing} {dataset.unit}')
    exact = ' × '.join(format(value, '.17g') for value in dataset.spacing)
    label.setToolTip(f'XYZ 间距（完整精度）：{exact} {dataset.unit}')
    return label


class ImageProcessWindow(QtWidgets.QDialog):
    """Shared host skin, scrolling content, fixed actions and explicit activation."""

    def _shell(self, title, size):
        self.setWindowTitle('维观 · ' + title)
        self.resize(*size)
        self.setMinimumSize(360, 260)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setSpacing(10)
        header = QtWidgets.QFrame()
        header.setObjectName('DialogHeader')
        header_layout = QtWidgets.QVBoxLayout(header)
        header_layout.addWidget(heading(title))
        outer.addWidget(header)

        body = QtWidgets.QWidget()
        body.setMinimumWidth(0)
        self.content = QtWidgets.QVBoxLayout(body)
        self.content.setContentsMargins(8, 8, 8, 8)
        self.content.setSpacing(10)
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.scroll.setMinimumSize(0, 0)
        self.scroll.setWidget(body)
        outer.addWidget(self.scroll, 1)

        actions = QtWidgets.QFrame()
        actions.setObjectName('DialogActions')
        self.footer = QtWidgets.QHBoxLayout(actions)
        self.footer.setContentsMargins(10, 6, 10, 6)
        self.footer.setSpacing(6)
        outer.addWidget(actions)

    def _finish(self):
        self._wheel_guard = NoWheelEdits(self)
        for control in self.findChildren(QtWidgets.QWidget):
            control.installEventFilter(self)
            if isinstance(control, (QtWidgets.QAbstractSpinBox, QtWidgets.QComboBox,
                                    QtWidgets.QSlider, QtWidgets.QLineEdit)):
                control.installEventFilter(self._wheel_guard)
        self._reset_defaults()
        fit_dialog_size(self)

    def _reset_defaults(self):
        for button in self.findChildren(QtWidgets.QPushButton):
            button.setAutoDefault(False)
            button.setDefault(False)

    def showEvent(self, event):
        super().showEvent(event)
        self._reset_defaults()

    def eventFilter(self, obj, event):
        if event.type() == QtCore.QEvent.KeyPress and event.key() in (
                QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            event.accept()
            return True
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event):
        if event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            event.accept()
            return
        super().keyPressEvent(event)


class _LineProfile(QtWidgets.QWidget):
    """横穿两侧光标的原始信号，以各自体素间距共用横坐标。"""

    def __init__(self, before, after, channel):
        super().__init__()
        self.views = before, after
        self.channel = channel
        self.setAccessibleName('原图与结果的光标水平剖面')
        self.setMinimumHeight(110)
        self.setToolTip('显示穿过两侧光标的水平信号。横轴从第一个体素中心起算，纵轴为原始值。'
                        '长剖面等间隔抽样，非有限采样点处断开。XYZ 模式显示 XY 剖面。')

    def _lines(self):
        plane = self.views[0].visible_planes()[0]
        axis = int(plane == 'YZ')
        for view in self.views:
            x, y, z = view.indices
            volume = view.dataset.data[view.t, self.channel]
            row = volume[z, :, x] if axis else volume[z, y]
            # 限制每次重绘访问的像素数，不复制整张切片。
            indices = np.linspace(0, len(row) - 1, min(len(row), 2 * self.width()), dtype=int)
            yield indices * view.dataset.spacing[axis], row[indices], len(indices) < len(row)

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        lines = list(self._lines())
        values = np.concatenate([row for _, row, _ in lines])
        values = values[np.isfinite(values)]
        if not values.size:
            painter.setPen(QtGui.QColor(TOKENS['muted']))
            painter.drawText(self.rect(), QtCore.Qt.AlignCenter, '当前剖面没有有限值')
            return
        low, high = float(values.min()), float(values.max())
        length = max(positions[-1] for positions, _, _ in lines)
        plane = self.views[0].visible_planes()[0]
        unit = self.views[0].dataset.unit
        suffix = ' · 抽样' if any(sampled for _, _, sampled in lines) else ''
        painter.setPen(QtGui.QColor(TOKENS['muted']))
        caption = f'{plane[0]}  0 – {length:.4g} {unit}{suffix}'
        painter.drawText(4, 16, self.fontMetrics().elidedText(caption, QtCore.Qt.ElideMiddle, self.width() - 166))
        labels = f'{low:.4g}', f'{high:.4g}'
        left = max(self.fontMetrics().horizontalAdvance(text) for text in labels) + 10
        area = self.rect().adjusted(left, 26, -8, -10)
        painter.drawText(2, area.top() + 5, labels[1])
        painter.drawText(2, area.bottom() + 5, labels[0])
        painter.setPen(QtGui.QColor(TOKENS['border_high']))
        painter.drawRect(area)
        for i, (positions, row, _) in enumerate(lines):
            pen = QtGui.QPen(QtGui.QColor(TOKENS[('accent', 'success')[i]]), 1.6)
            if i:
                pen.setStyle(QtCore.Qt.DashLine)
            painter.setPen(pen)
            offset = self.width() - 152 + i * 76
            painter.drawLine(offset, 11, offset + 28, 11)
            painter.drawText(offset + 33, 16, ('原图', '结果')[i])
            path = QtGui.QPainterPath()
            previous = False
            for x, y in zip(positions, row):
                if not np.isfinite(y):
                    previous = False
                    continue
                ratio = (float(y) - low) / (high - low) if high > low else .5
                point = QtCore.QPointF(area.left() + x / (length or 1) * (area.width() - 1),
                                       area.bottom() - ratio * (area.height() - 1))
                if previous:
                    path.lineTo(point)
                else:
                    painter.drawPoint(point)
                    path.moveTo(point)
                previous = True
            painter.drawPath(path)


class ImageComparisonDialog(ImageProcessWindow):
    """Modeless linked comparisons; signals request host-owned apply/export work."""
    applyRequested = QtCore.pyqtSignal()
    exportRequested = QtCore.pyqtSignal()

    def __init__(self, source, derived, summary, channel, frame, parent=None, *,
                 title='结果对比', description='', counts_text='', position_mapper=None,
                 policy_text=None):
        super().__init__(parent)
        self.setWindowModality(QtCore.Qt.NonModal)
        self._task_enabled = True
        self.source, self.derived = source, derived
        self._shell(title, (1040, 790))
        self.details = QtWidgets.QGroupBox('参数与数据范围')
        details = QtWidgets.QVBoxLayout(self.details)
        self.source_metadata = _metadata(source, '原图 · ')
        self.derived_metadata = _metadata(derived, '结果 · ')
        for label in (self.source_metadata, self.derived_metadata, _label(description), _label(counts_text)):
            if label.text():
                details.addWidget(label)
        self.details.hide()
        self.content.addWidget(self.details)
        self.channel = channel

        # Selected-channel views across T: sample_range gathers a bounded sample
        # even for noncontiguous arrays; no full-volume or channel copy is made.
        ranges = [sample_range(dataset.data[:, channel], max_samples=262144)
                  for dataset in (source, derived)]
        low = min(pair[0] for pair in ranges)
        high = max(pair[1] for pair in ranges)
        self.display_range = (low, high)
        self.individual_ranges = ranges
        self.range_label=_label(
            f'共同显示范围：[{low:.17g}, {high:.17g}]；线性灰度，gamma = 1；C = {channel + 1}。'
            '源图和结果各最多采样 262144 个所选通道值（涵盖全部 T），取两侧范围的并集；'
            '切换时间不改变范围。仅显示按此范围裁剪，不改变数据。')
        details.addWidget(self.range_label)

        toolbar = QtWidgets.QBoxLayout(QtWidgets.QBoxLayout.LeftToRight)
        controls = QtWidgets.QHBoxLayout()
        toolbar.addLayout(controls)
        controls.addWidget(QtWidgets.QLabel(f'C {channel + 1}   T'))
        self.time_spin = QtWidgets.QSpinBox()
        self.time_spin.setRange(1, source.n_frames)
        self.time_spin.setValue(frame + 1)
        self.time_spin.setAccessibleName('时间帧（从 1 开始）')
        self.time_spin.setToolTip('同时切换原图和结果的时间帧，保留 XYZ 位置。')
        controls.addWidget(self.time_spin)
        self.plane = QtWidgets.QComboBox()
        for plane in ('XY', 'XZ', 'YZ'):
            self.plane.addItem(icon('view-' + plane.lower()), plane)
        self.plane.setAccessibleName('对比切面')
        controls.addWidget(self.plane)
        self.xyz = QtWidgets.QCheckBox('三切面')
        controls.addWidget(self.xyz)
        controls.addStretch()
        controls = QtWidgets.QHBoxLayout()
        toolbar.addLayout(controls)
        self.individual_levels = QtWidgets.QCheckBox('独立灰度')
        self.individual_levels.setToolTip(
            '归一化后结果过暗时，可分别拉伸原图与结果。独立灰度下两侧明暗不可直接比较，'
            '原始数据、光标读数和信号剖面保持不变。')
        controls.addWidget(self.individual_levels)
        self.profile_toggle = QtWidgets.QCheckBox('信号剖面')
        controls.addWidget(self.profile_toggle)
        self.details_toggle = action_button('参数与范围', 'sliders-horizontal')
        self.details_toggle.setCheckable(True)
        self.details_toggle.toggled.connect(self.details.setVisible)
        controls.addWidget(self.details_toggle)
        self.content.insertLayout(0, toolbar)

        self.before, self.after = Sections(), Sections()
        comparison = self.comparison = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.comparison_controls = toolbar
        comparison.setChildrenCollapsible(False)
        comparison.setHandleWidth(9)
        self.readouts = []
        for title, dataset, sections in (('原图', source, self.before), ('结果', derived, self.after)):
            group = QtWidgets.QWidget()
            group_layout = QtWidgets.QVBoxLayout(group)
            group_layout.setContentsMargins(0, 0, 0, 0)
            header = QtWidgets.QHBoxLayout()
            header.setContentsMargins(0, 0, 8, 0)
            header.addWidget(heading(title))
            value = _label('')
            value.setAlignment(QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter)
            self.readouts.append(value)
            header.addWidget(value, 1)
            group_layout.addLayout(header)
            group_layout.addWidget(sections, 1)
            states = [dict(low=low, high=high, gamma=1., color=[1., 1., 1.], visible=i == channel)
                      for i in range(dataset.n_channels)]
            sections.set_dataset(dataset, states, frame)
            sections.set_mode(False)
            comparison.addWidget(group)
        comparison.setMinimumHeight(260)
        comparison.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        self.content.insertWidget(1, comparison, 1)
        self.individual_levels.toggled.connect(self._update_levels)
        self.profile = _LineProfile(self.before, self.after, channel)
        self.profile.hide()
        self.content.insertWidget(2, self.profile)
        self.profile_toggle.toggled.connect(self.profile.setVisible)
        self.profile_toggle.toggled.connect(self._fit_comparison)
        self.details_toggle.toggled.connect(self._fit_comparison)
        self._position_mapper=position_mapper;self._linking_position=False
        self.before.cursorChanged.connect(lambda:self._link_position(self.before,self.after))
        self.after.cursorChanged.connect(lambda:self._link_position(self.after,self.before))
        if position_mapper is not None:self._link_position(self.before,self.after)
        self.time_spin.valueChanged.connect(self._set_frame)
        self.xyz.toggled.connect(self.before.set_mode)
        self.xyz.toggled.connect(self.after.set_mode)
        self.xyz.toggled.connect(self.plane.setDisabled)
        self.xyz.toggled.connect(self.profile.update)
        self.plane.currentTextChanged.connect(self.before.set_slice_plane)
        self.plane.currentTextChanged.connect(self.after.set_slice_plane)
        self.plane.currentTextChanged.connect(self.profile.update)
        self._update_readouts()

        self.policy = _label(policy_text or '应用后需重新分析。Ctrl+Z 恢复原图、分析和 FLIM 配对。')
        self.layout().insertWidget(self.layout().count() - 1, self.policy)
        self.fit_button = action_button('适应窗口', 'maximize')
        self.fit_button.clicked.connect(self.before.fit_canvases)
        self.fit_button.clicked.connect(self.after.fit_canvases)
        self.footer.addWidget(self.fit_button)
        self.footer.addStretch()
        self.apply_button = action_button('应用到工作区', 'check', role='primary')
        self.export_button = action_button('导出结果', 'file-down')
        self.close_button = QtWidgets.QPushButton('关闭预览')
        for button in (self.apply_button, self.export_button, self.close_button):
            self.footer.addWidget(button)
        self.apply_button.clicked.connect(self._request_apply)
        self.export_button.clicked.connect(self._request_export)
        self.close_button.clicked.connect(self.close)
        self._finish()

    def showEvent(self, event):
        super().showEvent(event)
        self.plane.setCurrentText(self.before.slice_plane)
        self._fit_comparison()

    def eventFilter(self, obj, event):
        if event.type() == QtCore.QEvent.Resize and obj is self.scroll.viewport():
            self._fit_comparison()
        return super().eventFilter(obj, event)

    def _fit_comparison(self):
        viewport = self.scroll.viewport()
        narrow = viewport.width() < 660
        self.comparison_controls.setDirection(
            QtWidgets.QBoxLayout.TopToBottom if narrow else QtWidgets.QBoxLayout.LeftToRight)
        self.comparison.setOrientation(QtCore.Qt.Vertical if narrow else QtCore.Qt.Horizontal)
        self.comparison.setMinimumHeight(480 if narrow else 260)
        margins = self.content.contentsMargins()
        controls = self.comparison_controls.sizeHint().height() + self.content.spacing()
        available = viewport.height() - controls - margins.top() - margins.bottom()
        if not self.profile.isHidden():
            available -= self.profile.minimumHeight() + self.content.spacing()
        if not self.details.isHidden():
            available -= self.details.sizeHint().height() + self.content.spacing()
        self.comparison.setMaximumHeight(max(self.comparison.minimumHeight(), available))

    def _update_levels(self, independent):
        for view, levels in zip((self.before, self.after), self.individual_ranges):
            low, high = levels if independent else self.display_range
            view.states[self.channel].update(low=low, high=high)
            view.refresh()
        if independent:
            self._common_range_text = self.range_label.text()
            ranges = '，'.join(f'{name} [{low:.6g}, {high:.6g}]'
                             for name, (low, high) in zip(('原图', '结果'), self.individual_ranges))
            self.range_label.setText(f'独立灰度，明暗不可直接比较。{ranges}。显示拉伸不改变原始值。')
        else:
            self.range_label.setText(self._common_range_text)

    def _update_readouts(self):
        for view, label in zip((self.before, self.after), self.readouts):
            x, y, z = view.indices
            value = view.dataset.data[view.t, self.channel, z, y, x]
            label.setText(f'XYZ  {x + 1}, {y + 1}, {z + 1}   ·   {value:.6g}')
            label.setToolTip(f'与切片滑条一致，XYZ 从 1 开始。数组索引 [{z}, {y}, {x}]（ZYX），原始值 {value}。')
        self.profile.update()

    def _link_position(self,source,target):
        if self._linking_position:return
        self._linking_position=True
        try:
            indices=source.indices if self._position_mapper is None else self._position_mapper(source.dataset,target.dataset,source.indices)
            target.set_position(indices)
        finally:self._linking_position=False
        self._update_readouts()

    def _set_frame(self, one_based):
        for sections in (self.before, self.after):
            sections.t = one_based - 1
            sections.refresh()
        self._update_readouts()

    def set_task_enabled(self, enabled):
        """Host busy gate; close and scientific navigation remain available."""
        self._task_enabled = bool(enabled)
        self.apply_button.setEnabled(self._task_enabled)
        self.export_button.setEnabled(self._task_enabled)

    def _request_apply(self):
        if self._task_enabled:
            self.applyRequested.emit()

    def _request_export(self):
        if self._task_enabled:
            self.exportRequested.emit()
