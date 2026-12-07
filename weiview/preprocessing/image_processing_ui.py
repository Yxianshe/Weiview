"""Shared processing shell and linked comparison, extracted from FlatField."""
from PyQt5 import QtCore, QtWidgets

from weiview.data_io.data import sample_range
from weiview.app.screen_layout import fit_dialog_size
from weiview.app.widgets import NoWheelEdits, Sections, heading, note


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
        self.source_metadata=_metadata(source,'原图\n');self.content.addWidget(self.source_metadata)
        self.derived_metadata=_metadata(derived,'结果\n');self.content.addWidget(self.derived_metadata)
        self.content.addWidget(_label(description))
        self.content.addWidget(_label(counts_text))

        # Selected-channel views across T: sample_range gathers a bounded sample
        # even for noncontiguous arrays; no full-volume or channel copy is made.
        ranges = [sample_range(dataset.data[:, channel], max_samples=262144)
                  for dataset in (source, derived)]
        low = min(pair[0] for pair in ranges)
        high = max(pair[1] for pair in ranges)
        self.display_range=(low,high)
        self.range_label=_label(
            f'共同显示范围：[{low:.17g}, {high:.17g}]；线性灰度，gamma = 1；C = {channel + 1}。'
            '源图和结果各最多采样 262144 个所选通道值（涵盖全部 T），取两侧范围的并集；'
            '切换时间不改变范围。仅显示按此范围裁剪，不改变数据。')
        self.content.addWidget(self.range_label)

        controls = QtWidgets.QHBoxLayout()
        controls.addWidget(QtWidgets.QLabel('时间帧'))
        self.time_spin = QtWidgets.QSpinBox()
        self.time_spin.setRange(1, source.n_frames)
        self.time_spin.setValue(frame + 1)
        self.time_spin.setAccessibleName('时间帧（从 1 开始）')
        self.time_spin.setToolTip('同时切换原图和结果的时间帧，保留 XYZ 位置。')
        controls.addWidget(self.time_spin)
        self.xyz = QtWidgets.QCheckBox('显示 XYZ 三切面')
        controls.addWidget(self.xyz)
        controls.addStretch()
        self.content.insertLayout(0, controls)

        self.before, self.after = Sections(), Sections()
        comparison = self.comparison = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.comparison_controls=controls
        comparison.setChildrenCollapsible(False)
        for title, dataset, sections in (('原图', source, self.before), ('结果', derived, self.after)):
            group = QtWidgets.QWidget()
            group_layout = QtWidgets.QVBoxLayout(group)
            group_layout.setContentsMargins(0, 0, 0, 0)
            group_layout.addWidget(heading(title))
            group_layout.addWidget(sections, 1)
            states = [dict(low=low, high=high, gamma=1., color=[1., 1., 1.], visible=i == channel)
                      for i in range(dataset.n_channels)]
            sections.set_dataset(dataset, states, frame)
            sections.set_mode(False)
            comparison.addWidget(group)
        comparison.setMinimumHeight(260)
        comparison.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
        self.content.insertWidget(1, comparison, 1)
        self._position_mapper=position_mapper;self._linking_position=False
        self.before.cursorChanged.connect(lambda:self._link_position(self.before,self.after))
        self.after.cursorChanged.connect(lambda:self._link_position(self.after,self.before))
        if position_mapper is not None:self._link_position(self.before,self.after)
        self.time_spin.valueChanged.connect(self._set_frame)
        self.xyz.toggled.connect(self.before.set_mode)
        self.xyz.toggled.connect(self.after.set_mode)

        self.policy = _label(policy_text or '应用后需重新分析。Ctrl+Z 恢复原图、分析和 FLIM 配对。')
        self.layout().insertWidget(self.layout().count() - 1, self.policy)
        self.fit_button = QtWidgets.QPushButton('适应窗口')
        self.fit_button.clicked.connect(self.before.fit_canvases)
        self.fit_button.clicked.connect(self.after.fit_canvases)
        self.footer.addWidget(self.fit_button)
        self.footer.addStretch()
        self.apply_button = QtWidgets.QPushButton('应用到工作区')
        self.apply_button.setProperty('role', 'primary')
        self.export_button = QtWidgets.QPushButton('导出结果')
        self.close_button = QtWidgets.QPushButton('关闭预览')
        for button in (self.apply_button, self.export_button, self.close_button):
            self.footer.addWidget(button)
        self.apply_button.clicked.connect(self._request_apply)
        self.export_button.clicked.connect(self._request_export)
        self.close_button.clicked.connect(self.close)
        self._finish()

    def eventFilter(self,obj,event):
        if obj is self.scroll.viewport() and event.type()==QtCore.QEvent.Resize:
            margins=self.content.contentsMargins()
            controls=self.comparison_controls.sizeHint().height()+self.content.spacing()
            available=event.size().height()-controls-margins.top()-margins.bottom()
            self.comparison.setMaximumHeight(max(self.comparison.minimumHeight(),available))
        return super().eventFilter(obj,event)

    def _link_position(self,source,target):
        if self._linking_position:return
        self._linking_position=True
        try:
            indices=source.indices if self._position_mapper is None else self._position_mapper(source.dataset,target.dataset,source.indices)
            target.set_position(indices)
        finally:self._linking_position=False

    def _set_frame(self, one_based):
        for sections in (self.before, self.after):
            sections.t = one_based - 1
            sections.refresh()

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
