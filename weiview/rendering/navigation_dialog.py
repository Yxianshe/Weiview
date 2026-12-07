"""Metadata-only navigation drafts; the caller owns sections and camera actions."""
from PyQt5 import QtCore, QtWidgets

from weiview.app.screen_layout import fit_dialog_size
from weiview.app.widgets import NoWheelEdits, heading, note


class NavigationDialog(QtWidgets.QDialog):
    locateRequested = QtCore.pyqtSignal(object, int)
    cameraRequested = QtCore.pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.dataset = None
        self._task_enabled = True
        self.setWindowTitle('维观 · 导航')
        self.setWindowModality(QtCore.Qt.NonModal)
        self.resize(500, 600)
        self.setMinimumSize(360, 260)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)
        layout.addWidget(heading('导航'))

        body = QtWidgets.QWidget()
        content = QtWidgets.QVBoxLayout(body)
        content.setContentsMargins(8, 8, 8, 8)
        content.setSpacing(10)

        source = QtWidgets.QGroupBox('当前图像')
        source_layout = QtWidgets.QVBoxLayout(source)
        self.name_label = self._label()
        self.source_label = self._label()
        self.shape_label = self._label()
        self.channels_label = self._label()
        self.spacing_label = self._label()
        for label in (self.name_label, self.source_label, self.shape_label,
                      self.channels_label, self.spacing_label):
            source_layout.addWidget(label)
        content.addWidget(source)

        position = QtWidgets.QGroupBox('精确定位')
        position_layout = QtWidgets.QVBoxLayout(position)
        position_layout.addWidget(note('XYZ 为从 0 开始的体素索引；时间帧从 1 开始。编辑后点击“定位到切片”。'))
        form = QtWidgets.QFormLayout()
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        self.axes = []
        for axis in 'XYZ':
            spin = QtWidgets.QSpinBox()
            spin.setAccessibleName(axis + ' 体素索引（从 0 开始）')
            spin.setToolTip(axis + ' 体素中心索引，从 0 开始；点击定位后应用。')
            spin.valueChanged.connect(self._update_physical)
            self.axes.append(spin)
            form.addRow(axis, spin)
        self.time_spin = QtWidgets.QSpinBox()
        self.time_spin.setRange(1, 1)
        self.time_spin.setAccessibleName('时间帧（从 1 开始）')
        self.time_spin.setToolTip('时间帧从 1 开始；点击定位后应用。')
        form.addRow('时间帧', self.time_spin)
        position_layout.addLayout(form)
        self.physical_label = self._label()
        position_layout.addWidget(self.physical_label)
        position_layout.addWidget(note('物理中心 = 索引 × XYZ 间距，采用原点 0 的相对坐标约定。'))
        self.locate_button = QtWidgets.QPushButton('定位到切片')
        self.locate_button.setProperty('primary', True)
        self.locate_button.clicked.connect(self._locate)
        position_layout.addWidget(self.locate_button)
        content.addWidget(position)

        camera = QtWidgets.QGroupBox('视角与缩放')
        camera_layout = QtWidgets.QGridLayout(camera)
        self.camera_buttons = {}
        for column, command in enumerate(('XY', 'XZ', 'YZ')):
            button = QtWidgets.QPushButton(command)
            button.setToolTip('沿 ' + command + ' 平面观察三维视图')
            button.clicked.connect(lambda checked=False, command=command: self._camera(command))
            self.camera_buttons[command] = button
            camera_layout.addWidget(button, 0, column)
        for column, (command, title, tip) in enumerate((
                ('fit', '适应视图', '将当前视图内容适应窗口'),
                ('reset', '重置视图', '恢复当前视图缩放或三维默认相机'))):
            button = QtWidgets.QPushButton(title)
            button.setToolTip(tip)
            button.clicked.connect(lambda checked=False, command=command: self._camera(command))
            self.camera_buttons[command] = button
            camera_layout.addWidget(button, 1, column)
        content.addWidget(camera)
        content.addStretch()

        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.scroll.setMinimumSize(0, 0)
        self.scroll.setWidget(body)
        layout.addWidget(self.scroll, 1)

        footer = QtWidgets.QHBoxLayout()
        footer.addStretch()
        self.close_button = QtWidgets.QPushButton('关闭')
        self.close_button.clicked.connect(self.close)
        footer.addWidget(self.close_button)
        layout.addLayout(footer)
        for button in self.findChildren(QtWidgets.QPushButton):
            button.setAutoDefault(False)
            button.setDefault(False)

        self._wheel_guard = NoWheelEdits(self)
        for spin in [*self.axes, self.time_spin]:
            spin.installEventFilter(self._wheel_guard)
            spin.lineEdit().installEventFilter(self._wheel_guard)
        self.set_state(None, (0, 0, 0), 0)
        fit_dialog_size(self)

    @staticmethod
    def _label():
        label = note('')
        label.setTextFormat(QtCore.Qt.PlainText)
        label.setMinimumWidth(0)
        label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        return label

    def set_state(self, dataset, indices, frame):
        """Replace metadata and XYZ/T drafts silently; indices and frame are zero-based."""
        if dataset is None:
            shape = (1, 1, 1, 1, 1)
            values, time = (0, 0, 0), 1
            texts = ('尚未载入图像', '', '', '', '')
        else:
            shape = dataset.shape
            values = tuple(max(0, min(int(value), size - 1))
                           for value, size in zip(indices, shape[2:][::-1]))
            time = max(1, min(int(frame) + 1, dataset.n_frames))
            names = dataset.channel_names
            channels = '；'.join(f'{i + 1}: {names[i] if names else "通道 " + str(i + 1)}'
                                for i in range(dataset.n_channels))
            texts = (dataset.name or '未命名图像', dataset.source or '无源文件路径',
                     f'XYZ 尺寸：{shape[4]} × {shape[3]} × {shape[2]} · 时间帧：{dataset.n_frames}',
                     '通道：' + channels,
                     'XYZ 间距：' + ' × '.join(f'{value:g}' for value in dataset.spacing) + ' ' + dataset.unit)

        blockers = [QtCore.QSignalBlocker(spin) for spin in [*self.axes, self.time_spin]]
        try:
            self.dataset = dataset
            for spin, size, value in zip(self.axes, shape[2:][::-1], values):
                spin.setRange(0, size - 1)
                spin.setValue(value)
            self.time_spin.setRange(1, shape[0])
            self.time_spin.setValue(time)
            for label, text in zip((self.name_label, self.source_label, self.shape_label,
                                    self.channels_label, self.spacing_label), texts):
                label.setText(text)
            self._update_physical()
            self.set_task_enabled(self._task_enabled)
        finally:
            del blockers

    def set_task_enabled(self, enabled):
        """The caller supplies its idle state; metadata refresh never overrides it."""
        self._task_enabled = bool(enabled)
        ready = self._task_enabled and self.dataset is not None
        for control in [*self.axes, self.time_spin, self.locate_button, *self.camera_buttons.values()]:
            control.setEnabled(ready)

    def _update_physical(self):
        if self.dataset is None:
            self.physical_label.setText('物理中心：—')
            return
        centers = (spin.value() * spacing for spin, spacing in zip(self.axes, self.dataset.spacing))
        self.physical_label.setText('物理中心 XYZ：' + '，'.join(f'{value:g}' for value in centers)
                                    + ' ' + self.dataset.unit)

    def _locate(self):
        if self.dataset is None or not self._task_enabled:
            return
        for spin in [*self.axes, self.time_spin]:
            spin.interpretText()
        self.locateRequested.emit(tuple(spin.value() for spin in self.axes), self.time_spin.value() - 1)

    def _camera(self, command):
        if self.dataset is not None and self._task_enabled:
            self.cameraRequested.emit(command)
