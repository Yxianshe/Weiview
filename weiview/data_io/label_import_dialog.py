"""Metadata-only label mapping; the host owns measurement and scene mutation."""
from PyQt5 import QtCore, QtWidgets

from weiview.app.screen_layout import fit_dialog_size
from weiview.app.widgets import NoWheelEdits, heading, note


class LabelImportDialog(QtWidgets.QDialog):
    def __init__(self, source, target, *, target_channel, target_frame, parent=None):
        super().__init__(parent)
        self.setWindowTitle('维观 · 导入分割标签')
        self.resize(560, 640)
        self.setMinimumSize(360, 260)
        self._equal_frames = source.n_frames == target.n_frames
        dtype = source.data.dtype
        problems = []
        if tuple(source.shape[2:]) != tuple(target.shape[2:]):
            problems.append('源与目标的 ZYX 尺寸不一致；不能导入。')
        if dtype.kind not in 'iub':
            problems.append(f'源标签类型为 {dtype}；仅支持整数或布尔类型。')
        self._compatible = not problems

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)
        layout.addWidget(heading('导入分割标签'))

        body = QtWidgets.QWidget()
        content = QtWidgets.QVBoxLayout(body)
        content.setContentsMargins(8, 8, 8, 8)
        content.setSpacing(10)
        for title, dataset in (('源标签', source), ('目标图像', target)):
            group = QtWidgets.QGroupBox(title)
            group_layout = QtWidgets.QVBoxLayout(group)
            for text in self._metadata(dataset):
                group_layout.addWidget(self._label(text))
            if dataset is source:
                group_layout.addWidget(self._label(f'标签类型：{dtype}'))
            content.addWidget(group)

        mapping = QtWidgets.QGroupBox('通道与时间映射')
        mapping_layout = QtWidgets.QVBoxLayout(mapping)
        form = QtWidgets.QFormLayout()
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        self.label_channel = QtWidgets.QComboBox()
        self.label_channel.setAccessibleName('源标签通道（从 1 开始）')
        self.label_channel.setToolTip('选择标签所在的源通道；不改变目标强度通道。')
        self.label_channel.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.label_channel.setMinimumContentsLength(12)
        self.label_channel.setMinimumWidth(0)
        self.label_channel.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        for channel in range(source.n_channels):
            name = source.channel_names[channel] if source.channel_names else f'通道 {channel + 1}'
            self.label_channel.addItem(f'{channel + 1} · {name}', channel)
        form.addRow('源标签通道', self.label_channel)

        self.source_frame = QtWidgets.QSpinBox()
        self.source_frame.setRange(1, source.n_frames)
        self.source_frame.setAccessibleName('源标签帧（从 1 开始）')
        self.source_frame.setToolTip('当前帧和重复模式均使用此处明确选择的源标签帧。')
        form.addRow('源标签帧', self.source_frame)

        self.mode = QtWidgets.QComboBox()
        self.mode.setAccessibleName('标签时间映射模式')
        self.mode.setToolTip('选择导入当前目标帧、逐帧完整序列或将所选源帧重复到全部目标帧。')
        self.mode.addItem('当前目标帧', 'current')
        self.mode.addItem('完整时间序列', 'series')
        self.mode.addItem('所选源帧重复到全部目标帧', 'repeat')
        self.mode.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.mode.setMinimumContentsLength(12)
        self.mode.setMinimumWidth(0)
        self.mode.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        series_item = self.mode.model().item(self.mode.findData('series'))
        series_item.setEnabled(self._equal_frames)
        series_item.setToolTip('源与目标的时间帧数相等时，按同一时间索引逐帧导入。')
        form.addRow('导入模式', self.mode)
        mapping_layout.addLayout(form)
        target_name = target.channel_names[target_channel] if target.channel_names else f'通道 {target_channel + 1}'
        mapping_layout.addWidget(self._label(f'目标通道：{target_channel + 1} · {target_name}'))
        mapping_layout.addWidget(self._label(f'目标帧：{target_frame + 1}（当前帧模式的目的帧）'))
        mapping_layout.addWidget(self._label(
            f'源帧范围：1–{source.n_frames}；目标帧范围：1–{target.n_frames}。'
            '当前帧：所选源帧 → 当前目标帧；重复：所选源帧 → 全部目标帧；'
            '完整序列：源 T → 相同目标 T，仅帧数相等时可用。'))
        if not self._equal_frames:
            mapping_layout.addWidget(self._label('源与目标时间帧数不相等，完整时间序列不可用。'))
        content.addWidget(mapping)

        content.addWidget(self._label(
            '采用索引网格对齐：源与目标的 ZYX 尺寸必须一致，并假定同一索引对应同一位置。'
            '使用目标图像的标定和目标图像的强度进行测量；不进行配准或重采样，不复用源统计。'
            '此操作不修改源标签和目标图像的原始数据。'))
        if problems:
            content.addWidget(self._label('\n'.join(problems)))
        content.addStretch()

        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.scroll.setMinimumSize(0, 0)
        self.scroll.setWidget(body)
        layout.addWidget(self.scroll, 1)

        footer = QtWidgets.QHBoxLayout()
        footer.addStretch()
        self.import_button = QtWidgets.QPushButton('导入')
        self.import_button.setProperty('role', 'primary')
        self.import_button.clicked.connect(self.accept)
        self.cancel_button = QtWidgets.QPushButton('取消')
        self.cancel_button.clicked.connect(self.reject)
        for button in (self.import_button, self.cancel_button):
            button.setAutoDefault(False)
            button.setDefault(False)
            footer.addWidget(button)
        layout.addLayout(footer)

        self._wheel_guard = NoWheelEdits(self)
        for control in (self.label_channel, self.source_frame, self.source_frame.lineEdit(), self.mode):
            control.installEventFilter(self._wheel_guard)
        self.mode.currentIndexChanged.connect(self._update_mode)
        self._update_mode()
        fit_dialog_size(self)

    @staticmethod
    def _label(text):
        label = note(text)
        label.setTextFormat(QtCore.Qt.PlainText)
        label.setMinimumWidth(0)
        label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        return label

    @staticmethod
    def _metadata(dataset):
        shape = dataset.shape
        channels = '；'.join(f'{i + 1}: {name}' for i, name in enumerate(dataset.channel_names))
        return (
            dataset.name or '未命名图像',
            str(dataset.source or '无源文件路径'),
            f'C：1–{dataset.n_channels}；T：1–{dataset.n_frames}；ZYX：Z={shape[2]}，Y={shape[3]}，X={shape[4]}',
            '通道：' + (channels or '按通道编号选择'),
            'XYZ 间距：' + ' × '.join(f'{value:g}' for value in dataset.spacing) + ' ' + dataset.unit,
        )

    def _update_mode(self):
        series = self.mode.currentData() == 'series'
        self.source_frame.setEnabled(not series)
        self.import_button.setEnabled(self._compatible and (not series or self._equal_frames))

    def options(self):
        """Return zero-based source indices; series ignores the source-frame draft."""
        self.source_frame.interpretText()
        return {
            'label_channel': int(self.label_channel.currentData()),
            'source_frame': self.source_frame.value() - 1,
            'mode': self.mode.currentData(),
        }

    def keyPressEvent(self, event):
        if event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            event.accept()
            return
        super().keyPressEvent(event)
