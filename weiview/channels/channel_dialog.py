"""Metadata-only channel drafts; the host owns image edits and undo."""
import math

import numpy as np
from PyQt5 import QtCore, QtWidgets

from weiview.preprocessing.image_processing_ui import ImageProcessWindow, _label


def _channel_names(dataset):
    return list(dataset.channel_names) or [f'Channel{index + 1}' for index in range(dataset.shape[1])]


def _metadata(dataset, title, *, names=True):
    shape = ' × '.join(str(value) for value in dataset.shape)
    spacing = ' × '.join(format(value, '.4g') for value in dataset.spacing)
    label = _label(
        f'{title}：{dataset.name}\nTCZYX：{shape} · {dataset.data.dtype}\n'
        f'XYZ 间距：{spacing} {dataset.unit}')
    if names:
        channels = '；'.join(f'C{index + 1} · {name}'
                            for index, name in enumerate(_channel_names(dataset)))
        label.setText(label.text() + '\n通道：' + channels)
    exact = ' × '.join(format(value, '.17g') for value in dataset.spacing)
    label.setToolTip(f'XYZ 间距（完整精度）：{exact} {dataset.unit}')
    return label


class _ChannelDialog(ImageProcessWindow):
    def __init__(self, parent, title):
        super().__init__(parent)
        self.setModal(True)
        self._shell(title, (560, 620))
        for label in self.findChildren(QtWidgets.QLabel):
            label.setTextFormat(QtCore.Qt.PlainText)
            label.setWordWrap(True)

    def _actions(self, title):
        self.content.addWidget(_label('保留有效分析和测量；删除通道时只移除实际依赖。Ctrl+Z 恢复操作前的图像与场景。'))
        self.status = _label('')
        self.content.addWidget(self.status)
        self.content.addStretch()
        self.footer.addStretch()
        self.apply_button = QtWidgets.QPushButton(title)
        self.apply_button.setProperty('role', 'primary')
        self.cancel_button = QtWidgets.QPushButton('取消')
        self.footer.addWidget(self.apply_button)
        self.footer.addWidget(self.cancel_button)
        self.apply_button.clicked.connect(self.accept)
        self.cancel_button.clicked.connect(self.reject)

    def _output(self, shape, dtype):
        dtype = np.dtype(dtype)
        allocation = math.prod(shape) * dtype.itemsize
        size = ' × '.join(str(value) for value in shape)
        self.output_summary.setText(
            f'结果 TCZYX：{size}\n输出图像：{allocation / 1024**3:.4g} GiB · {dtype}')
        self.output_summary.setToolTip(
            f'输出图像：{allocation} 字节；仅输出图像大小，不含原图及撤销占用。')

    def accept(self):
        self._refresh()
        if self.apply_button.isEnabled():
            super().accept()


class AddChannelsDialog(_ChannelDialog):
    """Confirm all-source-channel append using only the core metadata plan."""

    def __init__(self, target, source, parent=None):
        super().__init__(parent, '添加通道')
        self._target, self._source = target, source
        self.content.addWidget(_metadata(target, '目标图像'))
        self.content.addWidget(_metadata(source, '源图像'))
        self.content.addWidget(_label('将源图像的全部通道添加到目标图像。'))
        self.align_by_index = QtWidgets.QCheckBox('按体素索引对齐')
        self.align_by_index.setChecked(False)
        self.align_by_index.setToolTip('沿用目标间距和单位，不进行配准或重采样。')
        self.content.addWidget(self.align_by_index)
        self.output_summary = _label('')
        self.content.addWidget(self.output_summary)
        self._actions('添加全部通道')
        self.align_by_index.toggled.connect(self._refresh)
        self._refresh()
        self._finish()

    def _plan(self, *, align_by_index=None):
        from weiview.channels.channel_edit import plan_add_channels
        if align_by_index is None:
            align_by_index = self.align_by_index.isChecked()
        return plan_add_channels(self._target, self._source, align_by_index=align_by_index)

    def parameters(self):
        """Return a fresh validated host request; no source metadata is changed."""
        self._plan()
        return {'align_by_index': self.align_by_index.isChecked()}

    def _refresh(self, *_):
        try:
            plan = self._plan()
        except (ValueError, TypeError, OverflowError):
            self.apply_button.setEnabled(False)
            self.output_summary.setText('无法生成输出图像。')
            self.output_summary.setToolTip('')
            target_shape, source_shape = self._target.shape, self._source.shape
            if (target_shape[0], *target_shape[2:]) != (source_shape[0], *source_shape[2:]):
                self.status.setText('时间帧或 XYZ 尺寸不一致，无法添加。')
            else:
                self.status.setText('无法添加，请检查校准、图像类型和输出大小。')
                if not self.align_by_index.isChecked():
                    try:
                        preview = self._plan(align_by_index=True)
                    except (ValueError, TypeError, OverflowError):
                        pass
                    else:
                        self._output(preview['shape'], preview['dtype'])
                        self.status.setText('校准不一致；可勾选按体素索引对齐。')
        else:
            self._output(plan['shape'], plan['dtype'])
            self.apply_button.setEnabled(True)
            self.status.setText('按体素索引沿用目标校准，不配准或重采样。'
                                if plan['calibration_overridden'] else '可添加全部通道。')
        self.status.setAccessibleName(self.status.text())


class DeleteChannelsDialog(_ChannelDialog):
    """Select zero-based removals while retaining at least one channel."""

    def __init__(self, dataset, parent=None, *, flim_channel=None):
        super().__init__(parent, '删除通道')
        self._shape = tuple(dataset.shape)
        self._dtype = dataset.data.dtype
        self._flim_channel = flim_channel
        self.content.addWidget(_metadata(dataset, '当前图像', names=False))
        self.content.addWidget(_label('勾选要删除的通道'))
        self.channels = QtWidgets.QListWidget()
        self.channels.setMinimumSize(0, 100)
        self.channels.setMaximumHeight(220)
        self.channels.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.channels.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.channels.setTextElideMode(QtCore.Qt.ElideRight)
        self.channels.setAccessibleName('勾选要删除的通道')
        for index, name in enumerate(_channel_names(dataset)):
            text = f'C{index + 1} · {name}'
            item = QtWidgets.QListWidgetItem(text, self.channels)
            item.setToolTip(text)
            item.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable
                          | QtCore.Qt.ItemIsUserCheckable)
            item.setCheckState(QtCore.Qt.Unchecked)
        self.content.addWidget(self.channels)
        selection = QtWidgets.QHBoxLayout()
        self.select_all_button = QtWidgets.QPushButton('全选')
        self.clear_button = QtWidgets.QPushButton('取消全选')
        selection.addWidget(self.select_all_button)
        selection.addWidget(self.clear_button)
        selection.addStretch()
        self.content.addLayout(selection)
        self.output_summary = _label('')
        self.content.addWidget(self.output_summary)
        self.flim_notice = _label('删除当前 FLIM 的强度通道会解除配对。撤销可恢复。')
        self.content.addWidget(self.flim_notice)
        self._actions('删除所选通道')
        self.channels.itemChanged.connect(self._refresh)
        self.select_all_button.clicked.connect(lambda: self._check_all(QtCore.Qt.Checked))
        self.clear_button.clicked.connect(lambda: self._check_all(QtCore.Qt.Unchecked))
        self._refresh()
        self._finish()

    def _checked(self):
        return tuple(index for index in range(self.channels.count())
                     if self.channels.item(index).checkState() == QtCore.Qt.Checked)

    def _check_all(self, state):
        blocker = QtCore.QSignalBlocker(self.channels)
        for index in range(self.channels.count()):
            self.channels.item(index).setCheckState(state)
        del blocker
        self._refresh()

    def parameters(self):
        """Return checked indices in original order, rejecting none and all."""
        remove = self._checked()
        if not remove:
            raise ValueError('请勾选要删除的通道。')
        if len(remove) == self._shape[1]:
            raise ValueError('至少保留一个通道。')
        return {'remove': remove}

    def _refresh(self, *_):
        checked = self._checked()
        self.flim_notice.setVisible(self._flim_channel in checked)
        remaining = self._shape[1] - len(checked)
        if remaining:
            shape = (self._shape[0], remaining, *self._shape[2:])
            self._output(shape, self._dtype)
        else:
            self.output_summary.setText('没有可保留的通道。')
            self.output_summary.setToolTip('')
        try:
            self.parameters()
        except ValueError as error:
            self.status.setText(str(error))
            self.apply_button.setEnabled(False)
        else:
            self.status.setText(f'保留 {remaining} 个通道。')
            self.apply_button.setEnabled(True)
        self.status.setAccessibleName(self.status.text())
