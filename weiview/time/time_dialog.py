"""Metadata-only time drafts; the host owns pixels, scene edits and undo."""
from math import isfinite
import re

from PyQt5 import QtCore, QtWidgets

from weiview.preprocessing.image_processing_ui import ImageProcessWindow, _label
from weiview.time.time_axis import appended_axis, validate_time_axis
from weiview.time.time_edit import plan_append_time


def _timeline(times, origin, *, exact=False):
    if times is None:
        text = '帧时间：未知'
    else:
        precision = '.17g' if exact else '.6g'
        first, last = format(times[0], precision), format(times[-1], precision)
        text = f'帧时间：{first} → {last} 秒'
    if exact:
        reference = origin or ('相对时间（未提供参考日期）' if times is not None else '未提供')
        text += '\n时间原点：' + reference
    return text


def _time_metadata(dataset, title):
    t, c, z, y, x = dataset.shape
    spacing = ' × '.join(format(value, '.4g') for value in dataset.spacing)
    label = _label(
        f'{title}：{dataset.name}\n'
        f'T{t} · C{c} · XYZ {x} × {y} × {z} · {dataset.data.dtype}\n'
        f'间距：{spacing} {dataset.unit}\n'
        + _timeline(dataset.frame_times, dataset.time_origin))
    shape = ' × '.join(str(value) for value in dataset.shape)
    exact_spacing = ' × '.join(format(value, '.17g') for value in dataset.spacing)
    label.setToolTip(
        f'TCZYX：{shape}\nXYZ 间距（完整精度）：{exact_spacing} {dataset.unit}\n'
        + _timeline(dataset.frame_times, dataset.time_origin, exact=True))
    return label


class _TimeDialog(ImageProcessWindow):
    def __init__(self, parent, title):
        super().__init__(parent)
        self.setModal(True)
        self._shell(title, (540, 540))

    def _finish(self):
        # Includes the labels QFormLayout creates after shell construction.
        for label in self.findChildren(QtWidgets.QLabel):
            label.setTextFormat(QtCore.Qt.PlainText)
            label.setWordWrap(True)
        super()._finish()

    def _actions(self):
        self.output_summary = _label('')
        self.content.addWidget(self.output_summary)
        self.status = _label('')
        self.content.addWidget(self.status)
        self.content.addStretch()
        self.footer.addStretch()
        self.apply_button = QtWidgets.QPushButton('应用')
        self.apply_button.setProperty('role', 'primary')
        self.cancel_button = QtWidgets.QPushButton('取消')
        self.footer.addWidget(self.apply_button)
        self.footer.addWidget(self.cancel_button)
        self.apply_button.clicked.connect(self.accept)
        self.cancel_button.clicked.connect(self.reject)

    def _output(self, shape, dtype):
        size = ' × '.join(str(value) for value in shape)
        self.output_summary.setText(f'结果 TCZYX：{size} · {dtype}')
        self.output_summary.setToolTip('')

    def _status(self, text, valid):
        self.status.setText(text)
        self.status.setAccessibleName(text)
        self.apply_button.setEnabled(valid)

    def accept(self):
        self._refresh()
        if self.apply_button.isEnabled():
            super().accept()


class AddTimeDialog(_TimeDialog):
    """Plan all-source-T append without reading or allocating image values."""

    def __init__(self, target, source, parent=None):
        super().__init__(parent, '添加时间帧')
        self._target, self._source = target, source
        self.content.addWidget(_time_metadata(target, '目标图像'))
        self.content.addWidget(_time_metadata(source, '源图像'))
        self.content.addWidget(_label('追加源图像的全部时间帧；通道按当前顺序对应。'))
        self.align_by_index = QtWidgets.QCheckBox('按体素索引对齐')
        self.align_by_index.setToolTip(
            '物理校准不同时须明确勾选；沿用目标间距和单位，不配准或重采样。CZYX 尺寸仍须一致。')
        self.content.addWidget(self.align_by_index)
        self.append_small_gap = QtWidgets.QCheckBox('以小时间间隔追加')
        self.append_small_gap.setChecked(True)
        self.append_small_gap.setToolTip(
            '已知时间：首个新增帧放在目标末帧后 1 秒，保留源帧间时间差。\n'
            '取消勾选时按可比较的时间原点保留源时间；发生重叠仍会平移。\n'
            '双方时间均未知时保持未知；一方未知时无法追加。')
        self.content.addWidget(self.append_small_gap)
        self._actions()
        self.align_by_index.toggled.connect(self._refresh)
        self.append_small_gap.toggled.connect(self._refresh)
        self._refresh()
        self._finish()

    def _plan(self):
        plan = plan_append_time(self._target, self._source,
                                align_by_index=self.align_by_index.isChecked())
        times, origin = appended_axis(self._target, self._source,
                                      self.append_small_gap.isChecked())
        return plan, times, origin

    def parameters(self):
        """Return a fresh, validated two-key request for the host."""
        self._plan()
        return {'align_by_index': self.align_by_index.isChecked(),
                'append_small_gap': self.append_small_gap.isChecked()}

    def _refresh(self, *_):
        try:
            plan, times, origin = self._plan()
        except (ValueError, TypeError, OverflowError) as error:
            self.output_summary.setText('无法追加时间帧。')
            self.output_summary.setToolTip('')
            self._status('请检查 CZYX、物理校准和时间信息：' + str(error), False)
        else:
            self._output(plan['shape'], plan['dtype'])
            self.output_summary.setText(self.output_summary.text() + '\n' + _timeline(times, origin))
            self.output_summary.setToolTip(_timeline(times, origin, exact=True))
            self._status('可追加；按体素索引沿用目标校准。' if plan['calibration_overridden']
                         else '可追加全部源时间帧。', True)


class TimeSelectionDialog(_TimeDialog):
    """One-based inclusive ranges, or a bounded output count, for host editing."""

    def __init__(self, dataset, mode='delete', parent=None):
        titles = {'delete': '删除时间帧', 'crop': '裁剪时间帧', 'resample': '时间重采样'}
        if mode not in titles:
            raise ValueError('Unknown time selection mode: ' + str(mode))
        super().__init__(parent, titles[mode])
        self._mode = mode
        self._shape = tuple(dataset.shape)
        self._dtype = dataset.data.dtype
        self._frames = dataset.n_frames
        self.content.addWidget(_time_metadata(dataset, '当前图像'))
        form = QtWidgets.QFormLayout()
        form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        if mode == 'resample':
            self.content.addWidget(_label(
                '按帧索引均匀选择最近帧，采用确定性取整（半数向上）。'
                '数量大于 1 时保留首末帧；数量为 1 时保留首帧。'
                '保留所选帧的原始值和时间，不进行时间插值。'))
            self.count_spin = self._spin('输出帧数', self._frames)
            self.count_spin.setToolTip('范围为 1 到原始帧数，仅减少帧数或保留全部帧。')
            form.addRow('输出帧数', self.count_spin)
        else:
            self.content.addWidget(_label(
                ('删除' if mode == 'delete' else '保留')
                + ' From 至 To 的全部帧（含两端，从 1 开始）；至少保留一帧。'))
            self.from_spin = self._spin('From（起始帧，从 1 开始）', 1)
            self.to_spin = self._spin('To（结束帧，从 1 开始）',
                                      1 if mode == 'delete' else self._frames)
            form.addRow('From（起始帧）', self.from_spin)
            form.addRow('To（结束帧）', self.to_spin)
        self.content.addLayout(form)
        self._actions()
        for field in self.findChildren(QtWidgets.QSpinBox):
            field.valueChanged.connect(self._refresh)
        self._refresh()
        self._finish()

    def _spin(self, name, value):
        field = QtWidgets.QSpinBox()
        field.setRange(1, self._frames)
        field.setValue(value)
        field.setMinimumWidth(0)
        field.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        field.setAccessibleName(name)
        field.setToolTip(name + '；可用键盘或箭头调整，滚轮仅滚动页面。')
        return field

    def parameters(self):
        """Return inclusive zero-based tuples, or an integer output count."""
        if self._mode == 'resample':
            count = self.count_spin.value()
            if not 1 <= count <= self._frames:
                raise ValueError('输出帧数须在 1 到原始帧数之间。')
            return {'count': count}
        start, end = self.from_spin.value(), self.to_spin.value()
        if not 1 <= start <= end <= self._frames:
            raise ValueError('From 不得大于 To，且两端须在原始帧范围内。')
        if self._mode == 'delete' and end - start + 1 == self._frames:
            raise ValueError('至少保留一帧，不能删除全部时间帧。')
        return {'remove' if self._mode == 'delete' else 'keep': tuple(range(start - 1, end))}

    def _refresh(self, *_):
        try:
            request = self.parameters()
        except ValueError as error:
            self.output_summary.setText('没有有效的输出帧范围。')
            self.output_summary.setToolTip('')
            self._status(str(error), False)
        else:
            if self._mode == 'delete':
                count = self._frames - len(request['remove'])
            elif self._mode == 'crop':
                count = len(request['keep'])
            else:
                count = request['count']
            self._output((count, *self._shape[1:]), self._dtype)
            self._status(f'保留 {count} 帧；请确认后点击应用。', True)


class TimeAxisDialog(_TimeDialog):
    """Explicit acquisition-time metadata assignment, without touching pixels."""

    def __init__(self, dataset, parent=None):
        super().__init__(parent, '时间信息')
        self._frames = dataset.n_frames
        self._uniform_initialized = False
        self.content.addWidget(_time_metadata(dataset, '当前图像'))
        self.content.addWidget(_label('明确指定帧时间（秒）；修改时间信息不会重算历史分析。'))

        form = QtWidgets.QFormLayout()
        form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        self.mode_combo = QtWidgets.QComboBox()
        self.mode_combo.setMinimumWidth(0)
        self.mode_combo.setMinimumContentsLength(4)
        self.mode_combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.mode_combo.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        self.mode_combo.setAccessibleName('帧时间设置方式')
        for title, value in (('未知', 'unknown'), ('均匀间隔', 'uniform'), ('逐帧输入', 'manual')):
            self.mode_combo.addItem(title, value)
        self.mode_combo.setCurrentIndex(0 if dataset.frame_times is None else 2)
        self.mode_combo.setToolTip('未知保持无帧时间；均匀间隔和逐帧输入均为明确赋值。')
        form.addRow('帧时间', self.mode_combo)
        self.content.addLayout(form)

        self.uniform_fields = QtWidgets.QWidget()
        uniform = QtWidgets.QFormLayout(self.uniform_fields)
        uniform.setContentsMargins(0, 0, 0, 0)
        uniform.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        uniform.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        self.first_edit = self._line('首帧时间（秒）')
        self.interval_edit = self._line('帧间隔（秒，须大于 0）')
        uniform.addRow('首帧（秒）', self.first_edit)
        uniform.addRow('间隔（秒）', self.interval_edit)
        self.content.addWidget(self.uniform_fields)

        self.manual_fields = QtWidgets.QWidget()
        manual = QtWidgets.QVBoxLayout(self.manual_fields)
        manual.setContentsMargins(0, 0, 0, 0)
        manual.addWidget(_label(f'逐帧秒数：共 {self._frames} 个，用逗号或空白分隔。'))
        self.manual_edit = QtWidgets.QPlainTextEdit()
        self.manual_edit.setMinimumSize(0, 80)
        self.manual_edit.setMaximumHeight(140)
        self.manual_edit.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.manual_edit.setAccessibleName('逐帧时间（秒）')
        self.manual_edit.setToolTip('按原始帧顺序填写完整秒数，须有限且非递减；可粘贴多行。')
        if dataset.frame_times is not None:
            self.manual_edit.setPlainText('\n'.join(repr(value) for value in dataset.frame_times))
        manual.addWidget(self.manual_edit)
        self.content.addWidget(self.manual_fields)

        reference = QtWidgets.QFormLayout()
        reference.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        reference.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        self.origin_edit = self._line('时间原点（ISO 8601，可留空）')
        self.origin_edit.setText(dataset.time_origin)
        self.origin_edit.setPlaceholderText('可留空；如 2026-11-03T08:00:00+08:00')
        self.origin_edit.setToolTip('原样保留 ISO 8601 参考日期；留空表示无参考日期，已知秒数为相对时间。')
        reference.addRow('参考日期', self.origin_edit)
        self.content.addLayout(reference)
        self._actions()
        self.mode_combo.currentIndexChanged.connect(self._mode_changed)
        for field in (self.first_edit, self.interval_edit, self.origin_edit):
            field.textChanged.connect(self._refresh)
        self.manual_edit.textChanged.connect(self._refresh)
        self._mode_changed()
        self._finish()

    @staticmethod
    def _line(name):
        field = QtWidgets.QLineEdit()
        field.setMinimumWidth(0)
        field.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        field.setAccessibleName(name)
        field.setToolTip(name)
        return field

    def _mode_changed(self, *_):
        mode = self.mode_combo.currentData()
        self.uniform_fields.setVisible(mode == 'uniform')
        self.uniform_fields.setEnabled(mode == 'uniform')
        self.manual_fields.setVisible(mode == 'manual')
        self.manual_fields.setEnabled(mode == 'manual')
        if mode == 'uniform' and not self._uniform_initialized:
            self._uniform_initialized = True
            self.first_edit.setText('0')
            self.interval_edit.setText('1')
        self._refresh()

    def parameters(self):
        """Return a fresh core-validated timeline and unchanged origin string."""
        mode = self.mode_combo.currentData()
        times = None
        if mode == 'uniform':
            try:
                first = float(self.first_edit.text())
                interval = float(self.interval_edit.text())
            except ValueError as error:
                raise ValueError('请填写有效的首帧秒数和正数帧间隔。') from error
            if not isfinite(first) or not isfinite(interval) or interval <= 0:
                raise ValueError('首帧时间须有限，帧间隔须为有限正数。')
            times = tuple(first + index * interval for index in range(self._frames))
            if self._frames > 1 and any(next_time <= prior for prior, next_time in zip(times, times[1:])):
                raise ValueError('帧间隔低于当前时间的浮点分辨率，请增大间隔或调整首帧时间。')
        elif mode == 'manual':
            tokens = re.split(r'[,\s]+', self.manual_edit.toPlainText().strip())
            try:
                times = tuple(float(value) for value in tokens if value)
            except ValueError as error:
                raise ValueError('逐帧时间只能包含用逗号或空白分隔的秒数。') from error
        times, origin = validate_time_axis(times, self.origin_edit.text(), self._frames)
        return {'frame_times': times, 'time_origin': origin}

    def _refresh(self, *_):
        try:
            request = self.parameters()
        except (ValueError, OverflowError) as error:
            self.output_summary.setText('时间信息无效。')
            self.output_summary.setToolTip('')
            self._status(str(error), False)
        else:
            times, origin = request['frame_times'], request['time_origin']
            self.output_summary.setText(_timeline(times, origin))
            self.output_summary.setToolTip(_timeline(times, origin, exact=True))
            self._status('请确认后点击应用。', True)
