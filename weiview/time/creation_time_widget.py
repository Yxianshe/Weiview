"""Metadata-only time-scope controls embedded in the existing creation panel."""
from numbers import Integral

from PyQt5 import QtCore, QtWidgets

from weiview.app.widgets import NoWheelEdits, note


class CreationTimeScope(QtWidgets.QGroupBox):
    """Edit zero-based scope records through one-based inclusive frame fields."""

    def __init__(self, parent=None):
        super().__init__('创建时间范围', parent)
        self.setMinimumWidth(0)
        self.setAccessibleName('对象创建时间范围')
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)
        form = QtWidgets.QFormLayout()
        form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(6)

        self.modeCombo = QtWidgets.QComboBox(self)
        for text, mode in (('当前帧', 'current'), ('全部帧', 'all'), ('指定范围', 'range')):
            self.modeCombo.addItem(text, mode)
        self.modeCombo.setSizeAdjustPolicy(
            QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.modeCombo.setMinimumContentsLength(0)
        self.firstSpin = QtWidgets.QSpinBox(self)
        self.lastSpin = QtWidgets.QSpinBox(self)
        for title, editor in (('时间模式', self.modeCombo), ('开始帧', self.firstSpin),
                              ('结束帧', self.lastSpin)):
            editor.setMinimumWidth(0)
            editor.setAccessibleName(title)
            form.addRow(title, editor)
        for editor in (self.firstSpin, self.lastSpin):
            editor.setKeyboardTracking(False)
            editor.setToolTip('帧编号从 1 开始；范围包含开始帧和结束帧。')
        layout.addLayout(form)

        self.errorLabel = note('')
        self.errorLabel.setProperty('muted', False)
        self.errorLabel.setAccessibleName('时间范围错误')
        explanation = note('各帧独立创建，使用相同参数、通道和 XYZ ROI；不建立轨迹。')
        batch_note = note('全部帧或指定范围会保留空结果帧；取消时整批放弃。')
        for label in (self.errorLabel, explanation, batch_note):
            label.setMinimumWidth(0)
            label.setTextFormat(QtCore.Qt.PlainText)
            label.setSizePolicy(QtWidgets.QSizePolicy.Ignored,
                                QtWidgets.QSizePolicy.Preferred)
            layout.addWidget(label)

        self._wheel_guard = NoWheelEdits(self)
        for editor in (self.modeCombo, self.firstSpin, self.lastSpin,
                       *self.findChildren(QtWidgets.QLineEdit)):
            editor.installEventFilter(self)
            editor.installEventFilter(self._wheel_guard)
        self.modeCombo.currentIndexChanged.connect(self._update_state)
        self.firstSpin.valueChanged.connect(self._update_state)
        self.lastSpin.valueChanged.connect(self._update_state)
        self.set_state(1)

    def set_state(self, n_frames, scope=None):
        """Validate before mutation; absent scope resets current/full-range drafts.

        Active range bounds must fit the dataset. Inactive bounds are drafts and
        may be clipped for display after core normalization has checked types.
        """
        from weiview.time.temporal_creation import normalize_scope

        if isinstance(n_frames, bool) or not isinstance(n_frames, Integral) or n_frames < 1:
            raise ValueError('帧数必须为正整数。')
        n_frames = int(n_frames)
        chosen = normalize_scope(scope)
        if scope is None:
            chosen['last'] = n_frames - 1
        if chosen['mode'] == 'range' and chosen['last'] >= n_frames:
            raise ValueError('所选结束帧超出图像时间范围。')
        first = min(chosen['first'], n_frames - 1) + 1
        last = min(chosen['last'], n_frames - 1) + 1
        blockers = [QtCore.QSignalBlocker(editor)
                    for editor in (self.modeCombo, self.firstSpin, self.lastSpin)]
        self.modeCombo.setCurrentIndex(self.modeCombo.findData(chosen['mode']))
        self.firstSpin.setRange(1, n_frames)
        self.lastSpin.setRange(1, n_frames)
        self.firstSpin.setValue(first)
        self.lastSpin.setValue(last)
        del blockers
        self._update_state()

    def _scope(self):
        from weiview.time.temporal_creation import normalize_scope

        return normalize_scope(dict(mode=self.modeCombo.currentData(),
                                    first=self.firstSpin.value() - 1,
                                    last=self.lastSpin.value() - 1))

    def _update_state(self):
        active = self.modeCombo.currentData() == 'range'
        self.firstSpin.setEnabled(active)
        self.lastSpin.setEnabled(active)
        try:
            self._scope()
        except ValueError as error:
            self.errorLabel.setText(str(error))
            self.errorLabel.show()
        else:
            self.errorLabel.clear()
            self.errorLabel.hide()

    def options(self):
        """Return a fresh normalized record, raising on invalid user ranges."""
        self.firstSpin.interpretText()
        self.lastSpin.interpretText()
        self._update_state()
        return self._scope()

    def eventFilter(self, obj, event):
        if (event.type() in (QtCore.QEvent.KeyPress, QtCore.QEvent.KeyRelease)
                and event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter)):
            if event.type() == QtCore.QEvent.KeyPress:
                spin = obj if isinstance(obj, QtWidgets.QAbstractSpinBox) else obj.parentWidget()
                if isinstance(spin, QtWidgets.QAbstractSpinBox):
                    spin.interpretText()
            event.accept()
            return True
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event):
        if event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            event.accept()
            return
        super().keyPressEvent(event)
