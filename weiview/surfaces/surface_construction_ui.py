"""Metadata-only construction controls for an existing scrolling inspector."""
from PyQt5 import QtCore, QtWidgets

from weiview.app.widgets import NoWheelEdits, note


class SurfaceConstructionControls(QtWidgets.QGroupBox):
    """Edit a construction recipe; None retains legacy label reconstruction."""

    changed = QtCore.pyqtSignal()

    def __init__(self, settings=None, parent=None):
        super().__init__('曲面构建', parent)
        self.setMinimumWidth(0)
        self.setAccessibleName('曲面构建设置')
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)
        form = QtWidgets.QFormLayout()
        form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(6)

        self.mode = QtWidgets.QComboBox(self)
        for title, value in (('原始标签表面', None), ('自动', 'auto'), ('手动', 'manual')):
            self.mode.addItem(title, value)
        self.mode.setSizeAdjustPolicy(
            QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.mode.setMinimumContentsLength(0)
        self.mode.setToolTip('原始标签表面沿用旧方式；自动或手动设置实际曲面构建网格。')

        self.resolution = QtWidgets.QDoubleSpinBox(self)
        self.resolution.setDecimals(1)
        self.resolution.setRange(1., 100.)
        self.resolution.setValue(100.)
        self._resolution_baseline = (100., 100.)  # Exact recipe, displayed value.
        self.resolution.setSuffix(' %')
        self.resolution.setKeyboardTracking(False)
        self.resolution.setToolTip('手动构建分辨率：1–100%；100% 使用源体素网格，降低后网格变粗。')

        self.preserve_features = QtWidgets.QCheckBox('保留特征', self)
        self.preserve_features.setChecked(True)
        self.preserve_features.setAccessibleName('保留特征')
        self.preserve_features.setToolTip('构建时使用保留局部特征的滤波；粗网格仍可能使细小特征消失。')
        for title, editor in (('构建模式', self.mode), ('手动分辨率', self.resolution)):
            editor.setMinimumWidth(0)
            editor.setAccessibleName(title)
            form.addRow(title, editor)
        form.addRow(self.preserve_features)
        layout.addLayout(form)

        explanation = note('构建改变实际网格，降低分辨率可能丢失细节。\n点击“应用到三维对象”生效。')
        explanation.setToolTip('这些设置改变实际构建的三角网格；自适应显示只调整显示质量。'
                               '粗网格可能使细小特征消失，即使启用“保留特征”也无法保证保留。')
        explanation.setMinimumWidth(0)
        explanation.setTextFormat(QtCore.Qt.PlainText)
        explanation.setSizePolicy(QtWidgets.QSizePolicy.Ignored,
                                  QtWidgets.QSizePolicy.Preferred)
        layout.addWidget(explanation)

        self._wheel_guard = NoWheelEdits(self)
        for widget in self.findChildren(QtWidgets.QWidget):
            widget.installEventFilter(self)
            widget.installEventFilter(self._wheel_guard)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.resolution.valueChanged.connect(self._resolution_changed)
        self.preserve_features.toggled.connect(self._emit_changed)
        self.set_settings(settings)

    def _update_enabled(self):
        mode = self.mode.currentData()
        self.resolution.setEnabled(mode == 'manual')
        self.preserve_features.setEnabled(mode is not None)

    def _emit_changed(self):
        self.changed.emit()

    def _resolution_changed(self, value):
        self._resolution_baseline = (value, value)
        self.changed.emit()

    def _resolution_value(self):
        value = self.resolution.value()
        if value != self._resolution_baseline[1]:
            self._resolution_baseline = (value, value)
        return self._resolution_baseline[0]

    def _mode_changed(self):
        # Commit an inactive manual draft without emitting a second change.
        blocker = QtCore.QSignalBlocker(self.resolution)
        try:
            self.resolution.interpretText()
            self._update_enabled()
            self._resolution_value()
        finally:
            blocker.unblock()
        self.changed.emit()

    def settings(self):
        """Return a fresh normalized recipe, consuming pending numeric text."""
        if self.mode.currentData() is None:
            return None
        from weiview.surfaces.surface_construction import normalize_settings

        self.resolution.interpretText()
        return normalize_settings(dict(mode=self.mode.currentData(),
                                       resolution=self._resolution_value(),
                                       preserve_features=self.preserve_features.isChecked()))

    def set_settings(self, settings):
        """Validate first, then restore silently, including descendant signals.

        None disables construction while retaining percentage/preservation
        drafts. Explicit mappings replace those drafts with normalized values.
        """
        chosen = None
        if settings is not None:
            from weiview.surfaces.surface_construction import normalize_settings

            chosen = normalize_settings(settings)
        blockers = [QtCore.QSignalBlocker(obj)
                    for obj in (self, *self.findChildren(QtCore.QObject))]
        try:
            if chosen is not None:
                self.resolution.setValue(chosen['resolution'])
                self._resolution_baseline = (chosen['resolution'], self.resolution.value())
                self.preserve_features.setChecked(chosen['preserve_features'])
            else:
                self.resolution.interpretText()
                self._resolution_value()
            mode = None if chosen is None else chosen['mode']
            self.mode.setCurrentIndex(self.mode.findData(mode))
            self._update_enabled()
        finally:
            for blocker in reversed(blockers):
                blocker.unblock()

    def eventFilter(self, obj, event):
        if (event.type() in (QtCore.QEvent.ShortcutOverride, QtCore.QEvent.KeyPress,
                             QtCore.QEvent.KeyRelease)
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
