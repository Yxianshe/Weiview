"""Detached camera metadata drafts; the host owns accepted-state application."""
from copy import deepcopy

from PyQt5 import QtCore, QtWidgets

from weiview.animation.animation_core import _camera, camera_view_angle
from weiview.app.screen_layout import fit_dialog_size
from weiview.app.widgets import NoWheelEdits, heading, note


class CameraSettingsDialog(QtWidgets.QDialog):
    def __init__(self, state, unit='px', parent=None):
        super().__init__(parent)
        self._original = deepcopy(state)
        _, _, _, self._original_scale = _camera(self._original)
        self._original_angle = camera_view_angle(self._original)
        self.setWindowTitle('维观 · 三维相机设置')
        self.setModal(True)
        self.resize(520, 480)
        self.setMinimumSize(360, 240)

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(14, 12, 14, 12)
        outer.setSpacing(10)
        outer.addWidget(heading('三维相机设置'))

        body = QtWidgets.QWidget()
        body.setObjectName('DialogPage')
        content = QtWidgets.QVBoxLayout(body)
        content.setContentsMargins(8, 8, 8, 8)
        content.setSpacing(10)
        content.addWidget(note('调整投影、透视视角与当前画面的相对放大。点击“应用”后生效；取消保留原画面。'))

        group = QtWidgets.QGroupBox('投影与视角')
        group_layout = QtWidgets.QVBoxLayout(group)
        form = QtWidgets.QFormLayout()
        form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        self.projection = QtWidgets.QComboBox()
        self.projection.addItem('透视投影', False)
        self.projection.addItem('平行投影', True)
        self.projection.setCurrentIndex(self.projection.findData(bool(self._original.get('parallel', False))))
        self.projection.setAccessibleName('三维投影方式')
        self.projection.setToolTip('透视投影显示远近变化；平行投影保留透视视角设置，切回透视后使用。')
        form.addRow('投影方式', self.projection)

        self.angle = QtWidgets.QDoubleSpinBox()
        self.angle.setDecimals(6)
        self.angle.setRange(1., 179.)
        self.angle.setSuffix('°')
        self.angle.setValue(self._original_angle)
        self._initial_angle_ui = self.angle.value()
        self.angle.setAccessibleName('透视垂直视角（度）')
        self.angle.setToolTip('垂直视角 1–179°。平行投影时暂不使用；未编辑时保留原始角度精度。')
        form.addRow('透视垂直视角', self.angle)
        group_layout.addLayout(form)
        group_layout.addWidget(note('新建三维视口默认 45°；旧工程或旧关键帧缺少视角记录时沿用 30°。这里显示当前保存的视角。'))
        content.addWidget(group)

        group = QtWidgets.QGroupBox('当前画面的相对缩放')
        group_layout = QtWidgets.QVBoxLayout(group)
        form = QtWidgets.QFormLayout()
        form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        self.zoom_percent = QtWidgets.QDoubleSpinBox()
        self.zoom_percent.setDecimals(3)
        self.zoom_percent.setRange(1., 10000.)
        self.zoom_percent.setSuffix('%')
        self.zoom_percent.setValue(100.)
        self.zoom_percent.setAccessibleName('相对于打开窗口时画面的放大百分比')
        self.zoom_percent.setToolTip('打开此窗口时的画面为 100%；200% 将原相机到焦点的距离和平行投影半高各减半，焦点和朝上方向保持不变。')
        form.addRow('相对放大', self.zoom_percent)
        group_layout.addLayout(form)
        group_layout.addWidget(note('当前画面 = 100%。200% 将相机距离和平行投影半高各减半；再次打开本窗口时，以那时的画面重新作为 100%。'))
        unit_note = note('这是视图的相对放大，不改变数据或体素间距，也不表示厂商软件的绝对缩放倍率。当前坐标单位：' + str(unit))
        unit_note.setTextFormat(QtCore.Qt.PlainText)
        group_layout.addWidget(unit_note)
        content.addWidget(group)
        content.addStretch()

        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setObjectName('DialogScroll')
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.scroll.setMinimumSize(0, 0)
        self.scroll.setWidget(body)
        outer.addWidget(self.scroll, 1)

        footer = QtWidgets.QWidget()
        footer.setObjectName('DialogActions')
        actions = QtWidgets.QHBoxLayout(footer)
        actions.setContentsMargins(0, 0, 0, 0)
        actions.addStretch()
        self.apply_button = QtWidgets.QPushButton('应用')
        self.apply_button.setProperty('role', 'primary')
        self.apply_button.clicked.connect(self.accept)
        self.cancel_button = QtWidgets.QPushButton('取消')
        self.cancel_button.clicked.connect(self.reject)
        for button in (self.apply_button, self.cancel_button):
            button.setAutoDefault(False)
            button.setDefault(False)
            actions.addWidget(button)
        outer.addWidget(footer)

        self.projection.currentIndexChanged.connect(self._projection_changed)
        self._projection_changed()
        self._wheel_guard = NoWheelEdits(self)
        for field in (self.projection, self.angle, self.zoom_percent):
            field.installEventFilter(self._wheel_guard)
        for spin in (self.angle, self.zoom_percent):
            spin.lineEdit().installEventFilter(self._wheel_guard)
        fit_dialog_size(self)

    def _projection_changed(self, *_):
        self.angle.setEnabled(not self.projection.currentData())

    def state(self):
        """Return a fresh camera draft, always relative to the opening snapshot."""
        self.angle.interpretText()
        self.zoom_percent.interpretText()
        result = deepcopy(self._original)
        result['parallel'] = bool(self.projection.currentData())
        angle = self.angle.value()
        result['view_angle'] = self._original_angle if angle == self._initial_angle_ui else angle
        factor = self.zoom_percent.value() / 100.
        # Identity must bypass subtraction/addition to retain exact coordinates.
        if factor != 1.:
            result['position'] = [focal + (position - focal) / factor
                                  for position, focal in zip(self._original['position'], self._original['focal'])]
            result['scale'] = self._original_scale / factor
        _camera(result)
        return result

    def keyPressEvent(self, event):
        if event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            event.accept()
            return
        super().keyPressEvent(event)
