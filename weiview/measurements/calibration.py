"""Edit calibration metadata with an explicit, precision-preserving conversion."""
from PyQt5 import QtCore, QtWidgets

from weiview.measurements.calibration_core import can_convert_units, convert_spacing, validate_spacing
from weiview.app.widgets import NoWheelEdits, heading, note
from weiview.app.screen_layout import fit_dialog_size


class CalibrationDialog(QtWidgets.QDialog):
    def __init__(self, spacing, unit, parent=None):
        super().__init__(parent)
        self.setWindowTitle('体素尺寸与单位')
        self.resize(480, 480)
        self.setMinimumSize(360, 220)
        self.values = None
        self.represented_unit = unit
        self._baseline_values = tuple(spacing)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setSpacing(10)
        layout.addWidget(heading('空间校准'))
        body = QtWidgets.QWidget()
        content = QtWidgets.QVBoxLayout(body)
        content.setContentsMargins(8, 8, 8, 8)
        content.setSpacing(10)
        content.addWidget(self._note('输入每个体素沿 X、Y、Z 的间距；未校准数据使用 px。'))
        form = QtWidgets.QFormLayout()
        form.setRowWrapPolicy(form.WrapLongRows)
        form.setFieldGrowthPolicy(form.AllNonFixedFieldsGrow)
        form.setVerticalSpacing(8)
        content.addLayout(form)
        self.fields = []
        for axis, value in zip('XYZ', self._baseline_values):
            field = QtWidgets.QLineEdit(format(value, '.12g'))
            field.setAccessibleName('Δ' + axis)
            field.setToolTip('沿 ' + axis + ' 轴的体素间距；支持小数和科学计数法。')
            field.setMinimumWidth(0)
            form.addRow('Δ' + axis, field)
            self.fields.append(field)
        self._baseline_text = tuple(field.text() for field in self.fields)
        self.unit = QtWidgets.QComboBox()
        self.unit.setEditable(True)
        self.unit.addItems(['px', 'µm', 'nm', 'mm', 'cm', 'm'])
        self.unit.setCurrentText(unit)
        self.unit.setAccessibleName('校准单位')
        self.unit.setToolTip('选择或输入单位仅指定单位；点击“换算数值”才换算当前数值。')
        self.unit.setMinimumWidth(0)
        self.unit.setSizeAdjustPolicy(self.unit.AdjustToMinimumContentsLengthWithIcon)
        self.unit.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        form.addRow('单位', self.unit)
        self.represented_note = self._note('')
        content.addWidget(self.represented_note)
        content.addWidget(self._note('仅修改单位不会换算数值；如需保持相同物理尺寸，请点击“换算数值”。'))
        self.convert_button = QtWidgets.QPushButton('换算数值')
        self.convert_button.clicked.connect(self.convert)
        content.addWidget(self.convert_button, 0, QtCore.Qt.AlignLeft)
        content.addWidget(self._note('实际更改标定并应用会清除旧分析对象和切片测量记录；请重新计算物理统计量。未更改时应用保持原状。'))
        self.status = self._note('')
        content.addWidget(self.status)
        content.addStretch()

        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.scroll.setMinimumSize(0, 0)
        self.scroll.setWidget(body)
        layout.addWidget(self.scroll, 1)
        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        self.buttons.button(self.buttons.Ok).setText('应用校准')
        self.buttons.button(self.buttons.Ok).setProperty('role', 'primary')
        self.buttons.button(self.buttons.Cancel).setText('取消')
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        for button in [self.convert_button, *self.buttons.buttons()]:
            button.setAutoDefault(False)
            button.setDefault(False)

        self._wheel_guard = NoWheelEdits(self)
        for control in (self.unit, self.unit.lineEdit()):
            control.installEventFilter(self._wheel_guard)
        self.unit.currentTextChanged.connect(self._update_conversion)
        self._update_conversion()
        fit_dialog_size(self)

    @staticmethod
    def _note(text):
        label = note(text)
        label.setTextFormat(QtCore.Qt.PlainText)
        label.setMinimumWidth(0)
        label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        return label

    def _update_conversion(self):
        target = self.unit.currentText()
        self.represented_note.setText(f'当前数值所代表的单位：{self.represented_unit}')
        supported = can_convert_units(self.represented_unit, target)
        self.convert_button.setEnabled(supported)
        self.convert_button.setToolTip(
            f'将当前间距从 {self.represented_unit} 换算为 {target}。' if supported else
            'px 或自定义单位无法自动换算；可直接输入已知间距并指定单位。')
        self.status.setText(
            '可输入小数或科学计数法；三个间距必须为有限正数。' if supported else
            '自动换算仅支持 m、cm、mm、µm、nm（µm 也接受 um、μm）；区分大小写。'
            'px 或自定义单位可手动指定间距和单位。')

    def _read_spacing(self):
        values, invalid = [], []
        for index, field in enumerate(self.fields):
            # Preserve each untouched axis, including after a successful conversion.
            value = self._baseline_values[index] if field.text() == self._baseline_text[index] else field.text()
            try:
                value = validate_spacing((value, value, value))[0]
                valid = True
            except ValueError:
                valid = False
            field.setProperty('invalid', not valid)
            field.style().unpolish(field)
            field.style().polish(field)
            (values if valid else invalid).append(value if valid else field)
        if invalid:
            self.status.setText('体素间距必须是有限正数，请修改标出的输入。')
            self.scroll.ensureWidgetVisible(invalid[0])
            invalid[0].setFocus()
            invalid[0].selectAll()
            return None
        return tuple(values)

    def convert(self):
        values = self._read_spacing()
        if values is None:
            return
        target = self.unit.currentText()
        try:
            converted = convert_spacing(values, self.represented_unit, target)
        except ValueError as error:
            self.status.setText('未换算，输入保持原样。' + str(error))
            return
        displayed = tuple(format(value, '.12g') for value in converted)
        for field, text in zip(self.fields, displayed):
            field.setText(text)
        self._baseline_values = converted
        self._baseline_text = displayed
        self.represented_unit = target
        self._update_conversion()
        self.status.setText('数值已换算；点击“应用校准”后生效。重复换算到当前单位不会再次缩放。')

    def accept(self):
        values = self._read_spacing()
        if values is None:
            return
        self.values = values
        super().accept()

    def showEvent(self, event):
        super().showEvent(event)
        # QDialogButtonBox chooses an accept-role default when it is shown.
        for button in [self.convert_button, *self.buttons.buttons()]:
            button.setAutoDefault(False)
            button.setDefault(False)

    def keyPressEvent(self, event):
        if event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            event.accept()
            return
        super().keyPressEvent(event)
