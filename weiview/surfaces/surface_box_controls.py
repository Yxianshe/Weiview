"""Surface-box parameters and slice gestures, independent of volume processing."""
import math
import re
from collections.abc import Mapping
from numbers import Integral

from PyQt5 import QtCore, QtGui, QtWidgets

from weiview.measurements.statistics_model import StatisticsModel
from weiview.app.theme import TOKENS, theme_events
from weiview.app.widgets import NoWheelEdits, ParameterNumber


def _field(value, name, default=None):
    return value.get(name, default) if isinstance(value, Mapping) else getattr(value, name, default)


def _bounds(values):
    values = tuple(values)
    if (len(values) != 6 or any(isinstance(v, bool) or not isinstance(v, Integral) for v in values)
            or any(values[i] < 0 or values[i] > values[i+1] for i in (0, 2, 4))):
        raise ValueError('范围必须为六个零基闭区间整数：xmin,xmax,ymin,ymax,zmin,zmax')
    return tuple(int(v) for v in values)


def _number(editor):
    text = editor.text().strip()
    # Do not call ParameterNumber.value(): its non-integer mode converts to float.
    if re.fullmatch(r'[+-]?[0-9]+', text):
        return int(text)
    value = float(text)
    if not math.isfinite(value):
        raise ValueError('阈值必须为有限数值')
    return value


class _CandidateStatisticsModel(StatisticsModel):
    """Translate candidate headers while retaining source keys and raw values."""
    _headers = {'id': '候选ID', 'voxel_count': '体素数', 'volume': '体积',
                'x': 'X', 'y': 'Y', 'z': 'Z', 'mean_intensity': '均值',
                'min_intensity': '最小', 'max_intensity': '最大',
                'sum_intensity': '总强度', 'unit': '单位'}

    def headerData(self, section, orientation, role=QtCore.Qt.DisplayRole):
        if orientation == QtCore.Qt.Horizontal and 0 <= section < len(self.columns):
            key = self.columns[section]
            if role == QtCore.Qt.DisplayRole:
                return self._headers.get(key, str(key))
            if role == QtCore.Qt.ToolTipRole:
                return str(key)
        return super().headerData(section, orientation, role)


class SurfaceBoxControls(QtWidgets.QWidget):
    """Emit requests only; the host owns label IDs, protection and patch lifetime."""
    parametersChanged = QtCore.pyqtSignal()
    previewRequested = QtCore.pyqtSignal()
    editRequested = QtCore.pyqtSignal()
    cancelRequested = QtCore.pyqtSignal()

    def __init__(self, shape, spacing, low, high, parent=None):
        super().__init__(parent)
        if len(shape) != 3 or any(isinstance(n, bool) or not isinstance(n, Integral) or n < 1 for n in shape):
            raise ValueError('shape 必须为正整数 ZYX')
        if len(spacing) != 3 or any(not math.isfinite(s) or s <= 0 for s in spacing):
            raise ValueError('spacing 必须为正的有限 XYZ 间距')
        self._limits = tuple(int(n)-1 for n in reversed(shape))
        self._busy = False
        self._has_patch = False
        self._wheel_guard = NoWheelEdits(self)
        self.setAccessibleName('框内信号参数与预览报告')
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        body = QtWidgets.QWidget()
        content = QtWidgets.QVBoxLayout(body)
        content.setContentsMargins(8, 8, 8, 8)
        content.setSpacing(8)
        scroll.setWidget(body)
        outer.addWidget(scroll)
        self._scroll = scroll
        self._body = body
        self._embedded = False

        form = QtWidgets.QFormLayout()
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        self.bounds_fields = []
        for axis, maximum in zip('XYZ', self._limits):
            pair = QtWidgets.QWidget()
            row = QtWidgets.QHBoxLayout(pair)
            row.setContentsMargins(0, 0, 0, 0)
            row.setSpacing(4)
            for suffix, initial in (('下限', 0), ('上限', maximum)):
                editor = QtWidgets.QSpinBox()
                editor.setRange(0, maximum)
                editor.setValue(initial)
                editor.setKeyboardTracking(False)
                editor.setAccessibleName(f'{axis} {suffix}（从 0，含端点）')
                editor.setToolTip(editor.accessibleName())
                editor.setMinimumWidth(80)
                self.bounds_fields.append(editor)
                row.addWidget(editor, 1)
            form.addRow(f'{axis} 范围', pair)
        self.low = ParameterNumber(low)
        self.high = ParameterNumber(high)
        self.min_voxels = QtWidgets.QSpinBox()
        self.min_voxels.setRange(1, 2147483647)
        self.min_voxels.setKeyboardTracking(False)
        self.connectivity = QtWidgets.QComboBox()
        for n in (6, 18, 26):
            self.connectivity.addItem(str(n), n)
        self.connectivity.setCurrentIndex(2)
        self.mode = QtWidgets.QComboBox()
        for text, key in (('创建新实例', 'new'), ('合入当前 ID', 'current'), ('删除命中整实例', 'delete')):
            self.mode.addItem(text, key)
        for title, editor, hint in (
            ('强度下限 ≥', self.low, '原始强度下限，含端点；整数保持精度，也支持科学计数法'),
            ('强度上限 ≤', self.high, '原始强度上限，含端点；整数保持精度，也支持科学计数法'),
            ('最少体素', self.min_voxels, '候选组件最少体素数（正整数）'),
            ('三维邻接', self.connectivity, '三维连通邻接：6 / 18 / 26'),
            ('操作', self.mode, '删除会移除框内信号命中的完整实例；实际框外改动见报告')):
            editor.setAccessibleName(title)
            editor.setToolTip(hint)
            form.addRow(title, editor)
        content.addLayout(form)

        self.preview_button = QtWidgets.QPushButton('预览框内信号')
        self.edit_button = QtWidgets.QPushButton('加入草稿')
        self.cancel_button = QtWidgets.QPushButton('取消预览任务')
        for button, signal in ((self.preview_button, self.previewRequested),
                               (self.edit_button, self.editRequested),
                               (self.cancel_button, self.cancelRequested)):
            button.setAutoDefault(False)
            button.setDefault(False)
            button.setAccessibleName(button.text())
            button.setToolTip(button.text())
            button.clicked.connect(signal.emit)
            content.addWidget(button)
        self.preview_button.setProperty('role', 'primary')
        self._summary = QtWidgets.QLabel()
        self._summary.setWordWrap(True)
        self._summary.setTextFormat(QtCore.Qt.PlainText)
        self._summary.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        content.addWidget(self._summary)
        self.report_table = QtWidgets.QTableView()
        self.report_table.setAccessibleName('全部候选组件报告（只读）')
        self.report_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.report_table.setAlternatingRowColors(True)
        self.report_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.report_table.setMinimumHeight(180)
        self.report_table.setMinimumWidth(0)
        self.report_table.setSizeAdjustPolicy(QtWidgets.QAbstractScrollArea.AdjustIgnored)
        self.report_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Interactive)
        self.report_table.horizontalHeader().setDefaultSectionSize(130)
        self.report_table.setModel(_CandidateStatisticsModel(self.report_table))
        content.addWidget(self.report_table, 1)

        self._parameters = [*self.bounds_fields, self.low, self.high, self.min_voxels,
                            self.connectivity, self.mode]
        for editor in self._parameters:
            targets = [editor]
            if isinstance(editor, QtWidgets.QAbstractSpinBox):
                targets.append(editor.lineEdit())
            for target in targets:
                target.installEventFilter(self)
                target.installEventFilter(self._wheel_guard)
            if isinstance(editor, QtWidgets.QLineEdit):
                editor.textChanged.connect(self._changed)
            elif isinstance(editor, QtWidgets.QAbstractSpinBox):
                editor.valueChanged.connect(self._changed)
            else:
                editor.currentIndexChanged.connect(self._changed)
        self.set_preview(None)
        self.set_busy(False)

    def set_embedded(self, embedded):
        """Let a host scroll the existing body; default standalone mode scrolls here."""
        embedded = bool(embedded)
        if embedded == self._embedded:
            return
        outer = self.layout()
        if embedded:
            self._scroll.takeWidget()
            outer.removeWidget(self._scroll)
            self._scroll.hide()
            outer.addWidget(self._body)
        else:
            outer.removeWidget(self._body)
            self._scroll.setWidget(self._body)
            outer.addWidget(self._scroll)
            self._scroll.show()
        self._embedded = embedded
        self._body.show()
        self.updateGeometry()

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

    def bounds(self):
        return tuple(editor.value() for editor in self.bounds_fields)

    def _validated_bounds(self, values):
        values = _bounds(values)
        if any(values[i*2+1] > limit for i, limit in enumerate(self._limits)):
            raise ValueError('范围超出图像体素边界')
        return values

    def set_bounds(self, bounds, *, emit=False):
        bounds = self._validated_bounds(bounds)
        if bounds == self.bounds():
            return
        blockers = [QtCore.QSignalBlocker(editor) for editor in self.bounds_fields]
        for editor, value in zip(self.bounds_fields, bounds):
            editor.setValue(value)
        del blockers
        self.set_preview(None)
        if emit:
            self.parametersChanged.emit()

    def parameters(self):
        bounds = self._validated_bounds(self.bounds())
        low, high = _number(self.low), _number(self.high)
        if low > high:
            raise ValueError('强度下限不能大于上限')
        return dict(bounds=bounds, low=low, high=high, min_voxels=self.min_voxels.value(),
                    connectivity=self.connectivity.currentData(), mode=self.mode.currentData())

    def _changed(self):
        self.set_preview(None)
        self.parametersChanged.emit()

    def _update_enabled(self):
        try:
            self.parameters()
            valid = True
        except ValueError as error:
            valid = False
            text = f'参数无效：{error}'
            self._summary.setText(text)
            self._summary.setToolTip(text)
            self._summary.setAccessibleName(text)
        for editor in self._parameters:
            editor.setEnabled(not self._busy)
        self.preview_button.setEnabled(not self._busy and valid)
        self.edit_button.setEnabled(not self._busy and valid and self._has_patch)

    def set_busy(self, busy, cancel_enabled=False):
        self._busy = bool(busy)
        self.cancel_button.setEnabled(bool(cancel_enabled))
        self._update_enabled()

    def set_preview(self, preview_or_None, report=None):
        rows = _field(preview_or_None, 'rows', ()) if preview_or_None is not None else ()
        self.report_table.model().set_rows(rows)
        if report is None:
            report = _field(preview_or_None, 'report')
        changed = _field(report, 'changed_voxels')
        outside = _field(report, 'outside_box_voxels')
        ids = _field(report, 'target_ids', ())
        self._has_patch = (preview_or_None is not None and len(ids) > 0
                           and isinstance(changed, Integral) and not isinstance(changed, bool) and changed > 0
                           and isinstance(outside, Integral) and not isinstance(outside, bool) and 0 <= outside <= changed)
        if report is None:
            text = '尚无有效的待改动报告'
        else:
            text = (f'实际目标 IDs：{", ".join(str(n) for n in ids) or "无"}\n'
                    f'待改体素：{changed if changed is not None else "未提供"}；'
                    f'框外改动体素：{outside if outside is not None else "未提供"}')
        self._summary.setText(text)
        self._summary.setToolTip(text)
        self._summary.setAccessibleName(text)
        self._update_enabled()


class BoxSelectionAdapter(QtCore.QObject):
    """Non-pickable physical bounds overlay and opt-in Shift-left UV gestures."""
    boxDrawn = QtCore.pyqtSignal(object)

    def __init__(self, canvas):
        super().__init__(canvas)
        self.canvas = canvas
        self._viewport = canvas.viewport()
        self._active = False
        self._context = None
        self._start = None
        self._captured = False
        self._item = QtWidgets.QGraphicsRectItem()
        self._item.setAcceptedMouseButtons(QtCore.Qt.NoButton)
        self._item.setAcceptHoverEvents(False)
        self._item.hide()
        canvas.scene().addItem(self._item)
        canvas.installEventFilter(self)
        self._viewport.installEventFilter(self)
        theme_events().changed.connect(self._apply_theme)
        self._apply_theme()

    def _apply_theme(self):
        color = QtGui.QColor(TOKENS['science_interaction'])
        pen = QtGui.QPen(color, 1.5, QtCore.Qt.DashLine)
        pen.setCosmetic(True)
        self._item.setPen(pen)
        color.setAlpha(28)
        self._item.setBrush(QtGui.QBrush(color))

    def set_active(self, active):
        self._active = bool(active)
        self._start = None
        self._captured = False
        self._refresh()

    def set_context(self, bounds, plane, index):
        bounds = _bounds(bounds)
        if plane not in ('XY', 'XZ', 'YZ'):
            raise ValueError('plane 必须为 XY / XZ / YZ')
        context = (bounds, plane, index)
        if self._context != context:
            self._start = None
        self._context = context
        self._refresh()

    def _refresh(self):
        if not self._active or self._context is None or self.canvas.pixmap is None:
            self._item.hide()
            return
        bounds, plane, index = self._context
        u, v, normal = {'XY': (0, 2, 4), 'XZ': (0, 4, 2), 'YZ': (2, 4, 0)}[plane]
        self._show_rect((bounds[u], bounds[u+1], bounds[v], bounds[v+1]))
        self._item.setVisible(bounds[normal] <= index <= bounds[normal+1])

    def _show_rect(self, uv):
        sx, sy = self.canvas.pixel_spacing
        u0, u1, v0, v1 = uv
        self._item.setRect(u0*sx, v0*sy, (u1-u0+1)*sx, (v1-v0+1)*sy)
        self._item.setZValue(self.canvas.pixmap.zValue()+1)
        self._item.show()

    def _point(self, position, *, clip=False):
        pixmap = self.canvas.pixmap
        if pixmap is None:
            return None
        p = pixmap.mapFromScene(self.canvas.mapToScene(position))
        rect = pixmap.boundingRect()
        if not clip and not (0 <= p.x() < rect.width() and 0 <= p.y() < rect.height()):
            return None
        # Pixel-center coordinate p-.5, then floor(center+.5), as DrawingCanvas.
        u, v = math.floor((p.x()-.5)+.5), math.floor((p.y()-.5)+.5)
        return (max(0, min(int(rect.width())-1, u)), max(0, min(int(rect.height())-1, v)))

    def _drag_bounds(self, endpoint):
        return (min(self._start[0], endpoint[0]), max(self._start[0], endpoint[0]),
                min(self._start[1], endpoint[1]), max(self._start[1], endpoint[1]))

    def eventFilter(self, obj, event):
        if not self._active:
            return False
        kind = event.type()
        if kind == QtCore.QEvent.KeyPress and event.key() == QtCore.Qt.Key_Escape and self._captured:
            self._start = None
            self._refresh()
            event.accept()
            return True
        if obj is not self._viewport:
            return False
        if (kind == QtCore.QEvent.MouseButtonPress and event.button() == QtCore.Qt.LeftButton
                and event.modifiers() & QtCore.Qt.ShiftModifier):
            start = self._point(event.pos())
            if start is not None:
                self._start = start
                self._captured = True
                self._show_rect(self._drag_bounds(start))
                event.accept()
                return True
        if kind == QtCore.QEvent.MouseMove and self._captured:
            if self._start is not None:
                self._show_rect(self._drag_bounds(self._point(event.pos(), clip=True)))
            event.accept()
            return True
        if kind == QtCore.QEvent.MouseButtonRelease and event.button() == QtCore.Qt.LeftButton and self._captured:
            self._captured = False
            if self._start is not None:
                uv = self._drag_bounds(self._point(event.pos(), clip=True))
                self._start = None
                self._refresh()
                self.boxDrawn.emit(uv)
            event.accept()
            return True
        return False
