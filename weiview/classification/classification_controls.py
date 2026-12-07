"""Borrowed-row classification draft editor; the parent owns scientific actions."""
import math
import re
import uuid
from fractions import Fraction
from numbers import Integral, Real

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from weiview.app.theme import TOKENS, theme_events
from weiview.app.widgets import NoWheelEdits


def _normalize(config):
    # Core has no Qt dependency; keep its schema and exact integer validation authoritative.
    from weiview.classification.classifications import normalize_config
    return normalize_config(config)


def _number(text):
    text = text.strip()
    if not text:
        return None
    try:
        value = int(text) if re.fullmatch(r'[+-]?[0-9]+', text) else float(text)
    except (ValueError, OverflowError):
        raise ValueError('阈值应为有限数值；空白表示不限制') from None
    if not isinstance(value, int) and not math.isfinite(value):
        raise ValueError('阈值必须为有限数值')
    return value


def _finite(value):
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bool) or not isinstance(value, Real):
        return None
    return value if isinstance(value, Integral) or math.isfinite(value) else None


def _ids(text):
    if not text.strip():
        return []
    # A trailing comma is an incomplete edit, not an implicit acceptance of a typo.
    parts = re.split(r'\s*[,，;；]\s*|\s+', text.strip())
    values = []
    for part in parts:
        if not part.strip():
            raise ValueError('ID 列表尚未完成；请移除空项')
        if not re.fullmatch(r'[0-9]+', part):
            raise ValueError('ID 必须为正整数，以逗号、空格或换行分隔')
        values.append(int(part))
    return values


class PropertyHistogram(QtWidgets.QWidget):
    """All finite property values, raw counts, and two scientific threshold handles.

    ``rangeChanged`` is user-only. ``set_range`` is silent and retains open bounds.
    Log1p affects bar height only. No display transfer function or gamma exists.
    """
    rangeChanged = QtCore.pyqtSignal(object, object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.values = ()
        self.raw_counts = np.zeros(0, dtype=np.int64)
        self.raw_counts.setflags(write=False)
        self.excluded_count = 0
        self.drag_enabled = False
        self.input_valid = True
        self._integer = False
        self._domain = (0, 1)
        self._range = (None, None)
        self._active = 0
        self._dragging = False
        self.setMinimumHeight(150)
        self.setMinimumWidth(0)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setAccessibleName('科学属性分布与两个闭区间阈值手柄')
        theme_events().changed.connect(self.update)

    def set_values(self, values, *, excluded_count=0):
        self.values = tuple(values)
        self.excluded_count = excluded_count
        self._integer = bool(self.values) and all(isinstance(v, Integral) for v in self.values)
        self.drag_enabled = bool(self.values) and not any(
            isinstance(v, Integral) and abs(v) > 2**53 for v in self.values)
        if self.values:
            lo, hi = min(self.values), max(self.values)
            self._domain = (lo, hi)
            if lo == hi:
                counts = np.array([len(self.values)], dtype=np.int64)
            elif self._integer:
                # Integer arithmetic keeps even uint64 bins exact, without float coercion.
                bins = min(32, hi-lo+1)
                counts = np.zeros(bins, dtype=np.int64)
                for value in self.values:
                    counts[min(bins-1, (value-lo)*bins//(hi-lo+1))] += 1
            else:
                # Rational ratios also handle adjacent floats, mixed uint64/float,
                # and finite endpoints whose subtraction would overflow a float.
                start = Fraction(lo)
                span = Fraction(hi)-start
                counts = np.zeros(32, dtype=np.int64)
                for value in self.values:
                    counts[min(31, int((Fraction(value)-start)*32//span))] += 1
        else:
            self._domain = (0, 1)
            counts = np.zeros(0, dtype=np.int64)
        counts.setflags(write=False)
        self.raw_counts = counts
        self._dragging = False
        self.setToolTip('整数超出浮点轴精度；已禁用拖动和方向键，请在规则表中输入精确阈值。'
                        if self.values and not self.drag_enabled else
                        '全部有效源值；柱高仅以 log1p 显示，原始计数不变。两手柄编辑科学规则；Tab 切换手柄，方向键调整。')
        self.update()

    def set_range(self, low, high):
        self._range = (low, high)
        self.update()

    def set_active_handle(self, index):
        if index not in (0, 1):
            raise ValueError('手柄序号必须为 0 或 1')
        self._active = index
        self.update()

    def _plot(self):
        return QtCore.QRectF(12, 22, max(1, self.width()-24), max(1, self.height()-58))

    def _fraction(self, value):
        lo, hi = self._domain
        # Clip exact typed thresholds before float division (integers are unbounded).
        if value < lo:
            return 0.
        if value > hi:
            return 1.
        if hi == lo:
            return .5
        return float((Fraction(value)-Fraction(lo))/(Fraction(hi)-Fraction(lo)))

    def handle_positions(self):
        rect = self._plot()
        low, high = self._range
        return tuple(QtCore.QPoint(round(rect.left()+rect.width()*fraction), round(rect.bottom()))
                     for fraction in (0 if low is None else self._fraction(low),
                                      1 if high is None else self._fraction(high)))

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor(TOKENS['field']))
        painter.setPen(QtGui.QColor(TOKENS['muted']))
        painter.drawText(8, 16, f'有效 {len(self.values)} · 排除 {self.excluded_count} · 柱高 log1p(计数)')
        plot = self._plot()
        low, high = self.handle_positions()
        if self.raw_counts.size:
            # Never replace raw_counts with transformed paint data.
            heights = np.log1p(self.raw_counts)
            maximum = float(heights.max()) or 1
            width = plot.width()/len(heights)
            painter.setPen(QtCore.Qt.NoPen)
            painter.setBrush(QtGui.QColor(TOKENS['muted']))
            for i, value in enumerate(heights):
                height = float(value)/maximum*plot.height()
                painter.drawRect(QtCore.QRectF(plot.left()+i*width, plot.bottom()-height,
                                               max(.5, width-1), height))
        else:
            painter.drawText(plot, QtCore.Qt.AlignCenter, '无有效数值（可直接编辑规则）')
        shade = QtGui.QColor(TOKENS['science_interaction'])
        shade.setAlpha(45)
        painter.fillRect(QtCore.QRectF(low.x(), plot.top(), max(0, high.x()-low.x()), plot.height()), shade)
        painter.setPen(QtGui.QPen(QtGui.QColor(TOKENS['science_interaction']), 2))
        for i, point in enumerate((low, high)):
            painter.drawLine(QtCore.QPointF(point.x(), plot.top()), QtCore.QPointF(point))
            painter.setBrush(QtGui.QColor(TOKENS['science_interaction'] if i == self._active else TOKENS['field']))
            painter.drawEllipse(point, 4, 4)
        painter.setPen(QtGui.QColor(TOKENS['text']))
        labels = [str(v) for v in self._domain]
        half = max(1, int(plot.width()/2))
        painter.drawText(QtCore.QRectF(plot.left(), plot.bottom()+9, half, 24), QtCore.Qt.AlignLeft,
                         painter.fontMetrics().elidedText(labels[0], QtCore.Qt.ElideRight, half))
        painter.drawText(QtCore.QRectF(plot.right()-half, plot.bottom()+9, half, 24), QtCore.Qt.AlignRight,
                         painter.fontMetrics().elidedText(labels[1], QtCore.Qt.ElideLeft, half))
        if self.hasFocus():
            painter.setPen(QtGui.QPen(QtGui.QColor(TOKENS['accent']), 1, QtCore.Qt.DashLine))
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.drawRect(self.rect().adjusted(1, 1, -2, -2))

    def _edit(self, value):
        low, high = self._range
        if self._active == 0:
            low = min(value, high) if high is not None else value
        else:
            high = max(value, low) if low is not None else value
        if (low, high) != self._range:
            self._range = (low, high)
            self.rangeChanged.emit(low, high)
            self.update()

    def _from_position(self, x):
        fraction = max(0., min(1., (x-self._plot().left())/self._plot().width()))
        lo, hi = self._domain
        value = (1-fraction)*lo+fraction*hi
        return round(value) if self._integer else value

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton and self.drag_enabled and self.input_valid:
            positions = self.handle_positions()
            distances = [abs(event.pos().x()-p.x()) for p in positions]
            # Retain active handle when coincident, so either remains keyboard-selectable.
            if distances[0] != distances[1]:
                self._active = 0 if distances[0] < distances[1] else 1
            self._dragging = True
            self.setFocus(QtCore.Qt.MouseFocusReason)
            self._edit(self._from_position(event.pos().x()))
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._dragging:
            self._edit(self._from_position(event.pos().x()))
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton and self._dragging:
            self._dragging = False
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def event(self, event):
        if event.type() == QtCore.QEvent.KeyPress and event.key() in (QtCore.Qt.Key_Tab, QtCore.Qt.Key_Backtab):
            # One internal Tab switches lower→upper; the next leaves the widget.
            reverse = event.key() == QtCore.Qt.Key_Backtab or bool(event.modifiers() & QtCore.Qt.ShiftModifier)
            if (not reverse and self._active == 0) or (reverse and self._active == 1):
                self.set_active_handle(1-self._active)
                event.accept()
                return True
        return super().event(event)

    def keyPressEvent(self, event):
        if (self.drag_enabled and self.input_valid and event.key() in
                (QtCore.Qt.Key_Left, QtCore.Qt.Key_Right, QtCore.Qt.Key_Home, QtCore.Qt.Key_End)):
            lo, hi = self._domain
            value = self._range[self._active]
            if value is None:
                value = (lo, hi)[self._active]
            value = max(lo, min(hi, value))
            step = max(1, round((hi-lo)/100)) if self._integer else hi/100-lo/100
            if event.key() == QtCore.Qt.Key_Home:
                value = lo
            elif event.key() == QtCore.Qt.Key_End:
                value = hi
            else:
                direction = -1 if event.key() == QtCore.Qt.Key_Left else 1
                next_value = value+step*direction
                if next_value == value and not self._integer:
                    next_value = math.nextafter(value, lo if direction < 0 else hi)
                value = next_value
            self._edit(max(lo, min(hi, value)))
            event.accept()
            return
        super().keyPressEvent(event)


class ClassificationControls(QtWidgets.QWidget):
    """One scroll-free body; all returned configuration is validated by Core."""
    configurationChanged = QtCore.pyqtSignal()
    previewRequested = QtCore.pyqtSignal()
    currentGroupChanged = QtCore.pyqtSignal(str)
    manualSelectionRequested = QtCore.pyqtSignal()

    def __init__(self, rows, configuration=None, parent=None, *, fields=None):
        super().__init__(parent)
        self.rows = rows
        self._fields = list(dict.fromkeys([str(f) for f in (fields or ())] + [
            key for row in rows for key, value in row.items()
            if isinstance(key, str) and not key.startswith('classification') and _finite(value) is not None]))
        self._groups = []
        self._current = None
        self._loading = False
        self._busy = False
        self._portable = False
        self._hist_field = None
        self._wheel_guard = NoWheelEdits(self)
        self.setAccessibleName('对象分类规则与手动分组')
        self.setMinimumWidth(0)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        layout.setSizeConstraint(QtWidgets.QLayout.SetMinimumSize)
        self.group_table = self._table(['启用', '组名称', '颜色', '数量'], 138)
        self.group_table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        for col, width in ((0, 40), (2, 80), (3, 57)):
            self.group_table.horizontalHeader().setSectionResizeMode(col, QtWidgets.QHeaderView.Fixed)
            self.group_table.setColumnWidth(col, width)
        layout.addWidget(self._label('分类组（独立，可重叠；首个命中组决定颜色）'))
        layout.addWidget(self.group_table)
        self.add_group_button, self.remove_group_button = self._buttons(layout, '添加组', '删除组')
        self.count_summary = self._label('尚未预览；数量待计算')
        layout.addWidget(self.count_summary)
        self.mode = QtWidgets.QComboBox()
        self.mode.addItem('数值规则（组内同时满足）', 'rules')
        self.mode.addItem('手动实例 ID', 'manual')
        self.mode.installEventFilter(self._wheel_guard)
        layout.addWidget(self.mode)
        self.rules_body = QtWidgets.QWidget()
        rules_layout = QtWidgets.QVBoxLayout(self.rules_body)
        rules_layout.setContentsMargins(0, 0, 0, 0)
        self.rule_help = self._label('零条规则表示匹配全部实例；空白端点表示不限制。')
        rules_layout.addWidget(self.rule_help)
        self.rule_table = self._table(['属性', '下限 ≥', '上限 ≤'], 142)
        self.rule_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        rules_layout.addWidget(self.rule_table)
        self.add_rule_button, self.remove_rule_button = self._buttons(rules_layout, '添加规则', '删除规则')
        self.histogram = PropertyHistogram()
        rules_layout.addWidget(self.histogram)
        layout.addWidget(self.rules_body)
        self.manual_body = QtWidgets.QWidget()
        manual_layout = QtWidgets.QVBoxLayout(self.manual_body)
        manual_layout.setContentsMargins(0, 0, 0, 0)
        manual_layout.addWidget(self._label('稳定实例 ID（正整数，逗号、空格或换行分隔；空列表不匹配）'))
        self.manual_ids = QtWidgets.QPlainTextEdit()
        self.manual_ids.setMinimumWidth(0)
        self.manual_ids.setFixedHeight(104)
        self.manual_ids.setAccessibleName('精确手动实例 ID')
        manual_layout.addWidget(self.manual_ids)
        layout.addWidget(self.manual_body)
        self.use_selection_button = self._button('使用已选实例')
        layout.addWidget(self.use_selection_button)
        self.validation_label = self._label('')
        layout.addWidget(self.validation_label)
        self.preview_button = self._button('预览分类')
        layout.addWidget(self.preview_button)
        layout.addStretch()
        self.add_group_button.clicked.connect(self._add_group)
        self.remove_group_button.clicked.connect(self._remove_group)
        self.add_rule_button.clicked.connect(self._add_rule)
        self.remove_rule_button.clicked.connect(self._remove_rule)
        self.group_table.currentCellChanged.connect(self._group_selected)
        self.group_table.itemChanged.connect(self._enabled_changed)
        self.rule_table.currentCellChanged.connect(lambda *_: self._refresh_histogram())
        self.mode.currentIndexChanged.connect(self._mode_changed)
        self.manual_ids.textChanged.connect(self._manual_changed)
        self.histogram.rangeChanged.connect(self._range_changed)
        self.use_selection_button.clicked.connect(self.manualSelectionRequested.emit)
        self.preview_button.clicked.connect(self._preview)
        self.set_configuration(configuration)

    @staticmethod
    def _label(text):
        label = QtWidgets.QLabel(text)
        label.setWordWrap(True)
        label.setTextFormat(QtCore.Qt.PlainText)
        label.setMinimumWidth(0)
        label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        return label

    @staticmethod
    def _button(text):
        button = QtWidgets.QPushButton(text)
        button.setAutoDefault(False)
        button.setDefault(False)
        button.setAccessibleName(text)
        return button

    def _buttons(self, layout, first, second):
        row = QtWidgets.QHBoxLayout()
        buttons = self._button(first), self._button(second)
        for button in buttons:
            row.addWidget(button)
        layout.addLayout(row)
        return buttons

    @staticmethod
    def _table(headers, height):
        table = QtWidgets.QTableWidget(0, len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.verticalHeader().hide()
        table.verticalHeader().setDefaultSectionSize(36)
        table.setMinimumWidth(0)
        table.setFixedHeight(height)
        table.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        table.setSizeAdjustPolicy(QtWidgets.QAbstractScrollArea.AdjustIgnored)
        table.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        table.horizontalHeader().setMinimumSectionSize(24)
        table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        return table

    def _group(self):
        return next((g for g in self._groups if g['id'] == self._current), None)

    def current_group_id(self):
        return self._current

    def configuration(self):
        groups = []
        for draft in self._groups:
            group = {key: draft[key] for key in ('id', 'name', 'color', 'enabled', 'mode')}
            if group['mode'] == 'rules':
                group['rules'] = [dict(field=r['field'], min=_number(r['min']), max=_number(r['max']))
                                  for r in draft['rules']]
            else:
                group['ids'] = _ids(draft['manual_text'])
            groups.append(group)
        return _normalize({'format': 'weiview-classifications-v1', 'groups': groups})

    def set_configuration(self, config, *, emit=False):
        normalized = _normalize(config)  # Validate before touching any editor.
        try:
            same = normalized == self.configuration()
        except ValueError:
            same = False
        if same:
            self._update_enabled()
            self._refresh_histogram()
            return
        old_id = self._current
        self._groups = []
        for group in normalized['groups']:
            draft = dict(group)
            draft['rules'] = [dict(field=r['field'], min='' if r['min'] is None else str(r['min']),
                                   max='' if r['max'] is None else str(r['max'])) for r in group.get('rules', [])]
            draft['manual_text'] = ', '.join(str(i) for i in group.get('ids', []))
            self._groups.append(draft)
        self._current = old_id if any(g['id'] == old_id for g in self._groups) else (
            self._groups[0]['id'] if self._groups else None)
        self._populate_groups()
        self.set_counts(None)
        self.validation_label.clear()
        if emit:
            self.configurationChanged.emit()

    def set_current_group(self, id, *, emit=False):
        if id is not None and not any(g['id'] == id for g in self._groups):
            raise ValueError('未知分类组 ID')
        if id == self._current:
            return
        self._current = id
        self._loading = True
        if id is None:
            self.group_table.setCurrentCell(-1, -1)
            self.group_table.clearSelection()
        else:
            self.group_table.setCurrentCell(next(i for i, g in enumerate(self._groups) if g['id'] == id), 1)
        self._loading = False
        self._populate_group()
        if emit:
            self.currentGroupChanged.emit(id or '')

    def _populate_groups(self):
        self._loading = True
        self.group_table.setRowCount(0)
        for row, draft in enumerate(self._groups):
            self.group_table.insertRow(row)
            enabled = QtWidgets.QTableWidgetItem()
            enabled.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable | QtCore.Qt.ItemIsUserCheckable)
            enabled.setCheckState(QtCore.Qt.Checked if draft['enabled'] else QtCore.Qt.Unchecked)
            self.group_table.setItem(row, 0, enabled)
            for col, key in ((1, 'name'), (2, 'color')):
                editor = QtWidgets.QLineEdit(draft[key])
                editor.setMinimumWidth(0)
                editor.setAccessibleName('组名称' if key == 'name' else '组颜色 #RRGGBB')
                editor.textChanged.connect(lambda text, d=draft, k=key: self._group_text(d, k, text))
                self.group_table.setCellWidget(row, col, editor)
            count = QtWidgets.QTableWidgetItem('—')
            count.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable)
            self.group_table.setItem(row, 3, count)
        if self._current is not None:
            self.group_table.setCurrentCell(next(i for i, g in enumerate(self._groups) if g['id'] == self._current), 1)
        self._loading = False
        self._populate_group()

    def _populate_group(self):
        self._loading = True
        group = self._group()
        self.rule_table.setRowCount(0)
        self._hist_field = None
        if group:
            self.mode.setCurrentIndex(self.mode.findData(group['mode']))
            self.manual_ids.setPlainText(group['manual_text'])
            for row, rule in enumerate(group['rules']):
                self.rule_table.insertRow(row)
                field = QtWidgets.QComboBox()
                field.setEditable(True)
                field.setMinimumWidth(0)
                field.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
                field.setMinimumContentsLength(1)
                field.addItems(list(dict.fromkeys(self._fields+[rule['field']])))
                field.setCurrentText(rule['field'])
                field.lineEdit().setCursorPosition(0)
                field.setToolTip(rule['field']);field.currentTextChanged.connect(field.setToolTip)
                field.installEventFilter(self._wheel_guard)
                field.lineEdit().installEventFilter(self._wheel_guard)
                field.currentTextChanged.connect(lambda text, r=rule: self._rule_text(r, 'field', text))
                self.rule_table.setCellWidget(row, 0, field)
                for column, key in ((1, 'min'), (2, 'max')):
                    editor = QtWidgets.QLineEdit(rule[key])
                    editor.setMinimumWidth(0)
                    editor.setCursorPosition(0)
                    editor.setToolTip(rule[key]);editor.textChanged.connect(editor.setToolTip)
                    editor.setAccessibleName('规则下限' if key == 'min' else '规则上限')
                    editor.textChanged.connect(lambda text, r=rule, k=key: self._rule_text(r, k, text))
                    self.rule_table.setCellWidget(row, column, editor)
            if group['rules']:
                self.rule_table.setCurrentCell(0, 0)
        else:
            self.manual_ids.clear()
        self._loading = False
        self._update_enabled()
        self._refresh_histogram()

    def _group_selected(self, row, *_):
        if not self._loading and 0 <= row < len(self._groups):
            self.set_current_group(self._groups[row]['id'], emit=True)

    def _group_text(self, group, key, text):
        if not self._loading and group[key] != text:
            group[key] = text
            self._changed()

    def _enabled_changed(self, item):
        if not self._loading and item.column() == 0:
            self._groups[item.row()]['enabled'] = item.checkState() == QtCore.Qt.Checked
            self._changed()

    def _rule_text(self, rule, key, text):
        if not self._loading and rule[key] != text:
            rule[key] = text
            self._refresh_histogram()
            self._changed()

    def _manual_changed(self):
        if not self._loading and self._group():
            self._group()['manual_text'] = self.manual_ids.toPlainText()
            self._changed()

    def _mode_changed(self):
        if not self._loading and self._group():
            self._group()['mode'] = self.mode.currentData()
            self._update_enabled()
            self._changed()

    def _changed(self):
        self.set_counts(None)
        self.validation_label.clear()
        self.configurationChanged.emit()

    def _add_group(self):
        names = {g['name'].strip() for g in self._groups}
        number = 1
        while f'分组 {number}' in names:
            number += 1
        group = dict(id=uuid.uuid4().hex, name=f'分组 {number}', color=TOKENS['science_interaction'],
                     enabled=True, mode='rules', rules=[], manual_text='')
        self._groups.append(group)
        self._current = group['id']
        self._populate_groups()
        self._changed()
        self.currentGroupChanged.emit(self._current)

    def _remove_group(self):
        group = self._group()
        if group is None:
            return
        index = self._groups.index(group)
        self._groups.pop(index)
        self._current = self._groups[min(index, len(self._groups)-1)]['id'] if self._groups else None
        self._populate_groups()
        self._changed()
        self.currentGroupChanged.emit(self._current or '')

    def _add_rule(self):
        group = self._group()
        if group is not None:
            group['rules'].append(dict(field=self._fields[0] if self._fields else '', min='', max=''))
            self._populate_group()
            self.rule_table.setCurrentCell(len(group['rules'])-1, 0)
            self._changed()

    def _remove_rule(self):
        group = self._group()
        row = self.rule_table.currentRow()
        if group is not None and 0 <= row < len(group['rules']):
            group['rules'].pop(row)
            self._populate_group()
            self._changed()

    def _refresh_histogram(self):
        if self._loading:
            return
        group = self._group()
        row = self.rule_table.currentRow()
        rule = group['rules'][row] if group and 0 <= row < len(group['rules']) else None
        field = rule['field'] if rule else None
        if field != self._hist_field or field is None:
            values = []
            for record in self.rows:
                value = _finite(record.get(field)) if field is not None else None
                if value is not None:
                    values.append(value)
            self.histogram.set_values(values, excluded_count=len(self.rows)-len(values))
            self._hist_field = field
        try:
            low, high = (_number(rule['min']), _number(rule['max'])) if rule else (None, None)
            valid = rule is not None and (low is None or high is None or low <= high)
        except ValueError:
            low = high = None
            valid = False
        self.histogram.input_valid = valid
        self.histogram.set_range(low, high)
        self.rule_help.setText('零条规则表示匹配全部实例；空白端点表示不限制。' if not group or not group['rules']
                               else f'共 {len(group["rules"])} 条 AND 规则；当前属性：{field or "未选择"}。含端点；空白为开放端点。')

    def _range_changed(self, low, high):
        row = self.rule_table.currentRow()
        if self._group() is None or row < 0:
            return
        rule = self._group()['rules'][row]
        self._loading = True
        for column, key, value in ((1, 'min', low), (2, 'max', high)):
            rule[key] = '' if value is None else str(value)
            self.rule_table.cellWidget(row, column).setText(rule[key])
            if not self.rule_table.cellWidget(row,column).hasFocus():self.rule_table.cellWidget(row,column).setCursorPosition(0)
        self._loading = False
        self._changed()

    def use_selected_ids(self, ids):
        group = self._group()
        if group is None:
            raise ValueError('请先添加或选择分类组')
        checked = _normalize({'format': 'weiview-classifications-v1', 'groups': [dict(
            id=group['id'], name='校验', color='#000000', enabled=True, mode='manual', ids=list(ids))]})
        text = ', '.join(str(i) for i in checked['groups'][0]['ids'])
        try:
            unchanged = group['mode'] == 'manual' and sorted(set(_ids(group['manual_text']))) == checked['groups'][0]['ids']
        except ValueError:
            unchanged = False
        if unchanged:
            return
        group['mode'] = 'manual'
        group['manual_text'] = text
        self._populate_group()
        self._changed()

    def set_counts(self, report_or_none):
        if report_or_none is not None and 'report' in report_or_none:
            report_or_none = report_or_none['report']
        counts = {g['id']: g.get('count') for g in (report_or_none or {}).get('groups', [])}
        summary = []
        for row, group in enumerate(self._groups):
            count = counts.get(group['id'])
            text = '—' if count is None else str(count)
            self.group_table.item(row, 3).setText(text)
            self.group_table.item(row, 3).setToolTip(text)
            if count is not None:
                summary.append(f'{group["name"]}：{count}')
        self.count_summary.setText('\n'.join(summary) if summary else '尚未预览；数量待计算')

    def set_busy(self, busy):
        self._busy = bool(busy)
        self._update_enabled()

    def set_portable(self, portable):
        """Limit creation-profile UI only; never rewrite or validate saved groups."""
        self._portable = bool(portable)
        self._update_enabled()

    def _update_enabled(self):
        group = self._group()
        active = not self._busy and group is not None
        for widget in (self.group_table, self.add_group_button, self.preview_button):
            widget.setEnabled(not self._busy)
        for widget in (self.remove_group_button, self.mode, self.rules_body):
            widget.setEnabled(active)
        for widget in (self.manual_body, self.use_selection_button):
            widget.setEnabled(active and not self._portable)
        self.mode.model().item(self.mode.findData('manual')).setEnabled(not self._portable)
        self.rules_body.setVisible(group is not None and group['mode'] == 'rules')
        self.manual_body.setVisible(group is not None and group['mode'] == 'manual')

    def _preview(self):
        try:
            self.configuration()
        except ValueError as error:
            self.validation_label.setText(f'请修正规则：{error}')
            return
        self.validation_label.clear()
        self.previewRequested.emit()

    def keyPressEvent(self, event):
        # Editors retain incomplete text immediately. Return must never bubble to
        # a host QDialog's default Apply button; explicit button clicks own actions.
        if event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            event.accept()
            return
        super().keyPressEvent(event)
