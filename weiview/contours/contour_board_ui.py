"""Metadata-only contour editing in the existing LabelEditor canvas/inspector."""
from copy import deepcopy
import math

from PyQt5 import QtCore, QtGui, QtWidgets

from weiview.app.theme import TOKENS, theme_events
from weiview.app.widgets import NoWheelEdits, ParameterNumber, note


class ContourBoardController(QtCore.QObject):
    """Own pending vectors, selection and their undo; the owner publishes labels."""

    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.records = []
        self._undo = []
        self._clipboard = []
        self._items = {}
        self._path_keys = {}
        self._styles = {}
        self._handles = []
        self._handle_points = []
        self._handle_spacing = None
        self._handle_style = None
        self._handle_key = None
        self._shown = set()
        self._drag = None
        self._keys = set()
        self._closed = False
        self._connections = []
        self._build_controls()
        self._filters = [owner.canvas, owner.canvas.viewport(), self.list, self.list.viewport()]
        self._wheel = NoWheelEdits(self)
        self._fields = []
        for field in self.controls.findChildren(QtWidgets.QWidget):
            if field not in self._filters:
                self._filters.append(field)
            if isinstance(field, (QtWidgets.QAbstractSpinBox, QtWidgets.QLineEdit, QtWidgets.QComboBox)):
                field.installEventFilter(self._wheel)
                self._fields.append(field)
        for widget in self._filters:
            widget.installEventFilter(self)
        self._connect(self.capture.toggled, self.context_changed)
        self._connect(self.draw.toggled, self.context_changed)
        self._connect(self.visibility.currentIndexChanged, self.context_changed)
        self._connect(self.list.itemSelectionChanged, self._selection_changed)
        for signal in (owner.plane.currentIndexChanged, owner.index.valueChanged,
                       owner.mode.currentIndexChanged, owner.instance.textChanged):
            self._connect(signal, self.context_changed)
        self._connect(theme_events().changed, self._theme_changed)
        self._last_context = self._context()
        self.update_controls()

    def _connect(self, signal, slot):
        signal.connect(slot)
        self._connections.append((signal, slot))

    def _button(self, text, action, *, name=None):
        button = QtWidgets.QPushButton(text, self.controls)
        button.setAutoDefault(False)
        button.setDefault(False)
        if name:
            button.setObjectName(name)
        self._connect(button.clicked, action)
        return button

    def _number(self, name, value, title):
        field = ParameterNumber(value)
        field.setObjectName(name)
        field.setAccessibleName(title)
        field.setToolTip(title + '；支持科学计数法。')
        field.setMinimumWidth(0)
        field.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        return field

    def _build_controls(self):
        self.controls = QtWidgets.QGroupBox('可编辑轮廓 · Board', self.owner)
        layout = QtWidgets.QVBoxLayout(self.controls)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)
        self.capture = QtWidgets.QCheckBox('暂存可编辑轮廓', self.controls)
        self.capture.setToolTip('开启后闭合轮廓只保存几何；点击加入草稿后才修改标签。')
        layout.addWidget(self.capture)
        self.body = QtWidgets.QWidget(self.controls)
        layout.addWidget(self.body)
        layout = QtWidgets.QVBoxLayout(self.body)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        row = QtWidgets.QHBoxLayout()
        self.draw = QtWidgets.QPushButton('Active · 绘制', self.controls)
        self.draw.setCheckable(True)
        self.draw.setChecked(True)
        self.draw.setAutoDefault(False)
        self.draw.setDefault(False)
        self.draw.setToolTip('Ctrl+Space 切换；Inactive 可选取并拖动轮廓或顶点。')
        self.visibility = QtWidgets.QComboBox(self.controls)
        for text, mode in (('隐藏 · None', 'none'), ('邻近 · Next', 'next'), ('全部 · All', 'all')):
            self.visibility.addItem(text, mode)
        self.visibility.setCurrentIndex(1)
        self.visibility.setToolTip('仅当前方向；邻近显示当前及最近的上下有轮廓切片。虚线是其他切片的二维投影。')
        row.addWidget(self.draw)
        row.addWidget(self.visibility, 1)
        layout.addLayout(row)
        self.list = QtWidgets.QListWidget(self.controls)
        self.list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.list.setMinimumWidth(0)
        self.list.setMinimumHeight(78)
        self.list.setMaximumHeight(140)
        self.list.setSizeAdjustPolicy(QtWidgets.QAbstractScrollArea.AdjustIgnored)
        self.list.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.list.setToolTip('可多选；编辑当前方向、当前切片的选中轮廓。切片索引从零开始。')
        layout.addWidget(self.list)
        actions = QtWidgets.QGridLayout()
        for index, (name, title, action) in enumerate((
                ('copy', '复制 C', self._copy), ('cut', '剪切 X', self._cut),
                ('paste', '粘贴 V', self._paste), ('delete', '删除', self._delete),
                ('smooth', '平滑 O', self._smooth), ('undo', '撤销', self._undo_action))):
            button = self._button(title, action)
            setattr(self, name + '_button', button)
            actions.addWidget(button, index // 3, index % 3)
        layout.addLayout(actions)
        unit = self.owner.source_unit
        self.translate_x = self._number('boardTranslateX', 0., '平移 X · ' + unit)
        self.translate_y = self._number('boardTranslateY', 0., '平移 Y · ' + unit)
        self.rotation = self._number('boardRotation', 0., '物理平面旋转 · 度')
        self.scale = self._number('boardScale', 1., '物理平面正比例缩放')
        form = QtWidgets.QGridLayout()
        for row_index, (title, first, second) in enumerate((
                ('平面平移 · ' + unit, self.translate_x, self.translate_y),
                ('旋转 ° / 缩放', self.rotation, self.scale))):
            label = QtWidgets.QLabel(title)
            label.setWordWrap(True)
            form.addWidget(label, row_index, 0)
            form.addWidget(first, row_index, 1)
            form.addWidget(second, row_index, 2)
        form.setColumnStretch(1, 1)
        form.setColumnStretch(2, 1)
        layout.addLayout(form)
        self.transform_button = self._button('变换选中轮廓', self._transform, name='boardTransform')
        self.transform_button.setToolTip('先绕整组顶点中心旋转、缩放，再按物理单位平移；各孔洞共用中心。')
        layout.addWidget(self.transform_button)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel('几何顶点数'))
        self.vertex_count = QtWidgets.QSpinBox(self.controls)
        self.vertex_count.setObjectName('boardVertexCount')
        self.vertex_count.setRange(3, 4096)
        self.vertex_count.setValue(64)
        self.vertex_count.setKeyboardTracking(False)
        self.vertex_count.setToolTip('每环的几何采样顶点数，不是曲面构建分辨率。')
        self.resample_button = self._button('采样', self._resample, name='boardResample')
        self.resample_button.setToolTip('按物理弧长均匀采样每个闭环；不改变曲面构建分辨率。')
        row.addWidget(self.vertex_count, 1)
        row.addWidget(self.resample_button)
        layout.addLayout(row)
        self.hint = note('Inactive 拖动顶点或边；Active 点边插入顶点。D+单击删顶点（至少3点）；'
                         'T/R/S+拖动平移/旋转/缩放。←/→跳转有轮廓切片。几何采样不是曲面分辨率。')
        self.hint.setWordWrap(True)
        self.hint.setTextFormat(QtCore.Qt.PlainText)
        layout.addWidget(self.hint)
        self.status = note('切片索引从零开始；邻片虚线保留原二维坐标。')
        self.status.setWordWrap(True)
        self.status.setTextFormat(QtCore.Qt.PlainText)
        layout.addWidget(self.status)
        row = QtWidgets.QHBoxLayout()
        self.commit_button = self._button('加入标签草稿', self._commit)
        self.commit_button.setProperty('role', 'primary')
        self.clear_button = self._button('清空', self._clear)
        row.addWidget(self.commit_button, 1)
        row.addWidget(self.clear_button)
        layout.addLayout(row)

    def capture_enabled(self):
        return (not self._closed and self.capture.isChecked()
                and self.owner.mode.currentData() == 'contour')

    def _allowed(self):
        return (self.capture_enabled() and not self.owner.host.busy and not self.owner.running
                and self.owner._ready())

    def _shape(self):
        return tuple(self.owner.dataset.shape[-3:])

    def _spacing(self):
        sx, sy, sz = self.owner.source_spacing
        return {'XY': (sx, sy), 'XZ': (sx, sz), 'YZ': (sy, sz)}[self.owner.plane.currentText()]

    def _context(self):
        o = self.owner
        return (id(o.dataset), self._shape(), tuple(o.dataset.spacing), o.source_spacing, o.source_unit,
                o.plane.currentText(), o.index.value(), o.mode.currentData(), o.instance.text(),
                o.host.busy, o.running, self.capture.isChecked(), self.draw.isChecked(),
                self.visibility.currentData())

    def _selected(self, *, current=True):
        rows = sorted(self.list.row(item) for item in self.list.selectedItems())
        if current:
            plane, index = self.owner.plane.currentText(), self.owner.index.value()
            rows = [row for row in rows if self.records[row]['plane'] == plane
                    and self.records[row]['slice'] == index]
        return rows

    def _remember(self, before=None):
        self._undo.append(deepcopy(self.records) if before is None else before)
        del self._undo[:-20]

    def _rebuild_list(self, selected=()):
        blocker = QtCore.QSignalBlocker(self.list)
        self.list.clear()
        for row, record in enumerate(self.records):
            text = (f'{record["plane"]} · {record["slice"]} · ID {record["label_id"]}'
                    f' · {len(record["loops"])}环')
            item = QtWidgets.QListWidgetItem(text, self.list)
            item.setToolTip(text + '；零基切片；孔洞随整组保存。')
            item.setSelected(row in selected)
        del blocker

    def _changed(self, selected=()):
        self._rebuild_list(selected)
        self.update_controls()
        self.owner.update_state()

    def add_contour(self, points):
        self.add_loops([points])

    def add_loops(self, loops, *, source=None):
        if not self._allowed():
            return
        from weiview.contours.contour_board import normalize_record
        try:
            record = dict(plane=self.owner.plane.currentText(), slice=self.owner.index.value(),
                          label_id=self.owner.target_id(), loops=loops)
            if source is not None:
                record['source'] = source
            record = normalize_record(record, self._shape())
        except (ValueError, OverflowError) as exc:
            self.status.setText(str(exc))
            return
        self._cancel_drag()
        self._remember()
        self.records.append(record)
        self._changed([len(self.records) - 1])

    def restore_records(self, records):
        """Trusted parent history restoration; intentionally usable during a job."""
        if self._closed:
            return
        from weiview.contours.contour_board import normalize_record
        normalized = [normalize_record(record, self._shape()) for record in records]
        self._cancel_drag()
        self.records = normalized
        self._undo.clear()
        self._changed()

    def reset_pending(self):
        """Trusted successful-publication hook; no user/job readiness gate."""
        if self._closed:
            return
        self._cancel_drag()
        self.records = []
        self._undo.clear()
        self._changed()

    def context_changed(self, *_):
        if self._closed:
            return
        context = self._context()
        if context != self._last_context:
            self._cancel_drag()
            self._keys.clear()
            self._last_context = context
            if self.capture_enabled():
                self.owner.canvas.clear_contour()
        self.update_controls()

    def update_controls(self):
        """Local UI refresh only: never call back to owner.update_state here."""
        if self._closed:
            return
        allowed = self._allowed()
        if self._drag and (not allowed or self._drag['context'] != self._context()):
            self._cancel_drag()
        selected = bool(self._selected())
        ready = not self.owner.host.busy and not self.owner.running and self.owner._ready()
        self.controls.setVisible(self.owner.mode.currentData() == 'contour')
        self.body.setVisible(self.capture.isChecked() or bool(self.records))
        self.controls.setEnabled(ready)
        self.draw.setText('Active · 绘制' if self.draw.isChecked() else 'Inactive · 编辑')
        for field, axis in zip((self.translate_x, self.translate_y), self.owner.plane.currentText()):
            title = '平面平移 ' + axis + ' · ' + self.owner.source_unit
            field.setAccessibleName(title)
            field.setToolTip(title + '；支持科学计数法。')
        self.draw.setEnabled(allowed)
        self.visibility.setEnabled(allowed)
        self.list.setEnabled(allowed)
        for button in (self.copy_button, self.cut_button, self.delete_button, self.smooth_button,
                       self.transform_button, self.resample_button):
            button.setEnabled(allowed and selected)
        matching = bool(self._clipboard) and all(record['plane'] == self.owner.plane.currentText()
                                                for record in self._clipboard)
        self.paste_button.setEnabled(allowed and matching)
        self.undo_button.setEnabled(allowed and bool(self._undo))
        self.commit_button.setEnabled(allowed and bool(self.records))
        self.clear_button.setEnabled(allowed and bool(self.records))
        if self._clipboard and not matching:
            self.status.setText('无法跨平面粘贴：剪贴轮廓为 ' + self._clipboard[0]['plane']
                                + '，当前为 ' + self.owner.plane.currentText() + '。')
        elif matching:
            self.status.setText('当前为 ' + self.owner.plane.currentText()
                                + '；同方向剪贴轮廓粘贴使用当前切片和目标 ID。')
        self.paint()
        boundary=getattr(self.owner,'contour_boundary',None)
        if boundary is not None:boundary.sync()

    def _selection_changed(self):
        self._cancel_drag()
        self.update_controls()

    def _copy(self, *_):
        if not self._allowed():
            return False
        rows = self._selected()
        if not rows:
            return False
        self._clipboard = [deepcopy(self.records[row]) for row in rows]
        self.status.setText('已复制几何；仅可粘贴到同方向的当前切片和当前目标 ID。')
        self.update_controls()
        return True

    def _cut(self, *_):
        if self._copy():
            self._delete()

    def _paste(self, *_):
        if not self._allowed() or not self._clipboard:
            return
        if any(record['plane'] != self.owner.plane.currentText() for record in self._clipboard):
            self.status.setText('无法跨平面粘贴；请切回复制时的方向。')
            return
        from weiview.contours.contour_board import normalize_record
        try:
            target = self.owner.target_id()
            pasted = []
            for record in self._clipboard:
                value = dict(record, slice=self.owner.index.value(), label_id=target)
                pasted.append(normalize_record(value, self._shape()))
        except (ValueError, OverflowError) as exc:
            self.status.setText(str(exc))
            return
        self._cancel_drag()
        self._remember()
        start = len(self.records)
        self.records.extend(pasted)
        self._changed(range(start, len(self.records)))

    def _delete(self, *_):
        if not self._allowed():
            return
        self._cancel_drag()
        rows = set(self._selected())
        if rows:
            self._remember()
            self.records = [record for row, record in enumerate(self.records) if row not in rows]
            self._changed()

    def _clear(self, *_):
        if self._allowed() and self.records:
            self._cancel_drag()
            self._remember()
            self.records = []
            self._changed()

    def _undo_action(self, *_):
        if self._allowed() and self._undo:
            self._cancel_drag()
            self.records = self._undo.pop()
            self._changed()

    def _commit(self, *_):
        boundary=getattr(self.owner,'contour_boundary',None)
        if self._allowed() and (self.records or boundary is not None and boundary.active):
            self._cancel_drag()
            self.owner.commit_contour_board()

    @staticmethod
    def _center(record):
        points = [point for loop in record['loops'] for point in loop]
        return tuple(sum(point[axis] for point in points) / len(points) for axis in (0, 1))

    def _vector_action(self, operation):
        if not self._allowed():
            return
        self._cancel_drag()
        rows = self._selected()
        try:
            replacements = {}
            for row in rows:
                record = deepcopy(self.records[row])
                record['loops'] = [operation(loop, record).tolist() for loop in record['loops']]
                replacements[row] = record
        except (ValueError, OverflowError) as exc:
            self.status.setText(str(exc))
            return
        if any(self.records[row] != record for row, record in replacements.items()):
            self._remember()
            for row, record in replacements.items():
                self.records[row] = record
            self._changed(rows)

    def _smooth(self, *_):
        if not self._allowed():
            return
        from weiview.contours.contour_board import smooth_points
        self._vector_action(lambda loop, record: smooth_points(loop))

    def _transform(self, *_):
        if not self._allowed():
            return
        from weiview.contours.contour_board import transform_points
        try:
            translation = (self.translate_x.value(), self.translate_y.value())
            degrees, scale = self.rotation.value(), self.scale.value()
        except ValueError:
            self.status.setText('请输入有效的平移、角度和正比例缩放值。')
            return
        self._vector_action(lambda loop, record: transform_points(
            loop, spacing=self._spacing(), translation=translation, degrees=degrees,
            scale=scale, pivot=self._center(record)))

    def _resample(self, *_):
        if not self._allowed():
            return
        from weiview.contours.contour_board import resample_points
        self.vertex_count.interpretText()
        self._vector_action(lambda loop, record: resample_points(
            loop, self.vertex_count.value(), spacing=self._spacing()))

    def _navigate(self, direction):
        index, plane = self.owner.index.value(), self.owner.plane.currentText()
        candidates = {record['slice'] for record in self.records if record['plane'] == plane
                      and (record['slice'] - index) * direction > 0}
        if candidates:
            self.owner.index.setValue(min(candidates) if direction > 0 else max(candidates))
            self.context_changed()

    def _theme_changed(self, *_):
        self._styles.clear()
        self._handle_key = None
        self.paint()

    def paint(self):
        if self._closed:
            return
        shown = set()
        plane, index = self.owner.plane.currentText(), self.owner.index.value()
        if self.capture_enabled() and self.records:
            from weiview.contours.contour_board import visible_indices
            shown.update(visible_indices(self.records, plane, index, self.visibility.currentData()))
            shown.update(self._selected())
        selected = set(self._selected(current=False))
        spacing = self._spacing()
        scene = self.owner.canvas.scene_
        for row in list(self._items):
            if row >= len(self.records):
                scene.removeItem(self._items.pop(row))
                self._path_keys.pop(row, None)
                self._styles.pop(row, None)
        for row, item in self._items.items():
            item.setVisible(row in shown)
        for row in shown:
            record = self.records[row]
            item = self._items.get(row)
            if item is None:
                item = QtWidgets.QGraphicsPathItem()
                item.setZValue(30)
                scene.addItem(item)
                self._items[row] = item
            path_key = (id(record), id(record['loops']), spacing)
            if self._path_keys.get(row) != path_key:
                path = QtGui.QPainterPath()
                path.setFillRule(QtCore.Qt.OddEvenFill)
                for loop in record['loops']:
                    for vertex, (x, y) in enumerate(loop):
                        point = QtCore.QPointF((x + .5) * spacing[0], (y + .5) * spacing[1])
                        if vertex:
                            path.lineTo(point)
                        else:
                            path.moveTo(point)
                    path.closeSubpath()
                item.setPath(path)
                self._path_keys[row] = path_key
            current = record['slice'] == index
            style = (row in selected, current, TOKENS['science_interaction'],
                     record['plane'], record['slice'], record['label_id'])
            if self._styles.get(row) != style:
                pen = QtGui.QPen(QtGui.QColor(style[2]), 2 if row in selected else 1)
                pen.setCosmetic(True)
                pen.setStyle(QtCore.Qt.SolidLine if current else QtCore.Qt.DashLine)
                item.setPen(pen)
                item.setOpacity(1. if current else .4)
                item.setToolTip(f'{record["plane"]} · 切片 {record["slice"]}（零基） · ID {record["label_id"]}'
                                + ('' if current else ' · 邻片二维投影'))
                self._styles[row] = style
            item.show()
        self._shown = shown
        self._paint_handles()

    def _paint_handles(self):
        rows = self._selected() if self.capture_enabled() else []
        spacing = self._spacing()
        key = (tuple((row, id(self.records[row]), id(self.records[row]['loops'])) for row in rows), spacing)
        if key == self._handle_key:
            return
        points = [point for row in rows for loop in self.records[row]['loops'] for point in loop]
        scene = self.owner.canvas.scene_
        while len(self._handles) > len(points):
            scene.removeItem(self._handles.pop())
        existing = len(self._handles)
        style = (TOKENS['science_interaction'], TOKENS['field'])
        restyle = style != self._handle_style
        reposition = spacing != self._handle_spacing
        pen = QtGui.QPen(QtGui.QColor(TOKENS['science_interaction']), 0)
        brush = QtGui.QBrush(QtGui.QColor(TOKENS['field']))
        while len(self._handles) < len(points):
            item = QtWidgets.QGraphicsEllipseItem(-3., -3., 6., 6.)
            item.setFlag(QtWidgets.QGraphicsItem.ItemIgnoresTransformations)
            item.setZValue(31)
            scene.addItem(item)
            self._handles.append(item)
        for slot, (item, point) in enumerate(zip(self._handles, points)):
            fresh = slot >= existing
            if fresh or restyle:
                item.setPen(pen)
                item.setBrush(brush)
            if fresh or reposition or self._handle_points[slot] != point:
                x, y = point
                item.setPos((x + .5) * spacing[0], (y + .5) * spacing[1])
        self._handle_points = points
        self._handle_spacing = spacing
        self._handle_style = style
        self._handle_key = key

    def _hit(self, event):
        """Screen-space hit testing only; return record, loop, vertex/edge slot."""
        if hasattr(event, 'board_hit'):
            return event.board_hit
        rows = self._selected() + [row for row in sorted(self._shown, reverse=True)
                                    if row not in self._selected()]
        px, py = event.pos().x(), event.pos().y()
        sx, sy = self._spacing()
        for row in rows:
            record = self.records[row]
            if record['plane'] != self.owner.plane.currentText() or record['slice'] != self.owner.index.value():
                continue
            for ring, loop in enumerate(record['loops']):
                vertices = [self.owner.canvas.mapFromScene(QtCore.QPointF((x + .5) * sx, (y + .5) * sy))
                            for x, y in loop]
                for vertex, point in enumerate(vertices):
                    if (point.x() - px)**2 + (point.y() - py)**2 <= 49:
                        return row, ring, vertex, None
                for vertex, point in enumerate(vertices):
                    next_point = vertices[(vertex + 1) % len(vertices)]
                    dx, dy = next_point.x() - point.x(), next_point.y() - point.y()
                    length = dx * dx + dy * dy
                    if not length:
                        continue
                    fraction = max(0., min(1., ((px - point.x()) * dx + (py - point.y()) * dy) / length))
                    if (point.x() + fraction * dx - px)**2 + (point.y() + fraction * dy - py)**2 <= 49:
                        return row, ring, None, vertex + 1
        return None

    def _select_row(self, row):
        blocker = QtCore.QSignalBlocker(self.list)
        self.list.clearSelection()
        self.list.setCurrentRow(row)
        del blocker
        self.update_controls()

    def _press(self, event):
        if event.button() != QtCore.Qt.LeftButton:
            return False
        hit = self._hit(event)
        if hit is None:
            if not self.draw.isChecked():
                self.list.clearSelection()
                return True
            return False
        row, ring, vertex, edge = hit
        self._select_row(row)
        before = deepcopy(self.records)
        if QtCore.Qt.Key_D in self._keys:
            if vertex is not None and len(self.records[row]['loops'][ring]) > 3:
                record = deepcopy(self.records[row])
                del record['loops'][ring][vertex]
                self._remember(before)
                self.records[row] = record
                self._changed([row])
            return True
        kind = next((letter for letter in ('T', 'R', 'S')
                     if getattr(QtCore.Qt, 'Key_' + letter) in self._keys), None)
        point = self.owner.canvas.point(event)
        if point is None:
            return True
        if kind is None and self.draw.isChecked():
            if edge is None:
                return False
            record = deepcopy(self.records[row])
            record['loops'][ring].insert(edge, list(point))
            self._remember(before)
            self.records[row] = record
            self._changed([row])
            return True
        self._drag = dict(row=row, ring=ring, vertex=vertex, kind=kind or ('vertex' if vertex is not None else 'T'),
                          start=point, before=before, context=self._context())
        return True

    def _move(self, event):
        drag = self._drag
        if not self._allowed() or drag['context'] != self._context():
            self._cancel_drag()
            return
        point = self.owner.canvas.point(event)
        if point is None:
            return
        if point == drag.get('last_point'):
            return
        row = drag['row']
        base = drag['before'][row]
        # The detached press snapshot is immutable during the gesture. Other
        # Board actions also replace records, so unchanged metadata/points can
        # be shared without copying the whole contour on every pointer event.
        record = dict(base)
        if drag['kind'] == 'vertex':
            record['loops'] = list(base['loops'])
            record['loops'][drag['ring']] = list(base['loops'][drag['ring']])
            record['loops'][drag['ring']][drag['vertex']] = list(point)
        else:
            from weiview.contours.contour_board import transform_points
            spacing = self._spacing()
            if 'center' not in drag:
                drag['center'] = self._center(base)
            center = drag['center']
            translation, degrees, scale = (0., 0.), 0., 1.
            if drag['kind'] == 'T':
                translation = tuple((point[axis] - drag['start'][axis]) * spacing[axis] for axis in (0, 1))
            else:
                start = tuple((drag['start'][axis] - center[axis]) * spacing[axis] for axis in (0, 1))
                end = tuple((point[axis] - center[axis]) * spacing[axis] for axis in (0, 1))
                if not math.hypot(*start) or not math.hypot(*end):
                    return
                if drag['kind'] == 'R':
                    degrees = math.degrees(math.atan2(end[1], end[0]) - math.atan2(start[1], start[0]))
                else:
                    scale = math.hypot(*end) / math.hypot(*start)
            try:
                record['loops'] = [transform_points(loop, spacing=spacing, translation=translation,
                                  degrees=degrees, scale=scale, pivot=center).tolist() for loop in base['loops']]
            except (ValueError, OverflowError) as exc:
                self.status.setText(str(exc))
                return
        self.records[row] = record
        drag['last_point'] = point
        self.paint()

    def _cancel_drag(self):
        if self._drag is not None:
            self.records = self._drag['before']
            self._drag = None
            self.paint()

    def _release(self, event):
        self._move(event)
        if self._drag is None:
            return
        drag, self._drag = self._drag, None
        if self.records != drag['before']:
            self._remember(drag['before'])
            self._changed([drag['row']])

    def _key_event(self, event):
        code = event.key()
        held = (QtCore.Qt.Key_D, QtCore.Qt.Key_T, QtCore.Qt.Key_R, QtCore.Qt.Key_S)
        if event.type() == QtCore.QEvent.KeyRelease:
            if code in held and code in self._keys:
                self._keys.discard(code)
                return True
            return False
        if code == QtCore.Qt.Key_Escape and self._drag:
            self._cancel_drag()
            self._keys.clear()
            return True
        if not self._allowed():
            return False
        modifiers = event.modifiers()
        if code == QtCore.Qt.Key_Space and modifiers == QtCore.Qt.ControlModifier:
            self.draw.toggle()
            return True
        if modifiers not in (QtCore.Qt.NoModifier, QtCore.Qt.ControlModifier):
            return False
        if code in held and modifiers == QtCore.Qt.NoModifier:
            self._keys.add(code)
            return True
        actions = {QtCore.Qt.Key_C: self._copy, QtCore.Qt.Key_X: self._cut,
                   QtCore.Qt.Key_V: self._paste, QtCore.Qt.Key_Delete: self._delete,
                   QtCore.Qt.Key_O: self._smooth}
        if code in actions:
            actions[code]()
            return True
        if code in (QtCore.Qt.Key_Left, QtCore.Qt.Key_Right) and modifiers == QtCore.Qt.NoModifier:
            self._navigate(1 if code == QtCore.Qt.Key_Right else -1)
            return True
        return False

    def eventFilter(self, obj, event):
        if self._closed:
            return False
        kind = event.type()
        if kind == QtCore.QEvent.KeyPress and event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            if obj is not self.owner.canvas and obj is not self.owner.canvas.viewport():
                if isinstance(obj, QtWidgets.QAbstractSpinBox):
                    obj.interpretText()
                return True
        if obj in (self.owner.canvas, self.owner.canvas.viewport(), self.list, self.list.viewport()):
            if kind == QtCore.QEvent.FocusOut:
                self._cancel_drag()
                self._keys.clear()
                return False
            if kind in (QtCore.QEvent.KeyPress, QtCore.QEvent.KeyRelease):
                return self._key_event(event)
        if obj is self.owner.canvas.viewport():
            if kind == QtCore.QEvent.UngrabMouse:
                self._cancel_drag()
                self._keys.clear()
            if kind == QtCore.QEvent.MouseMove and self._drag:
                self._move(event)
                return True
            if kind == QtCore.QEvent.MouseButtonRelease and self._drag and event.button() == QtCore.Qt.LeftButton:
                self._release(event)
                return True
            if kind in (QtCore.QEvent.MouseButtonPress, QtCore.QEvent.MouseButtonDblClick) and self.capture_enabled():
                if not self._allowed():
                    self._cancel_drag()
                    return True
                return self._press(event)
        return False

    def close(self):
        if self._closed:
            return
        self._cancel_drag()
        self._closed = True
        self._keys.clear()
        for signal, slot in self._connections:
            signal.disconnect(slot)
        self._connections.clear()
        for widget in self._filters:
            widget.removeEventFilter(self)
        for field in self._fields:
            field.removeEventFilter(self._wheel)
        scene = self.owner.canvas.scene_
        for item in list(self._items.values()) + self._handles:
            scene.removeItem(item)
        self._items.clear()
        self._handles.clear()
        self._handle_points.clear()
        self._shown.clear()
        self.controls.setEnabled(False)
