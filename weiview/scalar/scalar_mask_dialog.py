"""A closed XY contour and a pair of layer numbers form a FLIM display mask."""

from PyQt5 import QtCore, QtGui, QtWidgets

from weiview.app.screen_layout import fit_dialog_size
from weiview.app.theme import TOKENS
from weiview.app.widgets import NoWheelEdits, note
from weiview.scalar.scalar_mask import normalize_regions, rasterize_region
from weiview.scalar.scalar_slices import scalar_slice
from weiview.scene.label_editor import DrawingCanvas


class MaskCanvas(DrawingCanvas):
    def __init__(self):
        super().__init__()
        self.mode = 'contour'
        self._anchor = None
        self._dragging = False
        self.setToolTip('左键拖动圈选，或逐点单击后双击闭合。滚轮缩放。')

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            point = self.point(event)
            self._anchor = (event.pos(), point) if point is not None else None
            self._dragging = False
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._anchor is not None:
            origin, point = self._anchor
            if not self._dragging and (event.pos() - origin).manhattanLength() >= QtWidgets.QApplication.startDragDistance():
                self.clear_contour()
                self._append_contour(point)
                self._dragging = True
            current = self.point(event)
            if self._dragging and current is not None and len(self.vertices) < 8191:
                self._append_contour(current)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            dragging = self._dragging
            self._anchor = None
            self._dragging = False
            if dragging:
                self.contour_close(self.point(event))
                event.accept()
                return
        super().mouseReleaseEvent(event)


class ScalarMaskDialog(QtWidgets.QDialog):
    def __init__(self, parent, data, config, initial_layer):
        super().__init__(parent)
        self.setWindowTitle('FLIM · 区域遮罩')
        self.setMinimumSize(520, 440)
        self.resize(800, 710)
        self._data = data
        self._config = config
        self._shape = data['intensity'].shape
        self._frame = data.get('mask_frame', 0)
        self.regions = config['excluded_regions']
        self._regions = [record for record in self.regions if record[0] == self._frame]
        self._pending = ()
        self._overlays = []
        self._current_layer = min(max(1, initial_layer + 1), self._shape[0])

        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(note('在 XY 图上拖动圈出要遮掉的区域，也可逐点点击后双击闭合。'))
        self.canvas = MaskCanvas()
        self.canvas.contour_ready.connect(self.set_contour)
        self.canvas.contourError.connect(self._show_error)
        layout.addWidget(self.canvas, 1)

        navigation = QtWidgets.QHBoxLayout()
        self.layer = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.layer.setRange(1, self._shape[0])
        self.layer.setValue(self._current_layer)
        self.layer.setAccessibleName('显示的 XY 切片')
        self.layer_label = QtWidgets.QLabel()
        navigation.addWidget(self.layer_label)
        navigation.addWidget(self.layer, 1)
        layout.addLayout(navigation)

        range_row = QtWidgets.QHBoxLayout()
        range_row.addWidget(QtWidgets.QLabel('遮罩 Z 层'))
        self.first = self._layer_field('遮罩起始层')
        self.last = self._layer_field('遮罩结束层')
        range_row.addWidget(self.first)
        range_row.addWidget(QtWidgets.QLabel('到'))
        range_row.addWidget(self.last)
        self.add_button = QtWidgets.QPushButton('添加区域')
        self.add_button.clicked.connect(self.add_region)
        range_row.addStretch()
        range_row.addWidget(self.add_button)
        layout.addLayout(range_row)

        self.region_list = QtWidgets.QListWidget()
        self.region_list.setAccessibleName('此时间点的遮罩区域')
        self.region_list.setMaximumHeight(82)
        self.region_list.currentRowChanged.connect(self._refresh_actions)
        self.region_list.itemDoubleClicked.connect(self._go_to_region)
        layout.addWidget(self.region_list)

        footer = QtWidgets.QHBoxLayout()
        self.remove_button = QtWidgets.QPushButton('移除所选')
        self.remove_button.clicked.connect(self.remove_region)
        self.clear_button = QtWidgets.QPushButton('清空本帧')
        self.clear_button.clicked.connect(self.clear_regions)
        self.apply_button = QtWidgets.QPushButton('应用遮罩')
        self.apply_button.setProperty('role', 'primary')
        self.apply_button.clicked.connect(self.apply_regions)
        cancel = QtWidgets.QPushButton('取消')
        cancel.clicked.connect(self.reject)
        footer.addWidget(self.remove_button)
        footer.addWidget(self.clear_button)
        footer.addStretch()
        footer.addWidget(self.apply_button)
        footer.addWidget(cancel)
        self.status = note('')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        layout.addLayout(footer)

        self._no_wheel = NoWheelEdits(self)
        for field in (self.layer, self.first, self.last, self.first.lineEdit(), self.last.lineEdit()):
            field.installEventFilter(self._no_wheel)
        for button in (self.add_button, self.remove_button, self.clear_button, self.apply_button, cancel):
            button.setAutoDefault(False)
        self.layer.valueChanged.connect(self._show_slice)
        self._update_list()
        self._show_slice(self._current_layer)
        fit_dialog_size(self)

    def _layer_field(self, name):
        field = QtWidgets.QSpinBox()
        field.setAccessibleName(name)
        field.setRange(1, self._shape[0])
        field.setValue(self._current_layer)
        return field

    def _show_error(self, message):
        self.status.setText(message)

    def _show_slice(self, layer):
        if self.first.value() == self.last.value() == self._current_layer:
            self.first.setValue(layer)
            self.last.setValue(layer)
        self._current_layer = layer
        self.layer_label.setText(f'XY 切片 {layer} / {self._shape[0]}')
        # Show the unmasked slice for placement and adjustments, including data
        # outside the displayed volume's current Z slab.
        config = dict(self._config, z_range=(0, self._shape[0]))
        rgba = scalar_slice(self._data, config, 'XY', layer - 1)
        self.canvas.set_image(rgba, self._data['spacing'][:2], (0, 0), self._data['unit'])
        for line in self.canvas.crosshair:
            line.hide()
        self._show_outlines()

    def _show_outlines(self):
        for item in self._overlays:
            self.canvas.scene_.removeItem(item)
        self._overlays.clear()
        z = self._current_layer - 1
        for _, first, stop, vertices in self._regions:
            if first <= z < stop:
                self._add_outline(vertices, pending=False)
        if self._pending:
            self._add_outline(self._pending, pending=True)

    def _add_outline(self, vertices, *, pending):
        sx, sy = self.canvas.pixel_spacing
        roi = QtGui.QPolygonF([QtCore.QPointF((x + .5) * sx, (y + .5) * sy) for x, y in vertices])
        color = QtGui.QColor(TOKENS['science_interaction'])
        pen = QtGui.QPen(color, 0, QtCore.Qt.SolidLine if pending else QtCore.Qt.DashLine)
        color.setAlpha(35)
        item = self.canvas.scene_.addPolygon(roi, pen, QtGui.QBrush(color))
        item.setZValue(10)
        self._overlays.append(item)

    def set_contour(self, points):
        try:
            layer = self._current_layer
            _, _, _, vertices = normalize_regions(((self._frame, layer - 1, layer, points),), self._shape[0])[0]
            if not rasterize_region(vertices, self._shape[1:]).any():
                raise ValueError('轮廓未包含体素，请重新圈选。')
        except ValueError as error:
            self._show_error(str(error))
            return
        self._pending = vertices
        self._show_outlines()
        self._refresh_actions()
        self.status.setText('轮廓已闭合。起止层均包含。')

    def _refresh_actions(self):
        self.add_button.setEnabled(bool(self._pending))
        self.remove_button.setEnabled(self.region_list.currentRow() >= 0)

    def _update_list(self):
        with QtCore.QSignalBlocker(self.region_list):
            self.region_list.clear()
            for index, (_, first, stop, _) in enumerate(self._regions, 1):
                layers = str(stop) if stop == first + 1 else f'{first + 1}–{stop}'
                self.region_list.addItem(f'区域 {index} · Z {layers}')
        self.region_list.setVisible(bool(self._regions))
        self.remove_button.setVisible(bool(self._regions))
        self._refresh_actions()
        self._show_outlines()

    def _go_to_region(self, item):
        _, start, _, _ = self._regions[self.region_list.row(item)]
        self.layer.setValue(start + 1)

    def add_region(self):
        if not self._pending:
            return False
        self.first.interpretText()
        self.last.interpretText()
        first, stop = self.first.value() - 1, self.last.value()
        if first >= stop:
            self._show_error('起始层不能大于结束层。')
            return False
        self._regions.append((self._frame, first, stop, self._pending))
        self._pending = ()
        self._update_list()
        self.status.setText(f'已添加 {len(self._regions)} 个区域，可以继续圈选。')
        return True

    def remove_region(self):
        row = self.region_list.currentRow()
        if row >= 0:
            del self._regions[row]
            self._update_list()
            self.status.setText('已移除所选区域。')

    def clear_regions(self):
        self.canvas.clear_contour()
        self._pending=()
        self._regions.clear()
        self._update_list()
        self.status.setText('本帧区域已清空。点击“应用遮罩”保存。')

    def apply_regions(self):
        if self.canvas.vertices:
            self._show_error('还有未闭合的轮廓，请双击闭合或按 Esc 取消。')
            return
        if self._pending and not self.add_region():
            return
        other = tuple(record for record in self.regions if record[0] != self._frame)
        self.regions = other + tuple(self._regions)
        self.accept()
