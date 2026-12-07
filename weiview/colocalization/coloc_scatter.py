"""Intensity-pair density canvas; no voxel items, analysis, or host coupling.

Counts are owned uint64 data. Only their *display* uses floating-point log1p;
thresholds, original intensity coordinates, and the data never use color indices.
"""
import math

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from weiview.app.theme import TOKENS, theme_events


_HELP = ("左键拖动设置 A 阈值；Shift+左键拖动设置 B 阈值（以按下时为准）。\n"
         "Tab 聚焦后：←/→ 调 A，↑/↓ 调 B；步长为该轴强度范围的 1%，"
         "Shift 精调为 0.1%，Ctrl 快调为 10%。\n"
         "坐标是原始强度，阈值线仅作交互参考；密度不代表分子相互作用。")


def _finite(value, name):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name}必须是有限数值")
    return value


def _edges(values, bins, name):
    edges = np.array(values, dtype=np.float64, copy=True)
    if (edges.ndim != 1 or edges.size != bins + 1 or not np.isfinite(edges).all()
            or np.any(edges[1:] <= edges[:-1])):
        raise ValueError(f"{name}须为有限且严格递增的 bin 边界，长度须为计数维数 + 1")
    if bins and not math.isfinite(float(edges[-1] - edges[0])):
        raise ValueError(f"{name}强度范围过大")
    edges.flags.writeable = False
    return edges


def _image(rgba):
    rgba = np.ascontiguousarray(rgba, dtype=np.uint8)
    height, width = rgba.shape[:2]
    return QtGui.QImage(rgba.data, width, height, rgba.strides[0],
                        QtGui.QImage.Format_RGBA8888).copy()


class ColocScatter(QtWidgets.QWidget):
    """Show counts[A,B] with A rightward and B upward, in original intensity.

    Both setters are silent. Only a changed pointer/keyboard threshold emits
    thresholdsChanged. Programmatic out-of-range thresholds are kept verbatim;
    user interaction is constrained to the displayed edge interval.
    """

    thresholdsChanged = QtCore.pyqtSignal(float, float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("ColocScatter")
        self.setAccessibleName("共定位强度密度图")
        self.setAccessibleDescription(_HELP)
        self.setToolTip(_HELP)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self._counts = np.empty((0, 0), dtype=np.uint64)
        self._edges_a = self._edges_b = np.array([0.])
        self._thresholds = (0., 0.)
        self._regression = None
        self._drag_axis = None
        self._density_image = QtGui.QImage()
        self._display_image = QtGui.QImage()
        self._display_key = None
        self._rgba = None
        self._max_count = 0
        self._label_rects = []
        theme_events().changed.connect(self._refresh_theme)
        self._refresh_theme()

    def sizeHint(self):
        return QtCore.QSize(520, 380)

    def minimumSizeHint(self):
        fm = self.fontMetrics()
        left, right = self._plot_margins()
        return QtCore.QSize(max(320, left + right + 100,
                               fm.horizontalAdvance("←/→ A · ↑/↓ B · Shift 精调 · Ctrl 快调") + 20),
                            8 * fm.height() + 32 + fm.horizontalAdvance("B 强度（原始值）") + 12)

    def set_density(self, counts, edges_a, edges_b, threshold_a, threshold_b, regression=None):
        """Install a snapshot; validate everything before replacing the old plot.

        regression is None or dict(slope=..., intercept=...) for B=slope*A+intercept.
        A constant signal still needs finite-width, increasing edges. Empty
        (0,0) counts with singleton edge arrays clear the plot.
        """
        source = np.asarray(counts)
        if source.ndim != 2 or source.dtype.kind != "u" or source.dtype.itemsize != 8:
            raise ValueError("counts 须为二维 uint64 计数数组 [A bin, B bin]")
        a = _edges(edges_a, source.shape[0], "A 边界")
        b = _edges(edges_b, source.shape[1], "B 边界")
        thresholds = (_finite(threshold_a, "A 阈值"), _finite(threshold_b, "B 阈值"))
        fit = None
        if regression is not None:
            if not isinstance(regression, dict) or not {"slope", "intercept"} <= regression.keys():
                raise ValueError("regression 须为含 slope/intercept 的字典或 None")
            fit = {name: _finite(regression[name], name) for name in ("slope", "intercept")}
        owned = np.array(source, dtype=np.uint64, copy=True)
        owned.flags.writeable = False
        self._counts, self._edges_a, self._edges_b = owned, a, b
        self._thresholds, self._regression = thresholds, fit
        self._drag_axis = None
        self._max_count = int(owned.max()) if owned.size else 0
        self._build_density_image()
        self._display_key = None
        self._display_image = QtGui.QImage()
        self._update_description()
        self.updateGeometry()
        self.update()

    def set_thresholds(self, a, b):
        self._thresholds = (_finite(a, "A 阈值"), _finite(b, "B 阈值"))
        self._update_description()
        self.update()

    def _update_description(self):
        a, b = self._thresholds
        details = f"\n当前阈值 A={a!r}，B={b!r}；最大 bin 计数={self._max_count}。"
        self.setAccessibleDescription(_HELP + details)
        self.setToolTip(_HELP + details)

    def _build_density_image(self):
        if not self._counts.size:
            self._rgba = None
            self._density_image = QtGui.QImage()
            return
        # Fixed sequential density palette, independent of host channel colors
        # and shell theme. Zero is transparent and uses the themed canvas below.
        anchors = np.array([[68, 1, 84], [59, 82, 139], [33, 145, 140],
                            [94, 201, 98], [253, 231, 37]], dtype=float)
        ramp = np.linspace(0., 4., 256)
        lut = np.column_stack([np.interp(ramp, np.arange(5), anchors[:, c]) for c in range(3)]).astype(np.uint8)
        logs = np.log1p(self._counts.astype(np.float64))
        indices = (np.clip(logs * (255. / math.log1p(self._max_count)), 0., 255.).astype(np.uint8)
                   if self._max_count else np.zeros(self._counts.shape, np.uint8))
        rgba = np.empty(self._counts.shape + (4,), dtype=np.uint8)
        rgba[..., :3] = lut[indices]
        rgba[..., 3] = np.where(self._counts > 0, 255, 0)
        self._rgba = rgba
        self._density_image = _image(rgba.transpose(1, 0, 2)[::-1])

    def _refresh_theme(self):
        self._colors = {name: QtGui.QColor(TOKENS[name]) for name in
                        ("panel", "canvas", "text", "muted", "border_high", "science_interaction")}
        self.update()  # Density image and raster cache remain reusable.

    def _ticks(self, edges):
        if edges.size < 2:
            return [0., 1.], ["0", "1"]
        values = np.linspace(edges[0], edges[-1], 3)
        for precision in (6, 12, 17):
            labels = [format(float(v), f".{precision}g") for v in values]
            if len(set(labels)) == len(set(values)):
                break
        return values, labels

    def _plot_margins(self):
        fm = self.fontMetrics()
        _, labels = self._ticks(self._edges_b)
        left = fm.height() + max(map(fm.horizontalAdvance, labels)) + 18
        _, xlabels = self._ticks(self._edges_a)
        left = max(left, max(map(fm.horizontalAdvance, xlabels)) // 2 + 10)
        legend_width = max(fm.horizontalAdvance(format(self._max_count, ".4g")), fm.horizontalAdvance("log1p"))
        right = max(40 + legend_width, max(map(fm.horizontalAdvance, xlabels)) // 2 + 10)
        return left, right

    def _plot_rect(self):
        fm = self.fontMetrics()
        left, right = self._plot_margins()
        return QtCore.QRectF(left, 3 * fm.height() + 10,
                             max(1., self.width() - left - right),
                             max(1., self.height() - 8 * fm.height() - 32))

    def _ensure_display_image(self, rect):
        if self._rgba is None:
            return
        dpr = self.devicePixelRatioF()
        width, height = max(1, math.ceil(rect.width() * dpr)), max(1, math.ceil(rect.height() * dpr))
        cache_key = (width, height, dpr)
        if cache_key == self._display_key:
            return
        # Sample bin colors at physical pixel centers in original coordinates.
        # Unlike stretching the bin image, this also handles nonuniform edges.
        a = self._edges_a[0] + (np.arange(width) + .5) / width * (self._edges_a[-1] - self._edges_a[0])
        b = self._edges_b[-1] - (np.arange(height) + .5) / height * (self._edges_b[-1] - self._edges_b[0])
        ia = np.clip(np.searchsorted(self._edges_a, a, side="right") - 1, 0, self._counts.shape[0] - 1)
        ib = np.clip(np.searchsorted(self._edges_b, b, side="right") - 1, 0, self._counts.shape[1] - 1)
        self._display_image = _image(self._rgba[ia[None, :], ib[:, None]])
        self._display_image.setDevicePixelRatio(dpr)
        self._display_key = cache_key

    def _data_point(self, a, b):
        rect = self._plot_rect()
        return QtCore.QPointF(rect.left() + (a - self._edges_a[0]) / (self._edges_a[-1] - self._edges_a[0]) * rect.width(),
                             rect.bottom() - (b - self._edges_b[0]) / (self._edges_b[-1] - self._edges_b[0]) * rect.height())

    def _regression_segment(self):
        if self._regression is None or not self._counts.size:
            return None
        slope, intercept = self._regression["slope"], self._regression["intercept"]
        a0, a1 = map(float, self._edges_a[[0, -1]])
        b0, b1 = map(float, self._edges_b[[0, -1]])
        points = []
        for a in (a0, a1):
            b = slope * a + intercept
            if b0 <= b <= b1:
                points.append((a, b))
        if slope:
            for b in (b0, b1):
                a = (b - intercept) / slope
                if a0 <= a <= a1 and (a, b) not in points:
                    points.append((a, b))
        return tuple(sorted(points)[:2]) if len(points) >= 2 else None

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), self._colors["panel"])
        painter.setRenderHint(QtGui.QPainter.TextAntialiasing)
        rect, fm = self._plot_rect(), self.fontMetrics()
        h = fm.height()
        self._label_rects = []

        def text(box, value, align=QtCore.Qt.AlignCenter, muted=False):
            self._label_rects.append(QtCore.QRectF(box))
            painter.setPen(self._colors["muted" if muted else "text"])
            painter.drawText(box, align, value)

        text(QtCore.QRectF(10, 4, self.width() - 20, h), "强度密度 · 颜色 = log(1 + bin 计数)", QtCore.Qt.AlignLeft)
        summary = f"A 阈值 {self._thresholds[0]:.6g}   ·   B 阈值 {self._thresholds[1]:.6g}"
        text(QtCore.QRectF(10, h + 6, self.width() - 20, h),
             fm.elidedText(summary, QtCore.Qt.ElideRight, self.width() - 20), QtCore.Qt.AlignLeft, True)
        painter.fillRect(rect, self._colors["canvas"])
        if self._counts.size:
            self._ensure_display_image(rect)
            painter.drawImage(rect, self._display_image)
            painter.save()
            painter.setClipRect(rect.adjusted(-1, -1, 1, 1))
            segment = self._regression_segment()
            if segment:
                painter.setPen(QtGui.QPen(self._colors["text"], 1.5, QtCore.Qt.DotLine))
                painter.drawLine(self._data_point(*segment[0]), self._data_point(*segment[1]))
            painter.setPen(QtGui.QPen(self._colors["science_interaction"], 1.5, QtCore.Qt.DashLine))
            a, b = self._thresholds
            if self._edges_a[0] <= a <= self._edges_a[-1]:
                x = self._data_point(a, self._edges_b[0]).x()
                painter.drawLine(QtCore.QPointF(x, rect.top()), QtCore.QPointF(x, rect.bottom()))
            if self._edges_b[0] <= b <= self._edges_b[-1]:
                y = self._data_point(self._edges_a[0], b).y()
                painter.drawLine(QtCore.QPointF(rect.left(), y), QtCore.QPointF(rect.right(), y))
            painter.restore()
        if not self._counts.size or not self._max_count:
            text(rect, "等待强度密度数据" if not self._counts.size else "无计数：所有 bin 均为 0", muted=True)
        painter.setPen(QtGui.QPen(self._colors["border_high"], 1))
        painter.drawRect(rect)
        for edges, vertical in ((self._edges_a, False), (self._edges_b, True)):
            values, labels = self._ticks(edges)
            for index, (value, label) in enumerate(zip(values, labels)):
                fraction = index / (len(values) - 1)
                width = fm.horizontalAdvance(label) + 2
                if vertical:
                    y = rect.bottom() - fraction * rect.height()
                    box = QtCore.QRectF(rect.left() - width - 7, y - h / 2, width, h)
                else:
                    x = rect.left() + fraction * rect.width()
                    box = QtCore.QRectF(x - width / 2, rect.bottom() + 3, width, h)
                text(box, label, muted=True)
        text(QtCore.QRectF(rect.left(), rect.bottom() + h + 7, rect.width(), h), "A 强度（原始值）")
        y_label = QtCore.QRectF(5, rect.top(), h, rect.height())
        self._label_rects.append(y_label)
        painter.save()
        painter.translate(y_label.center())
        painter.rotate(-90)
        painter.setPen(self._colors["text"])
        painter.drawText(QtCore.QRectF(-y_label.height()/2, -h/2, y_label.height(), h),
                         QtCore.Qt.AlignCenter, "B 强度（原始值）")
        painter.restore()
        bar = QtCore.QRectF(rect.right() + 12, rect.top(), 10, rect.height())
        gradient = QtGui.QLinearGradient(bar.bottomLeft(), bar.topLeft())
        for t, color in ((0., "#440154"), (.25, "#3b528b"), (.5, "#21918c"), (.75, "#5ec962"), (1., "#fde725")):
            gradient.setColorAt(t, QtGui.QColor(color))
        painter.fillRect(bar, gradient)
        text(QtCore.QRectF(bar.left()-3, rect.top()-h-3, self.width()-bar.left()-2, h), "log1p", QtCore.Qt.AlignLeft, True)
        for y, label in ((rect.top(), format(self._max_count, ".4g")), (rect.bottom()-h, "0")):
            text(QtCore.QRectF(bar.right()+4, y, self.width()-bar.right()-7, h), label, QtCore.Qt.AlignLeft, True)
        text(QtCore.QRectF(5, self.height()-2*h-9, self.width()-10, h), "左拖 A · Shift+左拖 B", muted=True)
        text(QtCore.QRectF(5, self.height()-h-6, self.width()-10, h), "←/→ A · ↑/↓ B · Shift 精调 · Ctrl 快调", muted=True)
        if self.hasFocus():
            painter.setPen(QtGui.QPen(self._colors["science_interaction"], 1, QtCore.Qt.DotLine))
            painter.drawRect(self.rect().adjusted(1, 1, -2, -2))

    def _user_threshold(self, axis, value):
        edges = self._edges_a if axis == 0 else self._edges_b
        value = min(float(edges[-1]), max(float(edges[0]), value))
        if value != self._thresholds[axis]:
            values = list(self._thresholds)
            values[axis] = value
            self.set_thresholds(*values)
            self.thresholdsChanged.emit(*self._thresholds)

    def _pointer_threshold(self, point):
        rect = self._plot_rect()
        axis = self._drag_axis
        edges = self._edges_a if axis == 0 else self._edges_b
        fraction = ((point.x()-rect.left()) / rect.width() if axis == 0 else
                    (rect.bottom()-point.y()) / rect.height())
        fraction = min(1., max(0., fraction))
        self._user_threshold(axis, float(edges[0]) + fraction * float(edges[-1]-edges[0]))

    def mousePressEvent(self, event):
        if self._counts.size and event.button() == QtCore.Qt.LeftButton and self._plot_rect().contains(event.localPos()):
            self._drag_axis = 1 if event.modifiers() & QtCore.Qt.ShiftModifier else 0
            self.setFocus(QtCore.Qt.MouseFocusReason)
            self._pointer_threshold(event.localPos())
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_axis is not None and event.buttons() & QtCore.Qt.LeftButton:
            self._pointer_threshold(event.localPos())
            event.accept()
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._drag_axis is not None and event.button() == QtCore.Qt.LeftButton:
            self._pointer_threshold(event.localPos())
            self._drag_axis = None
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        keys = {QtCore.Qt.Key_Left: (0, -1), QtCore.Qt.Key_Right: (0, 1),
                QtCore.Qt.Key_Down: (1, -1), QtCore.Qt.Key_Up: (1, 1)}
        if self._counts.size and event.key() in keys:
            axis, sign = keys[event.key()]
            edges = self._edges_a if axis == 0 else self._edges_b
            factor = .001 if event.modifiers() & QtCore.Qt.ShiftModifier else (
                .1 if event.modifiers() & QtCore.Qt.ControlModifier else .01)
            value = self._thresholds[axis]
            moved = value + sign * float(edges[-1]-edges[0]) * factor
            if moved == value:
                moved = float(np.nextafter(value, math.inf if sign > 0 else -math.inf))
            self._user_threshold(axis, moved)
            event.accept()
        else:
            super().keyPressEvent(event)

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QtCore.QEvent.FontChange, QtCore.QEvent.ApplicationFontChange,
                            QtCore.QEvent.StyleChange):
            self.updateGeometry()
            self.update()

    def event(self, event):
        # The raster key also checks devicePixelRatioF at every paint. Qt5
        # screen-change events request a repaint without changing any data.
        if event.type() == getattr(QtCore.QEvent, "ScreenChangeInternal", 216):
            self.update()
        return super().event(event)
