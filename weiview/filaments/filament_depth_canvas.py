"""Projected physical voxel-center strokes on the existing scientific slice view."""
from math import floor
from operator import index

import numpy as np
from PyQt5 import QtCore, QtGui

from weiview.app.theme import TOKENS
from weiview.app.widgets import SliceCanvas


_AXES = {"XY": (0, 1), "XZ": (0, 2), "YZ": (1, 2)}


class DepthStrokeCanvas(SliceCanvas):
    """Shift-left draws; ordinary SliceCanvas hand-panning and zoom stay intact.

    ``strokeChanged`` carries only the newly appended physical (u, v) tuple.
    The adapter disables drawing while busy with ``set_drawing_enabled(False)``.
    No volume, graph, solver or worker is owned by this widget.
    """

    strokeStarted = QtCore.pyqtSignal()
    strokeChanged = QtCore.pyqtSignal(object)
    strokeFinished = QtCore.pyqtSignal(object)
    strokeCanceled = QtCore.pyqtSignal(str)

    def __init__(self, plane="XY", parent=None):
        if plane not in _AXES:
            raise ValueError("plane must be XY, XZ or YZ")
        super().__init__(plane)
        if parent is not None:
            self.setParent(parent)
        self._shape_xyz = None
        self._spacing_xyz = (1., 1., 1.)
        self._drawing_enabled = False
        self._max_samples = 20000
        self._points = []
        self._path = QtGui.QPainterPath()
        self._active = False
        self._consume_left = False
        self._stroke_pen = QtGui.QPen(QtGui.QColor(TOKENS["science_interaction"]))
        self._stroke_pen.setWidthF(2.)
        self._stroke_pen.setCosmetic(True)
        self._stroke_pen.setCapStyle(QtCore.Qt.RoundCap)
        self._stroke_pen.setJoinStyle(QtCore.Qt.RoundJoin)
        self._repaint_timer = QtCore.QTimer(self)
        self._repaint_timer.setSingleShot(True)
        self._repaint_timer.setInterval(16)
        self._repaint_timer.timeout.connect(self.viewport().update)

    def configure(self, plane, shape_zyx, spacing_xyz, *, enabled=True, max_samples=20000):
        """Set calibration and clear the previous stroke; invalid input is atomic."""
        if not isinstance(plane, str) or plane not in _AXES:
            raise ValueError("plane must be XY, XZ or YZ")
        try:
            shape = tuple(index(n) for n in shape_zyx)
            budget = index(max_samples)
        except TypeError:
            raise ValueError("shape_zyx and max_samples must be positive integers") from None
        if (len(shape) != 3 or min(shape) <= 0 or budget <= 0
                or isinstance(max_samples, (bool, np.bool_))):
            raise ValueError("shape_zyx and max_samples must be positive integers")
        try:
            spacing = np.asarray(spacing_xyz, dtype=float)
        except (TypeError, ValueError):
            raise ValueError("spacing_xyz must contain three finite positive values") from None
        if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
            raise ValueError("spacing_xyz must contain three finite positive values")
        self._cancel("configured")
        self._clear_points()
        self.plane = plane
        self._shape_xyz = shape[::-1]
        self._spacing_xyz = tuple(float(s) for s in spacing)
        self._max_samples = budget
        self._drawing_enabled = bool(enabled)

    def set_drawing_enabled(self, enabled):
        """Gate future gestures and cancel an in-flight gesture when becoming busy."""
        self._drawing_enabled = bool(enabled)
        if not self._drawing_enabled:
            self._cancel("disabled")

    def set_stroke(self, points):
        """Display an independent finite Nx2 physical stroke without drawing signals.

        An active gesture is canceled with reason ``replaced``. Coordinates must
        lie within the configured voxel-center extent; no clipping or decimation.
        """
        if self._shape_xyz is None:
            raise ValueError("configure the canvas before setting a stroke")
        try:
            array = np.asarray(points, dtype=float)
        except (TypeError, ValueError):
            raise ValueError("stroke must contain finite physical Nx2 points") from None
        if array.shape == (0,):
            array = array.reshape(0, 2)
        if array.ndim != 2 or array.shape[1] != 2 or not np.isfinite(array).all():
            raise ValueError("stroke must contain finite physical Nx2 points")
        axes = _AXES[self.plane]
        extent = [(self._shape_xyz[a] - 1) * self._spacing_xyz[a] for a in axes]
        if np.any(array < 0) or np.any(array > extent):
            raise ValueError("stroke is outside the configured voxel-center extent")
        if len(array) > self._max_samples:
            raise ValueError("stroke exceeds max_samples")
        self._cancel("replaced")
        self._points = [tuple(map(float, point)) for point in array]
        self._rebuild_path()
        self._queue_repaint()

    def clear_stroke(self):
        """Clear preview; cancel an active gesture once, consuming it until release."""
        self._cancel("cleared")
        self._clear_points()

    def stroke_points(self):
        """Return a detached float64 Nx2 snapshot (including shape (0, 2))."""
        return np.asarray(self._points, dtype=float).reshape(-1, 2)

    def set_image(self, rgb, spacing, position, unit="px", fit=False):
        self._cancel("image_changed")
        super().set_image(rgb, spacing, position, unit, fit)
        self._rebuild_path()
        self._queue_repaint()

    def _queue_repaint(self):
        # QPainterPath grows in place. Qt coalesces one update per 16 ms; no
        # scene item, NumPy snapshot or full-path replacement per input event.
        if not self._repaint_timer.isActive():
            self._repaint_timer.start()

    def _clear_points(self):
        self._points.clear()
        self._path = QtGui.QPainterPath()
        self._queue_repaint()

    def _cancel(self, reason):
        if self._active:
            self._active = False
            # Keep _consume_left set: re-entry / a late release cannot finish.
            self._clear_points()
            self.strokeCanceled.emit(reason)

    def _physical_point(self, event):
        if self.pixmap is None or self._shape_xyz is None:
            return None
        scene = self.mapToScene(event.pos())
        local = self.pixmap.mapFromScene(scene)
        u, v = local.x(), local.y()
        bounds = self.pixmap.boundingRect()
        # QRectF.contains includes its far boundary; raster cells are half-open.
        if not (0 <= u < bounds.width() and 0 <= v < bounds.height()):
            return None
        i, j = floor(u), floor(v)
        a, b = _AXES[self.plane]
        if i >= self._shape_xyz[a] or j >= self._shape_xyz[b]:
            return None
        return (i * self._spacing_xyz[a], j * self._spacing_xyz[b])

    def _display_point(self, point):
        a, b = _AXES[self.plane]
        # SliceCanvas pixmaps start at the first cell's boundary. Physical zero
        # is its center, so apply half a display pixel only to the overlay.
        local = QtCore.QPointF(point[0] / self._spacing_xyz[a] + .5,
                              point[1] / self._spacing_xyz[b] + .5)
        if self.pixmap is not None:
            return self.pixmap.mapToScene(local)
        return QtCore.QPointF(local.x() * self._spacing_xyz[a],
                             local.y() * self._spacing_xyz[b])

    def _rebuild_path(self):
        self._path = QtGui.QPainterPath()
        for i, point in enumerate(self._points):
            (self._path.lineTo if i else self._path.moveTo)(self._display_point(point))

    def _append_event(self, event):
        point = self._physical_point(event)
        if point is None:
            self._cancel("outside_image")
            return
        if self._points and point == self._points[-1]:
            return
        if len(self._points) >= self._max_samples:
            self._cancel(f"max_samples exceeded ({self._max_samples})")
            return
        self._points.append(point)
        (self._path.moveTo if len(self._points) == 1 else self._path.lineTo)(self._display_point(point))
        self._queue_repaint()
        self.strokeChanged.emit(point)

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            if self._consume_left:
                event.accept()
                return
            if (self._drawing_enabled and self.isEnabled()
                    and event.modifiers() & QtCore.Qt.ShiftModifier
                    and self._physical_point(event) is not None):
                self._clear_points()
                self._active = self._consume_left = True
                self.setFocus(QtCore.Qt.MouseFocusReason)
                self.strokeStarted.emit()
                if self._active:  # A connected slot may disable/clear the canvas.
                    self._append_event(event)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._consume_left:
            if self._active and event.buttons() & QtCore.Qt.LeftButton:
                self._append_event(event)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton and self._consume_left:
            if self._active:
                self._append_event(event)  # The final event can move to a new voxel.
            self._consume_left = False
            if self._active:
                self._active = False
                self.strokeFinished.emit(self.stroke_points())
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def keyPressEvent(self, event):
        if event.key() == QtCore.Qt.Key_Escape and self._consume_left:
            self._cancel("escape")
            event.accept()
            return
        super().keyPressEvent(event)

    def leaveEvent(self, event):
        self._cancel("outside_image")
        super().leaveEvent(event)

    def hideEvent(self, event):
        self._cancel("hidden")
        super().hideEvent(event)

    def drawForeground(self, painter, rect):
        super().drawForeground(painter, rect)
        if not self._points:
            return
        painter.save()
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        self._stroke_pen.setColor(QtGui.QColor(TOKENS['science_interaction']))
        painter.setPen(self._stroke_pen)
        if len(self._points) == 1:
            painter.drawPoint(self._display_point(self._points[0]))
        else:
            painter.drawPath(self._path)
        painter.restore()
