"""Metadata/RGB-only XY stitching preview; positions always retain physical Z."""
import math

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from weiview.app.theme import TOKENS, theme_events
from weiview.app.widgets import icon


def _positions(values, count):
    result = np.array(values, dtype=np.float64, copy=True)
    if count == 0 and result.size == 0:
        result = result.reshape(0, 3)
    if result.shape != (count, 3) or not np.isfinite(result).all():
        raise ValueError('positions_xyz must be finite N×3 physical coordinates')
    return result


def _metadata(tiles):
    result = []
    for tile in tiles:
        shape = tuple(tile['shape'])
        spacing = np.asarray(tile['spacing'], dtype=np.float64)
        if len(shape) != 5 or any(not np.isfinite(n) or n < 1 or int(n) != n for n in shape):
            raise ValueError('tile shape must contain five positive TCZYX dimensions')
        if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
            raise ValueError('tile spacing must contain three finite positive XYZ values')
        # Deliberately retain no dataset, file path, cache, or caller dictionary.
        result.append(dict(name=str(tile.get('name', '')), shape=tuple(map(int, shape)),
                           spacing=tuple(map(float, spacing)), unit=str(tile.get('unit', 'unit'))))
    return result


class StitchPreview(QtWidgets.QWidget):
    """A physical XY canvas with silent setters and user-only commit signals.

    Tile positions address the first voxel center. Outlines show pixel edges
    half a spacing outside the first/last centers, including singleton axes.
    RGB thumbnails are display snapshots, never volume datasets. User drags
    commit on release; Escape restores the pre-drag layout without a signal.
    """

    selectionChanged = QtCore.pyqtSignal(int)
    positionsChanged = QtCore.pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._tiles = []
        self._positions = np.empty((0, 3), np.float64)
        self._images = []
        self._selected = -1
        self._editable = True
        self._drag = None
        self._dragging = False
        self._center = np.zeros(2, np.float64)
        self._scale = 1.
        self._fit_scale = 1.
        self._auto_fit = True
        self._label_rects = []
        self._ruler = None
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setMouseTracking(True)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.setAccessibleName('Stitcher XY 图块预览')
        self.setToolTip('左键选择并拖动 XY；方向键移动 1 像素，Shift 移动 10 像素；'
                        'Esc 撤销拖动；滚轮缩放，适应或 F 显示全部。Z 始终保留。')
        self.fit_button = QtWidgets.QToolButton(self)
        self.fit_button.setText('适应')
        self.fit_button.setIcon(icon('maximize'))
        self.fit_button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.fit_button.setToolTip('适应全部图块（F）')
        self.fit_button.setAccessibleName('适应全部图块')
        self.fit_button.clicked.connect(self.fit)
        theme_events().changed.connect(self.update)
        self._place_button()

    @property
    def positions_xyz(self):
        """A detached physical N×3 float64 snapshot, including unchanged Z."""
        return self._positions.copy()

    @property
    def selected_index(self):
        return self._selected

    def sizeHint(self):
        return QtCore.QSize(480, 320)

    def minimumSizeHint(self):
        return QtCore.QSize(260, 180)

    def set_tiles(self, tiles, positions_xyz):
        metadata = _metadata(tiles)
        positions = _positions(positions_xyz, len(metadata))
        self._cancel_drag()
        self._tiles, self._positions = metadata, positions
        self._images = [None] * len(metadata)
        self._selected = -1
        self.fit()

    def set_positions(self, positions_xyz):
        positions = _positions(positions_xyz, len(self._tiles))
        self._cancel_drag()
        self._positions = positions
        if self._auto_fit:
            self.fit()
        self.update()

    def set_selected(self, index):
        if not isinstance(index, (int, np.integer)) or not -1 <= index < len(self._tiles):
            raise ValueError('selected index must be -1 or an existing tile index')
        self._cancel_drag()
        self._selected = int(index)
        self.update()

    def set_images(self, images):
        """Set N RGB uint8 thumbnails (individual entries may be None).

        None clears every image. [] is valid for an empty tileset. Copies
        detach QImage storage from mutable/noncontiguous caller arrays.
        """
        images = [None] * len(self._tiles) if images is None else list(images)
        if len(images) != len(self._tiles):
            raise ValueError('images must contain one RGB thumbnail or None per tile')
        result = []
        for image in images:
            if image is None:
                result.append(None)
                continue
            rgb = np.asarray(image)
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) == 0:
                raise ValueError('thumbnails must be nonempty H×W×3 uint8 RGB arrays')
            rgb = np.ascontiguousarray(rgb)
            result.append(QtGui.QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0],
                                      QtGui.QImage.Format_RGB888).copy())
        self._images = result
        self.update()

    def set_editable(self, editable):
        self._cancel_drag()
        self._editable = bool(editable)
        self.update()

    def _plot_rect(self):
        line = self.fontMetrics().height()
        if self.height() < 300:
            # One header and one ruler/direction footer; help stays in tooltip.
            return QtCore.QRectF(8., line + 16., max(1., self.width() - 16.),
                                max(1., self.height() - 2. * line - 32.))
        return QtCore.QRectF(8., 2. * line + 20., max(1., self.width() - 16.),
                            max(1., self.height() - 4. * line - 48.))

    def _place_button(self):
        height = max(26, self.fontMetrics().height() + 8)
        width = max(72, self.fontMetrics().horizontalAdvance('适应') + 38)
        self.fit_button.setGeometry(max(8, self.width() - width - 8), 5, width, height)

    def _world_rect(self, index):
        tile, position = self._tiles[index], self._positions[index]
        sx, sy, _ = tile['spacing']
        ny, nx = tile['shape'][-2:]
        return QtCore.QRectF(position[0] - sx / 2, position[1] - sy / 2, nx * sx, ny * sy)

    def fit(self):
        """Show all tile footprints; resize also refits. Never emits signals."""
        self._cancel_drag()
        self._auto_fit = True
        if self._tiles:
            bounds = self._world_rect(0)
            for index in range(1, len(self._tiles)):
                bounds = bounds.united(self._world_rect(index))
            plot = self._plot_rect()
            padding = min(14., .06 * min(plot.width(), plot.height()))
            plot = plot.adjusted(padding, padding, -padding, -padding)
            self._center = np.array([bounds.center().x(), bounds.center().y()])
            self._scale = min(max(1., plot.width()) / bounds.width(),
                              max(1., plot.height()) / bounds.height())
        else:
            self._center = np.zeros(2, np.float64)
            self._scale = 1.
        self._fit_scale = self._scale
        self.update()

    def world_to_view(self, x, y):
        """Map physical XY to widget logical pixels (positive Y points down)."""
        center = self._plot_rect().center()
        return QtCore.QPointF(center.x() + (x - self._center[0]) * self._scale,
                             center.y() + (y - self._center[1]) * self._scale)

    def view_to_world(self, point):
        center = self._plot_rect().center()
        return (self._center[0] + (point.x() - center.x()) / self._scale,
                self._center[1] + (point.y() - center.y()) / self._scale)

    def _screen_rect(self, index):
        rect = self._world_rect(index)
        return QtCore.QRectF(self.world_to_view(rect.left(), rect.top()),
                            QtCore.QSizeF(rect.width() * self._scale, rect.height() * self._scale))

    def _draw_order(self):
        return [i for i in range(len(self._tiles)) if i != self._selected] + (
            [self._selected] if self._selected >= 0 else [])

    def _hit(self, point):
        if not self._plot_rect().contains(point):
            return -1
        return next((i for i in reversed(self._draw_order()) if self._screen_rect(i).contains(point)), -1)

    def _cancel_drag(self):
        if self._drag is not None:
            self._positions = self._drag[2]
            self._drag = None
            self._dragging = False
            self.update()

    def resizeEvent(self, event):
        self._place_button()
        self.fit()
        super().resizeEvent(event)

    def mousePressEvent(self, event):
        if event.button() != QtCore.Qt.LeftButton or not self._plot_rect().contains(event.localPos()):
            return super().mousePressEvent(event)
        self._cancel_drag()
        index = self._hit(event.localPos())
        if index != self._selected:
            self._selected = index
            self.selectionChanged.emit(index)
        if self._editable and 0 <= index < len(self._tiles):
            self._drag = (index, QtCore.QPointF(event.localPos()), self._positions.copy())
        self.setFocus(QtCore.Qt.MouseFocusReason)
        self.update()
        event.accept()

    def mouseMoveEvent(self, event):
        if self._drag is None or not event.buttons() & QtCore.Qt.LeftButton:
            return super().mouseMoveEvent(event)
        index, start, original = self._drag
        delta = event.localPos() - start
        if not self._dragging and delta.manhattanLength() < QtWidgets.QApplication.startDragDistance():
            return
        self._dragging = True
        self._positions[index, :2] = original[index, :2] + np.array([delta.x(), delta.y()]) / self._scale
        self.update()
        event.accept()

    def mouseReleaseEvent(self, event):
        if event.button() != QtCore.Qt.LeftButton or self._drag is None:
            return super().mouseReleaseEvent(event)
        original = self._drag[2]
        changed = not np.array_equal(self._positions, original)
        self._drag = None
        self._dragging = False
        if changed:
            self.positionsChanged.emit(self.positions_xyz)
        self.update()
        event.accept()

    def keyPressEvent(self, event):
        code = event.key()
        if code == QtCore.Qt.Key_Escape and self._drag is not None:
            self._cancel_drag()
            event.accept()
            return
        if code == QtCore.Qt.Key_F:
            self.fit()
            event.accept()
            return
        steps = {QtCore.Qt.Key_Left: (-1, 0), QtCore.Qt.Key_Right: (1, 0),
                 QtCore.Qt.Key_Up: (0, -1), QtCore.Qt.Key_Down: (0, 1)}
        if self._editable and self._selected >= 0 and self._drag is None and code in steps:
            multiplier = 10 if event.modifiers() & QtCore.Qt.ShiftModifier else 1
            spacing = self._tiles[self._selected]['spacing'][:2]
            self._positions[self._selected, :2] += np.array(steps[code]) * spacing * multiplier
            self.positionsChanged.emit(self.positions_xyz)
            self.update()
            event.accept()
            return
        super().keyPressEvent(event)

    def wheelEvent(self, event):
        if not self._tiles or self._drag is not None or not self._plot_rect().contains(event.posF()):
            event.ignore()
            return
        delta = event.angleDelta().y() / 120. if event.angleDelta().y() else event.pixelDelta().y() / 60.
        anchor = np.array(self.view_to_world(event.posF()))
        zoom = min(100., max(.05, self._scale / self._fit_scale * 1.2 ** max(-20., min(20., delta))))
        self._scale = self._fit_scale * zoom
        after = np.array(self.view_to_world(event.posF()))
        self._center += anchor - after
        self._auto_fit = False
        self.update()
        event.accept()

    def focusOutEvent(self, event):
        self._cancel_drag()
        super().focusOutEvent(event)

    def hideEvent(self, event):
        self._cancel_drag()
        super().hideEvent(event)

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.fillRect(self.rect(), QtGui.QColor(TOKENS['canvas']))
        fm = painter.fontMetrics()
        line = fm.height()
        painter.setPen(QtGui.QColor(TOKENS['text']))
        title = f'XY  ·  {len(self._tiles)} 图块'
        compact = self.height() < 300
        header_width = max(1, self.fit_button.x() - 18)
        detail_width = header_width if compact else self.width() - 20
        if self._selected >= 0:
            tile = self._tiles[self._selected]
            z = f"Z {self._positions[self._selected, 2]:.6g} {tile['unit']}"
            prefix = f'{self._selected + 1} · '
            available = max(1, detail_width - fm.horizontalAdvance(prefix + ' · ' + z))
            name = fm.elidedText(tile['name'], QtCore.Qt.ElideMiddle, available)
            detail = prefix + name + ' · ' + z
        else:
            detail = '选择图块 · Z 保留' if self._tiles else '添加图块以预览 XY 布局'
        header = detail if compact and self._selected >= 0 else title
        if compact and self._selected < 0 and self._tiles:
            header += ' · Z 保留'
        painter.drawText(QtCore.QRectF(10, 5, header_width, line + 8), QtCore.Qt.AlignVCenter,
                         fm.elidedText(header, QtCore.Qt.ElideRight, header_width))
        if not compact:
            painter.setPen(QtGui.QColor(TOKENS['muted']))
            painter.drawText(QtCore.QRectF(10, line + 13, detail_width, line),
                             QtCore.Qt.AlignVCenter, fm.elidedText(detail, QtCore.Qt.ElideRight, detail_width))
        plot = self._plot_rect()
        painter.setPen(QtGui.QPen(QtGui.QColor(TOKENS['border_high']), 1.))
        painter.drawRect(plot)
        painter.save()
        painter.setClipRect(plot.adjusted(1, 1, -1, -1))
        self._label_rects = []
        if compact and not self._tiles:
            painter.setPen(QtGui.QColor(TOKENS['muted']))
            painter.drawText(plot, QtCore.Qt.AlignCenter, '添加图块以预览 XY 布局')
        for index in self._draw_order():
            rect = self._screen_rect(index)
            visible = rect.intersected(plot.adjusted(3, 3, -3, -3))
            if visible.isEmpty():
                continue
            image = self._images[index]
            if image is None:
                painter.fillRect(rect, QtGui.QColor(TOKENS['panel']))
            else:
                painter.drawImage(rect, image)
            role = 'science_interaction' if index == self._selected else 'muted'
            painter.setPen(QtGui.QPen(QtGui.QColor(TOKENS[role]), 2. if index == self._selected else 1.))
            painter.drawRect(rect)
            label = str(index + 1)
            label_rect = QtCore.QRectF(visible.left() + 2, visible.top() + 2,
                                       fm.horizontalAdvance(label) + 12, line + 4)
            label_rect.moveLeft(min(label_rect.left(), plot.right() - label_rect.width() - 3))
            label_rect.moveTop(min(label_rect.top(), plot.bottom() - label_rect.height() - 3))
            self._label_rects.append(label_rect)
            painter.fillRect(label_rect, QtGui.QColor(TOKENS['panel']))
            painter.setPen(QtGui.QColor(TOKENS['text']))
            painter.drawText(label_rect, QtCore.Qt.AlignCenter, label)
        painter.restore()
        self._paint_footer(painter, plot, fm)
        if self.hasFocus():
            painter.setPen(QtGui.QPen(QtGui.QColor(TOKENS['science_interaction']), 1, QtCore.Qt.DotLine))
            painter.drawRect(QtCore.QRectF(self.rect()).adjusted(1, 1, -2, -2))

    def _paint_footer(self, painter, plot, fm):
        self._ruler = None
        compact = self.height() < 300
        baseline = self.height() - 10 if compact else plot.bottom() + fm.height() + 4
        painter.setPen(QtGui.QPen(QtGui.QColor(TOKENS['text']), 1.))
        if self._tiles:
            target = min(88., self.width() * .22) / self._scale
            power = 10. ** math.floor(math.log10(target))
            length = max(value * power for value in (1, 2, 5, 10) if value * power <= target)
            pixels = length * self._scale
            painter.drawLine(QtCore.QPointF(12, baseline), QtCore.QPointF(12 + pixels, baseline))
            for x in (12., 12. + pixels):
                painter.drawLine(QtCore.QPointF(x, baseline - 4), QtCore.QPointF(x, baseline + 3))
            unit = self._tiles[0]['unit']
            text = f'{length:.4g} {unit}'
            painter.drawText(QtCore.QRectF(20 + pixels, baseline - fm.height(), self.width() * .42, fm.height() + 4),
                             QtCore.Qt.AlignVCenter, fm.elidedText(text, QtCore.Qt.ElideRight, int(self.width() * .4)))
            self._ruler = dict(length_physical=float(length), length_px=float(pixels), unit=unit)
        direction = 'X →  Y ↓'
        width = fm.horizontalAdvance(direction)
        painter.drawText(QtCore.QRectF(self.width() - width - 12, baseline - fm.height(), width + 1, fm.height() + 4),
                         QtCore.Qt.AlignVCenter, direction)
        if compact:
            return
        zoom = f'{self._scale / self._fit_scale:.2g}×'
        hint = '拖动 XY · 方向键 1 / Shift 10 px' if self._editable else '只读 · 可选择图块'
        available = max(1, self.width() - 30 - fm.horizontalAdvance(zoom))
        painter.setPen(QtGui.QColor(TOKENS['muted']))
        painter.drawText(QtCore.QRectF(10, self.height() - fm.height() - 4, available, fm.height()),
                         QtCore.Qt.AlignVCenter, fm.elidedText(hint, QtCore.Qt.ElideRight, available))
        painter.drawText(QtCore.QRectF(self.width() - fm.horizontalAdvance(zoom) - 10,
                                       self.height() - fm.height() - 4,
                                       fm.horizontalAdvance(zoom) + 1, fm.height()), QtCore.Qt.AlignVCenter, zoom)
