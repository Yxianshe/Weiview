# -*- coding: utf-8 -*-
"""图像库网格与详情列表共用的文件信息和绘制方式。

File metadata and shared delegates for library tiles and detail rows.
"""

from PyQt5 import QtCore, QtGui, QtWidgets


RECORD = QtCore.Qt.UserRole + 1
STATE = QtCore.Qt.UserRole + 2
DIMENSIONS = QtCore.Qt.UserRole + 3
ROW_HEIGHT = 64


def image_dimensions(axes, shape):
    """按来源轴名排列空间尺寸，单独标注通道数和时间帧数。"""
    sizes = dict(zip(axes, shape))
    spatial = ' × '.join(str(sizes[axis]) for axis in 'XYZ' if axis in sizes)
    additional = [f'{sizes[axis]}{axis}' for axis in 'CT' if sizes.get(axis, 1) > 1]
    return ' · '.join([spatial, *additional])


def file_size(size):
    """将文件字节数转换为带单位的短标签。"""
    if size < 1024:
        return f'{size} B'
    for unit in ('KiB', 'MiB', 'GiB', 'TiB'):
        size /= 1024
        if size < 1024:
            break
    return f'{size:.1f} {unit}'


def modified_time(record):
    """显示文件的本地修改时间，输入为索引记录的纳秒时间戳。"""
    stamp = QtCore.QDateTime.fromMSecsSinceEpoch(record['mtime_ns'] // 1_000_000)
    return stamp.toString('yyyy-MM-dd HH:mm')


class LibraryDelegate(QtWidgets.QStyledItemDelegate):
    """切换显示模式只改变绘制，保留同一个文件模型和选区。"""

    def __init__(self, view, *, recent=False):
        super().__init__(view)
        self.recent = recent

    def sizeHint(self, option, index):
        view = self.parent()
        if view.viewMode() == view.ListMode:
            return QtCore.QSize(1, max(ROW_HEIGHT, option.fontMetrics.height() * 2 + 18))
        return view.gridSize()

    @staticmethod
    def check_rect(cell):
        return QtCore.QRect(cell.left() + 12, cell.top() + 10, 19, 19)

    def paint(self, painter, option, index):
        cell = QtWidgets.QStyleOptionViewItem(option)
        self.initStyleOption(cell, index)
        icon = QtGui.QIcon(cell.icon)
        cell.icon = QtGui.QIcon()
        cell.text = ''
        cell.widget.style().drawControl(QtWidgets.QStyle.CE_ItemViewItem, cell, painter, cell.widget)
        area = cell.rect.adjusted(10, 8, -10, -8)
        lines = (index.data() or '').splitlines()
        painter.save()
        painter.setClipRect(area)
        painter.setFont(cell.font)
        selected = bool(cell.state & QtWidgets.QStyle.State_Selected)
        normal = cell.palette.color(QtGui.QPalette.HighlightedText if selected else QtGui.QPalette.Text)
        muted = cell.palette.color(QtGui.QPalette.PlaceholderText)
        metrics = cell.fontMetrics
        height = metrics.height()

        def label(text, rect, color, alignment=QtCore.Qt.AlignLeft):
            painter.setPen(color)
            elided = metrics.elidedText(text, QtCore.Qt.ElideMiddle, rect.width())
            painter.drawText(rect, alignment | QtCore.Qt.AlignVCenter, elided)

        dimensions = index.data(DIMENSIONS)
        record = None if self.recent else index.data(RECORD)
        if self.parent().viewMode() == QtWidgets.QListView.ListMode:
            size = file_size(record['size'])
            modified = modified_time(record)
            preview = QtCore.QRect(area.left(), area.top(), area.height(), area.height())
            area.setLeft(preview.right() + 12)
            if area.width() > metrics.horizontalAdvance('0') * 46:
                right = QtCore.QRect(area)
                right.setLeft(area.right() - metrics.horizontalAdvance('0000-00-00 00:00') - 8)
                label(size, right.adjusted(0, 0, 0, -area.height() // 2), normal, QtCore.Qt.AlignRight)
                label(modified, right.adjusted(0, area.height() // 2, 0, 0), muted, QtCore.Qt.AlignRight)
                area.setRight(right.left() - 14)
            else:
                lines.insert(1, size)
            if dimensions:
                lines.insert(1, dimensions)
            if len(lines) == 1:
                lines.append(record['root'])
            lines = [lines[0], ' · '.join(lines[1:])]
            text_top = area.top() + (area.height() - height * 2) // 2
        else:
            if dimensions and len(lines) < (2 if self.recent else 3):
                lines.append(dimensions.replace(' × ', '×').replace(' · ', ' '))
            if record and len(lines) < 3:
                lines.append(f"{file_size(record['size'])} · {modified_time(record)[:10]}")
            text_top = area.bottom() + 1 - (len(lines) if self.recent else 3) * height
            preview = QtCore.QRect(area.left(), area.top(), area.width(), text_top - area.top() - 6)
        if not icon.isNull() and preview.isValid():
            if index.data(STATE) == 'ready':
                painter.fillRect(preview, QtCore.Qt.black)
            icon.paint(painter, preview, QtCore.Qt.AlignCenter)
        elif preview.isValid() and index.data(STATE) == 'error':
            from weiview.app.widgets import icon as source_icon

            placeholder = QtWidgets.QStyle.alignedRect(
                cell.direction, QtCore.Qt.AlignCenter, QtCore.QSize(30, 30), preview,
            )
            source_icon('box', role='muted').paint(painter, placeholder)
        if record and self.parent().viewMode() == QtWidgets.QListView.IconMode:
            from weiview.app.theme import TOKENS

            badge = self.check_rect(cell.rect)
            painter.setRenderHint(QtGui.QPainter.Antialiasing)
            painter.setPen(QtGui.QColor(TOKENS['accent'] if selected else TOKENS['border_high']))
            painter.setBrush(QtGui.QColor(TOKENS['accent'] if selected else TOKENS['field']))
            painter.drawRoundedRect(badge.adjusted(1, 1, -1, -1), 3, 3)
            if selected:
                painter.setPen(QtGui.QPen(QtGui.QColor(TOKENS['on_accent']), 2))
                painter.drawPolyline(QtGui.QPolygon([
                    badge.topLeft() + QtCore.QPoint(x, y) for x, y in ((4, 9), (8, 13), (14, 6))
                ]))
        for number, line in enumerate(lines):
            label(line, QtCore.QRect(area.left(), text_top, area.width(), height), muted if number else normal)
            text_top += height
        painter.restore()
