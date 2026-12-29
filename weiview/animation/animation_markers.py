"""动画关键帧位置 / Direct editing of the existing percentage controls."""
from PyQt5 import QtCore, QtGui, QtWidgets

from weiview.app.theme import TOKENS


class KeyframeMarkers(QtWidgets.QWidget):
    """通过表格中的位置框写回时间，不另存相机、通道或关键帧副本。"""

    def __init__(self, table, position_label):
        super().__init__()
        self.table = table
        self.position_label = position_label
        self.drag = None
        self.setFixedHeight(26)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setAccessibleName('关键帧位置')
        self.setToolTip('拖动菱形调整关键帧间距，首尾外保持原姿态。\n'
                        '↑ ↓ 选帧，← → 移动 1%，按住 Shift 移动 0.1%。Esc 取消拖动。')
        self.table.currentCellChanged.connect(self.sync)

    def sync(self):
        field = self.table.cellWidget(self.table.currentRow(), 0)
        position = f'{field.value():g}%' if field is not None else '位置 %'
        self.position_label.setText(position)
        self.setAccessibleDescription(f'第 {self.table.currentRow()+1} 个关键帧，位置 {position}'
                                      if field is not None else '方向键选择和移动关键帧')
        self.update()

    def marker_x(self, percent):
        return 8 + round((self.width() - 16) * percent / 100)

    def positions(self):
        return [self.table.cellWidget(i, 0).value() for i in range(self.table.rowCount())]

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        if not self.isEnabled():
            painter.setOpacity(.6)
        y = self.height() // 2
        painter.setPen(QtGui.QColor(TOKENS['button_border']))
        painter.drawLine(self.marker_x(0), y, self.marker_x(100), y)
        for percent in range(0, 101, 5):
            x = self.marker_x(percent)
            tick = 5 if percent % 25 == 0 else 2
            painter.drawLine(x, y - tick, x, y + tick)
        selected = self.table.currentRow()
        positions = self.positions()
        for row in sorted(range(len(positions)), key=lambda i: i == selected):
            x = self.marker_x(positions[row])
            active = row == selected
            radius = 7 if active else 5
            painter.setPen(QtGui.QPen(QtGui.QColor(TOKENS['shell']), 1))
            painter.setBrush(QtGui.QColor(TOKENS['text' if active else 'accent']))
            painter.drawPolygon(QtGui.QPolygon([
                QtCore.QPoint(x, y - radius), QtCore.QPoint(x + radius, y),
                QtCore.QPoint(x, y + radius), QtCore.QPoint(x - radius, y)]))
        if self.hasFocus():
            painter.setPen(QtGui.QColor(TOKENS['accent']))
            painter.setBrush(QtCore.Qt.NoBrush)
            painter.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 4, 4)

    def mousePressEvent(self, event):
        if event.button() != QtCore.Qt.LeftButton or not self.table.rowCount():
            return
        positions = self.positions()
        row = min(range(len(positions)), key=lambda i: (abs(self.marker_x(positions[i]) - event.x()),
                                                       i != self.table.currentRow()))
        if abs(self.marker_x(positions[row]) - event.x()) <= 10:
            self.table.selectRow(row)
            self.drag = (row, event.x(), positions[row])

    def mouseMoveEvent(self, event):
        if self.drag is not None:
            row, start, percent = self.drag
            delta = event.x() - start
            target = percent + 100 * delta / (self.width() - 16)
            # 屏幕取整时，落在刻度线上的拖动仍应得到精确的百分比。
            tick = 5 * round(target / 5)
            if delta and abs(self.marker_x(target) - self.marker_x(tick)) <= 1:
                target = tick
            self.move_marker(row, target)

    def mouseReleaseEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            self.mouseMoveEvent(event)
            self.drag = None

    def move_marker(self, row, target):
        """按时间而非表格行号限制邻帧，保留三位小数的最小可编辑间隔。"""
        positions = self.positions()
        current = positions[row]
        left = max((p + .001 for p in positions if p < current), default=0)
        right = min((p - .001 for p in positions if p > current), default=100)
        self.table.cellWidget(row, 0).setValue(min(right, max(left, target)))

    def keyPressEvent(self, event):
        qt = QtCore.Qt
        key = event.key()
        if key == qt.Key_Escape and self.drag is not None:
            row, _, start = self.drag
            self.drag = None
            self.table.cellWidget(row, 0).setValue(start)
            return
        if self.drag is not None:
            return
        if key not in (qt.Key_Left, qt.Key_Right, qt.Key_Home, qt.Key_End, qt.Key_Up, qt.Key_Down):
            super().keyPressEvent(event)
            return
        row = self.table.currentRow()
        if row < 0:
            self.table.selectRow(0)
            return
        if key in (qt.Key_Up, qt.Key_Down):
            step = -1 if key == qt.Key_Up else 1
            self.table.selectRow(max(0, min(row + step, self.table.rowCount() - 1)))
            return
        step = .1 if event.modifiers() & qt.ShiftModifier else 1.
        current = self.table.cellWidget(row, 0).value()
        target = {qt.Key_Left: current - step, qt.Key_Right: current + step,
                  qt.Key_Home: 0., qt.Key_End: 100.}
        self.move_marker(row, target[key])
