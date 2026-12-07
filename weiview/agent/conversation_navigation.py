"""Question markers and text search over the current Agent conversation."""
from bisect import bisect_right
from html import escape

from PyQt5 import QtCore, QtGui, QtWidgets


_READING = QtCore.Qt.UserRole + 1
_SEARCH_TEXT = QtCore.Qt.UserRole + 2


class _NavigationList(QtWidgets.QListWidget):
    def keyPressEvent(self, event):
        item = self.currentItem()
        if event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter) and item and not item.isHidden():
            self.itemClicked.emit(item)
            event.accept()
            return
        super().keyPressEvent(event)


class _MarkerDelegate(QtWidgets.QStyledItemDelegate):
    def paint(self, painter, option, index):
        focused = bool(option.state & QtWidgets.QStyle.State_HasFocus)
        near_mouse = abs(index.row() - self.parent().hovered) <= 1
        reading = bool(index.data(_READING))
        width = 15 if reading or focused else 11 if near_mouse else 8
        color = option.palette.color(QtGui.QPalette.Link if reading or focused else QtGui.QPalette.Text)
        if not reading and not focused:
            color.setAlpha(165 if near_mouse else 95)
        painter.save()
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.setPen(QtGui.QPen(color, 3 if reading else 2, cap=QtCore.Qt.RoundCap))
        center = option.rect.center()
        painter.drawLine(center.x() - width // 2, center.y(), center.x() + width // 2, center.y())
        painter.restore()


class _MarkerList(_NavigationList):
    def __init__(self, parent):
        super().__init__(parent)
        self.hovered = -10
        self.setAccessibleName('对话提问刻度')
        self.setToolTip('滚轮浏览提问，点击或按 Enter 跳转')
        self.setFixedWidth(26)
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        self.setMouseTracking(True)
        self.setUniformItemSizes(True)
        self.setStyleSheet('QListWidget::item { min-height: 16px; padding: 0; }')
        self.setItemDelegate(_MarkerDelegate(self))
        self.entered.connect(self._hover)
        self.viewportEntered.connect(lambda: self._highlight(-10))

    def _hover(self, index):
        self._highlight(index.row())

    def _highlight(self, row):
        self.hovered = row
        self.viewport().update()

    def leaveEvent(self, event):
        self._highlight(-10)
        QtWidgets.QToolTip.hideText()
        super().leaveEvent(event)

    def focusInEvent(self, event):
        super().focusInEvent(event)
        if self.currentRow() < 0 and self.count():
            first_visible = self.itemAt(self.viewport().width() // 2, 1)
            self.setCurrentItem(first_visible or self.item(0))
        elif self.currentItem() is not None:
            self.show_preview(self.currentItem())

    def viewportEvent(self, event):
        if event.type() == QtCore.QEvent.ToolTip:
            item = self.itemAt(event.pos())
            if item is not None:
                self.show_preview(item)
                return True
        return super().viewportEvent(event)

    def show_preview(self, item):
        row = self.visualItemRect(item)
        if row.intersects(self.viewport().rect()):
            left = self.viewport().mapToGlobal(row.topLeft())
            QtWidgets.QToolTip.showText(left - QtCore.QPoint(249, 0), item.toolTip(), self)


def _preview(question, answer=''):
    def excerpt(text):
        text = ' '.join(text.split())
        return escape(text[:132]) + ('…' if len(text) > 132 else '')

    reply = f'<br><b>回答</b>　{excerpt(answer)}' if answer else ''
    return f'<table width="220"><tr><td><b>提问</b>　{excerpt(question)}{reply}</td></tr></table>'


class ConversationNavigation(QtWidgets.QStackedWidget):
    def __init__(self, transcript, parent):
        super().__init__(parent)
        self.transcript = transcript
        self.blocks = []
        self._reading = -1

        self.conversation = QtWidgets.QWidget(self)
        reading_layout = QtWidgets.QHBoxLayout(self.conversation)
        reading_layout.setContentsMargins(0, 0, 0, 0)
        reading_layout.setSpacing(3)
        reading_layout.addWidget(transcript, 1)
        self.rail = _MarkerList(self.conversation)
        reading_layout.addWidget(self.rail)
        self.addWidget(self.conversation)

        self.search = QtWidgets.QWidget(self)
        search_layout = QtWidgets.QVBoxLayout(self.search)
        search_layout.setContentsMargins(0, 0, 0, 0)
        search_layout.setSpacing(4)
        self.query = QtWidgets.QLineEdit()
        self.query.setPlaceholderText('搜索问题或回答')
        self.query.setAccessibleName(self.query.placeholderText())
        self.query.setClearButtonEnabled(True)
        search_layout.addWidget(self.query)
        self.results = _NavigationList(self.search)
        self.results.setAccessibleName('对话搜索结果')
        self.results.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        search_layout.addWidget(self.results, 1)
        self.empty_label = QtWidgets.QLabel('没有匹配的问题或回答')
        self.empty_label.setProperty('role', 'muted')
        self.empty_label.setAlignment(QtCore.Qt.AlignCenter)
        search_layout.addWidget(self.empty_label, 1)
        self.empty_label.hide()
        self.addWidget(self.search)

        self.find_button = QtWidgets.QToolButton(parent)
        self.find_button.setText('查找对话')
        self.find_button.setToolTip('搜索对话中的问题或回答（Ctrl+F）')
        self.find_button.setCheckable(True)
        self.find_button.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.find_button.toggled.connect(self._toggle_search)
        find = QtWidgets.QShortcut(QtGui.QKeySequence.Find, parent)
        find.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
        find.activated.connect(self._focus_search)
        close = QtWidgets.QShortcut(QtGui.QKeySequence('Escape'), self.search)
        close.setContext(QtCore.Qt.WidgetWithChildrenShortcut)
        close.activated.connect(lambda: self.find_button.setChecked(False))
        self.query.textChanged.connect(self._filter)
        self.query.returnPressed.connect(self._jump_current_result)
        self.results.itemClicked.connect(self._jump)
        self.rail.itemClicked.connect(self._jump)
        self.rail.currentItemChanged.connect(self._preview_focused_marker)

        self._sync = QtCore.QTimer(self)
        self._sync.setSingleShot(True)
        self._sync.timeout.connect(self._sync_reading_marker)
        scroll = transcript.verticalScrollBar()
        scroll.valueChanged.connect(self._queue_sync)
        scroll.rangeChanged.connect(self._queue_sync)
        self.clear()

    def append_question(self, text, block):
        index = len(self.blocks)
        self.blocks.append(block)
        marker = QtWidgets.QListWidgetItem(text)
        marker.setSizeHint(QtCore.QSize(26, 18))
        result = QtWidgets.QListWidgetItem(' '.join(text.split()))
        for item in (marker, result):
            item.setData(QtCore.Qt.UserRole, index)
            item.setToolTip(_preview(text))
        result.setData(_SEARCH_TEXT, text.casefold())
        self.rail.addItem(marker)
        self.results.addItem(result)
        self.rail.show()
        self.find_button.show()
        if self.find_button.isChecked():
            self._filter(self.query.text())
        self._queue_sync()

    def append_answer(self, text):
        if not self.blocks:
            return
        marker = self.rail.item(len(self.blocks) - 1)
        result = self.results.item(len(self.blocks) - 1)
        question = marker.text()
        preview = _preview(question, text)
        marker.setToolTip(preview)
        result.setToolTip(preview)
        result.setData(_SEARCH_TEXT, (question + '\n' + text).casefold())
        if self.find_button.isChecked():
            self._filter(self.query.text())

    def clear(self):
        self._sync.stop()
        self.blocks.clear()
        self._reading = -1
        self.find_button.setChecked(False)
        self.find_button.hide()
        self.rail.clear()
        self.rail.hide()
        self.results.clear()
        self.query.clear()
        QtWidgets.QToolTip.hideText()

    def _toggle_search(self, enabled):
        focus = QtWidgets.QApplication.focusWidget()
        search_had_focus = focus is not None and self.search.isAncestorOf(focus)
        self.setCurrentWidget(self.search if enabled else self.conversation)
        QtWidgets.QToolTip.hideText()
        if enabled:
            self._filter(self.query.text())
            self.query.setFocus()
            self.query.selectAll()
        elif search_had_focus:
            self.find_button.setFocus()

    def _focus_search(self):
        if self.blocks:
            self.find_button.setChecked(True)
            self.query.setFocus()
            self.query.selectAll()

    def _filter(self, pattern):
        terms = pattern.casefold().split()
        match = None
        for row in range(self.results.count()):
            item = self.results.item(row)
            visible = all(term in item.data(_SEARCH_TEXT) for term in terms)
            item.setHidden(not visible)
            if visible and match is None:
                match = item
        current = self.results.currentItem()
        if current is None or current.isHidden():
            self.results.setCurrentItem(match)
        self.results.setVisible(match is not None)
        self.empty_label.setVisible(match is None)

    def _jump_current_result(self):
        item = self.results.currentItem()
        if item is not None and not item.isHidden():
            self._jump(item)

    def _block_top(self, block):
        return int(self.transcript.document().documentLayout().blockBoundingRect(block).top())

    def _jump(self, item):
        self.find_button.setChecked(False)
        QtWidgets.QToolTip.hideText()
        target = self.blocks[item.data(QtCore.Qt.UserRole)]
        self.transcript.verticalScrollBar().setValue(self._block_top(target))
        self._queue_sync()

    def _preview_focused_marker(self, current, previous):
        if current is not None and self.rail.hasFocus():
            self.rail.show_preview(current)

    def _queue_sync(self, *_):
        self._sync.start(0)

    def _sync_reading_marker(self):
        if not self.blocks or self.currentWidget() is not self.conversation:
            return
        bar = self.transcript.verticalScrollBar()
        if bar.value() == bar.maximum():
            index = len(self.blocks) - 1
        else:
            index = max(0, bisect_right(self.blocks, bar.value() + 1, key=self._block_top) - 1)
        if self._reading == index:
            return
        if self._reading >= 0:
            self.rail.item(self._reading).setData(_READING, False)
        self._reading = index
        item = self.rail.item(index)
        item.setData(_READING, True)
        if not self.rail.hasFocus() and self.rail.hovered < 0:
            self.rail.scrollToItem(item)
