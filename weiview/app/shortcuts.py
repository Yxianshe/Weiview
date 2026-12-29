"""维观快捷工具 / Main-window keyboard shortcuts and command search."""
from PyQt5 import QtCore, QtWidgets

from weiview.preprocessing.image_processing_ui import ImageProcessWindow


shortcuts = {
    'open': 'Ctrl+O',
    'folder': 'Ctrl+Shift+O',
    'project': 'Ctrl+Alt+O',
    'flim': 'Ctrl+Shift+L',
    'flim_time': 'Ctrl+Shift+T',
    'save': 'Ctrl+S',
    'save_as': 'Ctrl+Alt+S',
    'export_data': 'Ctrl+Shift+S',
    'export_roi': 'Ctrl+Alt+E',
    'export_csv': 'Ctrl+E',
    'snapshot': 'Ctrl+Shift+E',
    'copy_view': 'Ctrl+Shift+C',
    'animation': 'Ctrl+Shift+M',
    'undo': 'Ctrl+Z',
    'redo': ('Ctrl+Y', 'Ctrl+Shift+Z'),
    'clear_roi': 'Ctrl+Alt+R',
    'home': 'Ctrl+0',
    '3d': 'Ctrl+1',
    'slice': 'Ctrl+2',
    'section': 'Ctrl+3',
    'stats': 'Ctrl+4',
    'arena': 'Ctrl+5',
    'gallery': 'Ctrl+Shift+G',
    'XY': 'Ctrl+Shift+1',
    'XZ': 'Ctrl+Shift+2',
    'YZ': 'Ctrl+Shift+3',
    'display': 'Ctrl+D',
    'auto_range': 'Ctrl+Shift+D',
    'ruler': 'Ctrl+Alt+M',
    'measurements': 'Ctrl+Shift+I',
    'slice_roi': 'Ctrl+Shift+R',
    'navigation': 'Ctrl+Shift+N',
    'fit': 'F',
    'reset': 'R',
    'fullscreen': 'F11',
    'screen': 'Ctrl+Shift+F11',
    'process': 'Ctrl+Alt+P',
    'coloc': 'Ctrl+Alt+C',
    'vantage': 'Ctrl+Alt+V',
    'preview': 'F5',
    'properties': 'Ctrl+I',
    'add_channels': 'Ctrl+Shift+A',
    'delete_channels': 'Ctrl+Shift+B',
    'shortcuts': 'Ctrl+Shift+P',
    'help': 'F1',
    'agent': 'Ctrl+J',
}


def shortcut_text(action):
    """按 Qt 实际绑定顺序显示快捷键，包括重做的两种组合。"""
    return ' / '.join(key.toString() for key in action.shortcuts())


def bind_shortcut(action, name):
    """菜单与按钮共用一个动作，文字输入和局部编辑继续由 Qt 优先处理。"""
    keys = shortcuts[name]
    action.setShortcuts([keys] if isinstance(keys, str) else keys)
    action.setAutoRepeat(name in ('undo', 'redo'))
    action.setToolTip(f'{action.text().rstrip("…")}（{shortcut_text(action)}）')


def menu_commands(host):
    """查找主菜单操作和单切片方向，动态子菜单仍由其原入口刷新。"""
    for group in host.menuBar().actions():
        menu = group.menu()
        if menu is None:
            continue
        for action in menu.actions():
            if action.menu() is not None:
                for option in action.menu().actions():
                    if option.shortcuts():
                        yield action.menu(), option
            elif action.isVisible() and not action.isSeparator() and action is not host.shortcuts_action:
                yield menu, action


class ShortcutDialog(ImageProcessWindow):
    def __init__(self, host):
        super().__init__(host)
        self._shell('快捷工具与快捷键', (620, 510))
        self.title_band = self.findChild(QtWidgets.QFrame, 'DialogHeader')
        self.search = QtWidgets.QLineEdit()
        self.search.setAccessibleName('查找快捷工具')
        self.search.setPlaceholderText('搜索操作或快捷键，例如 ROI、快照、Ctrl+2')
        self.search.setClearButtonEnabled(True)
        self.content.addWidget(self.search)
        self.results = QtWidgets.QTreeWidget()
        self.results.setAccessibleName('快捷工具列表')
        self.results.setHeaderLabels(['操作', '快捷键', '位置'])
        self.results.setRootIsDecorated(False)
        # 键盘焦点仍在搜索栏时也必须看得见将要执行的行。
        self.results.setStyleSheet('QTreeWidget::item:selected {background:palette(highlight);color:palette(highlighted-text);}')
        self.results.setHorizontalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        header = self.results.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        header.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.content.addWidget(self.results, 1)
        self.hint = QtWidgets.QLabel()
        self.hint.setWordWrap(True)
        self.hint.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.footer.addWidget(self.hint, 1)
        self.run = QtWidgets.QPushButton('执行')
        self.run.clicked.connect(self.accept)
        self.footer.addWidget(self.run)
        close = QtWidgets.QPushButton('关闭')
        close.clicked.connect(self.reject)
        self.footer.addWidget(close)
        self.commands = list(menu_commands(host))
        self.local_shortcuts = [
            ('点选', '1', '三维视口'),
            ('圆选', '2', '三维视口'),
            ('调整圆选半径', 'Ctrl+滚轮', '三维视口'),
            ('返回点选', 'Esc', '三维视口'),
            ('取消 ROI 框选', host.sections.cancel_roi_shortcut.key().toString(), '切片'),
            ('重命名', host._scene_rename_shortcut.key().toString(), '场景树'),
            ('移除选中项', host._scene_delete_shortcut.key().toString(), '场景树'),
            ('切换体积', 'Enter', '体积列表'),
        ]
        self.search.textChanged.connect(self.filter_commands)
        self.results.currentItemChanged.connect(self.update_selection)
        self.results.itemActivated.connect(self.accept)
        self.filter_commands('')
        self._finish()
        self.search.setFocus()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.title_band.setVisible(self.height() >= 340)
        self.results.setHeaderHidden(self.height() < 280)
        self.results.setColumnHidden(2, self.width() < 500)

    def filter_commands(self, text):
        """按名称、所属菜单和按键查找，禁用项也能查到。"""
        self.results.clear()
        terms = text.casefold().split()

        def matches(fields):
            haystack = ' '.join(fields).casefold()
            return all(term in haystack for term in terms)

        for index, (menu, action) in enumerate(self.commands):
            if not terms and not action.shortcuts():
                continue
            fields = [action.text().rstrip('…'), shortcut_text(action), menu.title()]
            if matches(fields):
                item = QtWidgets.QTreeWidgetItem(self.results, fields)
                item.setData(0, QtCore.Qt.UserRole, index)
                item.setToolTip(0, fields[0])
                if not menu.isEnabled() or not action.isEnabled():
                    item.setText(0, fields[0] + '（不可用）')
        for fields in self.local_shortcuts:
            if matches(fields):
                QtWidgets.QTreeWidgetItem(self.results, fields)
        self.results.setCurrentItem(self.results.topLevelItem(0))
        self.update_selection()

    def selected_action(self):
        item = self.results.currentItem()
        if item is not None and item.data(0, QtCore.Qt.UserRole) is not None:
            menu, action = self.commands[item.data(0, QtCore.Qt.UserRole)]
            if menu.isEnabled() and action.isEnabled() and self.parent().menuBar().isEnabled():
                return action

    def update_selection(self):
        available = self.selected_action() is not None
        self.run.setEnabled(available)
        item = self.results.currentItem()
        if item is None:
            self.hint.setText('没有匹配的快捷工具，换一个关键词试试。')
        elif item.data(0, QtCore.Qt.UserRole) is None:
            self.hint.setText(f'在{item.text(2)}中使用 {item.text(1)} {item.text(0)}。')
        elif not available:
            self.hint.setText(f'{item.text(0)}，请检查数据、选区或编辑记录。')
        else:
            self.hint.setText(f'{item.text(0)}　↑ ↓ 选择，Enter 执行，Esc 关闭。')

    def eventFilter(self, obj, event):
        if event.type() == QtCore.QEvent.KeyPress and obj in (self.search, self.results):
            if event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
                self.accept()
                return True
            if obj is self.search and event.key() in (QtCore.Qt.Key_Up, QtCore.Qt.Key_Down):
                row = self.results.indexOfTopLevelItem(self.results.currentItem())
                row += 1 if event.key() == QtCore.Qt.Key_Down else -1
                if 0 <= row < self.results.topLevelItemCount():
                    self.results.setCurrentItem(self.results.topLevelItem(row))
                return True
        return super().eventFilter(obj, event)

    def accept(self):
        if self.selected_action() is not None:
            super().accept()


def show_shortcuts(host):
    """关闭选择器后触发原菜单操作，避免叠加两个模态窗口。"""
    dialog = ShortcutDialog(host)
    selected = dialog.selected_action() if dialog.exec_() == QtWidgets.QDialog.Accepted else None
    dialog.deleteLater()
    if selected is not None:
        selected.trigger()
