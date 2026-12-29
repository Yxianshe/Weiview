# -*- coding: utf-8 -*-
"""维观主页。操作交给主窗口，历史只读复用图像库的预览模型。

Landing page with shared, read-only recent previews and live host actions.
"""

from PyQt5 import QtCore, QtWidgets

from weiview.app.identity import app_icon
from weiview.app.theme import TOKENS, theme_events
from weiview.app.widgets import icon


class StartCard(QtWidgets.QPushButton):
    """整块可点击的主入口，标题、副标题和图标只作展示。"""

    def __init__(self, title, description, glyph, callback, *, primary=False):
        super().__init__()
        self.setObjectName('StartCard')
        self.setProperty('primary', primary)
        self.setAccessibleName(title)
        self.setAccessibleDescription(description)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.setAutoDefault(False)
        self.clicked.connect(lambda: callback())
        layout = QtWidgets.QHBoxLayout(self)
        layout.setContentsMargins(18, 12, 18, 12)
        layout.setSpacing(14)
        self.glyph = glyph
        self.mark = QtWidgets.QLabel()
        layout.addWidget(self.mark)
        labels = QtWidgets.QVBoxLayout()
        labels.setSpacing(3)
        heading = QtWidgets.QLabel(title)
        heading.setObjectName('StartHeading')
        labels.addWidget(heading)
        hint = QtWidgets.QLabel(description)
        hint.setObjectName('StartHint')
        labels.addWidget(hint)
        layout.addLayout(labels, 1)
        for label in self.findChildren(QtWidgets.QLabel):
            label.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)

    def refresh_icon(self):
        role = 'on_accent' if self.property('primary') else 'accent'
        self.mark.setPixmap(icon(self.glyph, role=role).pixmap(32, 32))


class WelcomePage(QtWidgets.QWidget):
    def __init__(self, *, on_open, on_folder, on_project, on_sample, on_help,
                 gallery, shortcuts, library, parent=None):
        super().__init__(parent)
        self.setObjectName('WelcomePage')
        self.setAccessibleName('维观主页')
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self._scroll = QtWidgets.QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        root.addWidget(self._scroll)

        body = QtWidgets.QWidget()
        body.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        surround = QtWidgets.QHBoxLayout(body)
        surround.setContentsMargins(24, 20, 24, 18)
        content = QtWidgets.QWidget()
        content.setMaximumWidth(1080)
        content.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        surround.addWidget(content)
        layout = QtWidgets.QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(18)
        layout.addStretch(1)

        brand = QtWidgets.QHBoxLayout()
        brand.setSpacing(20)
        brand.addStretch()
        self.mark = QtWidgets.QLabel()
        self.mark.setPixmap(app_icon().pixmap(102, 102))
        brand.addWidget(self.mark)
        words = QtWidgets.QVBoxLayout()
        words.setSpacing(3)
        title = QtWidgets.QLabel('维观 · Weiview')
        title.setObjectName('WelcomeTitle')
        words.addWidget(title)
        subtitle = QtWidgets.QLabel('科研显微与定量成像工作站')
        subtitle.setObjectName('WelcomeSubtitle')
        words.addWidget(subtitle)
        brand.addLayout(words)
        brand.addStretch()
        layout.addLayout(brand)
        self.capabilities = QtWidgets.QLabel('多维图像处理　 │ 　定量分析测量　 │ 　三维可视化　 │ 　批量与工程管理')
        self.capabilities.setObjectName('Capabilities')
        self.capabilities.setAlignment(QtCore.Qt.AlignCenter)
        layout.addWidget(self.capabilities)

        self.open_button = StartCard('打开图像', '导入显微图像或图像序列', 'folder-open', on_open, primary=True)
        self.project_button = StartCard('打开工程', '载入已保存的分析工程', 'layers', on_project)
        self.gallery_button = StartCard('科研画廊', '浏览科研图例与分析案例', 'palette', gallery.trigger)
        self._cards = (self.open_button, self.project_button, self.gallery_button)
        self._action_grid = QtWidgets.QGridLayout()
        self._action_grid.setSpacing(16)
        layout.addLayout(self._action_grid)

        self.recent_panel = QtWidgets.QWidget()
        self.recent_panel.hide()
        layout.addWidget(self.recent_panel)
        self.library_button = self._button('图像库', 'library-images', library.trigger)
        self.folder_button = self._button('导入切片文件夹', 'folder-stack', on_folder)
        self.sample_button = self._button('加载快速示例', 'play', on_sample)
        self.help_button = self._button('操作指南  F1', 'circle-help', on_help)
        self.shortcuts_button = self._button('快捷工具  ' + shortcuts.shortcut().toString(),
                                              'settings-2', shortcuts.trigger)
        self.more_button = self._button('更多', 'arrow-right', library.trigger)
        self.more_button.setAccessibleName('在图像库查看全部最近记录')
        self._tools = (self.library_button, self.folder_button, self.sample_button,
                       self.help_button, self.shortcuts_button)
        layout.addStretch(1)
        footer = QtWidgets.QFrame()
        footer.setObjectName('WelcomeFooter')
        self._tool_grid = QtWidgets.QGridLayout(footer)
        self._tool_grid.setContentsMargins(8, 10, 8, 0)
        self._tool_grid.setSpacing(5)
        layout.addWidget(footer)
        self._narrow = None
        self._apply_theme()
        theme_events().changed.connect(self._apply_theme)
        self._scroll.setWidget(body)
        self._scroll.viewport().installEventFilter(self)
        self._reflow(self._scroll.viewport().width())

    @staticmethod
    def _button(text, glyph, callback):
        button = QtWidgets.QPushButton(icon(glyph), text)
        button.setProperty('homeLink', True)
        button.setAutoDefault(False)
        button.setCursor(QtCore.Qt.PointingHandCursor)
        button.clicked.connect(lambda: callback())
        return button

    def _apply_theme(self):
        """使用当前界面主题，不调整科学图像的颜色。"""
        t = TOKENS
        self.setStyleSheet(f"""
            QLabel#WelcomeTitle {{font-size:32pt;font-weight:700;}}
            QLabel#WelcomeSubtitle {{font-size:15pt;letter-spacing:2px;color:{t['muted']};}}
            QLabel#Capabilities {{font-size:11pt;color:{t['muted']};padding-bottom:6px;}}
            QPushButton#StartCard {{background:{t['panel']};border-radius:8px;padding:0;min-height:82px;}}
            QPushButton#StartCard:hover {{background:{t['hover']};border-color:{t['accent']};}}
            QPushButton#StartCard[primary="true"] {{background:{t['accent']};border-color:{t['accent']};}}
            QPushButton#StartCard[primary="true"]:hover {{background:{t['accent_hover']};}}
            QPushButton#StartCard:focus {{border:2px solid {t['text']};}}
            QLabel#StartHeading {{font-size:13pt;font-weight:600;}}
            QLabel#StartHint {{font-size:10pt;color:{t['muted']};}}
            QPushButton#StartCard[primary="true"] QLabel {{color:{t['on_accent']};}}
            QFrame#WelcomeFooter {{border-top:1px solid {t['border_high']};}}
            QPushButton[homeLink="true"] {{background:transparent;border:1px solid transparent;padding:0 6px;}}
            QPushButton[homeLink="true"]:hover {{background:{t['hover']};}}
            QPushButton[homeLink="true"]:focus {{border-color:{t['accent']};}}
            QListView#HomeRecents {{background:transparent;border:0;}}
            QListView#HomeRecents::item {{margin:5px;border-radius:6px;background:{t['panel']};border:1px solid {t['border']};}}
            QListView#HomeRecents::item:hover {{border-color:{t['accent_hover']};}}
            QListView#HomeRecents::item:selected {{background:{t['accent_soft']};border-color:{t['accent']};}}
        """)
        for card in self._cards:
            card.refresh_icon()

    def bind_recents(self, browser):
        """主页保留单独的选区和显示上限，图像库搜索不影响最近记录。"""
        from weiview.library.arena_views import LibraryDelegate

        layout = QtWidgets.QVBoxLayout(self.recent_panel)
        layout.setContentsMargins(0, 0, 0, 0)
        header = QtWidgets.QHBoxLayout()
        self.recent_heading = QtWidgets.QLabel()
        self.recent_heading.setProperty('cardTitle', True)
        header.addWidget(self.recent_heading)
        self.recent_hint = QtWidgets.QLabel('双击或按 Enter 继续')
        self.recent_hint.setProperty('muted', True)
        self.recent_hint.setWordWrap(True)
        header.addWidget(self.recent_hint, 1)
        header.addWidget(self.more_button)
        layout.addLayout(header)
        view = self.recents = QtWidgets.QListView()
        view.setObjectName('HomeRecents')
        view.setAccessibleName('最近打开')
        view.setViewMode(view.IconMode)
        view.setMovement(view.Static)
        view.setWrapping(True)
        view.setResizeMode(view.Adjust)
        view.setUniformItemSizes(True)
        view.setFrameShape(view.NoFrame)
        view.setMinimumWidth(0)
        view.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        view.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        view.setItemDelegate(LibraryDelegate(view, recent=True))
        model = browser.recent_list.model()
        view.setModel(model)
        layout.addWidget(view)

        def resume(index):
            error = browser.open_history_row(index.row())
            self.recent_hint.setText(error or '双击或按 Enter 继续')

        view.activated.connect(resume)
        model.modelReset.connect(self._sync_recents)
        model.rowsInserted.connect(self._sync_recents)
        model.rowsRemoved.connect(self._sync_recents)
        view.viewport().installEventFilter(self)
        self._sync_recents()
        self.setTabOrder(self.gallery_button, view)
        self.setTabOrder(view, self.more_button)
        self.setTabOrder(self.more_button, self.library_button)

    @QtCore.pyqtSlot()
    def _sync_recents(self):
        count = self.recents.model().rowCount()
        self.recent_panel.setVisible(count > 0)
        self.recent_heading.setText(f'最近打开 · {count} 项')
        self._fit_recents()

    def _fit_recents(self):
        """按可用宽度排至多两行，所有记录仍可从图像库打开。"""
        view = self.recents
        width = max(1, view.viewport().width())
        columns = min(4, max(1, width // 182))
        count = view.model().rowCount()
        for row in range(count):
            view.setRowHidden(row, row >= columns * 2)
        height = min(186, max(124, (self.height() - 408) // 2))
        # QListView 在恰好填满右边界时会提前换行。
        size = QtCore.QSize(max(1, (width - 1) // columns), height)
        if view.gridSize() != size:
            view.setGridSize(size)
        view.setFixedHeight(height * min(2, (count + columns - 1) // columns))

    def _reflow(self, width):
        narrow = width < 810
        self.mark.setVisible(width >= 500)
        if narrow == self._narrow:
            return
        self._narrow = narrow
        self.capabilities.setVisible(not narrow)
        for grid, buttons, columns in (
            (self._action_grid, self._cards, 1 if narrow else 3),
            (self._tool_grid, self._tools, 2 if narrow else 5),
        ):
            for button in buttons:
                grid.removeWidget(button)
            for column in range(5):
                grid.setColumnStretch(column, int(column < columns))
            for index, button in enumerate(buttons):
                grid.addWidget(button, index // columns, index % columns)

    def eventFilter(self, obj, event):
        if event.type() == QtCore.QEvent.Resize:
            if obj is self._scroll.viewport():
                self._reflow(event.size().width())
                if hasattr(self, 'recents'):
                    self._fit_recents()
            elif hasattr(self, 'recents') and obj is self.recents.viewport():
                self._fit_recents()
        return super().eventFilter(obj, event)
