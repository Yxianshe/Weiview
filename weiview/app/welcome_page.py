"""Branded entry page; the host owns all data actions and navigation."""
from PyQt5 import QtCore, QtWidgets

from weiview.app.identity import app_icon
from weiview.app.widgets import icon, note


class WelcomePage(QtWidgets.QWidget):
    def __init__(self, *, on_open, on_folder, on_project, on_sample, on_help,
                 gallery, shortcuts, library, parent=None):
        super().__init__(parent)
        self.setObjectName('WelcomePage')
        self.setAccessibleName('维观主页')
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        self._scroll = QtWidgets.QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        root.addWidget(self._scroll)

        body = QtWidgets.QWidget()
        body.setSizePolicy(QtWidgets.QSizePolicy.Ignored,
                           QtWidgets.QSizePolicy.Preferred)
        surround = QtWidgets.QHBoxLayout(body)
        surround.setContentsMargins(24, 24, 24, 24)
        content = QtWidgets.QWidget()
        content.setMaximumWidth(1080)
        content.setMinimumWidth(0)
        surround.addWidget(content, 1, QtCore.Qt.AlignTop)
        layout = QtWidgets.QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(18)

        hero = QtWidgets.QFrame()
        hero.setObjectName('WelcomeHero')
        hero_layout = QtWidgets.QVBoxLayout(hero)
        hero_layout.setContentsMargins(24, 24, 24, 24)
        hero_layout.setSpacing(12)
        brand = QtWidgets.QHBoxLayout()
        brand.setSpacing(14)
        mark = QtWidgets.QLabel()
        mark.setPixmap(app_icon().pixmap(64, 64))
        mark.setFixedSize(64, 64)
        brand.addWidget(mark)
        eyebrow = self._text('科研图像与三维分析工作站', muted=True)
        eyebrow.setProperty('eyebrow', True)
        brand.addWidget(eyebrow, 1)
        hero_layout.addLayout(brand)
        title = self._text('维观 · Weiview')
        title.setObjectName('WelcomeTitle')
        hero_layout.addWidget(title)
        subtitle = self._text('查看显微切片和三维结构，配对 FLIM 强度与寿命，测量并导出分析结果。', muted=True)
        subtitle.setProperty('pageSubtitle', True)
        hero_layout.addWidget(subtitle)

        self.open_button = self._button('打开图像或体数据', 'folder-open', on_open, primary=True)
        self.folder_button = self._button('导入切片文件夹', 'layers', on_folder)
        self.project_button = self._button('打开工程', 'layers', on_project)
        self.sample_button = self._button('加载快速示例', 'play', on_sample)
        self.library_button = self._button('图像库与最近打开', 'layout-grid', library.trigger)
        self.gallery_button = self._button('科研画廊', 'palette', gallery.trigger)
        self._actions = (self.open_button, self.folder_button, self.project_button,
                         self.library_button, self.sample_button, self.gallery_button)
        self._action_grid = QtWidgets.QGridLayout()
        self._action_grid.setSpacing(10)
        hero_layout.addLayout(self._action_grid)
        formats = self._text('支持 TIFF / OME-TIFF · NPY / NPZ · IMS', muted=True)
        formats.setProperty('small', True)
        hero_layout.addWidget(formats)
        layout.addWidget(hero)
        self.recent_panel = QtWidgets.QWidget()
        self.recent_panel.hide()
        layout.addWidget(self.recent_panel)

        self._steps = []
        self._step_grid = QtWidgets.QGridLayout()
        self._step_grid.setSpacing(12)
        for number, heading, description in (
            ('01', '观察与选区', 'Ctrl+2 查看切片，Ctrl+Shift+R 框选区域。'),
            ('02', '处理与重建', 'Ctrl+Alt+P 打开图像处理。在三维工作区创建并编辑对象。'),
            ('03', '统计与导出', 'Ctrl+4 查看对象统计。Ctrl+Shift+E 导出当前视图和标定信息。'),
        ):
            card = QtWidgets.QFrame()
            card.setObjectName('WelcomeStep')
            card_layout = QtWidgets.QVBoxLayout(card)
            card_layout.setContentsMargins(18, 18, 18, 18)
            card_layout.setSpacing(8)
            step = self._text(number)
            step.setProperty('stepNumber', True)
            card_layout.addWidget(step)
            label = self._text(heading)
            label.setProperty('cardTitle', True)
            card_layout.addWidget(label)
            card_layout.addWidget(self._text(description, muted=True))
            card_layout.addStretch()
            self._steps.append(card)
        layout.addLayout(self._step_grid)

        footer = QtWidgets.QHBoxLayout()
        self.help_button = self._button('操作指南', 'circle-help', on_help,
                                        welcome_action=False)
        footer.addWidget(self.help_button)
        self.shortcuts_button = self._button('快捷工具  ' + shortcuts.shortcut().toString(),
                                             'settings-2', shortcuts.trigger, welcome_action=False)
        footer.addWidget(self.shortcuts_button)
        footer.addStretch()
        layout.addLayout(footer)
        self._narrow = None
        self._reflow(self._scroll.viewport().width())
        self._scroll.setWidget(body)
        self._scroll.viewport().installEventFilter(self)
        for first, second in zip(self._actions, (*self._actions[1:], self.help_button)):
            QtWidgets.QWidget.setTabOrder(first, second)

    def bind_recents(self, browser):
        """Share cached thumbnails, keeping search and selection local to each view."""
        from weiview.library.arena_views import LibraryDelegate

        layout = QtWidgets.QVBoxLayout(self.recent_panel)
        layout.setContentsMargins(0, 0, 0, 0)
        title = self._text('最近打开 · 双击或按 Enter 继续')
        layout.addWidget(title)
        view = self.recents = QtWidgets.QListView()
        view.setAccessibleName('最近打开')
        view.setViewMode(view.IconMode)
        view.setMovement(view.Static)
        view.setWrapping(False)
        view.setResizeMode(view.Adjust)
        view.setUniformItemSizes(True)
        view.setGridSize(QtCore.QSize(176, 136))
        view.setFixedHeight(156)
        view.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        view.setHorizontalScrollMode(view.ScrollPerPixel)
        view.setStyleSheet(browser.recent_list.styleSheet())
        view.setItemDelegate(LibraryDelegate(view, recent=True))
        model = browser.recent_list.model()
        view.setModel(model)
        layout.addWidget(view)

        def resume(index):
            title.setText(browser.open_history_row(index.row()) or '最近打开 · 双击或按 Enter 继续')

        view.activated.connect(resume)
        model.modelReset.connect(self._sync_recents)
        model.rowsInserted.connect(self._sync_recents)
        model.rowsRemoved.connect(self._sync_recents)
        self._sync_recents()

    @QtCore.pyqtSlot()
    def _sync_recents(self):
        # The library may outlive the page when a window closes.
        self.recent_panel.setVisible(self.recents.model().rowCount() > 0)

    @staticmethod
    def _text(text, *, muted=False):
        label = note(text) if muted else QtWidgets.QLabel(text)
        label.setWordWrap(True)
        policy = label.sizePolicy()
        policy.setHorizontalPolicy(QtWidgets.QSizePolicy.Ignored)
        label.setSizePolicy(policy)
        return label

    @staticmethod
    def _button(text, glyph, callback, *, primary=False, welcome_action=True):
        button = QtWidgets.QPushButton(icon(glyph, role='on_accent' if primary else 'text'),
                                       text)
        button.setAccessibleName(text)
        button.setToolTip(text)
        button.setFocusPolicy(QtCore.Qt.StrongFocus)
        button.setAutoDefault(False)
        if welcome_action:
            button.setProperty('welcomeAction', True)
            button.setMinimumHeight(44 if primary else 36)
        if primary:
            button.setProperty('role', 'primary')
        button.clicked.connect(lambda checked=False: callback())
        return button

    def _reflow(self, width):
        narrow = width < 700
        if narrow == self._narrow:
            return
        self._narrow = narrow
        for grid, widgets, columns in (
            (self._action_grid, self._actions, 1 if narrow else 3),
            (self._step_grid, self._steps, 1 if narrow else 3),
        ):
            for widget in widgets:
                grid.removeWidget(widget)
            for column in range(3):
                grid.setColumnStretch(column, 0)
            for index, widget in enumerate(widgets):
                grid.addWidget(widget, index // columns, index % columns)
            for column in range(columns):
                grid.setColumnStretch(column, 1)

    def eventFilter(self, watched, event):
        if watched is self._scroll.viewport() and event.type() == QtCore.QEvent.Resize:
            self._reflow(event.size().width())
        return super().eventFilter(watched, event)
