"""Host-independent Arena library: background indexing and bounded real previews."""
from collections import OrderedDict
import os
from pathlib import Path
import threading

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
from weiview.data_io.data import same_name_source_parents
from weiview.library.arena_views import (
    DIMENSIONS, RECORD as _RECORD, STATE as _STATE, ROW_HEIGHT, LibraryDelegate,
    file_size, image_dimensions, modified_time,
)


def scan_library(roots, **kwargs):
    # The pure indexer can be deployed independently; importing this component
    # never imports a main window or creates an application/settings instance.
    from weiview.library.arena_index import scan_library as scan
    return scan(roots, **kwargs)


def thumbnail(path, **kwargs):
    from weiview.library.arena_index import thumbnail as preview
    kwargs.setdefault('middle', True)
    return preview(path, **kwargs)


_PATH = QtCore.Qt.UserRole
_CACHE_LIMIT = 96
_GRID = QtCore.QSize(206, 198)
_COMPACT_GRID = QtCore.QSize(164, 132)
_RECENT_GRID = QtCore.QSize(190, 144)
_COMPACT_RECENT = QtCore.QSize(150, 86)


def _folder_label(path, sources):
    name = Path(path).name or path
    return str(Path(sources[path]) / name) if path in sources else name


class _FileItem(QtWidgets.QListWidgetItem):
    """Native sorting follows the scanner's exact order, not display text."""
    def __lt__(self, other):
        return self.order < other.order


class _Completion(QtCore.QObject):
    finished = QtCore.pyqtSignal(int, object, object)


class _Work(QtCore.QRunnable):
    def __init__(self, number, generation, kind, function, args, kwargs, lifetime, key=None):
        super().__init__()
        self.number, self.generation, self.kind = number, generation, kind
        self.function, self.args, self.kwargs = function, args, kwargs
        self.key = key
        self.token = threading.Event()
        self.lifetime = lifetime
        self.signals = _Completion()

    def cancelled(self):
        return self.token.is_set() or self.lifetime.is_set()

    def run(self):
        result, error = None, None
        try:
            if self.cancelled():
                raise InterruptedError()
            result = self.function(*self.args, **self.kwargs, cancel=self.cancelled)
        except Exception as exc:
            # GUI errors need type/message, not failed worker frames retaining
            # a preview's memmap (and Windows input-file handle).
            error = exc.with_traceback(None)
        self.signals.finished.emit(self.number, result, error)


class ArenaBrowser(QtWidgets.QWidget):
    """Directory references, explicit folder creation, selection and previews.

    ``filesChanged`` publishes the entire indexed path list after every accepted
    scan, including an empty result. Search filters only the visible selection.
    A stack request is a folder path for the host's full image-header preflight.
    """
    openRequested = QtCore.pyqtSignal(str)
    openBatchRequested = QtCore.pyqtSignal(list)
    plotRequested = QtCore.pyqtSignal(str)
    recentOpenRequested = QtCore.pyqtSignal(str, object)
    stackRequested = QtCore.pyqtSignal(str)
    filesChanged = QtCore.pyqtSignal(list)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('ArenaBrowser')
        self._roots = []
        self._scan_records = []
        self._records = []
        self._source_labels = {}
        self._items = {}
        self._cache = OrderedDict()
        self._history = None
        self._edited_icons = {}
        self._edited_paths = {}
        self._failed = {}
        self._jobs = {}
        self._number = 0
        self._generation = 0
        self._scan_job = None
        self._closed = False
        self._busy = False
        self._scan_errors = []
        self._scan_failure = ''
        self._lifetime = threading.Event()
        # The destruction connection captures only a token, never a widget.
        self.destroyed.connect(self._lifetime.set)
        self._pool = QtCore.QThreadPool(self)
        self._pool.setMaxThreadCount(3)
        self._pool.setExpiryTimeout(2000)
        self._build_ui()
        self._thumb_timer = QtCore.QTimer(self)
        self._thumb_timer.setSingleShot(True)
        self._thumb_timer.setInterval(25)
        self._thumb_timer.timeout.connect(self._load_visible)
        self._watch_timer = QtCore.QTimer(self)
        self._watch_timer.setInterval(2000)
        self._watch_timer.timeout.connect(self._watch_refresh)
        self._watch_debounce = QtCore.QTimer(self)
        self._watch_debounce.setSingleShot(True)
        self._watch_debounce.setInterval(150)
        self._watch_debounce.timeout.connect(self._watch_scan)
        self._update_actions()

    def _build_ui(self):
        from weiview.app.widgets import icon

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)
        tools = QtWidgets.QHBoxLayout()
        self.folders_button = QtWidgets.QToolButton()
        self.folders_button.setIcon(icon('folder-open'))
        self.folders_button.setAccessibleName('文件夹')
        self.folders_button.setCheckable(True)
        self.folders_button.setChecked(True)
        self.folders_button.setToolTip('显示或折叠文件夹引用列表')
        self.add_button = QtWidgets.QPushButton(icon('plus'), '添加文件夹')
        self.add_button.setToolTip('添加目录引用；不会复制、修改或删除源文件')
        self.refresh_button = QtWidgets.QPushButton('刷新')
        self.recursive_check = QtWidgets.QCheckBox('子目录')
        self.recursive_check.setToolTip('递归索引文件夹，不追随链接目录')
        self.watch_check = QtWidgets.QCheckBox('自动刷新')
        self.watch_check.setToolTip('运行期间定期刷新深层目录；只更新列表，不启动批处理')
        for control in (self.folders_button, self.add_button, self.refresh_button,
                        self.recursive_check, self.watch_check):
            tools.addWidget(control)
        tools.addStretch()
        self.plot_button = QtWidgets.QPushButton(icon('chart-scatter'), '新建图表')
        self.plot_button.setToolTip('选择一个已分析的维观工程，在 Vantage 中绘制多维统计图')
        tools.addWidget(self.plot_button)
        layout.addLayout(tools)

        self.splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        self.splitter.setChildrenCollapsible(True)
        self.splitter.setHandleWidth(5)
        self.folder_panel = QtWidgets.QWidget()
        self.folder_panel.setObjectName('LibraryFolders')
        self.folder_panel.setMinimumWidth(0)
        folders = QtWidgets.QVBoxLayout(self.folder_panel)
        folders.setContentsMargins(8, 6, 8, 8)
        folders.setSpacing(5)
        self.folder_heading = QtWidgets.QLabel('文件夹引用')
        self.folder_heading.setProperty('cardTitle', True)
        folders.addWidget(self.folder_heading)
        self.folder_list = QtWidgets.QListWidget()
        self.folder_list.setObjectName('arenaFolders')
        self.folder_list.setMinimumSize(0, 0)
        self.folder_list.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Expanding)
        self.folder_list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.folder_list.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.folder_list.setTextElideMode(QtCore.Qt.ElideMiddle)
        self.folder_list.setAccessibleName('Arena 文件夹引用')
        self.folder_list.setStyleSheet(
            'QListWidget::item {border:1px solid transparent;}'
            'QListWidget::item:selected {background:palette(highlight);border-color:palette(link);}')
        folders.addWidget(self.folder_list, 1)
        self.new_folder_button = QtWidgets.QPushButton('新建文件夹…')
        self.new_folder_button.setToolTip('在选定目录下创建实际文件夹；未选定时先选择上级目录')
        folders.addWidget(self.new_folder_button)
        self.remove_button = QtWidgets.QPushButton('移除引用')
        self.remove_button.setToolTip('仅从本列表移除，不删除磁盘内容')
        folders.addWidget(self.remove_button)
        self.splitter.addWidget(self.folder_panel)

        content = QtWidgets.QWidget()
        content.setMinimumSize(0, 0)
        body = QtWidgets.QVBoxLayout(content)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(5)
        self.search_edit = QtWidgets.QLineEdit()
        self.search_edit.setPlaceholderText('搜索名称或相对路径…')
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.setAccessibleName('搜索 Arena 文件')
        search_bar = QtWidgets.QHBoxLayout()
        self.select_all = QtWidgets.QCheckBox('全选')
        self.select_all.setToolTip('仅选择当前搜索结果，批量打开仍使用原始文件顺序')
        search_bar.addWidget(self.select_all)
        search_bar.addWidget(self.search_edit, 1)
        self.sort_combo = QtWidgets.QComboBox()
        self.sort_combo.setAccessibleName('文件排序')
        self.sort_combo.setToolTip('切换浏览顺序，不改变堆栈或批量打开顺序')
        self.sort_combo.addItem('文件名', '')
        self.sort_combo.addItem('最近修改', 'mtime_ns')
        self.sort_combo.addItem('大小降序', 'size')
        search_bar.addWidget(self.sort_combo)
        self.tile_scale = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.tile_scale.setRange(0, 4)
        self.tile_scale.setValue(2)
        self.tile_scale.setAccessibleName('缩略图大小')
        self.tile_scale.setToolTip('调节网格缩略图大小')
        self.tile_scale.setFixedWidth(82)
        search_bar.addWidget(self.tile_scale)
        self.view_group = QtWidgets.QButtonGroup(self)
        self.grid_button = QtWidgets.QToolButton()
        self.detail_button = QtWidgets.QToolButton()
        for button, glyph, title in ((self.grid_button, 'layout-grid', '网格'),
                                     (self.detail_button, 'table', '列表')):
            button.setText(title)
            button.setIcon(icon(glyph))
            button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
            button.setCheckable(True)
            self.view_group.addButton(button)
            search_bar.addWidget(button)
        self.grid_button.setToolTip('网格视图，浏览缩略图和图像尺寸')
        self.detail_button.setToolTip('详细列表，查看文件大小、修改时间和图像尺寸')
        self.grid_button.setChecked(True)
        body.addLayout(search_bar)
        self.recent_label = QtWidgets.QToolButton()
        self.recent_label.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        self.recent_label.setCheckable(True)
        self.recent_label.setChecked(True)
        self.recent_label.setArrowType(QtCore.Qt.DownArrow)
        self.recent_label.setToolTip('展开或收起最近打开的来源和最后编辑预览')
        self.recent_label.hide()
        self.recent_list = QtWidgets.QListWidget()
        self.recent_list.setObjectName('arenaRecent')
        self.recent_list.setAccessibleName('最近打开的源图像、序列、文件夹与工程')
        self.recent_list.setViewMode(QtWidgets.QListView.IconMode)
        self.recent_list.setMovement(QtWidgets.QListView.Static)
        self.recent_list.setResizeMode(QtWidgets.QListView.Adjust)
        self.recent_list.setWrapping(False)
        self.recent_list.setUniformItemSizes(True)
        self.recent_list.setIconSize(QtCore.QSize(132, 94))
        self.recent_list.setGridSize(_RECENT_GRID)
        self.recent_list.setFixedHeight(_RECENT_GRID.height() + 18)
        self.recent_list.setMinimumWidth(0)
        self.recent_list.setTextElideMode(QtCore.Qt.ElideMiddle)
        self.recent_list.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.recent_list.setHorizontalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        self.recent_list.installEventFilter(self)
        self.recent_list.hide()
        self.file_list = QtWidgets.QListWidget()
        self.file_list.setObjectName('arenaFiles')
        self.file_list.setMinimumSize(0, 0)
        self.file_list.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Expanding)
        self.file_list.setViewMode(QtWidgets.QListView.IconMode)
        self.file_list.setMovement(QtWidgets.QListView.Static)
        self.file_list.setResizeMode(QtWidgets.QListView.Adjust)
        self.file_list.setWrapping(True)
        self.file_list.setUniformItemSizes(True)
        self.file_list.setIconSize(QtCore.QSize(132, 94))
        self.file_list.setGridSize(_GRID)
        self.file_list.setWordWrap(False)
        self.file_list.setTextElideMode(QtCore.Qt.ElideMiddle)
        self.file_list.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.file_list.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.file_list.setVerticalScrollMode(QtWidgets.QAbstractItemView.ScrollPerPixel)
        self.file_list.setAccessibleName('Arena 数据与工程，多选或双击打开')
        self.recent_list.setItemDelegate(LibraryDelegate(self.recent_list, recent=True))
        self.file_list.setItemDelegate(LibraryDelegate(self.file_list))
        # Keep multi-selection visible even in inactive/background windows.
        # Palette roles follow the host theme without importing its owner.
        self.file_list.setStyleSheet(
            'QListWidget::item {margin:3px;padding:4px;border:1px solid palette(mid);border-radius:4px;}'
            'QListWidget::item:hover {background:palette(alternate-base);}'
            'QListWidget::item:selected {background:palette(highlight);border-color:palette(link);}')
        self.recent_list.setStyleSheet(self.file_list.styleSheet())
        self.file_list.installEventFilter(self)
        self.file_list.viewport().installEventFilter(self)
        self.file_view = QtWidgets.QStackedWidget()
        self.file_view.addWidget(self.file_list)
        empty = QtWidgets.QFrame()
        empty.setObjectName('LibraryEmpty')
        empty_layout = QtWidgets.QVBoxLayout(empty)
        empty_layout.setContentsMargins(12, 8, 12, 8)
        empty_layout.addStretch(1)
        self.empty_heading = QtWidgets.QLabel()
        self.empty_heading.setProperty('cardTitle', True)
        self.empty_heading.setAlignment(QtCore.Qt.AlignCenter)
        self.empty_detail = QtWidgets.QLabel()
        self.empty_detail.setAlignment(QtCore.Qt.AlignCenter)
        self.empty_detail.setWordWrap(True)
        self.empty_detail.setProperty('muted', True)
        self.empty_button = QtWidgets.QPushButton()
        self.empty_button.clicked.connect(self._recover_empty)
        empty_layout.addWidget(self.empty_heading)
        empty_layout.addWidget(self.empty_detail)
        empty_layout.addWidget(self.empty_button, 0, QtCore.Qt.AlignHCenter)
        empty_layout.addStretch(1)
        self.file_view.addWidget(empty)
        self.empty_page = empty
        body.addWidget(self.file_view, 1)
        body.addWidget(self.recent_label, 0, QtCore.Qt.AlignLeft)
        body.addWidget(self.recent_list)
        self.splitter.addWidget(content)
        self.splitter.setCollapsible(1, False)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([214, 550])
        layout.addWidget(self.splitter, 1)

        actions = QtWidgets.QHBoxLayout()
        self.open_button = QtWidgets.QPushButton('打开选中')
        self.open_button.setProperty('role', 'primary')
        self.open_button.setToolTip('打开当前选中文件；双击或 Enter 同样可打开')
        self.stack_button = QtWidgets.QPushButton('文件夹导入堆栈')
        self.stack_button.setToolTip('从选中的文件夹或图像所在文件夹导入堆栈')
        self.status_label = QtWidgets.QLabel('添加文件夹以浏览数据和工程。')
        self.status_label.setWordWrap(True)
        self.status_label.setTextFormat(QtCore.Qt.PlainText)
        self.status_label.setMinimumWidth(0)
        self.status_label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        actions.addWidget(self.status_label, 1)
        actions.addWidget(self.stack_button)
        actions.addWidget(self.open_button)
        layout.addLayout(actions)
        self.add_button.clicked.connect(self._choose_folder)
        self.new_folder_button.clicked.connect(self._new_folder)
        self.remove_button.clicked.connect(self._remove_folders)
        self.refresh_button.clicked.connect(self.refresh)
        self.recursive_check.toggled.connect(self.refresh)
        self.watch_check.toggled.connect(self._set_watch)
        self.search_edit.textChanged.connect(self._filter)
        self.select_all.clicked.connect(self._select_visible)
        self.sort_combo.currentIndexChanged.connect(self._sort_files)
        self.tile_scale.valueChanged.connect(self._resize_tiles)
        self.detail_button.toggled.connect(self._set_detailed)
        self.recent_label.toggled.connect(self._toggle_history)
        self.folder_list.itemSelectionChanged.connect(self._folder_selection_changed)
        self.folder_list.itemClicked.connect(self._folder_selection_changed)
        self.file_list.itemSelectionChanged.connect(self._selection_changed)
        self.file_list.itemDoubleClicked.connect(self._open_item)
        self.recent_list.itemSelectionChanged.connect(self._recent_selection_changed)
        self.recent_list.itemDoubleClicked.connect(self._open_recent)
        self.open_button.clicked.connect(self._open_selected)
        self.plot_button.clicked.connect(self._request_plot)
        self.stack_button.clicked.connect(self._request_stack)
        self.folders_button.toggled.connect(self.folder_panel.setVisible)
        self.splitter.splitterMoved.connect(self._queue_thumbnails)
        self.file_list.verticalScrollBar().valueChanged.connect(self._queue_thumbnails)
        self._summary()

    def _select_visible(self, checked):
        if checked:
            self.file_list.selectAll()
        else:
            self.file_list.clearSelection()

    def _sort_files(self):
        self._apply_scan(dict(files=self._scan_records, errors=self._scan_errors))

    def _resize_tiles(self):
        if self.file_list.viewMode() == QtWidgets.QListView.IconMode:
            grid = _COMPACT_GRID if self.height() < 490 else _GRID
            delta = (10 if grid == _COMPACT_GRID else 20) * (self.tile_scale.value() - 2)
            self.file_list.setGridSize(grid + QtCore.QSize(delta, delta))
            self._queue_thumbnails()

    def _set_detailed(self, detailed):
        """复用同一模型及选区，切换后让当前文件留在视野内。"""
        view = self.file_list
        current = view.currentItem()
        view.setViewMode(view.ListMode if detailed else view.IconMode)
        view.setFlow(view.TopToBottom if detailed else view.LeftToRight)
        view.setWrapping(not detailed)
        view.setMovement(view.Static)
        self.tile_scale.setEnabled(not detailed)
        if detailed:
            view.setGridSize(QtCore.QSize())
        else:
            self._resize_tiles()
        view.doItemsLayout()
        if current is not None and not current.isHidden():
            view.scrollToItem(current)
        self._queue_thumbnails()

    def _toggle_history(self, expanded):
        self.recent_label.setArrowType(QtCore.Qt.DownArrow if expanded else QtCore.Qt.RightArrow)
        if not expanded:
            self.recent_list.clearSelection()
        self.recent_list.setVisible(expanded and not self.recent_label.isHidden())

    def _choose_folder(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, '添加图像库文件夹')
        if path:
            self.add_folder(path)

    def _new_folder(self):
        if self._closed:
            return
        selected = self.folder_list.selectedItems()
        parent = selected[0].data(_PATH) if len(selected) == 1 else QtWidgets.QFileDialog.getExistingDirectory(
            self, '选择新文件夹的上级目录')
        if not parent:
            return
        from weiview.library.arena_folder_dialog import NewFolderDialog
        dialog = NewFolderDialog(parent, self)
        if dialog.exec_() == QtWidgets.QDialog.Accepted and dialog.created_path is not None:
            self.add_folder(dialog.created_path)
        dialog.deleteLater()

    def add_folder(self, path):
        """Add a read-only reference and immediately start an asynchronous scan."""
        if self._closed:
            return
        folder = str(Path(path).expanduser().resolve())
        if folder not in self._roots:
            self._roots.append(folder)
            self._sync_roots()
        with QtCore.QSignalBlocker(self.folder_list):
            self.folder_list.setCurrentRow(self._roots.index(folder), QtCore.QItemSelectionModel.ClearAndSelect)
        self._folder_selection_changed()
        self.refresh()

    def _sync_roots(self):
        from weiview.app.widgets import icon

        self.folder_heading.setText(f'文件夹引用 · {len(self._roots)}')
        sources = same_name_source_parents((Path(root).name, root) for root in self._roots)
        with QtCore.QSignalBlocker(self.folder_list):
            self.folder_list.clear()
            for root in self._roots:
                item = QtWidgets.QListWidgetItem(icon('folder-open'), _folder_label(root, sources))
                item.setData(_PATH, root)
                item.setToolTip(root)
                self.folder_list.addItem(item)
            if self.folder_list.count():
                self.folder_list.setCurrentRow(0)
        self._update_actions()

    def _folder_selection_changed(self):
        if self.folder_list.selectedItems():
            self.file_list.clearSelection()
            self.recent_list.clearSelection()
        self._update_actions()

    def _remove_folders(self):
        removed = {item.data(_PATH) for item in self.folder_list.selectedItems()}
        self._roots = [root for root in self._roots if root not in removed]
        self._sync_roots()
        self.refresh()

    def get_config(self):
        """Return plain values for the host's own QSettings storage."""
        config = dict(roots=list(self._roots), recursive=self.recursive_check.isChecked(),
                      watch=self.watch_check.isChecked())
        if self.detail_button.isChecked():
            config['view'] = 'details'
        if self.sort_combo.currentIndex():
            config['sort'] = self.sort_combo.currentData()
        if self.tile_scale.value() != 2:
            config['tile_scale'] = self.tile_scale.value()
        if not self.recent_label.isChecked():
            config['history_collapsed'] = True
        return config

    def set_history_store(self, settings, *, max_entries=24):
        """Attach the host's QSettings; restore recents without scanning sources."""
        if self._closed:
            return
        from weiview.library.arena_history import ArenaHistory
        self._history = ArenaHistory(settings, max_entries=max_entries)
        self._sync_history()

    def remember_opened(self, path, display_metadata=None, rgb=None, *, series_key=''):
        """Record a successful host open and optional edited RGB display snapshot."""
        if self._closed or self._history is None:
            return False
        result = self._history.remember_opened(path, display_metadata, rgb, series_key=series_key)
        self._sync_history()
        return result

    def update_preview(self, path, rgb, display_metadata=None, *, series_key=''):
        """Replace an opened series' preview; never creates/reorders a recent."""
        if self._closed or self._history is None:
            return False
        result = self._history.update_preview(path, rgb, display_metadata, series_key=series_key)
        if result:
            self._sync_history()
        return result

    def _sync_history(self):
        from weiview.app.widgets import icon as source_icon
        from weiview.library.arena_history import FLIM_TIME_FOLDER_LABEL, arena_preview_image, flim_time_value_source
        current = self.recent_list.currentItem()
        selected = current.data(_RECORD) if current else None
        was_selected = current.isSelected() if current else False
        position = self.recent_list.horizontalScrollBar().value()
        previous = self._edited_icons
        previous_paths = self._edited_paths
        edited, versions, originals = {}, {}, {}
        sources = same_name_source_parents((Path(entry['path']).name, entry['path']) for entry in self._history.entries)
        entries = [(entry, flim_time_value_source(entry)) for entry in self._history.entries]
        lifetime_sources = same_name_source_parents((Path(path).name, path) for _, path in entries if path)
        with QtCore.QSignalBlocker(self.recent_list):
            self.recent_list.clear()
            for entry, lifetime in entries:
                path = entry['path']
                if lifetime:
                    lifetime_label = lifetime_sources.get(lifetime) or Path(lifetime).name or lifetime
                    name = f'强度 · {_folder_label(path, sources)}\n寿命 · {lifetime_label}'
                    tip = f'{FLIM_TIME_FOLDER_LABEL}\n强度：{path}\n寿命：{lifetime}'
                    icon_name = 'palette'
                else:
                    name = Path(path).name or path
                    series = entry['series_key']
                    if entry['display_metadata'].get('scalar_display'):
                        source_type, icon_name = 'FLIM 配对', 'palette'
                    elif series in ('TIFF 序列', '场景叠加'):
                        source_type, icon_name = series, 'layers'
                    else:
                        source_type, icon_name = {
                            'project': ('维观工程', 'folder-open'),
                            'folder': ('图像文件夹', 'folder-open'),
                        }.get(entry['kind'], ('图像体积', 'box'))
                    tip = f'{source_type}\n{path}'
                    if series:
                        label = '序列 ' + str(int(series) + 1) if series.isdecimal() else series
                        name += ' · ' + label
                        tip += '\n' + label
                    if path in sources:
                        name += '\n' + sources[path]
                item = QtWidgets.QListWidgetItem(name)
                item.setData(_PATH, path)
                item.setData(_RECORD, entry)
                shape = entry['display_metadata'].get('shape')
                if isinstance(shape, list) and len(shape) == 5 and all(type(n) is int for n in shape):
                    item.setData(DIMENSIONS, image_dimensions('TCZYX', shape))
                    tip += '\n' + item.data(DIMENSIONS)
                accessible = Path(path).exists()
                image = arena_preview_image(entry['preview_png'])
                if not image.isNull():
                    icon = QtGui.QIcon(QtGui.QPixmap.fromImage(image))
                    item.setIcon(icon)
                    item.setData(_STATE, 'ready')
                    key = os.path.normcase(path)
                    if key not in versions or entry['updated_ns'] > versions[key]:
                        versions[key] = entry['updated_ns']
                        dimensions = '编辑 · ' + item.data(DIMENSIONS) if item.data(DIMENSIONS) else '编辑预览'
                        series = entry['series_key']
                        description = '最后编辑预览' + (f' · 序列 {series}' if series else '')
                        edited[key] = (icon, description, dimensions)
                        originals[key] = path
                else:
                    item.setIcon(source_icon(icon_name))
                    if accessible:
                        tip += '\n预览不可用，仍可双击打开来源。'
                if not accessible:
                    tip += ('\n原始来源不可访问，可尝试从当前工程恢复。' if lifetime
                            else '\n源不可访问，请检查位置。')
                item.setToolTip(tip)
                self.recent_list.addItem(item)
                if selected and (path, entry['series_key']) == (selected['path'], selected['series_key']):
                    self.recent_list.setCurrentItem(item, QtCore.QItemSelectionModel.NoUpdate)
                    item.setSelected(was_selected)
        self.recent_list.horizontalScrollBar().setValue(position)
        self._edited_icons = edited
        self._edited_paths = originals
        # Only the bounded set of edited source paths needs icon reconciliation.
        # The large scanned list keeps its native items, order and selection.
        for key in previous.keys() | edited.keys():
            item = self._items.get(originals.get(key, previous_paths.get(key, key)))
            if item is not None:
                record = item.data(_RECORD)
                cached = edited.get(key) or self._cache.get(self._key(record))
                if cached:
                    self._set_preview_icon(item, cached)
                else:
                    item.setIcon(QtGui.QIcon())
                    item.setData(_STATE, 'pending')
                    item.setData(DIMENSIONS, None)
                    self._update_file_label(item, record)
                    item.setToolTip(self._record_tip(record))
        self._filter_recent(self.search_edit.text().strip().casefold())
        self._summary()
        self._update_actions()
        self._queue_thumbnails()

    def _filter_recent(self, query):
        shown = 0
        for row in range(self.recent_list.count()):
            item = self.recent_list.item(row)
            hidden = bool(query and query not in (item.text() + ' ' + item.toolTip()).casefold())
            item.setHidden(hidden)
            if hidden:
                item.setSelected(False)
            else:
                shown += 1
        self.recent_label.setText(f'最近打开 · {shown}')
        self.recent_label.setVisible(bool(shown))
        self.recent_list.setVisible(bool(shown) and self.recent_label.isChecked())

    def _recent_selection_changed(self):
        if self.recent_list.selectedItems():
            self.file_list.clearSelection()
        self._update_actions()
        self._summary()

    def _open_recent(self, item):
        if item is not None and not item.isHidden():
            self.open_history_row(self.recent_list.row(item))

    def open_history_row(self, row):
        """Open a history entry from either view, independent of library search."""
        item = self.recent_list.item(row)
        if item is None or self._closed or self._busy:
            return
        entry = item.data(_RECORD)
        path = Path(entry['path'])
        accessible = path.is_dir() if entry['kind'] == 'folder' else path.is_file()
        scalar = entry['display_metadata'].get('scalar_display') or {}
        if not accessible and not scalar.get('time_series'):
            self.status_label.setText('最近来源已移动、移除或离线。请核对位置，或重新打开原文件。')
            self.status_label.setToolTip(str(path))
            tip = item.toolTip()
            if '源不可访问' not in tip:
                item.setToolTip(tip + '\n源不可访问，请检查位置。')
            return self.status_label.text()
        metadata = dict(entry['display_metadata'], series_key=entry['series_key'], kind=entry['kind'])
        self.recentOpenRequested.emit(str(path), metadata)

    def _edited_preview(self, path):
        return self._edited_icons.get(os.path.normcase(path))

    def _set_preview_icon(self, item, cached):
        icon, description, dimensions = cached
        record = item.data(_RECORD)
        item.setIcon(icon)
        item.setData(_STATE, 'ready')
        item.setData(DIMENSIONS, dimensions)
        self._update_file_label(item, record)
        tip = self._record_tip(record)
        if dimensions:
            tip += '\n' + dimensions
        item.setToolTip(tip + '\n' + description)

    def _update_file_label(self, item, record):
        label = record['name']
        source = self._source_labels.get(record['path'])
        if source:
            label += '\n' + source
        if item.data(_STATE) == 'error':
            label += '\n预览不可用'
        if item.text() != label:
            item.setText(label)

    def set_config(self, config):
        if self._closed:
            return
        roots = config.get('roots', self._roots)
        with QtCore.QSignalBlocker(self.sort_combo):
            self.sort_combo.setCurrentIndex(max(0, self.sort_combo.findData(config.get('sort', ''))))
        scale = config.get('tile_scale', 2)
        self.tile_scale.setValue(scale if isinstance(scale, int) and 0 <= scale <= 4 else 2)
        if config.get('view') == 'details':
            self.detail_button.setChecked(True)
        else:
            self.grid_button.setChecked(True)
        self.recent_label.setChecked(not config.get('history_collapsed', False))
        self._roots = list(dict.fromkeys(str(Path(root).expanduser().resolve()) for root in roots))
        with QtCore.QSignalBlocker(self.recursive_check), QtCore.QSignalBlocker(self.watch_check):
            self.recursive_check.setChecked(bool(config.get('recursive', self.recursive_check.isChecked())))
            self.watch_check.setChecked(bool(config.get('watch', self.watch_check.isChecked())))
        self._sync_roots()
        self._set_watch(self.watch_check.isChecked())
        self.refresh()

    def all_paths(self):
        return [record['path'] for record in self._scan_records]

    def selected_paths(self):
        selected = {index.data(_PATH) for index in self.file_list.selectionModel().selectedRows()
                    if not self.file_list.isRowHidden(index.row())}
        return [path for path in self.all_paths() if path in selected]

    def set_busy(self, busy):
        self._busy = bool(busy)
        self._update_actions()

    def _update_actions(self):
        if not hasattr(self, 'open_button'):
            return
        enabled = not self._busy and not self._closed
        recent_selected = any(not item.isHidden() for item in self.recent_list.selectedItems())
        paths = self.selected_paths()
        self.open_button.setEnabled(enabled and bool(paths or recent_selected))
        self.plot_button.setEnabled(enabled and bool(self._selected_project(paths)))
        self.recent_list.setEnabled(enabled)
        self.empty_button.setEnabled(enabled)
        self.stack_button.setEnabled(enabled and bool(paths or self.folder_list.selectedItems()))
        self.remove_button.setEnabled(not self._closed and bool(self.folder_list.selectedItems()))
        self.new_folder_button.setEnabled(not self._closed)

    def _start(self, kind, function, args, kwargs, key=None):
        self._number += 1
        job = _Work(self._number, self._generation, kind, function, args, kwargs, self._lifetime, key)
        self._jobs[job.number] = job
        job.signals.finished.connect(self._completed, QtCore.Qt.QueuedConnection)
        self._pool.start(job, 1 if kind == 'scan' else 0)
        return job.number

    def _cancel(self, kind=None):
        for number, job in list(self._jobs.items()):
            if kind is None or job.kind == kind:
                job.token.set()
                # Queued jobs observe the token before doing any IO. Do not
                # tryTake auto-deleted QRunnables: a finished one may already
                # have been deleted while its completion signal is queued.
                self._jobs.pop(number, None)

    def refresh(self):
        if self._closed:
            return
        self._generation += 1
        self._cancel()
        self._failed.clear()
        self._scan_failure = ''
        self._scan_job = self._start('scan', scan_library, (tuple(self._roots),),
                                     dict(recursive=self.recursive_check.isChecked(), exclude=()))
        self._summary()

    @QtCore.pyqtSlot(int, object, object)
    def _completed(self, number, result, error):
        job = self._jobs.pop(number, None)
        if job is None or self._closed or job.generation != self._generation or job.cancelled():
            return
        if job.kind == 'scan':
            self._scan_job = None
            if error:
                self._scan_failure = str(error)
                self._summary()
                return
            self._apply_scan(result)
        else:
            self._apply_thumbnail(job.key, result, error)
            self._queue_thumbnails()

    @staticmethod
    def _key(record):
        return (record['path'], record['mtime_ns'], record['size'])

    @staticmethod
    def _unchanged(key):
        try:
            stat = Path(key[0]).stat()
            return Path(key[0]).is_file() and (stat.st_mtime_ns, stat.st_size) == key[1:]
        except OSError:
            return False

    def _apply_scan(self, result):
        self._scan_records = result['files']
        sort_key = self.sort_combo.currentData()
        if sort_key:
            result = dict(result, files=sorted(self._scan_records, key=lambda row: row[sort_key], reverse=True))
        # Watching unchanged directories must not reset the native view or
        # discard its current item. Compare every ordered metadata field, not
        # just paths/signatures: changed metadata still needs reconciliation.
        if result['files'] == self._records:
            self._scan_errors = result['errors']
            self._summary()
            self._update_actions()
            self.filesChanged.emit(self.all_paths())
            self._queue_thumbnails()
            return
        old_records = {record['path']: record for record in self._records}
        old_items = self._items
        self._records = result['files']
        self._scan_errors = result['errors']
        self._source_labels = same_name_source_parents((record['name'], record['path']) for record in self._records)
        paths = {record['path'] for record in self._records}
        old_survivors = [path for path in old_items if path in paths]
        new_survivors = [record['path'] for record in self._records if record['path'] in old_items]
        keys = {self._key(record) for record in self._records}
        self._cache = OrderedDict((key, value) for key, value in self._cache.items() if key in keys)
        self._failed = {key: error for key, error in self._failed.items() if key in keys}
        updates = self.file_list.updatesEnabled()
        with QtCore.QSignalBlocker(self.file_list):
            self.file_list.setUpdatesEnabled(False)
            try:
                if old_items and not old_survivors:
                    self.file_list.clear()  # All old files disappeared.
                else:
                    # Remove contiguous native ranges from the end. No survivor
                    # is taken/reinserted; Qt retains its persistent selection.
                    ranges = []
                    start = None
                    for row, path in enumerate(old_items):
                        if path not in paths:
                            if start is None:
                                start = row
                        elif start is not None:
                            ranges.append((start, row - start))
                            start = None
                    if start is not None:
                        ranges.append((start, len(old_items) - start))
                    for first, count in reversed(ranges):
                        self.file_list.model().removeRows(first, count)
                items = {}
                for row, record in enumerate(self._records):
                    path = record['path']
                    item = old_items.get(path)
                    new = item is None
                    if new:
                        item = _FileItem()
                        item.setData(_PATH, path)
                    if new or old_records[path] != record:
                        item.setData(_RECORD, record)
                        item.setToolTip(self._record_tip(record))
                        item.setData(DIMENSIONS, None)
                        cached = self._edited_preview(path) or self._cache.get(self._key(record))
                        if cached:
                            self._set_preview_icon(item, cached)
                        else:
                            item.setIcon(QtGui.QIcon())
                            item.setData(_STATE, 'pending')
                    self._update_file_label(item, record)
                    item.order = row
                    items[path] = item
                    if new:
                        self.file_list.insertItem(row, item)
                self._items = items
                if old_survivors != new_survivors:
                    # Qt maps persistent indexes when sorting. This also handles
                    # complete reorderings without N individual native moves.
                    self.file_list.sortItems()
                self._filter()
            finally:
                self.file_list.setUpdatesEnabled(updates)
        self.filesChanged.emit(self.all_paths())

    @staticmethod
    def _record_tip(record):
        kind = '工程' if record['kind'] == 'project' else '数据'
        return f"{record['path']}\n{kind} · {file_size(record['size'])} · 修改于 {modified_time(record)}"

    def _summary(self):
        shown = sum(not self.file_list.isRowHidden(row) for row in range(len(self._records)))
        count = len(self._records)
        query = bool(self.search_edit.text().strip())
        self._show_file_state(shown, query)
        selected = self.file_list.selectedItems()
        self.select_all.setEnabled(bool(shown))
        self.select_all.setChecked(bool(shown) and len(selected) == shown)
        text = f'{shown} / {count} 个文件 · 已选 {len(selected)}'
        if selected:
            text += ' · ' + file_size(sum(item.data(_RECORD)['size'] for item in selected))
        elif self.recent_list.selectedItems():
            text = '已选最近打开的来源 · 1 项'
        if self._scan_job is not None:
            text = '正在扫描文件夹…'
        elif self._scan_failure:
            text += ' · 扫描失败，刷新后重试'
        elif self._scan_errors:
            text += f' · {len(self._scan_errors)} 个来源无法读取（悬停查看）'
        self.status_label.setText(text)
        self.status_label.setToolTip(self._scan_failure or '\n'.join(f"{e['path']}: {e['error']}" for e in self._scan_errors))

    def _show_file_state(self, shown, query):
        self.file_view.setCurrentWidget(self.file_list if shown else self.empty_page)
        if shown:
            return
        if self._scan_job is not None and self._roots:
            title, detail, action = '正在扫描文件夹', '扫描完成后会显示图像和工程。', ''
        elif not self._roots:
            title, detail, action = '还没有添加文件夹', '添加目录后，可以浏览其中的图像和工程。', '添加文件夹'
        elif self._scan_failure or (self._scan_errors and not self._records):
            title, detail, action = '无法读取文件夹', '检查目录是否可访问，然后刷新。详情见底部状态。', '刷新'
        elif query and self._records:
            title, detail, action = '文件夹中没有匹配项', '清空搜索后查看所有已索引的文件。', '清空搜索'
        else:
            title, detail, action = '未发现支持的文件', '如果图像放在下一级目录，可勾选「子目录」。', '刷新'
        self.empty_heading.setText(title)
        self.empty_detail.setText(detail)
        self.empty_button.setText(action)
        self.empty_button.setVisible(bool(action))

    def _recover_empty(self):
        action = self.empty_button.text()
        if action == '添加文件夹':
            self._choose_folder()
        elif action == '清空搜索':
            self.search_edit.clear()
            self.search_edit.setFocus(QtCore.Qt.ShortcutFocusReason)
        else:
            self.refresh()

    def _filter(self):
        query = self.search_edit.text().strip().casefold()
        # One search operation can deselect thousands of rows. Preserve the
        # caller's blocking state and update the native selection model once;
        # blocking QListWidget alone still makes its visible view repaint and
        # recalculate selection for every individual setSelected(False).
        with QtCore.QSignalBlocker(self.file_list):
            deselect = QtCore.QItemSelection()
            model = self.file_list.model()
            selection = self.file_list.selectionModel()
            start = None
            # The accepted scan already owns these scalar metadata dictionaries.
            # Avoid copying every one back through QVariant for each refresh.
            for row, record in enumerate(self._records):
                source = self._source_labels.get(record['path'], '')
                hidden = bool(query and query not in f"{record['name']} {record['relative']} {source}".casefold())
                if hidden and selection.isSelected(model.index(row, 0)):
                    if start is None:
                        start = row
                elif start is not None:
                    deselect.select(model.index(start, 0), model.index(row - 1, 0))
                    start = None
                # Insertions/reorders invalidate QListWidgetItem's guessed row;
                # use the known index instead of asking Qt to find each item.
                self.file_list.setRowHidden(row, hidden)
            if start is not None:
                deselect.select(model.index(start, 0), model.index(self.file_list.count() - 1, 0))
            if not deselect.isEmpty():
                selection.select(deselect, QtCore.QItemSelectionModel.Deselect)
        self._filter_recent(query)
        self._summary()
        self._update_actions()
        self._queue_thumbnails()

    def _selection_changed(self):
        if self.selected_paths():
            self.recent_list.clearSelection()
        self._update_actions()
        self._summary()
        self._queue_thumbnails()

    def _queue_thumbnails(self, *args):
        if not self._closed and self.isVisible():
            self._thumb_timer.start()

    def _visible_items(self):
        viewport = self.file_list.viewport()
        grid = self.file_list.gridSize()
        # Sample each half-cell, independent of library size and scroll offset.
        rows = set()
        detailed = self.file_list.viewMode() == QtWidgets.QListView.ListMode
        row_height = ROW_HEIGHT if detailed else grid.height()
        samples = (8,) if detailed else range(0, viewport.width(), max(1, grid.width() // 2))
        for y in range(0, viewport.height(), max(1, row_height // 2)):
            for x in samples:
                index = self.file_list.indexAt(QtCore.QPoint(x, y))
                if index.isValid():
                    rows.add(index.row())
        items = [self.file_list.item(row) for row in sorted(rows)]
        paths = {item.data(_PATH) for item in items}
        items += [item for item in self.file_list.selectedItems()
                  if not item.isHidden() and item.data(_PATH) not in paths]
        return items[:_CACHE_LIMIT]

    def _load_visible(self):
        if self._closed or not self.file_list.isVisible() or self._scan_job is not None:
            return
        pending = {job.key for job in self._jobs.values() if job.kind == 'thumbnail'}
        capacity = 2 - len(pending)
        for item in self._visible_items():
            key = self._key(item.data(_RECORD))
            if self._edited_preview(key[0]):
                continue
            if key in self._cache:
                self._cache.move_to_end(key)
            elif key not in pending and key not in self._failed and capacity > 0:
                self._start('thumbnail', thumbnail, (key[0],), dict(max_edge=192, max_plane_bytes=67108864), key)
                pending.add(key)
                capacity -= 1

    def _apply_thumbnail(self, key, result, error):
        item = self._items.get(key[0])
        if item is None or key != self._key(item.data(_RECORD)):
            return
        edited = self._edited_preview(key[0])
        if edited:
            self._set_preview_icon(item, edited)
            return
        if not self._unchanged(key):
            error = ValueError('源文件已变化或不可访问，请刷新后重试')
        if error:
            self._failed[key] = str(error)
            item.setData(_STATE, 'error')
            record = item.data(_RECORD)
            self._update_file_label(item, record)
            item.setToolTip(self._record_tip(record) + '\n' + str(error))
            item.setIcon(QtGui.QIcon())
            return
        rgb = np.ascontiguousarray(result['rgb'], dtype=np.uint8)
        height, width = rgb.shape[:2]
        image = QtGui.QImage(rgb.data, width, height, rgb.strides[0], QtGui.QImage.Format_RGB888).copy()
        icon = QtGui.QIcon(QtGui.QPixmap.fromImage(image))
        dimensions = image_dimensions(result.get('axes', ''), result.get('shape', ()))
        cached = (icon, result['description'], dimensions)
        self._cache[key] = cached
        self._cache.move_to_end(key)
        self._set_preview_icon(item, cached)
        while len(self._cache) > _CACHE_LIMIT:
            expired, _ = self._cache.popitem(last=False)
            previous = self._items.get(expired[0])
            if previous is not None and self._key(previous.data(_RECORD)) == expired:
                edited = self._edited_preview(expired[0])
                if edited:
                    self._set_preview_icon(previous, edited)
                else:
                    previous.setIcon(QtGui.QIcon())
                    previous.setData(_STATE, 'pending')

    def _preflight(self, paths):
        if self._closed or self._busy:
            return False
        for path in paths:
            item = self._items.get(path)
            if item is None or not self._unchanged(self._key(item.data(_RECORD))):
                self.status_label.setText('源文件已变化或不可访问，请刷新后重试。')
                self.status_label.setToolTip(str(path))
                return False
        return True

    def _open_item(self, item):
        path = item.data(_PATH)
        if not item.isHidden() and self._preflight([path]):
            self.openRequested.emit(path)

    def _open_selected(self):
        paths = self.selected_paths()
        if not paths:
            selected = self.recent_list.selectedItems()
            if selected:
                self._open_recent(selected[0])
            return
        if len(paths) > 1 and any(Path(path).suffix.lower()=='.weiview' for path in paths):
            self.status_label.setText('项目文件请单独打开；普通图像可以批量打开。')
            return
        if self._preflight(paths):
            if len(paths)==1:self.openRequested.emit(paths[0])
            else:self.openBatchRequested.emit(paths)

    def _selected_project(self, paths):
        """只对明确选中的单个维观工程启用图表入口。"""
        if not paths:
            paths = [item.data(_PATH) for item in self.recent_list.selectedItems() if not item.isHidden()]
        if len(paths) == 1 and Path(paths[0]).suffix.lower() == '.weiview':
            return paths[0]
        return None

    def _request_plot(self):
        paths = self.selected_paths()
        project = self._selected_project(paths)
        if not project or not self._preflight(paths):
            return
        if not Path(project).is_file():
            self.status_label.setText('工程文件不可访问，请检查位置。')
            self.status_label.setToolTip(project)
            return
        self.plotRequested.emit(project)

    def _request_stack(self):
        paths = self.selected_paths()
        if not self._preflight(paths):
            return
        if paths:
            folders = {str(Path(path).parent) for path in paths}
        else:
            folders = {item.data(_PATH) for item in self.folder_list.selectedItems()}
        if len(folders) != 1:
            self.status_label.setText('请选中同一文件夹中的文件，或单个文件夹引用。')
            return
        folder = folders.pop()
        if not Path(folder).is_dir():
            self.status_label.setText('源文件夹不可访问，请刷新后重试。')
            return
        # Even root-only requests recheck every indexed source in that folder.
        siblings = [record['path'] for record in self._records if str(Path(record['path']).parent) == folder]
        if self._preflight(siblings):
            self.stackRequested.emit(folder)

    def _set_watch(self, enabled):
        if enabled and not self._closed:
            self._watch_timer.start()
        else:
            self._watch_timer.stop()
            self._watch_debounce.stop()

    def _watch_refresh(self):
        if not self._closed and self._scan_job is None and not self._watch_debounce.isActive():
            self._watch_debounce.start()

    def _watch_scan(self):
        if self.watch_check.isChecked() and self._scan_job is None:
            self.refresh()

    def eventFilter(self, obj, event):
        if hasattr(self, 'file_list'):
            if obj is self.recent_list and event.type() == QtCore.QEvent.KeyPress and event.key() in (
                    QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
                self._open_recent(self.recent_list.currentItem())
                return True
            if obj is self.file_list and event.type() == QtCore.QEvent.KeyPress and event.key() in (
                    QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
                self._open_selected()
                return True
            if obj is self.file_list.viewport() and event.type() in (QtCore.QEvent.Resize, QtCore.QEvent.Show):
                self._queue_thumbnails()
            if (obj is self.file_list.viewport() and self.grid_button.isChecked()
                    and event.type() in (QtCore.QEvent.MouseButtonPress, QtCore.QEvent.MouseButtonDblClick)
                    and event.button() == QtCore.Qt.LeftButton):
                item = self.file_list.itemAt(event.pos())
                if item and LibraryDelegate.check_rect(self.file_list.visualItemRect(item)).contains(event.pos()):
                    if event.type() == QtCore.QEvent.MouseButtonPress:
                        self.file_list.setCurrentItem(item, QtCore.QItemSelectionModel.NoUpdate)
                        item.setSelected(not item.isSelected())
                    return True
        return super().eventFilter(obj, event)

    def showEvent(self, event):
        super().showEvent(event)
        self._queue_thumbnails()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        compact = event.size().height() < 490
        self.tile_scale.setVisible(event.size().width() >= 820)
        for button in (self.grid_button, self.detail_button):
            button.setToolButtonStyle(QtCore.Qt.ToolButtonIconOnly if event.size().width() < 720
                                      else QtCore.Qt.ToolButtonTextBesideIcon)
        recent_grid = _COMPACT_RECENT if compact else _RECENT_GRID
        if self.recent_list.gridSize() != recent_grid:
            self.recent_list.setGridSize(recent_grid)
            self.recent_list.setFixedHeight(recent_grid.height() + 18)
            self._resize_tiles()

    def hideEvent(self, event):
        self._thumb_timer.stop()
        self._cancel('thumbnail')
        super().hideEvent(event)

    def shutdown(self):
        """Cancel cooperatively without waiting in the GUI; safe to repeat."""
        if self._closed:
            return
        self._closed = True
        self._lifetime.set()
        self._thumb_timer.stop()
        self._watch_timer.stop()
        self._watch_debounce.stop()
        self._cancel()
        self._scan_job = None
        self._cache.clear()
        self._edited_icons.clear()
        self._edited_paths.clear()
        self.recent_list.clear()
        for item in self._items.values():
            item.setIcon(QtGui.QIcon())
        self._update_actions()

    def closeEvent(self, event):
        self.shutdown()
        super().closeEvent(event)
