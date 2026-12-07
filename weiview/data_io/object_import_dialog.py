"""Metadata-only project object selection; loading and scene changes belong to the host."""
from PyQt5 import QtCore, QtWidgets

from weiview.app.screen_layout import fit_dialog_size
from weiview.app.widgets import heading, note


class ObjectImportDialog(QtWidgets.QDialog):
    def __init__(self, catalog, target_metadata, parent=None):
        # The Qt-free core may be developed independently of this UI module.
        from weiview.data_io.object_import import compatibility_errors, selection_ids

        super().__init__(parent)
        self._catalog = catalog
        self._selection_ids = selection_ids
        problems = compatibility_errors(catalog['dataset'], target_metadata)
        self._compatible = not problems
        self.setWindowTitle('维观 · 导入分析对象（工程）')
        self.resize(580, 660)
        self.setMinimumSize(360, 260)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)
        header = QtWidgets.QHBoxLayout()
        header.addWidget(heading('导入分析对象（工程）'), 1)
        self.details_button = QtWidgets.QPushButton('查看源与目标')
        self.details_button.setCheckable(True)
        self.details_button.setAutoDefault(False)
        header.addWidget(self.details_button)
        layout.addLayout(header)

        body = QtWidgets.QWidget()
        content = QtWidgets.QVBoxLayout(body)
        content.setContentsMargins(8, 8, 8, 8)
        content.setSpacing(10)

        selection = QtWidgets.QGroupBox('选择分析对象')
        selection_layout = QtWidgets.QVBoxLayout(selection)
        selection_layout.addWidget(self._label(
            '默认全选。选中细胞组合的任一部件会带上整个组合。'))
        self.query = QtWidgets.QLineEdit()
        self.query.setPlaceholderText('按对象名或类型筛选…')
        self.query.setAccessibleName('筛选源工程对象')
        self.query.setClearButtonEnabled(True)
        selection_layout.addWidget(self.query)
        actions = QtWidgets.QHBoxLayout()
        self.select_filtered_button = QtWidgets.QPushButton('仅选筛选结果')
        self.clear_selection_button = QtWidgets.QPushButton('清空选择')
        for button in (self.select_filtered_button, self.clear_selection_button):
            button.setAutoDefault(False)
            actions.addWidget(button)
        actions.addStretch()
        selection_layout.addLayout(actions)
        self.object_list = QtWidgets.QListWidget()
        self.object_list.setAccessibleName('源工程分析对象选择')
        self.object_list.setWordWrap(True)
        self.object_list.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.object_list.setMinimumWidth(0)
        self.object_list.setFixedHeight(190)
        self.object_list.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        self._search_terms = {}
        for record in catalog['objects']:
            source_id = record['id']
            frame = '全部帧' if record['kind'] in ('tracks','external') and record['frame'] == -1 else str(record['frame'] + 1)
            channel = '不绑定' if record['kind']=='external' and record['channel']==-1 else str(record['channel']+1)
            text = (f'{record["name"]} · {record["kind"]}\n'
                    f'源 ID：{source_id}；通道：{channel}；'
                    f'帧：{frame}；源统计行数：{len(record.get("rows", []))}')
            item = QtWidgets.QListWidgetItem(text, self.object_list)
            item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
            item.setData(QtCore.Qt.UserRole, source_id)
            item.setCheckState(QtCore.Qt.Checked)
            item.setToolTip(text)
            self._search_terms[source_id] = f'{record["name"]} {record["kind"]}'.casefold()
        selection_layout.addWidget(self.object_list)
        if not catalog['objects']:
            selection_layout.addWidget(self._label('源工程没有可导入的分析对象。'))
        content.addWidget(selection)

        details = QtWidgets.QWidget()
        details_layout = QtWidgets.QVBoxLayout(details)
        details_layout.setContentsMargins(0, 0, 0, 0)
        for title, metadata in (('源工程图像', catalog['dataset']), ('目标图像', target_metadata)):
            group = QtWidgets.QGroupBox(title)
            group_layout = QtWidgets.QVBoxLayout(group)
            for text in self._metadata(metadata):
                group_layout.addWidget(self._label(text))
            if title == '源工程图像':
                group_layout.addWidget(self._label(f'对象来源工程：{catalog["path"]}'))
            details_layout.addWidget(group)
        content.insertWidget(0, details)
        details.hide()
        content.addStretch()

        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.scroll.setMinimumSize(0, 0)
        self.scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.scroll.setWidget(body)
        layout.addWidget(self.scroll, 1)
        self.details_button.toggled.connect(details.setVisible)
        self.details_button.toggled.connect(lambda _: self.scroll.verticalScrollBar().setValue(0))

        layout.addWidget(self._label('按源索引导入对象，保留来源统计。请核对位置、通道和时间的对应关系。'))
        self.alignmentCheck = QtWidgets.QCheckBox('我确认源与目标采用同一索引网格')
        self.alignmentCheck.setAccessibleName('明确确认源与目标采用同一索引网格')
        self.alignmentCheck.setToolTip('确认同一索引对应同一位置、通道和时间；软件不进行配准。')
        self.alignmentCheck.setChecked(False)
        self.alignmentCheck.setMinimumWidth(0)
        self.alignmentCheck.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        layout.addWidget(self.alignmentCheck)
        if problems:
            self.alignmentCheck.setEnabled(False)
            layout.addWidget(self._label('无法导入：\n' + '\n'.join(problems)))

        footer = QtWidgets.QHBoxLayout()
        self.selection_summary = self._label('')
        footer.addWidget(self.selection_summary, 1)
        self.import_button = QtWidgets.QPushButton('导入')
        self.import_button.setProperty('role', 'primary')
        self.import_button.clicked.connect(self.accept)
        self.cancel_button = QtWidgets.QPushButton('取消')
        self.cancel_button.clicked.connect(self.reject)
        for button in (self.import_button, self.cancel_button):
            button.setAutoDefault(False)
            button.setDefault(False)
            footer.addWidget(button)
        layout.addLayout(footer)

        self.object_list.itemChanged.connect(self._selection_changed)
        self.query.textChanged.connect(self._filter_objects)
        self.select_filtered_button.clicked.connect(self._select_filtered)
        self.clear_selection_button.clicked.connect(lambda: self._set_checked_ids(()))
        self.alignmentCheck.toggled.connect(self._update_import)
        self._update_import()
        fit_dialog_size(self)

    @staticmethod
    def _label(text):
        label = note(text)
        label.setTextFormat(QtCore.Qt.PlainText)
        label.setMinimumWidth(0)
        label.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        label.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        return label

    @staticmethod
    def _metadata(metadata):
        shape = metadata['shape']
        channels = '；'.join(f'{i + 1}: {name}' for i, name in enumerate(metadata['channel_names']))
        return (
            metadata['name'] or '未命名图像',
            str(metadata['source'] or '无源文件路径'),
            'TCZYX：' + '，'.join(f'{axis}={value}' for axis, value in zip('TCZYX', shape)),
            'XYZ 间距：' + ' × '.join(f'{value:g}' for value in metadata['spacing']) + ' ' + metadata['unit'],
            '通道：' + (channels or '按通道编号'),
        )

    def _selection_changed(self, changed):
        family = set(self._selection_ids(self._catalog, [changed.data(QtCore.Qt.UserRole)]))
        state = changed.checkState()
        # Block only the list's recursive itemChanged signals while synchronizing.
        blocker = QtCore.QSignalBlocker(self.object_list)
        for index in range(self.object_list.count()):
            item = self.object_list.item(index)
            if item.data(QtCore.Qt.UserRole) in family:
                item.setCheckState(state)
        del blocker
        self._update_import()

    def _filter_objects(self, query):
        query = query.strip().casefold()
        for index in range(self.object_list.count()):
            item = self.object_list.item(index)
            item.setHidden(query not in self._search_terms[item.data(QtCore.Qt.UserRole)])
        self._update_import()

    def _select_filtered(self):
        visible = [self.object_list.item(i) for i in range(self.object_list.count())
                   if not self.object_list.item(i).isHidden()]
        self._set_checked_ids(self._selection_ids(self._catalog, [item.data(QtCore.Qt.UserRole) for item in visible]))

    def _set_checked_ids(self, ids):
        chosen = set(ids)
        with QtCore.QSignalBlocker(self.object_list):
            for index in range(self.object_list.count()):
                item = self.object_list.item(index)
                item.setCheckState(QtCore.Qt.Checked if item.data(QtCore.Qt.UserRole) in chosen else QtCore.Qt.Unchecked)
        self._update_import()

    def selected_ids(self):
        """Return source-order IDs including complete selected cell families."""
        checked = [self.object_list.item(i).data(QtCore.Qt.UserRole)
                   for i in range(self.object_list.count())
                   if self.object_list.item(i).checkState() == QtCore.Qt.Checked]
        return self._selection_ids(self._catalog, checked)

    def _update_import(self):
        selected = self.selected_ids()
        items = [self.object_list.item(i) for i in range(self.object_list.count())]
        hidden = sum(item.isHidden() and item.checkState() == QtCore.Qt.Checked for item in items)
        summary = f'已选 {len(selected)} 个对象'
        if hidden:
            summary += f' · 筛选外 {hidden}'
        self.selection_summary.setText(summary)
        self.select_filtered_button.setEnabled(any(not item.isHidden() for item in items))
        self.clear_selection_button.setEnabled(bool(selected))
        self.import_button.setEnabled(
            self._compatible and self.alignmentCheck.isChecked() and bool(selected))

    def accept(self):
        if self.import_button.isEnabled():
            super().accept()

    def keyPressEvent(self, event):
        if event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            event.accept()
            return
        super().keyPressEvent(event)
