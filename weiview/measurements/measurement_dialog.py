"""Borrowed, read-only slice measurement records; the host owns every action."""
from PyQt5 import QtCore, QtWidgets

from weiview.app.screen_layout import fit_dialog_size
from weiview.measurements.statistics_model import StatisticsModel, StatisticsProxy
from weiview.app.widgets import heading, note

Qt = QtCore.Qt
_COLUMNS = ('id', 'name', 'plane', 'frame', 'slice_index', 'distance', 'unit', 'channels')
_HEADERS = ('ID', '名称', '平面', '时间帧（1 起）', '切片（0 起）', '距离', '单位', '来源显示通道（1 起）')


class MeasurementModel(StatisticsModel):
    """Fixed raw schema keys, lazy display conversion and exact numeric roles."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.columns = list(_COLUMNS)

    def set_rows(self, rows):
        # StatisticsModel's union scan is unnecessary for the validated schema.
        self.beginResetModel()
        self._rows = rows
        self.endResetModel()

    def data(self, index, role=Qt.DisplayRole):
        if not self._valid_index(index):
            return None
        column = self.columns[index.column()]
        if role == Qt.DisplayRole:
            if column == 'frame':
                return str(self._value(index) + 1)
            if column == 'channels':
                return ', '.join(str(channel + 1) for channel in self._value(index))
        if role == Qt.ToolTipRole:
            if column == 'distance':
                return repr(self._value(index))
            return self.data(index, Qt.DisplayRole)
        return super().data(index, role)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal and 0 <= section < len(_HEADERS):
            return _HEADERS[section]
        return super().headerData(section, orientation, role)


class MeasurementDialog(QtWidgets.QDialog):
    """Modeless request surface. Supply validated records and keep them read-only.

    ``model`` is the source MeasurementModel; ``proxy`` is the StatisticsProxy
    attached to ``table``. Sorting keeps selection and drafts by record ID.
    """

    locateRequested = QtCore.pyqtSignal(object)
    renameRequested = QtCore.pyqtSignal(object, str)
    deleteRequested = QtCore.pyqtSignal(object)
    undoRequested = QtCore.pyqtSignal()
    exportRequested = QtCore.pyqtSignal()
    exportSelectedRequested = QtCore.pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._task_enabled = True
        self._can_undo = False
        self._record_source = None
        self._selection_before_reset = ((), None, '')
        self.setWindowTitle('维观 · 切片测量记录')
        self.setWindowModality(Qt.NonModal)
        self.resize(780, 520)
        self.setMinimumSize(360, 260)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(10)
        layout.addWidget(heading('切片测量记录'))
        scope = note('两点距离按测量时的切片标定计算。时间帧和通道从 1 开始，切片从 0 开始。')
        scope.setToolTip('坐标以体素中心为准。通道列保留测量时的来源，临时三维标尺不计入此表。')
        scope.setTextFormat(Qt.PlainText)
        scope.setWordWrap(True)
        scope.setMinimumWidth(0)
        scope.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        layout.addWidget(scope)

        self.model = MeasurementModel(self)
        self.proxy = StatisticsProxy(self)
        self.proxy.setSourceModel(self.model)
        self.table = QtWidgets.QTableView()
        self.proxy.modelAboutToBeReset.connect(self._remember_selection)
        self.table.setModel(self.proxy)
        self.table.setAccessibleName('切片测量记录表')
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.table.setMinimumSize(0, 80)
        self.table.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Expanding)
        self.table.verticalHeader().hide()
        header = self.table.horizontalHeader()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(QtWidgets.QHeaderView.Interactive)
        for column, width in enumerate((56, 160, 64, 112, 100, 112, 62, 156)):
            self.table.setColumnWidth(column, width)
        header.moveSection(header.visualIndex(_COLUMNS.index('distance')), 2)
        header.moveSection(header.visualIndex(_COLUMNS.index('unit')), 3)
        self.table.setSortingEnabled(True)
        self.table.horizontalHeader().setSortIndicator(-1, Qt.AscendingOrder)
        layout.addWidget(self.table, 1)

        self.nameEdit = QtWidgets.QLineEdit()
        self.nameEdit.setPlaceholderText('选择一条记录后编辑名称，再点击重命名')
        self.nameEdit.setAccessibleName('测量名称')
        self.nameEdit.setMinimumWidth(0)
        layout.addWidget(self.nameEdit)
        actions = QtWidgets.QHBoxLayout()
        self.locate_button = QtWidgets.QPushButton('定位')
        self.rename_button = QtWidgets.QPushButton('重命名')
        self.delete_button = QtWidgets.QPushButton('删除')
        self.undo_button = QtWidgets.QPushButton('撤销')
        self.undo_button.setToolTip('撤销上一次测量记录修改，由主窗口管理')
        for button in (self.locate_button, self.rename_button, self.delete_button, self.undo_button):
            actions.addWidget(button)
        layout.addLayout(actions)
        footer = QtWidgets.QHBoxLayout()
        footer.addStretch()
        self.export_button = QtWidgets.QPushButton('导出全部…')
        self.export_selected_button = QtWidgets.QPushButton('导出选中…')
        self.close_button = QtWidgets.QPushButton('关闭')
        footer.addWidget(self.export_button)
        footer.addWidget(self.export_selected_button)
        footer.addWidget(self.close_button)
        layout.addLayout(footer)

        self.table.selectionModel().selectionChanged.connect(self._selection_changed)
        self.proxy.modelReset.connect(self._restore_selection)
        self.nameEdit.textChanged.connect(self._update_controls)
        self.locate_button.clicked.connect(self._locate)
        self.rename_button.clicked.connect(self._rename)
        self.delete_button.clicked.connect(self._delete)
        self.undo_button.clicked.connect(self._undo)
        self.export_button.clicked.connect(self._export)
        self.export_selected_button.clicked.connect(self._export_selected)
        self.close_button.clicked.connect(self.close)
        for button in self.findChildren(QtWidgets.QPushButton):
            button.setAutoDefault(False)
            button.setDefault(False)
            button.installEventFilter(self)
        self.nameEdit.installEventFilter(self)
        self._selection_changed()
        fit_dialog_size(self)

    def set_records(self, records, *, can_undo=False, source=None):
        """Borrow validated dicts and retain matching selections within the same dataset.

        The host must replace/reset the collection after any mutation; neither
        the sequence nor its dictionaries may change while attached to a view.
        """
        self._can_undo = bool(can_undo)
        if source is not self._record_source:
            self.table.clearSelection()
        self._record_source = source
        self.model.set_rows(records)

    def set_task_enabled(self, enabled):
        """Gate requests while the host is busy; table and close stay available."""
        self._task_enabled = bool(enabled)
        self._update_controls()

    def selected_ids(self):
        """Return record IDs, mapped through the current proxy ordering."""
        rows = self.proxy.selected_source_rows(self.table.selectionModel())
        return [self.model.row_record(row)['id'] for row in rows]

    def _remember_selection(self):
        rows = self.proxy.selected_source_rows(self.table.selectionModel())
        records = [self.model.row_record(row) for row in rows]
        original_name = records[0]['name'] if len(records) == 1 else None
        draft = self.nameEdit.text() if records else ''
        self._selection_before_reset = (tuple(record['id'] for record in records), original_name, draft)

    def _restore_selection(self):
        identities, original_name, draft = self._selection_before_reset
        selected = set(identities)
        rows = [i for i, record in enumerate(self.model.source_rows()) if record['id'] in selected] if selected else []
        self.proxy.restore_selection(self.table.selectionModel(), rows)
        self._selection_changed()
        if len(identities) == len(rows) == 1 and self.model.row_record(rows[0])['name'] == original_name:
            self.nameEdit.setText(draft)

    def _selection_changed(self, *args):
        indexes = self.table.selectionModel().selectedRows()
        text = ''
        if len(indexes) == 1:
            record = self.model.row_record(self.proxy.mapToSource(indexes[0]))
            if record is not None:
                text = record['name']
        self.nameEdit.setText(text)
        self._update_controls()

    def _update_controls(self, *args):
        ids = self.selected_ids()
        single = self._task_enabled and len(ids) == 1
        self.nameEdit.setEnabled(single)
        self.locate_button.setEnabled(single)
        self.rename_button.setEnabled(single and bool(self.nameEdit.text().strip()))
        self.delete_button.setEnabled(self._task_enabled and bool(ids))
        self.undo_button.setEnabled(self._task_enabled and self._can_undo)
        self.export_button.setEnabled(self._task_enabled and self.model.rowCount() > 0)
        self.export_selected_button.setEnabled(self._task_enabled and bool(ids))

    def _locate(self):
        ids = self.selected_ids()
        if self._task_enabled and len(ids) == 1:
            self.locateRequested.emit(ids[0])

    def _rename(self):
        ids, name = self.selected_ids(), self.nameEdit.text().strip()
        if self._task_enabled and len(ids) == 1 and name:
            self.renameRequested.emit(ids[0], name)

    def _delete(self):
        ids = self.selected_ids()
        if self._task_enabled and ids:
            self.deleteRequested.emit(ids)

    def _undo(self):
        if self._task_enabled and self._can_undo:
            self.undoRequested.emit()

    def _export(self):
        if self._task_enabled and self.model.rowCount():
            self.exportRequested.emit()

    def _export_selected(self):
        ids = self.selected_ids()
        if self._task_enabled and ids:
            self.exportSelectedRequested.emit(ids)

    def eventFilter(self, obj, event):
        if event.type() == QtCore.QEvent.KeyPress and event.key() in (Qt.Key_Return, Qt.Key_Enter):
            event.accept()
            return True
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            event.accept()
            return
        super().keyPressEvent(event)
