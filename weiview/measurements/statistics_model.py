"""Read-only statistics tables with lazy display text and source-row identity.

Only QtCore is used: importing this module never creates an application/window.
See docs/STATS_MODEL.md for ownership, sorting and reset semantics.
"""

from numbers import Real

import numpy as np
from PyQt5 import QtCore
from weiview.surfaces.voxel_morphology import MORPHOLOGY_HEADERS

Qt = QtCore.Qt
_ABSENT = object()
_FLOAT_TYPES = (float, np.floating)
_NUMERIC_TYPES = (Real, np.integer, np.floating, np.bool_)


def _is_missing(value):
    return (value is _ABSENT or value is None
            or isinstance(value, _FLOAT_TYPES) and not np.isfinite(value))


def _display(value):
    if value is _ABSENT:
        return ''
    if _is_missing(value):
        return 'N/A'
    if isinstance(value, _FLOAT_TYPES):
        return f'{value:.6g}'
    return str(value)


def _sort_key(value):
    if isinstance(value, _NUMERIC_TYPES):
        # Python comparisons preserve large integer precision across int/float.
        # NumPy otherwise coerces mixed comparisons to a common scalar dtype.
        if isinstance(value, np.generic):
            value = value.item()
        return (0, value)
    return (1, str(value))


class StatisticsModel(QtCore.QAbstractTableModel):
    """Borrow a sequence of row mappings; never copy records or format on reset.

    Treat the supplied collection, its records and ``columns`` as read-only
    while attached. Call ``set_rows`` after any external change. Source row
    numbers are stable until that reset, independently of record ``id`` keys.
    """

    RawValueRole = Qt.UserRole
    RowIdRole = Qt.UserRole + 1

    def __init__(self, parent=None):
        super().__init__(parent)
        self._rows = ()
        self.columns = []

    def set_rows(self, rows):
        """Reset to a sized, indexable sequence, retaining that exact collection."""
        columns = list(dict.fromkeys(key for row in rows for key in row))
        self.beginResetModel()
        self._rows = rows
        self.columns = columns
        self.endResetModel()

    def source_rows(self):
        """Return the unfiltered rows bound to the table, as a borrowed sequence."""
        return self._rows

    def rowCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self._rows)

    def columnCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self.columns)

    def _valid_index(self, index):
        return (index.isValid() and index.model() is self
                and 0 <= index.row() < len(self._rows)
                and 0 <= index.column() < len(self.columns))

    def _value(self, index):
        return self._rows[index.row()].get(self.columns[index.column()], _ABSENT)

    def data(self, index, role=Qt.DisplayRole):
        if not self._valid_index(index):
            return None
        if role == self.RowIdRole:
            return index.row()
        if role == Qt.DisplayRole:
            return _display(self._value(index))
        if role == self.RawValueRole:
            value = self._value(index)
            return None if value is _ABSENT else value
        return None

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if orientation==Qt.Horizontal and 0<=section<len(self.columns):
            key=self.columns[section];metric=MORPHOLOGY_HEADERS.get(key)
            if metric and role==Qt.DisplayRole:return metric[0]
            if metric and role==Qt.ToolTipRole:return f'{key}\n{metric[1]}；unit 为统计行中的物理单位。'
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal and 0 <= section < len(self.columns):
            return str(self.columns[section])
        if orientation == Qt.Vertical and 0 <= section < len(self._rows):
            return str(section + 1)
        return None

    def flags(self, index):
        if not self._valid_index(index):
            return Qt.NoItemFlags
        return Qt.ItemIsEnabled | Qt.ItemIsSelectable

    def row_record(self, index):
        """Return the original mapping for a source index/row, or None if invalid."""
        if isinstance(index, (QtCore.QModelIndex, QtCore.QPersistentModelIndex)):
            if not self._valid_index(index):
                return None
            index = index.row()
        if isinstance(index, int) and 0 <= index < len(self._rows):
            return self._rows[index]
        return None


class StatisticsProxy(QtCore.QAbstractProxyModel):
    """Bulk row-permutation proxy; sorting/filtering reset view selection.

    Source dictionaries stay in place. Only row numbers and, while searching,
    normalized display text are cached. Call set_rows after external edits.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self._query = ''
        self._sort_column = -1
        self._sort_order = Qt.AscendingOrder
        self._ordered_rows = []
        self._row_map = []
        self._reverse_map = []
        self._search_cache = None

    def setSourceModel(self, source):
        previous = self.sourceModel()
        if source is previous:
            return
        self.beginResetModel()
        if previous is not None:
            previous.modelAboutToBeReset.disconnect(self.beginResetModel)
            previous.modelReset.disconnect(self._source_reset)
            previous.destroyed.disconnect(self._source_destroyed)
        super().setSourceModel(source)
        if source is not None:
            source.modelAboutToBeReset.connect(self.beginResetModel)
            source.modelReset.connect(self._source_reset)
            source.destroyed.connect(self._source_destroyed)
        self._source_reset()

    def _source_reset(self):
        # Called after beginResetModel, either from the source or setSourceModel.
        self._search_cache = None
        self._build_order()
        self._filter_rows()
        self.endResetModel()

    def _source_destroyed(self):
        # QAbstractProxyModel's earlier destroyed slot has already cleared source.
        self.beginResetModel()
        self._source_reset()

    def _build_order(self):
        source = self.sourceModel()
        if source is None:
            self._ordered_rows = []
            return
        rows = source._rows
        if not 0 <= self._sort_column < len(source.columns):
            self._ordered_rows = list(range(len(rows)))
            return
        column = source.columns[self._sort_column]
        present, missing = [], []
        for row_number, record in enumerate(rows):
            value = record.get(column, _ABSENT)
            if _is_missing(value):
                missing.append(row_number)
            else:
                present.append((_sort_key(value), row_number))
        # One key per row; comparisons stay inside Python's bulk stable sort,
        # with no QModelIndex creation or C++/Python callback per comparison.
        present.sort(key=lambda pair: pair[0], reverse=self._sort_order == Qt.DescendingOrder)
        self._ordered_rows = [row_number for _, row_number in present] + missing

    def _filter_rows(self):
        source = self.sourceModel()
        if source is None:
            self._row_map, self._reverse_map = [], []
            return
        if not self._query:
            self._search_cache = None
            self._row_map = self._ordered_rows
        else:
            if self._search_cache is None:
                # Keep cell boundaries: joining with any delimiter could produce
                # false matches when a query contains that delimiter. Absent keys
                # display as '', which cannot match a nonempty query.
                self._search_cache = [tuple(_display(value).casefold() for value in record.values())
                                      for record in source._rows]
            query, cache = self._query, self._search_cache
            self._row_map = [row for row in self._ordered_rows
                             if any(query in cell for cell in cache[row])]
        self._reverse_map = [-1] * len(source._rows)
        for proxy_row, source_row in enumerate(self._row_map):
            self._reverse_map[source_row] = proxy_row

    def set_query(self, query):
        """Filter by a Unicode-casefolded literal substring of any display cell."""
        query = query.casefold()
        if query == self._query:
            return
        self.beginResetModel()
        self._query = query
        self._filter_rows()
        self.endResetModel()

    def sort(self, column, order=Qt.AscendingOrder):
        """Bulk stable sort, missing last; -1 restores source order.

        A column requested before rows arrive is applied on the next source reset.
        """
        if column < -1 or (column == self._sort_column and order == self._sort_order):
            return
        self.beginResetModel()
        self._sort_column, self._sort_order = column, order
        self._build_order()
        self._filter_rows()
        self.endResetModel()

    def sortColumn(self):
        return self._sort_column

    def sortOrder(self):
        return self._sort_order

    def rowCount(self, parent=QtCore.QModelIndex()):
        return 0 if parent.isValid() else len(self._row_map)

    def columnCount(self, parent=QtCore.QModelIndex()):
        source = self.sourceModel()
        return 0 if parent.isValid() or source is None else len(source.columns)

    def index(self, row, column, parent=QtCore.QModelIndex()):
        if parent.isValid() or not (0 <= row < len(self._row_map) and 0 <= column < self.columnCount()):
            return QtCore.QModelIndex()
        return self.createIndex(row, column)

    def parent(self, index=None):
        # Preserve QObject.parent() as well as the flat model's parent(index).
        return QtCore.QObject.parent(self) if index is None else QtCore.QModelIndex()

    def hasChildren(self, parent=QtCore.QModelIndex()):
        return not parent.isValid() and bool(self._row_map) and self.columnCount() > 0

    def mapToSource(self, index):
        source = self.sourceModel()
        row = self.source_row(index)
        if row is None or source is None:
            return QtCore.QModelIndex()
        return source.index(row, index.column())

    def mapFromSource(self, index):
        source = self.sourceModel()
        if (source is None or not index.isValid() or index.model() is not source
                or not 0 <= index.row() < len(self._reverse_map)
                or not 0 <= index.column() < len(source.columns)):
            return QtCore.QModelIndex()
        row = self._reverse_map[index.row()]
        return self.index(row, index.column())

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        source = self.sourceModel()
        if source is None:
            return None
        if orientation == Qt.Vertical:
            section = self.source_row(section)
            if section is None:
                return None
        return source.headerData(section, orientation, role)

    def source_row(self, index):
        """Map a proxy index/row to its source row number; invalid input yields None."""
        if isinstance(index, (QtCore.QModelIndex, QtCore.QPersistentModelIndex)):
            if (not index.isValid() or index.model() is not self
                    or not 0 <= index.column() < self.columnCount()):
                return None
            index = index.row()
        if isinstance(index, int) and 0 <= index < len(self._row_map):
            return self._row_map[index]
        return None

    def visible_rows(self):
        """Yield original dictionaries in proxy order; do not mutate while iterating."""
        source = self.sourceModel()
        if source is not None:
            for row in self._row_map:
                yield source._rows[row]

    def selected_source_rows(self, selection_model):
        indexes = sorted(selection_model.selectedRows(), key=lambda index: index.row())
        return tuple(self.source_row(index) for index in indexes)

    def restore_selection(self, selection_model, source_rows):
        source = self.sourceModel()
        selection = QtCore.QItemSelection()
        for row in source_rows:
            index = self.mapFromSource(source.index(row, 0))
            if index.isValid():
                selection.select(index, index)
        with QtCore.QSignalBlocker(selection_model):
            selection_model.select(selection, QtCore.QItemSelectionModel.ClearAndSelect | QtCore.QItemSelectionModel.Rows)
