# Statistics table core

`weiview/statistics_model.py` provides a read-only `StatisticsModel` and a bulk
row-permutation `StatisticsProxy`, based on `QAbstractTableModel` and
`QAbstractProxyModel`. The proxy sorts Python keys once per row instead of
crossing the Qt/Python boundary for every comparison. It keeps forward and
reverse row maps, and retains the source collection and dictionaries by reference.

This revision changes only the model, its tests and this document. The current
MainWindow and ObjectEditor use the same API; no caller changes are required.
There are no cell widgets, application/window creation, font/color roles or
style overrides in the module. Views inherit the existing Qt theme.

## Exact integration API

```python
from PyQt5 import QtCore
from weiview.statistics_model import StatisticsModel, StatisticsProxy

model = StatisticsModel(parent)  # parent=None or a keyword parent also works
model.set_rows(rows)            # retain the existing list of dictionaries
proxy = StatisticsProxy(parent)
proxy.setSourceModel(model)
proxy.set_query(search_text)
proxy.sort(model.columns.index('value'), QtCore.Qt.AscendingOrder)

# Existing ObjectEditor path, using a current proxy index:
record = model.row_record(proxy.mapToSource(index).row())

# Original dictionaries, in current sorted/filtered order:
for record in proxy.visible_rows():
    consume(record)
```

| API | Contract |
| --- | --- |
| `StatisticsModel(parent=None)` | Empty read-only table; positional/keyword QObject parent. |
| `set_rows(rows)` | Sized, indexable sequence of mappings; retains that exact collection, resets once, includes every row. Generators are not supported. |
| `.columns` | List of keys in first-appearance order across all rows, rebuilt on source reset. Treat as read-only. |
| `row_record(source_row)` | Original dictionary for an integer source row, or `None` if invalid. Also accepts source QModelIndex/QPersistentModelIndex. |
| `StatisticsProxy(parent=None)` | Adapter specifically for StatisticsModel; standard `setSourceModel`, `sort`, `mapToSource`, `mapFromSource` and selection mapping. |
| `set_query(text)` | Literal, Unicode-casefolded substring matching within any displayed cell. Empty string accepts every row; no regex, trimming or cross-cell matching. |
| `source_row(index_or_row)` | Proxy index or integer proxy row to integer source row, or `None` if invalid. |
| `visible_rows()` | Generator of original dictionary references for all accepted rows, not only viewport rows; no copied record collection. |
| `sortColumn()`, `sortOrder()` | Current requested sort column/order. `sort(-1)` restores source order. A sort requested before rows arrive applies on source reset. |

`RawValueRole = Qt.UserRole` returns the original scalar (`None` for absent keys).
`RowIdRole = Qt.UserRole + 1` returns the zero-based source row, also through the
proxy. Horizontal headers use column names; vertical headers show one-based
source row labels. Valid cells are selectable/enabled and not editable.

The base class is now QAbstractProxyModel. QSortFilterProxyModel-specific regex,
filter-role and dynamic-sort APIs are not part of this adapter's contract; current
UI callers use `set_query` and `sort` and do not require them.

## Row identity, resets and ownership

Source row numbers identify positions independently of dictionary `id` fields,
which may be missing or duplicated. Sort/filter never reorder the source list.
Forward and reverse maps give O(1) index lookup, preserve the column, and reject
foreign/invalid indexes. `mapFromSource` returns an invalid index for filtered-out
rows. Empty dictionaries retain their rows even with zero columns.

**Changing sort, changing the normalized query, switching source, and source
reset emit paired `modelAboutToBeReset` / `modelReset` signals. Selections clear
and persistent proxy indexes become invalid.** Repeating the same sort/query is
a no-op. Reacquire view indexes after a reset. If a caller needs selection
restoration after sort/filter, it may retain source row numbers beforehand and
map them back with `mapFromSource`; source row numbers remain stable until
`set_rows` replaces/resets the source collection. They are not persistent IDs
across source resets. This deliberate selection-reset behavior replaces the old
proxy's selection-preservation behavior.

The proxy disconnects the previous source when switched, rebuilds maps/cache on
source reset, and clears mappings when the source is destroyed. It supports this
source model's reset-based update API, not arbitrary incremental row insertion
or external dataChanged notifications.

The caller owns the list/dictionaries. Keep them stable during use and call
`set_rows(rows)` on the model's Qt thread after external edits to refresh schema,
sort order and search text. Do not reset, change query/sort or mutate records
while consuming `visible_rows()`.

## Formatting, sorting and search

The original statistics display rules are retained: finite Python/NumPy floats
use `f'{value:.6g}'`; `None`, NaN and either infinity display as `N/A`; absent keys
are blank; other values use `str(value)`, including booleans. Source reset scans
keys without formatting values. Display cells are formatted on demand.

Sorting extracts one key per present value and uses Python's stable bulk sort:

- Python/NumPy real numbers, including booleans, compare numerically (`False == 0`,
  `True == 1`, `2 < 10`). Numeric strings remain strings. Raw float precision is
  retained even when displayed values look equal. NumPy scalars are normalized
  with `.item()` so mixed ordinary NumPy/Python integers and floats do not force
  large integers through a common floating dtype.
- Strings compare lexically and case-sensitively by Unicode code points. Other
  nonnumeric values use their string representation. Ascending mixed columns
  place numbers before text; descending reverses that group order.
- **Absent keys, None, NaN and infinities stay last in both directions.** Infinity
  follows the existing `N/A` display policy. An actual empty string is ordinary
  text. Equal values and missing rows retain source order in both directions.

The full source permutation is reused when the query changes. Search reads
source dictionaries directly; neither sorting nor filtering calls Qt
`data(index)` or constructs QModelIndex objects per cell. The first nonempty
query builds a tuple of normalized display strings for each row. Tuples preserve
cell boundaries, including for queries containing NUL characters. Absent keys
need no cached string: a blank cell cannot match a nonempty query.

Subsequent queries reuse normalized text. The cache is invalidated on source
reset/replacement and released when the query becomes empty. Sorting while a
query is active reuses the cache. `STRASSE` matches `Straße`, and micro-sign `µ`
and Greek `μ` casefold together. `1.23457` matches displayed `1.23456789`, while
the full unrounded spelling does not. `N/A` matches explicit missing/non-finite
values, but not absent keys' blank cells.

Storage is O(rows) for row maps plus on-demand normalized display text; no source
records are copied. Sorting uses O(rows) temporary keys and O(rows log rows)
comparisons without Qt callbacks. Filtering scans cached cells; cache creation
is proportional to the total displayed values/text. These are synchronous
operations, not background jobs.

## Verification and widget lifecycle

The focused suite passes **61 tests**. It retains the original 46 cases, with the
selection expectation updated to the documented reset contract, plus mapping,
reset-signal, cache, Qt model-contract and widget-lifecycle regressions.
Coverage includes all 12,037 input rows, queries past row 10,000, mixed numeric
precision/booleans/NumPy values, stable missing/tie ordering, sparse schemas,
Unicode/literal search, original list/dictionary identity and the exact
ObjectEditor call. A counting source confirms zero Qt cell-access calls during
bulk sort/search. Qt's QAbstractItemModelTester checks reset/view contracts.

QtCore model tests create no QApplication/QCoreApplication in the pytest process.
Four separate offscreen subprocesses, with faulthandler, test QWidget/QTableView
lifecycle: normal main-function return, explicit window deletion, explicit
QApplication deletion, and deferred window deletion. Each has both a main-window
table and child-dialog table with active sort/search. All exit 0. Initial isolated
probes used 100,000 rows per table; maintained lifecycle tests use 1,000 per table.
They do not import VTK or Weiview's MainWindow. A separate import test checks that
numerical modules remain Qt-independent and model use does not import QtWidgets.

The broader acceptance run was performed by the integrator, not these tests.
The integrator reported successful real-data/100k workflows and exit 0 after
closing/restoring settings, scheduling window deletion, and processing
DeferredDelete events before QApplication destruction. Earlier implicit teardown
crashed at main-function return. Isolated model/widget tests did not reproduce
that crash; no speculative model lifecycle fix was made. Application shutdown
ordering remains the caller's responsibility.

Run only this bounded suite from the project root in PowerShell:

```powershell
$statsTemp = Join-Path (Get-Location) 'temp\feature-stats'
New-Item -ItemType Directory -Path $statsTemp -Force | Out-Null
$env:TMP = $statsTemp
$env:TEMP = $statsTemp
$env:TMPDIR = $statsTemp
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:QT_QPA_PLATFORM = 'offscreen'
.\.venv\Scripts\python.exe -B -m pytest tests/test_statistics_model.py -q -p no:cacheprovider --basetemp "$statsTemp\pytest"
```

## Measured 100,000-row benchmark

Measured 2026-10-28 on Windows 11 build 26200, Python 3.13.13, PyQt 5.15.11 /
Qt 5.15.2, NumPy 2.4.6. The same prebuilt six-column dataset as the original
benchmark is used: id, shuffled finite float value, label, frame, channel, unit.
Imports, input creation, per-run preparation and garbage collection are outside
timed regions. Every operation runs five times with equivalent initial state;
sort calls actually change order rather than timing repeated no-ops. Cold search
includes building all normalized text; warm search uses an existing cache. Reset
with active sorting/search includes rebuilding keys, text and both row maps.

| Operation | Median | Min–max (5 runs) |
| --- | ---: | ---: |
| Model + proxy creation, set rows, build maps | 29.616 ms | 29.534–29.920 ms |
| Unattached source reset | 24.375 ms | 23.566–24.457 ms |
| Attached reset, empty query and no sort | 30.388 ms | 29.162–31.244 ms |
| Numeric ascending sort, shuffled floats | 152.619 ms | 150.031–155.414 ms |
| Numeric descending sort, shuffled floats | 155.220 ms | 153.577–171.296 ms |
| Cold six-column display search | 313.059 ms | 306.889–340.901 ms |
| Warm display search, reused text cache | 74.678 ms | 65.099–78.785 ms |
| Source reset with active sort and search | 500.053 ms | 492.430–531.291 ms |

The previous comparison-callback implementation took 10,720.390 ms for the same
ascending sort and 1,706.712 ms for search (one measurement each). Its setup/reset
medians were 62.128/25.175 ms. The new sort/search measurements meet the requested
1–2 second target for this dataset on this host; timing is not a portable test
threshold and depends on row count, value types, text length and machine load.

These are **model-core timings**, without widgets, painting, scrolling or column
autosizing. Separately, the integrator reported 92 ms reset/first-paint and 138 ms
sort/paint for the 100k-row acceptance workflow, using a different three-column
dataset. Those caller-reported GUI results are not the model benchmark and are
not treated as directly comparable. No VTK acceptance workflow was rerun here.

The benchmark printed to stdout from a temporary script under
`temp/feature-stats`; the script was removed after its results were recorded.
For reproduction, pipe the following Python code to
`.\.venv\Scripts\python.exe -B -` from the project root after the environment
setup above. It also checks row identity, sorted endpoints and mapping results.

```python
import gc
import platform
import statistics
import sys
from time import perf_counter
import numpy as np
from PyQt5 import QtCore
from weiview.statistics_model import StatisticsModel, StatisticsProxy

n = 100_000
rows = [dict(id=i, value=((i * 7919) % n - 50000) / 13,
             label=f'object-{i}', frame=i % 10, channel=i % 5, unit='µm')
        for i in range(n)]
print('platform:', platform.platform())
print('python:', sys.version.split()[0], 'numpy:', np.__version__,
      'PyQt:', QtCore.PYQT_VERSION_STR, 'Qt:', QtCore.QT_VERSION_STR)
print('rows:', n, 'columns:', len(rows[0]), 'application:', QtCore.QCoreApplication.instance())
print('timings exclude imports, input generation, preparation, GC and post-run assertions; no widgets/paint')


def create():
    source = StatisticsModel()
    source.set_rows(rows)
    proxy = StatisticsProxy()
    proxy.setSourceModel(source)
    assert proxy.rowCount() == n
    return source, proxy


def report(label, prepare, operation, check, repeats=5):
    samples = []
    for _ in range(repeats):
        context = prepare()
        gc.collect()
        start = perf_counter()
        result = operation(context)
        elapsed = (perf_counter() - start) * 1000
        check(context, result)
        samples.append(elapsed)
        del result, context
    print(f'{label}: n={repeats}; median_ms={statistics.median(samples):.3f}; '
          f'min_ms={min(samples):.3f}; max_ms={max(samples):.3f}; '
          f'samples_ms={[round(s, 3) for s in samples]}', flush=True)


def check_full(context, result):
    source, proxy = result if context is None else context
    assert source._rows is rows
    assert proxy.rowCount() == n
    assert source.row_record(proxy.mapToSource(proxy.index(99999, 0)).row()) is rows[proxy.source_row(99999)]


def unattached():
    source = StatisticsModel()
    source.set_rows(rows)
    return source


def check_unattached(source, result):
    assert source.rowCount() == n
    assert source._rows is rows


def reset_pair(pair):
    pair[0].set_rows(rows)
    return pair[1].rowCount()


def sorted_pair():
    pair = create()
    pair[1].sort(1)
    return pair


def searched_pair():
    pair = sorted_pair()
    pair[1].set_query('OBJECT-99998')
    return pair


def check_sorted(pair, result):
    source, proxy = pair
    assert proxy.rowCount() == n
    first = next(proxy.visible_rows())['value']
    expected = -50000 / 13 if proxy.sortOrder() == QtCore.Qt.AscendingOrder else 49999 / 13
    assert first == expected
    assert proxy.mapFromSource(source.index(proxy.source_row(99), 1)) == proxy.index(99, 1)


def check_search(pair, result):
    source, proxy = pair
    assert proxy.rowCount() == 1
    assert next(proxy.visible_rows()) is rows[99999]
    assert proxy.mapFromSource(source.index(99999, 0)) == proxy.index(0, 0)


def check_active_reset(pair, result):
    assert pair[1].rowCount() == 1
    assert next(pair[1].visible_rows()) is rows[99998]


report('create model + proxy + map', lambda: None, lambda _: create(), check_full)
report('unattached model reset', unattached, lambda source: source.set_rows(rows), check_unattached)
report('attached unsorted/unfiltered reset + count', create, reset_pair, check_full)
report('numeric ascending sort, 100k shuffled floats', create, lambda pair: pair[1].sort(1), check_sorted)
report('numeric descending sort, 100k shuffled floats', sorted_pair,
       lambda pair: pair[1].sort(1, QtCore.Qt.DescendingOrder), check_sorted)
report('cold search: normalize six columns + filter', sorted_pair,
       lambda pair: pair[1].set_query('OBJECT-99999'), check_search)
report('warm search: reuse normalized text', searched_pair,
       lambda pair: pair[1].set_query('OBJECT-99999'), check_search)
report('source reset with active sort and search', searched_pair, reset_pair, check_active_reset)
assert QtCore.QCoreApplication.instance() is None
assert 'PyQt5.QtWidgets' not in sys.modules

```

Qt references: [QAbstractTableModel](https://doc.qt.io/archives/qt-5.15/qabstracttablemodel.html)
and [Qt 5 QAbstractProxyModel source and reset contract](https://github.com/qt/qtbase/blob/5.15/src/corelib/itemmodels/qabstractproxymodel.cpp).
