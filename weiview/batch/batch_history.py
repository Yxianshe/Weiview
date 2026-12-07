"""Read-only batch history: runner rows -> VantagePlot, independent of the host."""
import copy
import csv
import json
from collections import Counter
from numbers import Integral, Real
from pathlib import Path

import numpy as np
from PyQt5 import QtCore, QtWidgets

from weiview.measurements.statistics_model import StatisticsModel, StatisticsProxy
from weiview.measurements.vantage_plot import VantagePlot
from weiview.measurements.vantage_stats import summarize, time_summary
from weiview.app.widgets import NoWheelEdits, heading, note


_STATUS = dict(pending='待处理', not_started='未开始', running='运行中', ok='已完成',
               error='失败', cancelled='已取消', disabled='已禁用', skipped='已跳过',
               awaiting_result='等待结果', writing='写入中')


def _status(value):
    return _STATUS.get(str(value), str(value or '未知'))


def _channel(value):
    return f'C{value + 1}' if _frame(value) else (_text(value) or '—')


def _elapsed(value):
    return f'{value:.4g}' if _finite(value) else '—'


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and np.isfinite(value)


def _frame(value):
    return isinstance(value, Integral) and not isinstance(value, (bool, np.bool_)) and value >= 0


def _text(value):
    return json.dumps(value, ensure_ascii=False, default=str) if isinstance(value, (dict, list, tuple)) else ('' if value is None else str(value))


def _measure(key):
    name = str(key).lower()
    return (not name.startswith('_') and name not in
            {'id', 'frame', 'channel', 'channel_b', 'sourceids', 'source_ids', 'label', 'label_id'}
            and not name.endswith(('_id', '_ids')))


def _combo(items, name):
    widget = QtWidgets.QComboBox()
    widget.setAccessibleName(name)
    widget.setMinimumContentsLength(9)
    widget.setSizeAdjustPolicy(widget.AdjustToMinimumContentsLengthWithIcon)
    for title, value in items:
        widget.addItem(title, value)
    widget.currentTextChanged.connect(widget.setToolTip)
    return widget


class BatchHistoryDialog(QtWidgets.QDialog):
    """Inspect a manifest without constructing a Dataset or touching its parent.

    ``manifest`` is a runner manifest mapping (a manifest path is also accepted).
    ``rows`` and JSON retain original identities; plot grouping is a separate copy.
    Project opening and retry requests are handled by the host.
    """

    openProjectRequested = QtCore.pyqtSignal(str)
    retryRequested = QtCore.pyqtSignal(object)

    def __init__(self, manifest, parent=None):
        super().__init__(parent)
        self.manifest = {}
        self.manifest_path = None
        self.rows, self.plot_rows, self.summary_rows, self.time_rows = [], [], [], []
        self._loaded = False
        self._history_valid = False
        self._retry_available = True
        self._building = True
        self.setWindowTitle('批处理历史 · 文件、步骤与统计')
        self.resize(1160, 800)
        self.setMinimumSize(700, 500)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(12, 10, 12, 10)
        outer.setSpacing(7)
        outer.addWidget(heading('批处理历史 · 可追溯结果'))
        self.run_info = note('')
        self.run_info.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        outer.addWidget(self.run_info)
        self.run_path = QtWidgets.QLineEdit()
        self.run_path.setReadOnly(True)
        self.run_path.setAccessibleName('批处理输出目录')
        outer.addWidget(self.run_path)

        self.tabs = QtWidgets.QTabWidget()
        outer.addWidget(self.tabs, 1)
        self.file_table = QtWidgets.QTreeWidget()
        self.file_table.setAccessibleName('文件与步骤进度表')
        self.file_table.setHeaderLabels(['文件 / 步骤', '状态', '实际 T', '通道', '记录', '耗时 / s', '错误 / 说明'])
        self.file_table.headerItem().setToolTip(2, '显示 T = 原始帧 + 1；完整行和 JSON 保留原始零基帧号。')
        self.file_table.setAlternatingRowColors(True)
        self.file_table.setUniformRowHeights(True)
        self.file_table.setSelectionMode(self.file_table.SingleSelection)
        self.file_table.setHorizontalScrollMode(self.file_table.ScrollPerPixel)
        self.file_table.header().setStretchLastSection(False)
        for column, width in enumerate((285, 100, 105, 90, 80, 100, 290)):
            self.file_table.setColumnWidth(column, width)
        self.tabs.addTab(self.file_table, '文件 / 步骤')

        graph = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(graph)
        layout.setContentsMargins(4, 6, 4, 4)
        self.controls = QtWidgets.QScrollArea()
        self.controls.setWidgetResizable(True)
        self.controls.setMinimumWidth(195)
        self.controls.setMaximumWidth(245)
        self.controls.setAccessibleName('图表变量设置')
        panel = QtWidgets.QWidget()
        panel_layout = QtWidgets.QVBoxLayout(panel)
        panel_layout.setContentsMargins(5, 4, 8, 4)
        panel_layout.setSizeConstraint(panel_layout.SetMinimumSize)
        form = QtWidgets.QFormLayout()
        self.field_form = form
        form.setRowWrapPolicy(form.WrapAllRows)
        form.setContentsMargins(0, 0, 0, 0)
        panel_layout.addLayout(form)
        self.mode = _combo([('1D · 直方图', 'histogram'), ('Box · 箱线图', 'box'),
                            ('2D · 散点图', 'scatter'), ('Time · 实际 T', 'time')], '图表类型')
        self.x_field = _combo([], '统计量 / X')
        self.y_field = _combo([], '散点 Y')
        self.bins = QtWidgets.QSpinBox()
        self.bins.setRange(1, 512)
        self.bins.setValue(32)
        self.bins.setKeyboardTracking(False)
        self.bins.setAccessibleName('直方图区间数')
        for label, widget in (('视图', self.mode), ('统计量 / X', self.x_field),
                              ('散点 Y', self.y_field), ('直方图区间数', self.bins)):
            form.addRow(label, widget)
        self.plot_note = note('各源文件、步骤、来源 ID 与单位分别分组。Time 为实际 T 的均值 ± SD，空缺 T 不插值。')
        panel_layout.addWidget(self.plot_note)
        panel_layout.addStretch()
        self.controls.setWidget(panel)
        layout.addWidget(self.controls)
        self.plot = VantagePlot()
        self.plot.setMinimumSize(250, 180)
        layout.addWidget(self.plot, 1)
        self.tabs.addTab(graph, '统计图表')
        self.data_model, self.data_table = self._table('完整统计行')
        self.summary_model, self.summary_table = self._table('描述统计 / 实际 T')
        self.tabs.addTab(self.data_table, '完整行')
        self.tabs.addTab(self.summary_table, '统计汇总')
        self.metadata = QtWidgets.QPlainTextEdit()
        self.metadata.setReadOnly(True)
        self.metadata.setLineWrapMode(self.metadata.NoWrap)
        self.metadata.setAccessibleName('原始 manifest 与选中文件步骤元数据')
        self.tabs.addTab(self.metadata, 'JSON 元数据')
        self.status = note('')
        self.status.setAccessibleName('历史窗口状态')
        self.status.setMaximumHeight(52)
        self.status.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        outer.addWidget(self.status)
        footer = QtWidgets.QGridLayout()
        outer.addLayout(footer)
        self.reload_button = self._button('重新读取', self.reload_history)
        self.open_button = self._button('打开结果工程', self.open_selected_project)
        self.retry_button = self._button('重试未完成', self.retry_unfinished)
        self.export_button = self._button('导出完整 CSV…', self._csv_dialog)
        self.json_button = self._button('导出 JSON…', self._json_dialog)
        self.chart_button = self._button('导出图表…', self._chart_dialog)
        self.close_button = self._button('关闭', self.reject)
        for i, button in enumerate((self.reload_button, self.open_button, self.retry_button, self.export_button,
                                     self.json_button, self.chart_button, self.close_button)):
            footer.addWidget(button, 0, i)
        self._wheel_guard = NoWheelEdits(self)
        self.open_button.setEnabled(False)
        self.retry_button.setEnabled(False)
        self.json_button.setEnabled(False)
        for widget in (self.mode, self.x_field, self.y_field, self.bins, self.bins.lineEdit()):
            widget.installEventFilter(self._wheel_guard)
        for widget in (self.mode, self.x_field, self.y_field):
            widget.currentIndexChanged.connect(self.update_plot)
        self.bins.valueChanged.connect(self.update_plot)
        self.file_table.currentItemChanged.connect(self._selection_changed)
        self.file_table.itemDoubleClicked.connect(lambda *_: self.open_selected_project())
        self._building = False
        if isinstance(manifest, (str, Path)):
            self.load_manifest(manifest)
        else:
            self.set_manifest(manifest)

    def _button(self, text, slot):
        button = QtWidgets.QPushButton(text)
        button.setAccessibleName(text.replace('…', ''))
        button.setToolTip(text)
        button.setAutoDefault(False)
        button.clicked.connect(slot)
        return button

    def _table(self, name):
        model = StatisticsModel(self)
        proxy = StatisticsProxy(self)
        proxy.setSourceModel(model)
        table = QtWidgets.QTableView()
        table.setModel(proxy)
        table.setSortingEnabled(True)
        table.setAlternatingRowColors(True)
        table.setShowGrid(False)
        table.setSelectionBehavior(table.SelectRows)
        table.setAccessibleName(name)
        table.verticalHeader().hide()
        table.horizontalHeader().setDefaultSectionSize(145)
        table.setHorizontalScrollMode(table.ScrollPerPixel)
        return model, table

    def _message(self, message):
        self.status.setText(message)
        self.status.setToolTip(message)

    def load_manifest(self, path):
        """Read a manifest with the runner's validator; errors remain retryable."""
        self.manifest_path = Path(path)
        try:
            from weiview.batch.batch_runner import load_history
            manifest = load_history(path)
        except Exception as exc:
            self._history_valid = False
            self._update_retry_button()
            self._clear_rows()
            self._message(f'历史读取失败：{exc}。可重新读取。')
            return False
        return self._set_manifest(manifest)

    def set_manifest(self, manifest):
        """Replace the read-only snapshot, then read all canonical runner rows."""
        self.manifest_path = None
        return self._set_manifest(manifest)

    def _set_manifest(self, manifest):
        self._history_valid = True
        self.manifest = copy.deepcopy(manifest)
        self._populate_files()
        self._update_retry_button()
        return self._read_rows()

    def reload_history(self):
        return self.load_manifest(self.manifest_path) if self.manifest_path else self._read_rows()

    def _populate_files(self):
        self.file_table.clear()
        files = self.manifest.get('files', [])
        counts = Counter(str(file.get('status', 'unknown')) for file in files)
        self.run_info.setText(f"{self.manifest.get('run_id', '—')} · {_status(self.manifest.get('status'))} · "
                              + ' / '.join(f'{_status(status)} {count}' for status, count in counts.items()))
        self.run_info.setToolTip(f"开始：{self.manifest.get('started_at', '—')}\n结束：{self.manifest.get('finished_at', '—')}")
        if self.manifest.get('retry_of'):
            self.run_info.setText(self.run_info.text() + f" · 重试自 {self.manifest['retry_of']}")
        self.run_path.setText(str(self.manifest.get('run_dir', '')))
        self.run_path.setToolTip(self.run_path.text())
        self.run_path.setCursorPosition(0)
        for file in files:
            source = Path(file.get('source') or '—')
            item = self._progress_item(file, f'{source.name} · {source.parent}', file)
            self.file_table.addTopLevelItem(item)
            for step in file.get('steps', []):
                name = str(step.get('name') or step.get('kind') or '未命名步骤')
                item.addChild(self._progress_item(step, name, file, step))
            item.setExpanded(True)
        self.metadata.setPlainText(json.dumps(self.manifest, ensure_ascii=False, indent=2))
        self.json_button.setEnabled(bool(self.manifest))
        if files:
            self.file_table.setCurrentItem(self.file_table.topLevelItem(0))
        else:
            self.open_button.setEnabled(False)

    def _progress_item(self, data, title, file, step=None):
        frames = data.get('frames', [])
        times = ', '.join(str(t + 1) for t in frames if _frame(t)) if isinstance(frames, (list, tuple)) else _text(frames)
        reason = _text(data.get('reason'))
        reason = {'cancelled': '运行已取消', 'stop_on_error': '遇到失败后停止'}.get(reason, reason)
        item = QtWidgets.QTreeWidgetItem([title, _status(data.get('status')), times or '—',
                                         _channel(data.get('channel')) + (f" / {_channel(data['channel_b'])}" if data.get('channel_b') is not None else ''),
                                         str(len(data['records'])) if isinstance(data.get('records'), list) else _text(data.get('records')),
                                         _elapsed(data.get('elapsed_s')), _text(data.get('error') or reason or data.get('details'))])
        item.setData(0, QtCore.Qt.UserRole, (file, step))
        metadata = json.dumps(dict(file=file, step=step), ensure_ascii=False, indent=2)
        for column in range(item.columnCount()):
            item.setToolTip(column, metadata)
        return item

    def _selected_project(self):
        item = self.file_table.currentItem()
        if item is None:
            return None
        file, step = item.data(0, QtCore.Qt.UserRole)
        if file.get('status') != 'ok' or step is not None and step.get('status') != 'ok' or not file.get('project'):
            return None
        path = Path(file['project'])
        if not path.is_absolute():
            root = self.manifest.get('run_dir')
            if not root:
                return None
            path = Path(root) / path
        return path if path.suffix.lower() == '.weiview' and path.is_file() else None

    def _selection_changed(self, *_):
        self.open_button.setEnabled(self._selected_project() is not None)
        item = self.file_table.currentItem()
        if item is not None:
            self.metadata.setPlainText(json.dumps(dict(manifest=self.manifest, selected=item.data(0, QtCore.Qt.UserRole)), ensure_ascii=False, indent=2))

    def open_selected_project(self):
        """Emit only for an existing project of a completed file/selected step."""
        path = self._selected_project()
        self.open_button.setEnabled(path is not None)
        if path is None:
            self._message('所选文件未成功完成，或结果工程不存在；可检查路径后重新读取。')
            return False
        self.openProjectRequested.emit(str(path))
        self._message(f'已请求打开：{path}')
        return True

    def set_retry_available(self, enabled):
        self._retry_available = bool(enabled)
        self._update_retry_button()

    def _update_retry_button(self):
        from weiview.batch.batch_runner import retry_batch_sources

        sources = ()
        tooltip = '本次记录没有可重试的输入。'
        directory = self.manifest.get('run_dir')
        if self.manifest_path is not None and self._history_valid:
            try:
                sources = retry_batch_sources(self.manifest)
                if sources and (not isinstance(directory, str) or not Path(directory).is_absolute()):
                    raise ValueError('历史记录缺少有效输出位置，请从输入页重新运行。')
            except ValueError as error:
                sources = ()
                tooltip = str(error)
        self.retry_button.setEnabled(self._retry_available and bool(sources))
        self.retry_button.setText(f'重试未完成（{len(sources)}）' if sources else '重试未完成')
        if sources:
            root = Path(directory).parent
            tooltip = f'使用此次运行保存的流程，只处理失败、取消或未执行的文件。\n新运行目录将建在 {root}'
        self.retry_button.setToolTip(tooltip)

    def retry_unfinished(self):
        if self.retry_button.isEnabled():
            self.retryRequested.emit(self.manifest)

    def _clear_rows(self):
        self._loaded = False
        self.rows, self.plot_rows, self.summary_rows, self.time_rows = [], [], [], []
        self.data_model.set_rows([])
        self.summary_model.set_rows([])
        self.plot.clear()
        self.export_button.setEnabled(False)
        self.chart_button.setEnabled(False)

    def _read_rows(self):
        self._clear_rows()
        try:
            from weiview.batch.batch_runner import history_rows
            rows = list(history_rows(self.manifest))
        except Exception as exc:
            self._message(f'统计读取失败：{exc}。文件状态仍可查看，可重新读取。')
            return False
        self.rows = rows
        self._loaded = True
        self._group_labels = {}
        groups = {}
        step_names = {(_text(file.get('source')), _text(step.get('id'))): step.get('name')
                      for file in self.manifest.get('files', []) for step in file.get('steps', [])}
        for row in rows:
            # Opaque source IDs must not pass through a numeric array or float.
            names = ('_source_file', '_step_id', '_v_source', '_v_unit', '_v_kind')
            component_names=('component','component_name') if row.get('_v_kind')=='cell_model' else ()
            identity = tuple((type(row.get(key)).__name__, _text(row.get(key))) for key in names+component_names)
            if identity not in groups:
                source, step, sid, unit, kind = (_text(row.get(key)) for key in names)
                full = f'{len(groups) + 1} · {source} · {step} · source {sid} · {unit} · {kind}'
                if component_names:full+=f" · {row.get('component')} · {row.get('component_name')}"
                groups[identity] = full
                path = Path(source)
                name = row.get('_v_name') or step_names.get((source, step)) or kind or '统计'
                label = f'{len(groups)} · {path.parent.name}/{path.name} · {name} · {unit}'
                if component_names:label+=f" · {row.get('component_name')} ({row.get('component')})"
                self._group_labels[full] = label
            self.plot_rows.append(dict(row, _v_group=groups[identity]))
        self.data_model.set_rows(self.rows)
        keys = list(dict.fromkeys(key for row in rows for key, value in row.items() if _measure(key) and _finite(value)))
        self._building = True
        for combo, default in ((self.x_field, 'volume'), (self.y_field, 'x')):
            previous = combo.currentData()
            combo.clear()
            for key in keys:
                combo.addItem(key, key)
            index = combo.findData(previous if previous in keys else default)
            combo.setCurrentIndex(max(0, index) if keys else -1)
        self._building = False
        self.update_plot()
        return True

    def update_plot(self, *_):
        if self._building:
            return
        mode, key = self.mode.currentData(), self.x_field.currentData()
        form = self.field_form
        for widget, visible in ((self.y_field, mode == 'scatter'), (self.bins, mode == 'histogram')):
            widget.setVisible(visible)
            form.labelForField(widget).setVisible(visible)
        self.summary_rows, self.time_rows = [], []
        if not self._loaded or not self.rows or key is None:
            self.plot.clear()
            self.summary_model.set_rows([])
            self.export_button.setEnabled(self._loaded and bool(self.rows))
            self.chart_button.setEnabled(False)
            self._message('暂无可绘制统计量；文件 / 步骤与 JSON 可查看，可重新读取。')
            return
        samples = {row['_v_group']: row for row in self.plot_rows}
        for result in summarize(self.plot_rows, key):
            exemplar = samples[result['_v_group']]
            result.update({name: exemplar.get(name) for name in ('_source_file', '_step_id', '_v_source', '_v_unit', '_v_kind')})
            if exemplar.get('_v_kind')=='cell_model':result.update({name:exemplar.get(name) for name in ('component','component_name')})
            result['measure'] = key
            self.summary_rows.append(result)
        valid_time = [row for row in self.plot_rows if _frame(row.get('_v_frame'))]
        time_key = f'mean({key})' if key in ('sd', 'count') else key
        for result in time_summary(valid_time, key):
            exemplar = samples[result['_v_group']]
            result.update({name: exemplar.get(name) for name in ('_source_file', '_step_id', '_v_source', '_v_unit', '_v_kind')})
            if exemplar.get('_v_kind')=='cell_model':result.update({name:exemplar.get(name) for name in ('component','component_name')})
            result['measure'] = key
            result[time_key] = result['value']
            self.time_rows.append(result)
        view_rows = self.time_rows if mode == 'time' else self.plot_rows
        many=len(self._group_labels)>6
        labels={full:f'组 {index}' if many else label for index,(full,label) in enumerate(self._group_labels.items(),1)}
        display = [dict(row, _v_group=labels[row['_v_group']]) for row in view_rows]
        if mode == 'time':
            self.plot.set_data(mode, display, y=time_key)
        else:
            self.plot.set_data(mode, display, x=key, y=self.y_field.currentData(), bins=self.bins.value())
        if many and self.plot.axes.get_legend() is not None:
            handles,titles=self.plot.axes.get_legend_handles_labels()
            self.plot.axes.legend(handles[:12],titles[:12],ncol=3,fontsize=8,loc='upper right')
            self.plot.refresh_theme()
        self.plot_note.setText('各源文件、步骤、来源 ID 与单位分别分组。Time 为实际 T 的均值 ± SD，空缺 T 不插值。'+
            ('组数较多，图例使用编号并最多列12组；完整组名见图表提示和统计汇总。' if many else ''))
        self.summary_model.set_rows(self.time_rows if mode == 'time' else self.summary_rows)
        self.export_button.setEnabled(True)
        self.chart_button.setEnabled(self.plot.valid_count > 0)
        self.plot.canvas.setToolTip('\n'.join(f'{labels[full]} · {label}: {full}' for full, label in self._group_labels.items()))
        suffix = f' · 无有效 T 的行 {len(self.rows) - len(valid_time)}' if mode == 'time' else ''
        self._message(f'完整行 {len(self.rows):,} · 来源 / 步骤组 {len(samples)} · 图表有效 {self.plot.valid_count:,}{suffix}；CSV 导出全部行。')

    @staticmethod
    def _write_csv(path, rows):
        columns = list(dict.fromkeys(key for row in rows for key in row))
        with Path(path).open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows({key: _text(value) for key, value in row.items()} for row in rows)

    def export_csv(self, path):
        """Write every raw row, description, actual-T means and exact manifest."""
        if not self._loaded or not self.rows:
            self._message('无可导出的统计行；请重新读取结果。')
            return False
        path = Path(path)
        try:
            self._write_csv(path, self.rows)
            self._write_csv(path.with_name(path.stem + '-summary.csv'), self.summary_rows)
            self._write_csv(path.with_name(path.stem + '-time.csv'), self.time_rows)
            path.with_name(path.stem + '-manifest.json').write_text(json.dumps(self.manifest, ensure_ascii=False, indent=2), encoding='utf-8')
        except (OSError, ValueError, TypeError) as exc:
            self._message(f'CSV 导出失败：{exc}。可能已有部分文件写入，可选择其他路径重试。')
            return False
        self._message(f'已导出全部 {len(self.rows):,} 行及统计、Time、manifest：{path}')
        return True

    def export_manifest(self, path):
        try:
            Path(path).write_text(json.dumps(self.manifest, ensure_ascii=False, indent=2), encoding='utf-8')
        except (OSError, ValueError, TypeError) as exc:
            self._message(f'JSON 导出失败：{exc}。可选择其他路径重试。')
            return False
        self._message(f'已导出运行记录 · {path}')
        return True

    def export_chart(self, path):
        if not self._loaded or not self.plot.valid_count:
            self._message('当前没有有效图表；请选择统计量或重新读取。')
            return False
        try:
            self.plot.save_to(path)
            metadata = dict(manifest=self.manifest, mode=self.mode.currentData(), measure=self.x_field.currentData(),
                            y=self.y_field.currentData(), bins=self.bins.value(), groups=self._group_labels,
                            full_rows=len(self.rows), valid=self.plot.valid_count, displayed=self.plot.displayed_count,
                            time='zero-based raw _v_frame; displayed T = _v_frame + 1; mean ± descriptive SD')
            Path(str(path) + '.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
        except (OSError, ValueError, TypeError) as exc:
            self._message(f'图表导出失败：{exc}。可选择其他路径重试。')
            return False
        self._message(f'已导出 300 dpi 图表与来源 / 步骤元数据：{path}')
        return True

    def _csv_dialog(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, '导出完整统计行与汇总', '', 'CSV (*.csv)')
        if path:
            self.export_csv(path)

    def _json_dialog(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, '导出原始 manifest', '', 'JSON (*.json)')
        if path:
            self.export_manifest(path)

    def _chart_dialog(self):
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, '导出当前图表', '', 'PNG (*.png);;SVG (*.svg)')
        if path:
            self.export_chart(path)
