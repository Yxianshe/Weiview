"""独立强度重心重定位：后台只生成预览，显式提交交由宿主管理。"""
from copy import deepcopy
from numbers import Integral
from threading import Event

import numpy as np
from PyQt5 import QtCore, QtWidgets

from weiview.spots.spot_recenter import recenter_spots
from weiview.measurements.statistics_model import StatisticsModel
from weiview.app.widgets import ParameterNumber, heading, note


class RecenterReportModel(StatisticsModel):
    """固定列、借用 Core 报告行；仅对请求的单元格取值与格式化。"""

    COLUMNS = ('实例 ID', '原 X', '原 Y', '原 Z', '新 X', '新 Y', '新 Z', '位移', '状态', '原因', '背景值')
    STATUS_NAMES = {'moved': '已移动', 'unchanged': '未移动', 'skipped': '保留原位'}
    REASON_NAMES = {'no_finite_voxels': '无有限体素', 'no_shell': '无有限外壳体素',
                    'no_positive_mass': '无正残差质量', 'already_centered': '重心与原中心相同',
                    'unrepresentable_intensity': '强度超出可靠数值范围', 'centroid': '强度重心'}

    def __init__(self, parent=None):
        super().__init__(parent)
        self.columns = self.COLUMNS

    def set_rows(self, rows):
        self.beginResetModel()
        self._rows = rows
        self.endResetModel()

    def _value(self, index):
        row, column = self._rows[index.row()], index.column()
        if column == 0:
            return row['id']
        if 1 <= column <= 3:
            return row['old_point'][column - 1]
        if 4 <= column <= 6:
            return row['new_point'][column - 4]
        return row[('shift', 'status', 'reason', 'background')[column - 7]]

    def data(self, index, role=QtCore.Qt.DisplayRole):
        if role in (QtCore.Qt.DisplayRole, QtCore.Qt.ToolTipRole) and self._valid_index(index):
            value = self._value(index)
            if role == QtCore.Qt.ToolTipRole:
                row=self._rows[index.row()]
                if index.column()==0 and 'radii_xyz' in row:
                    return f"{value}\nXYZ半轴：{row['radii_xyz']}\n搜索XYZ半轴：{row['search_radii_xyz']}"
                return str(value)
            if index.column() == 8:
                value = self.STATUS_NAMES.get(value, value)
            elif index.column() == 9:
                value = self.REASON_NAMES.get(value, value)
            if value is None:
                return '—'
            return format(float(value), '.8g') if isinstance(value, (float, np.floating)) else str(value)
        return super().data(index, role)


class SpotRecenterDialog(QtWidgets.QDialog):
    """绑定显式实例选择；不复制整幅图像，不建立自己的场景历史。"""

    METHOD = 'independent_intensity_centroid'

    @property
    def running(self):
        return bool(self._running or self._applying)

    def __init__(self, host, obj, ids):
        values = tuple(ids) if ids is not None else ()
        if not values or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, Integral) or i <= 0 for i in values):
            raise ValueError('请明确选择至少一个正整数斑点 ID。')
        selected = tuple(dict.fromkeys(int(i) for i in values))
        if (host.dataset is None or obj.get('kind') != 'spots'
                or not any(item is obj for item in host.objects)
                or not set(selected).issubset(row['id'] for row in obj['result']['rows'])):
            raise ValueError('所选 ID 必须属于当前数据中的同一个斑点对象。')
        if obj.get('cell_model') or 'cell_parent' in obj:
            raise ValueError('细胞组合为冻结快照，请先复制为独立斑点后重定位。')
        super().__init__(host)
        self.host, self.obj, self.ids = host, obj, selected
        self.preview_result = self.preview_report = None
        self._context = None
        self._generation = 0
        self._running = self._applying = self._closed = False
        self._task_enabled = not host.busy
        self._cancel_event = None
        self.setWindowTitle('维观 · 斑点重定位')
        self.resize(900, 700)
        self.setMinimumSize(600, 400)
        self._build_ui()
        self._sync_controls()
        from weiview.app.screen_layout import fit_dialog_size
        fit_dialog_size(self)

    def _build_ui(self):
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        layout.addWidget(heading('独立强度重心重定位'))
        self.source_label = note(f'{self.obj["name"]} · 已选 {len(self.ids)} 个斑点 · '
                                 f'T {self.obj["frame"] + 1} · 通道 {self.obj["channel"] + 1} · '
                                 f'XYZ / 位移单位：{self.host.dataset.unit}')
        layout.addWidget(self.source_label)

        self.parameter_scroll = QtWidgets.QScrollArea()
        self.parameter_scroll.setWidgetResizable(True)
        self.parameter_scroll.setMaximumHeight(220)
        self.parameter_scroll.setMinimumHeight(100)
        body = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(body)
        form.setFieldGrowthPolicy(form.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(form.WrapLongRows)
        self.search_scale = ParameterNumber(1.5)
        shape='椭球' if 'radii_xyz' in self.obj['result'] else '球'
        self.search_scale.setAccessibleName('搜索半径倍数')
        self.search_scale.setToolTip(f'相对原斑点各轴半径的搜索{shape}倍数；必须为有限正数。')
        form.addRow('搜索半径 / 原半径', self.search_scale)
        self.background = QtWidgets.QComboBox()
        self.background.addItem('外壳强度中位数', 'shell_median')
        self.background.addItem('零背景', 'zero')
        self.background.setAccessibleName('背景估计')
        form.addRow('背景估计', self.background)
        self.shell_fraction = ParameterNumber(.75)
        self.shell_fraction.setAccessibleName('外壳内半径比例')
        self.shell_fraction.setToolTip(f'外壳内半径 / 搜索{shape}半径；各轴使用相同比例，范围 [0, 1)。')
        self.shell_label = QtWidgets.QLabel('外壳内半径 / 搜索半径')
        form.addRow(self.shell_label, self.shell_fraction)
        form.addRow(note(f'在原中心周围的固定物理{shape}内，使用有限原始体素的非负残差强度计算重心。'
                         '半径与 ID 保持；预览只列报告，点击“应用”后才更新场景。'
                         '这是独立方法，不声称复现专有 Recenter 算法。'))
        self.parameter_scroll.setWidget(body)
        layout.addWidget(self.parameter_scroll)

        layout.addWidget(QtWidgets.QLabel('预览报告 · 每个所选 ID 一行，可横向滚动查看全部坐标与原因'))
        self.report_table = QtWidgets.QTableView()
        self.report_model = RecenterReportModel(self.report_table)
        self.report_table.setModel(self.report_model)
        self.report_table.setEditTriggers(self.report_table.NoEditTriggers)
        self.report_table.setSelectionBehavior(self.report_table.SelectRows)
        self.report_table.setAlternatingRowColors(True)
        self.report_table.verticalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Fixed)
        self.report_table.verticalHeader().hide()
        self.report_table.setMinimumHeight(120)
        self.report_table.setWordWrap(False)
        for col in range(11):
            self.report_table.setColumnWidth(col, 90 if col else 155)
        self.report_table.setColumnWidth(9, 210)
        layout.addWidget(self.report_table, 1)
        self.status = note('先预览并核对逐 ID 报告，再显式应用；最近两次提交可在宿主撤销。')
        layout.addWidget(self.status)

        self.footer = QtWidgets.QFrame()
        self.footer.setObjectName('DialogActions')
        actions = QtWidgets.QHBoxLayout(self.footer)
        actions.setContentsMargins(8, 6, 8, 6)
        for attr, title, callback in (
                ('preview_button', '预览', self.preview), ('apply_button', '应用', self.apply),
                ('cancel_button', '取消任务', self.cancel_job)):
            button = QtWidgets.QPushButton(title)
            button.clicked.connect(callback)
            setattr(self, attr, button)
            actions.addWidget(button)
        self.apply_button.setProperty('role', 'primary')
        self.cancel_button.setProperty('role', 'stop')
        actions.addStretch()
        self.close_button = QtWidgets.QPushButton('关闭')
        self.close_button.clicked.connect(self.reject)
        actions.addWidget(self.close_button)
        layout.addWidget(self.footer)
        for button in self.findChildren(QtWidgets.QPushButton):
            button.setDefault(False)
            button.setAutoDefault(False)
        self.search_scale.textChanged.connect(self._parameters_changed)
        self.shell_fraction.textChanged.connect(self._parameters_changed)
        self.background.currentIndexChanged.connect(self._background_changed)

    def _draft(self):
        # 比较原始草稿，避免无效文本或未触发 editingFinished 的修改漏过校验。
        return self.search_scale.text(), self.background.currentData(), self.shell_fraction.text()

    def _parameters(self):
        background = self.background.currentData()
        try:
            scale = self.search_scale.value()
            shell = self.shell_fraction.value() if background == 'shell_median' else .75
        except (ValueError, OverflowError):
            raise ValueError('搜索半径倍数和外壳比例必须为有效数值。') from None
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('搜索半径倍数必须为有限正数。')
        if not np.isfinite(shell) or not 0 <= shell < 1:
            raise ValueError('外壳内半径比例必须为有限数，范围 [0, 1)。')
        return dict(search_scale=scale, background=background, shell_fraction=shell)

    def _capture(self):
        dataset = self.host.dataset
        return dict(dataset=dataset, data=dataset.data, result=self.obj['result'],
                    frame=self.obj['frame'], channel=self.obj['channel'],
                    spacing=tuple(dataset.spacing), unit=dataset.unit, draft=self._draft())

    def _current(self, context):
        dataset = self.host.dataset
        return (not self._closed and dataset is context['dataset']
                and dataset.data is context['data']
                and any(item is self.obj for item in self.host.objects)
                and self.obj['result'] is context['result']
                and self.obj['frame'] == context['frame'] and self.obj['channel'] == context['channel']
                and tuple(dataset.spacing) == context['spacing'] and dataset.unit == context['unit']
                and self._draft() == context['draft'])

    def _invalidate(self):
        self._generation += 1
        self.preview_result = self.preview_report = self._context = None
        self.report_model.set_rows(())
        self.apply_button.setEnabled(False)

    def _parameters_changed(self, *_):
        self._invalidate()
        if (self._running or self._applying) and self._cancel_event is not None:
            self._cancel_event.set()
        self.status.setText('参数已改变，请重新预览。')
        self._sync_controls()

    def _background_changed(self, *_):
        visible = self.background.currentData() == 'shell_median'
        self.shell_label.setVisible(visible)
        self.shell_fraction.setVisible(visible)
        self._parameters_changed()

    def _sync_controls(self):
        running = self._running or self._applying
        idle = self._task_enabled and not self.host.busy and not running and not self._closed
        for field in (self.search_scale, self.background, self.shell_fraction):
            field.setEnabled(idle)
        self.preview_button.setEnabled(idle)
        self.apply_button.setEnabled(idle and self.preview_result is not None)
        self.cancel_button.setEnabled(running and self._cancel_event is not None and not self._cancel_event.is_set())
        self.close_button.setEnabled(not running and not self.host.busy)

    def set_task_enabled(self, enabled):
        """宿主在自己的任务开始/结束时也会调用此方法，不能禁用整个窗口。"""
        self._task_enabled = bool(enabled)
        if not enabled and not (self._running or self._applying):
            self._invalidate()
            self.status.setText('宿主任务已开始，旧预览已清除。')
        if enabled and self._applying:
            # run_object_operation 沿用宿主 run_job；它在结果回调前解除 busy。
            self._applying = False
        self._sync_controls()

    def preview(self):
        if self._running or self._applying or self.host.busy or not self._task_enabled or self._closed:
            return
        self._invalidate()
        try:
            params = self._parameters()
            context = self._capture()
            if not self._current(context):
                raise ValueError('源对象已改变，请重新选择斑点。')
            volume = context['dataset'].volume(context['frame'], context['channel'])
        except (ValueError, IndexError, KeyError) as exc:
            self.status.setText(str(exc))
            self._sync_controls()
            return
        token = self._generation
        event = self._cancel_event = Event()
        source, spacing, ids = context['result'], context['spacing'], self.ids
        self._running = True
        self.status.setText('正在后台计算预览；可取消，参数在任务期间冻结。')
        self._sync_controls()

        def calculate():
            # 只使用捕获引用；取消为正常 payload，避免宿主显示异常对话框。
            try:
                return dict(result=recenter_spots(source, volume, spacing, ids, cancel=event.is_set, **params))
            except InterruptedError:
                return dict(cancelled=True)

        def done(payload):
            if token != self._generation:
                return  # 已失效的回调不能拆除后续生成的新预览。
            if event.is_set() or payload.get('cancelled') or not self._current(context):
                self._invalidate()
                self.status.setText('预览已取消或来源 / 参数已改变，结果已丢弃。')
                return
            result = payload['result']
            self.preview_result = result
            self.preview_report = result['recenter_report']
            self._context = context
            # 仅冻结新建坐标数组，绝不改变 Core 可能共享的原始数组标志。
            for key in ('points', 'radii', 'radii_xyz'):
                array, original = result.get(key), source.get(key)
                if isinstance(array, np.ndarray) and not np.shares_memory(array, original):
                    array.setflags(write=False)
            self._show_report()
            self.status.setText(f'预览完成 · {len(ids)} 个所选斑点；请核对坐标与原因后点击应用。')

        def finished():
            self._running = False
            self._cancel_event = None
            if self.preview_result is None and token == self._generation and not event.is_set():
                self.status.setText('未生成可应用预览；请检查宿主错误信息或重新预览。')
            self._sync_controls()

        try:
            self.host.run_job('斑点重定位预览', calculate, done, on_finished=finished)
        except Exception:
            finished()
            raise

    def _show_report(self):
        self.report_model.set_rows(self.preview_report['rows'])

    def apply(self):
        if self._running or self._applying or self.host.busy or not self._task_enabled or self._closed:
            return
        if self.preview_result is None:
            self.status.setText('请先生成有效预览。')
            return
        try:
            params = self._parameters()
            if not self._current(self._context):
                raise ValueError('来源或参数草稿已改变，旧预览不可应用；请重新预览。')
        except ValueError as exc:
            self._invalidate()
            self.status.setText(str(exc))
            self._sync_controls()
            return
        result = self.preview_result
        definition = dict(method=self.METHOD, **params, ids=list(self.ids), report=deepcopy(self.preview_report))
        event = self._cancel_event = Event()
        self._applying = True
        self.status.setText('正在提交预览；场景与撤销历史由宿主管理。')
        self._sync_controls()

        def complete(message):
            self._applying = False
            self._cancel_event = None
            self._invalidate()
            self.status.setText(message)
            self._sync_controls()

        self.host.run_object_operation(
            self.obj, '应用斑点强度重心重定位', lambda: result,
            parameters={'spot_recenter': definition},
            on_done=lambda: complete('已应用重定位，可使用宿主对象撤销恢复。'),
            on_discard=lambda: complete('提交已取消或来源已改变；场景保留。'), cancel_event=event)

    def cancel_job(self):
        if self._cancel_event is not None:
            self._cancel_event.set()
        self._invalidate()
        self.status.setText('已请求取消；正在等待后台任务结束。' if self._running or self._applying else '预览已清除。')
        self._sync_controls()

    def keyPressEvent(self, event):
        if event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            event.accept()
            return
        super().keyPressEvent(event)

    def reject(self):
        if self._running or self._applying or self.host.busy:
            return
        self._closed = True
        self._invalidate()
        super().reject()

    def closeEvent(self, event):
        if self._running or self._applying or self.host.busy:
            event.ignore()
            return
        self._closed = True
        self._invalidate()
        super().closeEvent(event)
