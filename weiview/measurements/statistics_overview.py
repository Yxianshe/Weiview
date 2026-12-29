"""Object statistics linked to a calibrated, read-only section and the sorted table."""

from PyQt5 import QtCore, QtWidgets
import numpy as np

from weiview.app.widgets import SliceCanvas, icon
from weiview.measurements.statistics_model import StatisticsModel
from weiview.rendering.display_composite import composite_slice
from weiview.scene.object_scalar_colors import numeric_fields


_COLUMNS = {
    'id': 'ID', 'x': 'X', 'y': 'Y', 'z': 'Z', 'radius': '半径', 'diameter': '直径',
    'volume': '体积', 'area': '面积', 'quality': '检测质量', 'voxel_count': '体素数',
    'mean_intensity': '平均强度', 'peak_intensity': '峰值强度', 'fitted_sphere_volume': '拟合球体积',
    'frame': '帧索引', 'channel': '通道索引', 'unit': '单位', 'speed': '速度',
    'displacement': '位移', 'distance': '距离',
}


class ObjectTableView(QtWidgets.QTableView):
    """Keep a visible selection in view when the chart leaves less room."""

    def resizeEvent(self, event):
        index = self.currentIndex()
        follow = (index.isValid() and event.size().height() < event.oldSize().height()
                  and self.selectionModel().isSelected(index)
                  and 0 <= self.rowViewportPosition(index.row()) < event.oldSize().height())
        super().resizeEvent(event)
        if follow:
            x = self.horizontalScrollBar().value()
            self.scrollTo(index, self.EnsureVisible)
            self.horizontalScrollBar().setValue(x)


class ObjectTableModel(StatisticsModel):
    """Translate screen labels without changing source keys or exports."""
    def headerData(self, section, orientation, role=QtCore.Qt.DisplayRole):
        if orientation == QtCore.Qt.Horizontal and 0 <= section < len(self.columns):
            field = self.columns[section]
            if field in _COLUMNS:
                if role == QtCore.Qt.DisplayRole:
                    return _COLUMNS[field]
                if role == QtCore.Qt.ToolTipRole:
                    return field
        return super().headerData(section, orientation, role)


def _combo(name):
    box = QtWidgets.QComboBox()
    box.setAccessibleName(name)
    box.setMinimumContentsLength(3)
    box.setSizeAdjustPolicy(box.AdjustToMinimumContentsLengthWithIcon)
    box.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
    return box


class StatisticsOverview(QtWidgets.QSplitter):
    """Plot indices address the current proxy order, never a reinterpreted object ID."""

    def __init__(self, host):
        super().__init__(QtCore.Qt.Horizontal)
        self.host = host
        self.plot = None
        self.marker = None
        self.binding = None
        self.revision = None
        self._image_key = None
        self._dataset_id = None
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.redraw)
        self.setChildrenCollapsible(False)
        self.setHandleWidth(6)
        self.setMinimumHeight(195)
        left, header = self.panel()
        self.caption = QtWidgets.QLabel('图像联动')
        self.caption.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        header.addWidget(self.caption, 1)
        self.image = SliceCanvas('XY')
        self.image.setAccessibleName('统计联动 XY 切片')
        fit = QtWidgets.QToolButton()
        fit.setIcon(icon('focus'))
        fit.setAccessibleName('重置统计切片缩放')
        fit.setToolTip('重置缩放')
        fit.clicked.connect(self.image.reset_view)
        header.addWidget(fit)
        self.layers = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.layers.setAccessibleName('统计图像 Z 层')
        self.layers.valueChanged.connect(self.draw_image)
        left.addWidget(self.image, 1)
        left.addWidget(self.layers)
        self.chart_layout, controls = self.panel()
        self.x = _combo('统计横轴')
        self.y = _combo('统计纵轴')
        self.axis_controls = []
        for label, box in (('X', self.x), ('Y', self.y)):
            title = QtWidgets.QLabel(label)
            self.axis_controls.extend((title, box))
            controls.addWidget(title)
            controls.addWidget(box, 1)
            box.currentIndexChanged.connect(self.schedule)
        self.message = QtWidgets.QLabel()
        self.message.setAlignment(QtCore.Qt.AlignCenter)
        self.message.setWordWrap(True)
        self.empty = QtWidgets.QWidget()
        placeholder = QtWidgets.QVBoxLayout(self.empty)
        placeholder.addStretch()
        placeholder.addWidget(self.message)
        self.create = QtWidgets.QPushButton(icon('plus'), '创建分析对象')
        self.create.setToolTip('返回三维工作区的“创建 / 编辑”页，保留当前视角。')
        self.create.clicked.connect(self.open_creator)
        placeholder.addWidget(self.create, 0, QtCore.Qt.AlignCenter)
        placeholder.addStretch()
        self.chart_layout.addWidget(self.empty, 1)
        self.setSizes([510, 620])
        host.stats_proxy.modelReset.connect(self.schedule)
        host.stats_model.modelReset.connect(self.new_source)

    def open_creator(self):
        if self.host.dataset is not None and not self.host.busy:
            self.host.return_to_workspace()
            self.host.editor_tabs.setCurrentIndex(1)

    def panel(self):
        frame = QtWidgets.QFrame()
        frame.setObjectName('PageCard')
        layout = QtWidgets.QVBoxLayout(frame)
        layout.setContentsMargins(10, 7, 10, 8)
        layout.setSpacing(5)
        header = QtWidgets.QHBoxLayout()
        layout.addLayout(header)
        self.addWidget(frame)
        return layout, header

    def new_source(self):
        self.binding = None
        self._image_key = None
        self.schedule()

    def showEvent(self, event):
        super().showEvent(event)
        self._image_key = None
        self.schedule()

    def schedule(self):
        self.revision = None
        if self.isVisible():
            self.timer.start(40)

    def _sync_fields(self):
        host = self.host
        fields = numeric_fields(host.stats_model.source_rows())
        for control in self.axis_controls:
            control.setVisible(bool(fields))
        preferred = ('mean_intensity', 'quality', 'volume', 'area', 'intensity', 'x', 'y', 'diameter')
        ordered = [f for f in preferred if f in fields] + [f for f in fields if f not in preferred]
        for i, box in enumerate((self.x, self.y)):
            previous = box.currentData()
            with QtCore.QSignalBlocker(box):
                box.clear()
                if i:
                    box.addItem('直方图', None)
                for field in ordered:
                    box.addItem(_COLUMNS.get(field, str(field)), field)
                    box.setItemData(box.count()-1, str(field), QtCore.Qt.ToolTipRole)
                if previous in fields:
                    box.setCurrentIndex(box.findData(previous))
                elif i:
                    box.setCurrentIndex(next((j for j in range(1, box.count())
                                              if box.itemData(j) != self.x.currentData()), 0))
        obj = next((o for o in host.objects if o['id'] == host._statistics_object_id), None)
        self.source_frame = obj['frame'] if obj and obj['frame'] >= 0 else host.current_frame
        self.kind = obj['kind'] if obj else ''
        ds = host.dataset
        with QtCore.QSignalBlocker(self.layers):
            self.layers.setRange(0, ds.shape[-3] - 1 if ds else 0)
            self.layers.setValue(host.sections.indices[2] if ds else 0)
        self.layers.setVisible(self.layers.maximum() > 0)
        self.binding = host.stats_model.source_rows()

    def redraw(self):
        if not self.isVisible():
            return
        host = self.host
        if self.binding is not host.stats_model.source_rows():
            self._sync_fields()
        self.revision = host._statistics_view_revision
        self.marker = None
        x, y = self.x.currentData(), self.y.currentData()
        ready = bool(x and host.stats_proxy.rowCount())
        self.empty.setVisible(not ready)
        if not ready:
            missing = not host.stats_model.rowCount()
            self.create.setVisible(missing and host.dataset is not None)
            if missing:
                message = ('请在下方切换统计来源，或创建新的分析对象。' if host.objects else
                           '创建斑点、表面或细胞后，可在这里查看分布和对应切片。')
            elif not host.stats_proxy.rowCount():
                message = '没有匹配的行。清空下方搜索框可恢复全部结果。'
            else:
                message = '当前来源没有可绘图的数值列。请在下方切换统计来源。'
            self.message.setText(message)
        if ready and self.plot is None:
            from weiview.measurements.vantage_plot import VantagePlot
            self.plot = VantagePlot()
            self.plot.pointPicked.connect(self.pick)
            self.chart_layout.addWidget(self.plot, 1)
        if self.plot:
            self.plot.setVisible(ready)
            if ready:
                unit = host.dataset.unit if host.dataset else ''
                self.plot.set_data('scatter' if y else 'histogram', host.stats_proxy.visible_rows(),
                                   x=x, y=y, table_context=(unit, self.kind))
                axes = self.plot.axes
                axes.set_title('')
                if axes.get_legend():
                    axes.get_legend().remove()
                if y and self.plot.displayed_count:
                    self.marker, = axes.plot([], [], 'o', ms=11, mfc='none', mec='#ffb13a', mew=2)
        self.sync_selection()

    def pick(self, row):
        if self.revision != self.host._statistics_view_revision:
            return
        table = self.host.table
        index = table.model().index(row, 0)
        if index.isValid():
            table.setCurrentIndex(index)
            table.selectRow(row)
            table.scrollTo(index, table.EnsureVisible)

    def sync_selection(self):
        host = self.host
        if not self.isVisible() or self.revision != host._statistics_view_revision:
            return
        selected = host.table.selectionModel().selectedRows()
        self.selected_count = len(selected)
        self.selected_id = None
        if self.marker is not None:
            indices = np.array([index.row() for index in selected], dtype=np.intp)
            # A selected row may be absent from the deterministic display sample.
            x, y = (column[indices] for column in self.plot.table_axes)
            valid = np.isfinite(x) & np.isfinite(y)
            self.marker.set_data(x[valid], y[valid])
            self.plot.canvas.draw_idle()
        self.point = None
        self.frame = self.source_frame
        if selected and host.dataset is not None:
            row = host.stats_model.row_record(host.stats_proxy.source_row(selected[0]))
            self.selected_id = row.get('id')
            location = host.statistic_location(row)
            if location is not None:
                position, frame = location
                self.frame = frame
                self.point = position
                with QtCore.QSignalBlocker(self.layers):
                    self.layers.setValue(int(np.floor(position[2] + .5)))
        self.draw_image()

    def draw_image(self):
        host = self.host
        ds = host.dataset
        self.image.setVisible(ds is not None)
        if ds is None or not self.isVisible() or self.revision != host._statistics_view_revision:
            return
        z, t = self.layers.value(), self.frame
        scalar = host.sections.scalar_provider
        key = scalar.slice_key(t) if scalar else None
        flim = key is not None
        if flim:
            mode = 'FLIM'
        else:
            channels = host.render_ids()
            states = [host.channels[c] for c in channels]
            mode = ' + '.join(f'C{i+1}' for i in channels if host.channels[i]['visible']) or '通道隐藏'
            key = tuple((c, s['low'], s['high'], s['gamma'], s['opacity'], tuple(s['color']), s['visible'])
                        for c, s in zip(channels, states))
        image_key = (id(ds), id(ds.data), t, z, ds.spacing, ds.unit, key)
        point = self.point
        show_point = point is not None and int(np.floor(point[2] + .5)) == z
        cursor = point[:2] if show_point else (0, 0)
        if image_key != self._image_key:
            image = (scalar.slice_image('XY', z, frame=t) if flim else
                     composite_slice([ds.volume(t, c)[z] for c in channels], states))
            self.image.set_image(image, ds.spacing[:2], cursor, ds.unit,
                                 fit=self._dataset_id != id(ds) or self.image.auto_fit)
            self._dataset_id, self._image_key = id(ds), image_key
        else:
            self.image.set_cursor_position(cursor)
        from weiview.measurements.calibration_core import can_convert_units
        calibrated = 'X' in ds.spatial_provenance.get('calibrated_axes', 'XYZ')
        self.image.scale_unit = ds.unit if calibrated and (can_convert_units(ds.unit, 'm') or ds.unit == 'pm') else ''
        for item in self.image.crosshair:
            item.setVisible(show_point)
        if show_point and not self.image.auto_fit:
            self.image.centerOn(*[(v + .5) * s for v, s in zip(point[:2], ds.spacing[:2])])
        ident = ''
        if self.selected_count:
            ident = (f'   ·   ID {self.selected_id}' if self.selected_count == 1 and self.selected_id is not None
                     else f'   ·   选中 {self.selected_count}')
        self.caption.setText(f'XY   ·   {mode}   ·   Z {z+1} / {ds.shape[-3]}   ·   T {t+1}{ident}')
