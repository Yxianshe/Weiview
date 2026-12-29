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
    'frame': '帧索引', 'speed': '速度', 'displacement': '位移', 'distance': '距离',
}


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
        for label, box in (('X', self.x), ('Y', self.y)):
            controls.addWidget(QtWidgets.QLabel(label))
            controls.addWidget(box, 1)
            box.currentIndexChanged.connect(self.schedule)
        self.message = QtWidgets.QLabel()
        self.message.setAlignment(QtCore.Qt.AlignCenter)
        self.message.setWordWrap(True)
        self.chart_layout.addWidget(self.message, 1)
        self.setSizes([510, 620])
        host.stats_proxy.modelReset.connect(self.schedule)
        host.stats_model.modelReset.connect(self.new_source)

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
        self.schedule()

    def showEvent(self, event):
        super().showEvent(event)
        self.schedule()

    def schedule(self):
        self.revision = None
        if self.isVisible():
            self.timer.start(40)

    def _sync_fields(self):
        host = self.host
        fields = numeric_fields(host.stats_model.source_rows())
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
        self.message.setVisible(not ready)
        if not ready:
            self.message.setText('筛选结果为空' if x else '选择有数值的分析对象后，在这里查看散点或分布。')
        if ready and self.plot is None:
            from weiview.measurements.vantage_plot import VantagePlot
            self.plot = VantagePlot()
            self.plot.pointPicked.connect(self.pick)
            self.chart_layout.addWidget(self.plot, 1)
        if self.plot:
            self.plot.setVisible(ready)
            if ready:
                unit = host.dataset.unit if host.dataset else ''
                rows = ({x: row.get(x), **({y: row.get(y)} if y else {}),
                         '_v_unit': unit, '_v_kind': self.kind} for row in host.stats_proxy.visible_rows())
                self.plot.set_data('scatter' if y else 'histogram', rows, x=x, y=y)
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
        if self.marker is not None:
            indices = np.array([index.row() for index in selected], dtype=np.intp)
            mask = np.isin(self.plot.displayed_indices, indices)
            points = self.plot.axes.collections[0].get_offsets()[mask]
            self.marker.set_data(points[:, 0], points[:, 1])
            self.plot.canvas.draw_idle()
        self.point = None
        self.frame = self.source_frame
        if selected and host.dataset is not None:
            row = host.stats_model.row_record(host.stats_proxy.source_row(selected[0]))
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
        if ds is None or self.revision != host._statistics_view_revision:
            return
        z, t = self.layers.value(), self.frame
        scalar = host.sections.scalar_provider
        flim = bool(t == host.current_frame and scalar and scalar.slice_key() is not None)
        if flim:
            image = scalar.slice_image('XY', z)
        else:
            channels = host.render_ids()
            image = composite_slice([ds.volume(t, c)[z] for c in channels],
                                    [host.channels[c] for c in channels])
        point = self.point
        show_point = point is not None and int(np.floor(point[2] + .5)) == z
        self.image.set_image(image, ds.spacing[:2], point[:2] if show_point else (0, 0), ds.unit,
                             fit=self.image.auto_fit)
        from weiview.measurements.calibration_core import can_convert_units
        calibrated = 'X' in ds.spatial_provenance.get('calibrated_axes', 'XYZ')
        self.image.scale_unit = ds.unit if calibrated and (can_convert_units(ds.unit, 'm') or ds.unit == 'pm') else ''
        for item in self.image.crosshair:
            item.setVisible(show_point)
        if show_point and not self.image.auto_fit:
            self.image.centerOn(*[(v + .5) * s for v, s in zip(point[:2], ds.spacing[:2])])
        mode = 'FLIM' if flim else ' + '.join(f'C{i+1}' for i in channels if host.channels[i]['visible']) or '通道隐藏'
        total = host.table.selectionModel().selectedRows()
        ident = ''
        if total:
            row = host.stats_model.row_record(host.stats_proxy.source_row(total[0]))
            ident = f"   ·   ID {row['id']}" if len(total) == 1 and 'id' in row else f'   ·   选中 {len(total)}'
        self.caption.setText(f'XY   ·   {mode}   ·   Z {z+1} / {ds.shape[-3]}   ·   T {t+1}{ident}')
