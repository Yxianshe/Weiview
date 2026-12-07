"""Detached scene-light drafts using the shared scrolling dialog shell."""
from html import escape

from PyQt5 import QtCore, QtGui, QtWidgets

from weiview.preprocessing.image_processing_ui import ImageProcessWindow, _label
from weiview.app.widgets import ParameterNumber


class LightSettingsDialog(ImageProcessWindow):
    """Edit canonical light metadata; the caller alone applies it to the scene."""

    def __init__(self, specs, parent=None, selected_id=None):
        # Keep collection independent of the portable light owner.
        from weiview.scene.scene_lights import MAX_LIGHTS, normalize_lights

        drafts = normalize_lights(specs)
        super().__init__(parent)
        self._drafts = drafts
        self._limit = MAX_LIGHTS
        self._row = -1
        self._loading = False
        self._shell('光源设置', (520, 650))
        self.content.addWidget(_label(
            f'最多 {self._limit} 个独立光源。编辑为草稿，点击应用后生效。\n'
            '用于光照体渲染或开启光照的表面；MIP不受光源影响。'))

        self.list = QtWidgets.QListWidget()
        self.list.setAccessibleName('光源列表')
        self.list.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.list.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.list.setTextElideMode(QtCore.Qt.ElideRight)
        self.list.setMinimumWidth(0)
        self.list.setFixedHeight(112)
        self.list.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        self.content.addWidget(self.list)
        actions = QtWidgets.QHBoxLayout()
        self.add_button = QtWidgets.QPushButton('添加光源')
        self.add_button.setToolTip(f'添加默认光源草稿；本地最多 {self._limit} 个。')
        self.remove_button = QtWidgets.QPushButton('删除光源')
        self.remove_button.setToolTip('删除选中光源草稿；可删除全部光源。')
        actions.addWidget(self.add_button)
        actions.addWidget(self.remove_button)
        actions.addStretch()
        self.content.addLayout(actions)

        self._editor = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(self._editor)
        form.setContentsMargins(0, 0, 0, 0)
        form.setRowWrapPolicy(form.WrapLongRows)
        form.setFieldGrowthPolicy(form.AllNonFixedFieldsGrow)
        self.name = QtWidgets.QLineEdit()
        self.name.setMaxLength(2**31 - 1)
        self.name.setAccessibleName('光源名称')
        self.name.setToolTip('名称按原文显示；不能为空。')
        form.addRow('名称', self.name)
        self.enabled = QtWidgets.QCheckBox('启用此光源')
        form.addRow(self.enabled)
        self.color_button = QtWidgets.QPushButton('选择颜色…')
        self.color_button.setAccessibleName('光源颜色')
        form.addRow('颜色', self.color_button)
        self.intensity = ParameterNumber(1.)
        self.intensity.setAccessibleName('光源强度')
        self.intensity.setToolTip('0–5；支持科学计数法。')
        form.addRow('强度（0–5）', self.intensity)
        self.space = QtWidgets.QComboBox()
        self.space.setAccessibleName('光源坐标')
        self.space.addItem('跟随相机', 'camera')
        self.space.addItem('固定于数据', 'data')
        self.space.setSizeAdjustPolicy(self.space.AdjustToMinimumContentsLengthWithIcon)
        self.space.setMinimumContentsLength(6)
        self.space.setToolTip('跟随相机旋转，或固定在数据坐标系中。')
        form.addRow('坐标', self.space)
        self.azimuth = ParameterNumber(0.)
        self.azimuth.setAccessibleName('光源水平角')
        self.azimuth.setToolTip('−180–180 度；支持科学计数法。')
        form.addRow('水平角（°）', self.azimuth)
        self.elevation = ParameterNumber(0.)
        self.elevation.setAccessibleName('光源仰角')
        self.elevation.setToolTip('−90–90 度；支持科学计数法。')
        form.addRow('仰角（°）', self.elevation)
        for field in (self.name, self.intensity, self.space, self.azimuth, self.elevation):
            field.setMinimumWidth(0)
            field.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        self.content.addWidget(self._editor)
        self.content.addWidget(_label('两个角度均为 0° 时，光源位于目标的 +Z 方向。'))
        self.error = _label('')
        self.content.addWidget(self.error)
        self.content.addStretch()

        self.cancel_button = QtWidgets.QPushButton('取消')
        self.apply_button = QtWidgets.QPushButton('应用')
        self.apply_button.setProperty('role', 'primary')
        self.footer.addStretch()
        self.footer.addWidget(self.cancel_button)
        self.footer.addWidget(self.apply_button)
        self.cancel_button.clicked.connect(self.reject)
        self.apply_button.clicked.connect(self._apply)
        self.add_button.clicked.connect(self._add)
        self.remove_button.clicked.connect(self._remove)
        self.color_button.clicked.connect(self._choose_color)
        self.list.currentRowChanged.connect(self._select)
        for field in (self.name, self.intensity, self.azimuth, self.elevation):
            field.textChanged.connect(self._changed)
        self.enabled.toggled.connect(self._changed)
        self.space.currentIndexChanged.connect(self._changed)

        selected = next((i for i, spec in enumerate(drafts)
                         if spec['id'] == selected_id), 0 if drafts else -1)
        self._rebuild_list(selected)
        self._finish()

    def _capture(self):
        if self._row >= 0:
            self._drafts[self._row].update(
                name=self.name.text(), enabled=self.enabled.isChecked(),
                intensity=self.intensity.text(), space=self.space.currentData(),
                azimuth=self.azimuth.text(), elevation=self.elevation.text())

    def _refresh_item(self, row):
        name = self._drafts[row]['name']
        item = self.list.item(row)
        item.setText(name if name.strip() else '（名称未填写）')
        item.setToolTip('<pre>' + escape(name) + '</pre>')

    def _rebuild_list(self, selected):
        # IDs stay Python integers, including values beyond Qt's signed int64.
        self._row = -1
        with QtCore.QSignalBlocker(self.list):
            self.list.clear()
            for row in range(len(self._drafts)):
                self.list.addItem(QtWidgets.QListWidgetItem())
                self._refresh_item(row)
            self.list.setCurrentRow(selected)
        self._select(selected)

    def _select(self, row):
        self._capture()
        self._row = row
        self._loading = True
        self._editor.setEnabled(row >= 0)
        if row >= 0:
            spec = self._drafts[row]
            self.name.setText(spec['name'])
            self.enabled.setChecked(spec['enabled'])
            self.intensity.setText(str(spec['intensity']))
            self.space.setCurrentIndex(self.space.findData(spec['space']))
            self.azimuth.setText(str(spec['azimuth']))
            self.elevation.setText(str(spec['elevation']))
        else:
            for field in (self.name, self.intensity, self.azimuth, self.elevation):
                field.clear()
            self.enabled.setChecked(False)
            self.space.setCurrentIndex(0)
        self._loading = False
        self._refresh_color()
        self._validate()

    def _changed(self, *_):
        if self._loading:
            return
        self._capture()
        if self._row >= 0:
            self._refresh_item(self._row)
        self._validate()

    def light_specs(self):
        """Return fresh canonical specs, or raise ValueError for any draft error."""
        from weiview.scene.scene_lights import normalize_lights

        self._capture()
        values = []
        for row, draft in enumerate(self._drafts):
            value = dict(draft)
            for key, title in (('intensity', '强度'), ('azimuth', '水平角'),
                               ('elevation', '仰角')):
                try:
                    value[key] = float(draft[key])
                except (ValueError, TypeError, OverflowError):
                    raise ValueError(f'第 {row + 1} 个光源：{title}须为有效数值。') from None
            values.append(value)
        return normalize_lights(values)

    def _validate(self):
        try:
            self.light_specs()
        except ValueError as exc:
            self.error.setText(str(exc))
            self.apply_button.setEnabled(False)
        else:
            self.error.clear()
            self.apply_button.setEnabled(True)
        self.add_button.setEnabled(len(self._drafts) < self._limit)
        self.remove_button.setEnabled(self._row >= 0)

    def _add(self):
        from weiview.scene.scene_lights import normalize_lights

        if len(self._drafts) >= self._limit:
            return
        self._capture()
        used = {spec['id'] for spec in self._drafts}
        identity = next(value for value in range(1, self._limit + 2) if value not in used)
        self._drafts.extend(normalize_lights([{'id': identity}]))
        self._rebuild_list(len(self._drafts) - 1)

    def _remove(self):
        if self._row < 0:
            return
        self._capture()
        row = self._row
        del self._drafts[row]
        self._rebuild_list(min(row, len(self._drafts) - 1))

    def _refresh_color(self):
        if self._row < 0:
            self.color_button.setIcon(QtGui.QIcon())
            self.color_button.setToolTip('添加光源后选择颜色。')
            return
        rgb = self._drafts[self._row]['color']
        swatch = QtGui.QPixmap(18, 18)
        swatch.fill(QtGui.QColor.fromRgbF(*rgb))
        self.color_button.setIcon(QtGui.QIcon(swatch))
        self.color_button.setIconSize(QtCore.QSize(18, 18))
        self.color_button.setToolTip('RGB（0–1）：' + ', '.join(repr(v) for v in rgb))

    def _choose_color(self):
        if self._row < 0:
            return
        color = QtWidgets.QColorDialog.getColor(
            QtGui.QColor.fromRgbF(*self._drafts[self._row]['color']), self,
            '光源颜色', QtWidgets.QColorDialog.DontUseNativeDialog)
        if color.isValid():
            self._drafts[self._row]['color'] = [color.redF(), color.greenF(), color.blueF()]
            self._refresh_color()
            self._changed()

    def _apply(self):
        self._validate()
        if self.apply_button.isEnabled():
            self.accept()
