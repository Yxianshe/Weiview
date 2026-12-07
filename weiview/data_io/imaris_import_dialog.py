"""Bounded, metadata-only Imaris selection in the shared processing shell."""
from PyQt5 import QtCore, QtWidgets

from weiview.data_io import imaris_scene_workflow
from weiview.preprocessing.image_processing_ui import ImageProcessWindow, _label
from weiview.app.widgets import ParameterNumber


def _combo():
    combo = QtWidgets.QComboBox()
    combo.setMinimumWidth(0)
    combo.setMinimumContentsLength(6)
    combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
    return combo


def _units(declared):
    combo = _combo()
    combo.setEditable(True)
    combo.setInsertPolicy(QtWidgets.QComboBox.NoInsert)
    combo.addItem('请选择／明确声明单位', None)
    for unit in dict.fromkeys(['µm', 'nm', 'mm', 'cm', 'm', 'px', *declared]):
        if isinstance(unit, str) and unit.strip():
            combo.addItem(unit, unit)
    combo.setCurrentIndex(0)
    return combo


def _unit_value(combo):
    # An untouched placeholder has no declaration. Editable custom units retain
    # their literal text and are checked by the same workflow as known units.
    if combo.currentText() == combo.itemText(0):
        return None
    return combo.currentText().strip() or None


class ImarisSceneImportDialog(ImageProcessWindow):
    """Borrow catalog/target metadata; the host alone reads and imports bodies."""

    def __init__(self, catalog, target_metadata, channel=0, frame=0, parent=None):
        super().__init__(parent)
        self._catalog = catalog
        self._target = target_metadata
        self._objects = catalog['objects']
        self._shell('导入 Imaris 场景对象', (700, 780))

        shape = target_metadata['shape']
        unit = target_metadata['unit']
        self.content.addWidget(_label(
            f'来源：{catalog["path"]}\n场景版本：{catalog.get("scene_version")}\n'
            f'源图像 ExtMin XYZ：{catalog.get("image_origin_xyz")}\n'
            f'源图像 ExtMax XYZ：{catalog.get("image_extent_max_xyz")}\n'
            f'源图像原始单位（空值表示未声明）：{catalog.get("image_unit")!r}'))
        image = catalog.get('image')
        if image is not None:
            self.content.addWidget(_label(
                f'源图像 TCZYX：{image["shape_tczyx"]}\n'
                f'报告 XYZ 间距：{image.get("physical_spacing", image.get("spacing"))}；'
                f'报告单位：{image.get("physical_unit", image.get("unit"))!r}\n'
                '以上图像头报告不代替原始图像单位声明。'))
        self.content.addWidget(_label(
            f'目标：{target_metadata.get("name", "")}\n'
            f'目标来源：{target_metadata.get("source", "")}\n'
            f'TCZYX：{shape}；XYZ 间距：{target_metadata["spacing"]} {unit}\n'
            '目标图像与校准只读。校准未知时，请在主窗明确设置物理间距和单位后重新导入。'))
        self.content.addWidget(_label(
            '勾选要导入的对象。当前支持已验证的静态 Scene8 Filaments、旧版 Scene Spots 和静态 Scene8 MegaSurfaces；'
            '目录资格只依据表结构，完整几何在导入时校验。其它类型和时间布局保留在目录中并说明原因。'))

        self.object_list = QtWidgets.QListWidget()
        self.object_list.setMinimumWidth(0)
        self.object_list.setFixedHeight(170)
        self.object_list.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        self.object_list.setWordWrap(True)
        self.object_list.setTextElideMode(QtCore.Qt.ElideNone)
        self.object_list.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.object_list.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        for obj in self._objects:
            reason = imaris_scene_workflow.support_error(obj)
            item = QtWidgets.QListWidgetItem(obj['name'])
            item.setData(QtCore.Qt.UserRole, obj['source_path'])
            item.setData(QtCore.Qt.UserRole + 1, reason is None)
            if reason is None:
                item.setFlags(QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsUserCheckable)
                item.setCheckState(QtCore.Qt.Checked)
            else:
                item.setCheckState(QtCore.Qt.Unchecked)
                item.setFlags(QtCore.Qt.NoItemFlags)
                item.setText(obj['name'] + ' — ' + reason)
                item.setToolTip(reason)
            self.object_list.addItem(item)
        self.content.addWidget(self.object_list)
        # These plain wrapping labels keep exact paths/IDs and unsupported
        # reasons readable even when a list row is clipped on a small screen.
        for obj in self._objects:
            reason = imaris_scene_workflow.support_error(obj)
            counts = [f'{name}：{entry["record_count"]}'
                      for name, entry in obj['datasets'].items()
                      if entry['record_count'] is not None]
            coords = obj['datasets'].get('CoordsXYZR')
            if coords is not None and coords['record_count'] is None and len(coords['shape']) == 2:
                counts.append(f'CoordsXYZR：{coords["shape"][0]}（点行数）')
            self.content.addWidget(_label(
                f'对象：{obj["name"]}\n来源路径：{obj["source_path"]}\n'
                f'来源类型：{obj["source_type"]}；kind：{obj["kind"]}\n'
                f'原始 source_id：{obj["source_id"]}；对象原始单位：{obj["unit"]!r}\n'
                f'数据集数：{len(obj["datasets"])}；表记录数／点行数：{"；".join(counts) or "无"}\n'
                f'{reason or "目录元数据符合当前支持范围；正文尚未校验。"}'))
        self.content.addWidget(_label(
            '旧版 Scene Spots 无原始逐点 ID，导入时使用从 1 开始的序号 ID；原始对象 source_id 单独保留。'
            'Scene XML 中尚未映射的显示样式和树关系保留为来源元数据，不代表完整还原原场景。'))
        if any(obj['kind']=='surface' for obj in self._objects):
            surface_note=_label('原始表面逐模型校验；原始ID保留，包括0，内部实例ID单独映射。')
            surface_note.setToolTip('只接受已验证的静态单块分层编码；面数、闭合性、面积和体积均校验。'
                '面积／体积相对容差5e-6；任何模型不通过则整批拒绝，不保留半份结果。'
                '多块路由和多时间表面尚未开放；原厂材质与场景树仅保留来源元数据。')
            self.content.addWidget(surface_note)

        form = QtWidgets.QFormLayout()
        form.setRowWrapPolicy(QtWidgets.QFormLayout.WrapLongRows)
        self.content.addLayout(form)
        self.origin_mode = _combo()
        self.origin_mode.addItem('原始物理坐标', 'physical')
        self.origin_mode.addItem('按源图像体素中心对齐', 'image_centers')
        form.addRow(_label('坐标原点'), self.origin_mode)

        declared = [unit, catalog.get('image_unit'), *(obj['unit'] for obj in self._objects)]
        self.source_unit = _units(declared)
        form.addRow(_label('缺失对象单位的回退声明'), self.source_unit)
        self.image_unit = _units(declared)
        if catalog.get('image_unit'):
            self.image_unit.setCurrentIndex(self.image_unit.findData(catalog['image_unit']))
        form.addRow(_label('源图像单位（中心对齐）'), self.image_unit)
        self.content.addWidget(_label(
            '每个对象已有的单位分别生效，不能由共同回退值覆盖；回退仅用于已勾选且缺失单位的对象。'
            '源图像单位单独声明，原始单位为空时不会从对象单位或图像显示单位推断。'
            '可输入已明确声明的自定义单位；是否可换算由共同校验决定。'))

        self.offset_fields = []
        for axis in 'XYZ':
            field = ParameterNumber(0.)
            self.offset_fields.append(field)
            form.addRow(_label(f'{axis} 平移（目标单位 {unit}）'), field)
            field.textChanged.connect(self._validate)
        self.channel = _combo()
        names = target_metadata.get('channel_names', [])
        for index in range(shape[1]):
            title = f'{index + 1} · {names[index] if index < len(names) else "通道"}'
            self.channel.addItem(title, index)
        self.channel.setCurrentIndex(channel)
        form.addRow(_label('目标通道（仅绑定）'), self.channel)
        self.frame_spin = QtWidgets.QSpinBox()
        self.frame_spin.setRange(1, shape[0])
        self.frame_spin.setValue(frame + 1)
        form.addRow(_label('目标时间 T（从1开始）'), self.frame_spin)
        for row in range(form.rowCount()):
            form.itemAt(row, QtWidgets.QFormLayout.LabelRole).widget().setSizePolicy(
                QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Preferred)

        self.allow_outside = QtWidgets.QCheckBox('允许图像外节点')
        self.content.addWidget(self.allow_outside)
        self.content.addWidget(_label(
            '物理模式按各对象单位换算坐标。中心对齐模式另减去源图像原始 ExtMin 和半个报告间距，'
            '再加目标单位 XYZ 平移。默认检查节点中心位于目标体素盒内；不会自动配准、裁剪或修改图像。'
            '名称沿用来源；目标通道由当前选择指定，不按对象名称推断。'
            '只计算当前几何统计，不重新测量图像强度。'))
        self.content.addWidget(_label('请核对坐标原点、方向、单位、平移以及目标通道和时间，再明确确认对齐。'))
        self.alignment_check = QtWidgets.QCheckBox('确认坐标与时间已对齐')
        self.alignment_check.setMinimumWidth(0)
        self.content.addWidget(self.alignment_check)
        self.error = _label('')
        self.content.addWidget(self.error)
        self.content.addStretch()

        self.import_button = QtWidgets.QPushButton('导入')
        self.import_button.setProperty('role', 'primary')
        self.import_button.clicked.connect(self._import)
        self.cancel_button = QtWidgets.QPushButton('取消')
        self.cancel_button.clicked.connect(self.reject)
        self.footer.addStretch()
        self.footer.addWidget(self.import_button)
        self.footer.addWidget(self.cancel_button)

        self.object_list.itemChanged.connect(self._validate)
        for combo in (self.origin_mode, self.source_unit, self.image_unit, self.channel):
            combo.currentIndexChanged.connect(self._validate)
            if combo.isEditable():
                combo.editTextChanged.connect(self._validate)
        self.frame_spin.valueChanged.connect(self._validate)
        self.allow_outside.toggled.connect(self._validate)
        self.alignment_check.toggled.connect(self._validate)
        self._finish()
        self._validate()

    def selected_paths(self):
        """Checked, eligible source paths in the original catalog order."""
        return [self.object_list.item(i).data(QtCore.Qt.UserRole)
                for i in range(self.object_list.count())
                if self.object_list.item(i).data(QtCore.Qt.UserRole + 1)
                and self.object_list.item(i).checkState() == QtCore.Qt.Checked]

    def _sync_units(self, paths):
        needs_fallback = any(obj['source_path'] in paths and not obj['unit'] for obj in self._objects)
        self.source_unit.setEnabled(needs_fallback)
        centers = self.origin_mode.currentData() == 'image_centers'
        self.image_unit.setEnabled(centers and not self._catalog.get('image_unit'))
        return needs_fallback, centers

    def parameters(self):
        """Return the workflow's common normalized mapping, without source IO."""
        paths = self.selected_paths()
        needs_fallback, centers = self._sync_units(paths)
        common = dict(
            alignment_confirmed=self.alignment_check.isChecked(),
            channel=self.channel.currentData(), frame=self.frame_spin.value() - 1,
            name=None, source_unit=_unit_value(self.source_unit) if needs_fallback else None,
            origin_mode=self.origin_mode.currentData(),
            image_unit=_unit_value(self.image_unit) if centers else None,
            offset_xyz=[field.text() for field in self.offset_fields],
            allow_outside=self.allow_outside.isChecked())
        return imaris_scene_workflow.validate_selection(self._catalog, paths, common, self._target)

    def _validate(self, *_):
        if not hasattr(self, 'import_button'):
            return
        try:
            self.parameters()
        except (ValueError, TypeError, OverflowError) as exc:
            self.error.setText(str(exc))
            self.import_button.setEnabled(False)
        else:
            self.error.clear()
            self.import_button.setEnabled(True)

    def _import(self):
        self._validate()
        if self.import_button.isEnabled():
            self.accept()
