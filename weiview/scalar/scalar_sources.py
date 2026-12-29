"""Explicit intensity/value source pairing, shared with the scene catalog."""
from pathlib import Path
from weiview.data_io.data import VolumeDataset, sampled_grid_conflict
from weiview.data_io.multiple_data import read_source


def validate_flim_spatial_grid(reference, actual, *, roles=('强度', '寿命 / 数值')):
    """Validate spatial sampling. A singleton axis has no inter-voxel spacing."""
    if reference.shape[-3:] != actual.shape[-3:]:
        def xyz(dataset):
            return ' × '.join(map(str, reversed(dataset.shape[-3:])))

        first, second = roles
        raise ValueError(f'尺寸不同（X × Y × Z）。{first} {xyz(reference)}，{second} {xyz(actual)}。')
    issue = sampled_grid_conflict(reference, actual)
    if issue:
        raise ValueError(issue)


def _validate_pair_grid(intensity, value):
    """Check the two loaded grids without sampling or allocating image data."""
    if any(ds.n_channels != 1 or ds.n_frames != 1 for ds in (intensity, value)):
        raise ValueError('FLIM 配对请选择单时间点、单通道图像。')
    validate_flim_spatial_grid(intensity, value)
    if intensity.frame_times is not None and value.frame_times is not None and (
            intensity.frame_times != value.frame_times or intensity.time_origin != value.time_origin):
        raise ValueError('强度和寿命的时间标记不同，请选择同一时间点的数据。')


def load_selected_pair(intensity_source, value_source, *, cancel=None, value_paths=None):
    from weiview.scalar.lifetime_data import _validate, _unit_check
    intensity = intensity_source if isinstance(intensity_source, VolumeDataset) else read_source(intensity_source, cancel=cancel)
    value = value_source if isinstance(value_source, VolumeDataset) else read_source(value_source, cancel=cancel)
    _validate_pair_grid(intensity, value)
    if cancel and cancel(): raise InterruptedError('已取消配对。')
    paths=value_paths or ([str(value_source)] if isinstance(value_source,(str,Path)) else
        list(value_source) if not isinstance(value_source,VolumeDataset) else [value.source] if value.source else [])
    unit = _unit_check(paths, cancel=cancel)
    pair = _validate(dict(intensity=intensity.volume(), lifetime=value.volume(),
        spacing=intensity.spacing, unit=intensity.unit, scalar_unit=unit,
        scalar_name='Lifetime' if unit == 'ns' else 'Scalar',
        intensity_source=intensity.source, lifetime_source=value.source,
        spatial_provenance=dict(intensity.spatial_provenance)))
    return intensity, pair


def install_sources(pane):
    from PyQt5 import QtCore, QtWidgets
    from weiview.app.widgets import ElidedHeading, icon, note, action_button
    from weiview.data_io.multiple_data import active_source_entry, scene_sources, source_display_name
    from weiview.data_io.multiple_open import activate_volume, open_paths, open_tiff_sequence
    class SourcesPanel(QtWidgets.QFrame):
        def __init__(self):
            super().__init__()
            self.setObjectName('FlimSources')
            layout = QtWidgets.QVBoxLayout(self)
            layout.setContentsMargins(0, 0, 0, 8)
            layout.setSpacing(6)
            self.hint = note('')
            self.hint.setTextFormat(QtCore.Qt.PlainText)
            layout.addWidget(self.hint)
            self.manual_fields = QtWidgets.QWidget()
            self.manual_fields.setObjectName('FlimSourceFields')
            fields = QtWidgets.QFormLayout(self.manual_fields)
            fields.setContentsMargins(0, 0, 0, 0)
            fields.setFieldGrowthPolicy(fields.AllNonFixedFieldsGrow)
            fields.setRowWrapPolicy(fields.WrapLongRows)
            layout.addWidget(self.manual_fields)
            self.intensity = QtWidgets.QComboBox(); self.value = QtWidgets.QComboBox()
            for label, widget in [('强度', self.intensity), ('寿命 / 数值', self.value)]:
                widget.setMinimumWidth(0); widget.setSizeAdjustPolicy(widget.AdjustToMinimumContentsLengthWithIcon)
                widget.setMinimumContentsLength(6); widget.setAccessibleName(label)
                fields.addRow(label, widget)
            row = QtWidgets.QHBoxLayout()
            layout.addLayout(row)
            self.add_button = QtWidgets.QToolButton()
            self.add_button.setObjectName('FlimAddData')
            self.add_button.setText('添加数据')
            self.add_button.setIcon(icon('plus'))
            self.add_button.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
            self.add_button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
            self.add_button.setFocusPolicy(QtCore.Qt.StrongFocus)
            self.add_menu = QtWidgets.QMenu(self.add_button)
            self.add_menu.addAction(icon('library-images'), '图像文件…', lambda: self.add(False))
            self.folder_action = self.add_menu.addAction(icon('folder-stack'), '文件夹 · Z 堆叠…', self.choose_folder)
            self.add_menu.addAction(icon('layers'), 'TIFF 切片 · 手动排序…', lambda: self.add(True))
            self.add_menu.addSeparator()
            self.time_action = self.add_menu.addAction(icon('folder-time'), '两个时间文件夹 · 同名配对…', self.choose_time_pair)
            self.add_button.setMenu(self.add_menu)
            self.add_button.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Preferred)
            row.addWidget(self.add_button, 1)
            self.swap_button = action_button('', 'arrow-right-left')
            self.swap_button.setProperty('compact', True)
            self.swap_button.setAccessibleName('互换强度和寿命来源')
            self.swap_button.setToolTip('互换强度和寿命来源，点击“应用配对”后生效。')
            self.swap_button.clicked.connect(self.swap_sources)
            row.addWidget(self.swap_button)
            self.merge = action_button('应用配对', 'flim', role='primary')
            row.addWidget(self.merge, 1)
            self.merge.clicked.connect(self.apply_pair)
            self.time_button = QtWidgets.QPushButton(self.time_action.icon(), '按时间配对两个文件夹…')
            self.time_button.setToolTip('同名 TIFF 配对到时间轴。保留每份 TIFF 内的 Z 层。')
            self.time_button.clicked.connect(self.time_action.trigger)
            layout.addWidget(self.time_button)
            self.pair_label = ElidedHeading('')
            self.pair_label.setProperty('muted', True)
            self.pair_label.setTextFormat(QtCore.Qt.PlainText)
            self.pair_label.hide()
            layout.addWidget(self.pair_label)
            self.time_notice = note('')
            self.time_notice.setTextFormat(QtCore.Qt.PlainText)
            self.time_notice.hide()
            layout.addWidget(self.time_notice)
            self.intensity.currentIndexChanged.connect(self.update_merge)
            self.value.currentIndexChanged.connect(self.update_merge)
            self.refresh()

        def swap_sources(self):
            left, right = self.intensity.currentIndex(), self.value.currentIndex()
            with QtCore.QSignalBlocker(self.intensity), QtCore.QSignalBlocker(self.value):
                self.intensity.setCurrentIndex(right)
                self.value.setCurrentIndex(left)
            self.update_merge()

        def refresh(self):
            pair = pane.controller.data or {}
            entries = []
            for entry in scene_sources(pane.host):
                ds = entry['dataset']
                if ds is not None and (ds.n_frames > 1 or (pair.get('time_series') and ds is pane.host.dataset)):
                    continue
                entries.append(entry)
            for combo in (self.intensity, self.value):
                with QtCore.QSignalBlocker(combo):
                    selected = combo.currentData()
                    combo.clear()
                    for entry in entries:
                        name = source_display_name(entry)
                        combo.addItem(name, entry['id'])
                        combo.setItemData(combo.count()-1, '\n'.join(entry['paths']) or name, QtCore.Qt.ToolTipRole)
                    index = combo.findData(selected) if selected is not None else -1
                    if index >= 0: combo.setCurrentIndex(index)
            if self.value.count() > 1 and self.value.currentIndex() == self.intensity.currentIndex():
                self.value.setCurrentIndex(0 if self.intensity.currentIndex() else 1)
            self.update_merge()

        def update_merge(self):
            intensity, value = self.intensity.currentData(), self.value.currentData()
            distinct = intensity is not None and value is not None and intensity != value
            conflict = ''
            if distinct:
                datasets = {entry['id']: entry['dataset'] for entry in scene_sources(pane.host)}
                left, right = datasets.get(intensity), datasets.get(value)
                if left is not None and right is not None:
                    try:
                        _validate_pair_grid(left, right)
                    except ValueError as error:
                        conflict = str(error)
            for combo in (self.intensity, self.value):
                combo.setToolTip(combo.currentData(QtCore.Qt.ToolTipRole) or '')
            series = (pane.controller.data or {}).get('time_series')
            manual = not series or self.value.count()>0
            self.manual_fields.setVisible(manual)
            self.merge.setVisible(manual)
            self.swap_button.setVisible(manual)
            self.swap_button.setEnabled(distinct)
            self.merge.setEnabled(distinct and not conflict)
            if series and self.value.count() < 2:
                text = ''
            elif self.value.count() < 2:
                text = '添加强度和寿命图像后即可配对。'
            elif not distinct:
                text = '强度和寿命需要选择不同的来源。'
            else:
                text = conflict
            self.hint.setText(text)
            self.hint.setToolTip(text)
            self.hint.setVisible(bool(text))

        def choose_folder(self):
            host = pane.host
            path = QtWidgets.QFileDialog.getExistingDirectory(
                self, '添加来源文件夹', host.settings.value('last_open_directory', ''))
            if path:
                host.inspect_folder(path)

        def choose_time_pair(self):
            from weiview.scalar.scalar_time_import import open_time_folders
            open_time_folders(pane.host, self)

        def applied_entries(self):
            data = pane.controller.data
            intensity = active_source_entry(pane.host)
            entries = scene_sources(pane.host)
            identity = data.get('value_entry_id')
            value = next((entry for entry in entries if entry['id'] == identity), None)
            if value is None:
                paths = tuple(data.get('value_paths') or ([data['lifetime_source']] if data['lifetime_source'] else []))
                if paths:
                    value = next((entry for entry in entries if entry['paths'] == paths), None)
            return intensity, value

        def show_applied_sources(self, info, series):
            self.refresh()
            if info is None:
                self.pair_label.hide()
                self.time_notice.hide()
                return
            paths = info['intensity_source'], info['value_source']
            self.pair_label.setVisible(not series)
            if not series:
                names = [source_display_name(entry) if entry else Path(path).name or fallback
                         for entry, path, fallback in zip(self.applied_entries(), paths, ('当前强度', '寿命 / 数值'))]
                self.pair_label.setText('已配对 · ' + ' + '.join(names))
                self.pair_label.setToolTip(f'强度：{paths[0] or names[0]}\n寿命 / 数值：{paths[1] or names[1]}')
            self.time_notice.setVisible(series is not None)
            if series is None:
                return
            lines = [f"已配对 {len(series['names'])} 帧 · 用时间轴切换"]
            full = list(lines)
            for field, title in (('missing_intensity','缺强度'),('missing_lifetime','缺寿命')):
                missing = series[field]
                if missing:
                    prefix = f'跳过 {len(missing)} 帧（{title}）：'
                    lines.append(prefix + '、'.join(missing[:3]) + ('…' if len(missing)>3 else ''))
                    full.append(prefix + '、'.join(missing))
            self.time_notice.setText('\n'.join(lines))
            self.time_notice.setToolTip('\n'.join(full))

        def add(self, sequence):
            filters = 'TIFF 切片 (*.tif *.tiff)' if sequence else '体数据 (*.tif *.tiff *.npy *.npz *.ims)'
            paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, '添加 TIFF 切片序列' if sequence else '添加场景体数据', '',
                filters)
            if not paths: return
            if sequence:
                open_tiff_sequence(pane.host, paths)
            else:
                open_paths(pane.host,paths,from_flim=True)

        def sync_pair(self):
            data = pane.controller.data
            if data is None or data.get('time_series'):
                return
            for combo, entry in zip((self.intensity, self.value), self.applied_entries()):
                if entry is not None:
                    combo.setCurrentIndex(combo.findData(entry['id']))

        def apply_pair(self):
            host = pane.host
            if host.busy or pane.controller.running: return
            ids = (self.intensity.currentData(), self.value.currentData())
            if None in ids or ids[0] == ids[1]:
                pane.controller.status.setText('请分别选择两份不同的强度和寿命 / 数值数据。'); return
            entries = {entry['id']: entry for entry in scene_sources(host)}
            name = pane.controller.value_name.text().strip()
            unit = pane.controller.value_unit.text().strip()
            def read(cancel, progress):
                from weiview.data_io.project_volumes import read_workspace_volume
                from weiview.scalar.lifetime_dialog import LifetimeDialog
                progress('检查体素尺寸与空间标定…', 0, 0)
                intensity, saved = read_workspace_volume(entries[ids[0]], cancel=cancel)
                value, _ = read_workspace_volume(entries[ids[1]], cancel=cancel, restore_scene=False)
                intensity, pair = load_selected_pair(intensity,value,cancel=cancel,value_paths=entries[ids[1]]['paths'])
                pair.update(intensity_paths=list(entries[ids[0]]['paths']),value_paths=list(entries[ids[1]]['paths']))
                pair['value_entry_id'] = ids[1]
                if pair['scalar_unit'] and unit and pair['scalar_unit'] != unit:
                    raise ValueError('文件中的数值单位与填写单位不同，请明确换算后再合并。')
                if name and name not in ('数值', 'Scalar'): pair['scalar_name'] = name
                if unit: pair['scalar_unit'] = pair['lifetime_unit'] = unit
                result = LifetimeDialog.prepare_first_display(pair,cancel=cancel,progress=progress)
                return intensity, pair, saved, result
            def done(payload):
                intensity, pair, saved, result = payload
                if host.dataset is intensity:
                    target = pane
                else:
                    activate_volume(host, entries[ids[0]], intensity, restore_flim=False, saved_scene=saved)
                    host.open_lifetime(); target = host.scalar_workspace
                target.controller.set_pair(pair, prepared_result=result)
                host._render_source_groups=[list(entries[ids[0]]['paths'])]
                host.arena_session.remember_scene(label='FLIM模式')
                target.sources_panel.refresh()
                for combo,identity in ((target.sources_panel.intensity,ids[0]),(target.sources_panel.value,ids[1])):
                    combo.setCurrentIndex(combo.findData(identity))
                host.rebuild_tree()
            host.run_open_job('应用 FLIM 配对', entries[ids[0]]['name'] + ' + ' + entries[ids[1]]['name'], read, done)
    panel = SourcesPanel(); pane.sources_panel = panel
    d = pane.controller; page = d.settings_tabs.widget(0)
    d.pairChanged.connect(panel.sync_pair)
    d.open_file.hide(); d.open_folder.hide(); page.layout().insertWidget(0, panel)
