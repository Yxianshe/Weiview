"""Read same-named FLIM TIFF pairs on T, one YX image or ZYX volume per file."""
from pathlib import Path

import numpy as np

from weiview.data_io.data import VolumeDataset, _natural_key
from weiview.data_io.multiple_data import _tiff_source_info, _tiff_stem, _z_identity
from weiview.scalar.scalar_sources import load_selected_pair, validate_flim_spatial_grid


def _time_files(folder, cancel, *, role):
    files = {}
    for path in Path(folder).resolve().iterdir():
        if cancel and cancel():
            raise InterruptedError('已取消配对。')
        if path.is_file() and path.suffix.lower() in ('.tif', '.tiff'):
            name = _tiff_stem(path).casefold()
            if name in files:
                duplicates = '、'.join(sorted((files[name].name, path.name)))
                raise ValueError(f'{role}文件夹有重名的 TIFF 帧：{duplicates}')
            files[name] = path
    return files


def _reject_z_slices(paths, role, cancel):
    if len(paths) < 2 or not all(_z_identity(path) for path in paths):
        return
    for path in paths:
        if cancel and cancel():
            raise InterruptedError('已取消配对。')
        try:
            _, shape = _tiff_source_info(path)
        except (ValueError, OSError):
            return  # Normal reading reports the invalid file with its frame name.
        if shape is None or shape[:3] != (1, 1, 1):
            return
    raise ValueError(f'{role}文件夹的配对文件是 Z 编号的单层切片。请用「文件夹 · Z 堆叠」导入体积。')


def scan_time_folders(intensity_dir, lifetime_dir, *, cancel=None):
    """按 TIFF 文件名生成配对路径和缺帧清单，不读取图像。"""
    if Path(intensity_dir).resolve() == Path(lifetime_dir).resolve():
        raise ValueError('请分别选择强度文件夹和寿命文件夹。')
    intensity = _time_files(intensity_dir, cancel, role='强度')
    lifetime = _time_files(lifetime_dir, cancel, role='寿命')

    def order(name):
        return _natural_key(name), name

    names = sorted(intensity.keys() & lifetime.keys(), key=order)
    intensity_paths = [intensity[name] for name in names]
    value_paths = [lifetime[name] for name in names]
    metadata = dict(names=[_tiff_stem(path) for path in intensity_paths],
                    missing_intensity=[lifetime[name].name for name in sorted(lifetime.keys()-intensity.keys(), key=order)],
                    missing_lifetime=[intensity[name].name for name in sorted(intensity.keys()-lifetime.keys(), key=order)])
    return intensity_paths, value_paths, metadata


def load_time_selection(intensity_paths, value_paths, metadata, *, cancel=None, progress=None):
    """读取已确认的时间帧，保留预览时的配对顺序。"""
    if not intensity_paths:
        raise ValueError('两个文件夹中没有同名 TIFF 帧，请检查文件名。')
    _reject_z_slices(intensity_paths, '强度', cancel)
    _reject_z_slices(value_paths, '寿命', cancel)
    return load_time_pairs(intensity_paths, value_paths, metadata, cancel=cancel, progress=progress)


def load_time_folders(intensity_dir, lifetime_dir, *, cancel=None, progress=None):
    selection = scan_time_folders(intensity_dir, lifetime_dir, cancel=cancel)
    return load_time_selection(*selection, cancel=cancel, progress=progress)


def _recorded_time_axis(stamps):
    if any(stamp is None for stamp in stamps):
        return None, ''
    times, origins = zip(*stamps)
    if len(set(origins)) == 1 and all(a < b for a, b in zip(times, times[1:])):
        return times, origins[0]
    return None, ''


def load_time_pairs(intensity_paths, value_paths, metadata, *, cancel=None, progress=None):
    """Reopen the exact ordered pairs; validate spatial grids before installing a scene."""
    count = len(intensity_paths)
    if not count or len(value_paths) != count or len(metadata['names']) != count:
        raise ValueError('FLIM 时间配对缺少帧或路径。')
    unit = ''
    stamps = []
    for index, (ipath, vpath) in enumerate(zip(intensity_paths, value_paths)):
        if cancel and cancel():
            raise InterruptedError('已取消配对。')
        name = metadata['names'][index]
        if progress:
            progress(f'读取配对 {index+1}/{count} · {name}', index, count)
        try:
            intensity, pair = load_selected_pair(str(ipath), str(vpath), cancel=cancel)
            if pair['scalar_unit'] and unit and pair['scalar_unit'] != unit:
                raise ValueError('寿命单位与其他帧不同。')
            unit = pair['scalar_unit'] or unit
            if index == 0:
                first = intensity
                images = np.empty((count,1,*intensity.shape[-3:]), dtype=intensity.data.dtype)
                values = np.empty((count,*intensity.shape[-3:]), dtype=pair['lifetime'].dtype)
            else:
                validate_flim_spatial_grid(first, intensity, roles=('第一帧', '当前帧'))
                if intensity.data.dtype != images.dtype or pair['lifetime'].dtype != values.dtype:
                    raise ValueError('强度或寿命的数据类型与第一帧不同。')
            images[index,0] = pair['intensity']
            values[index] = pair['lifetime']
            stamps.append((intensity.frame_times[0], intensity.time_origin) if intensity.frame_times is not None else None)
        except (ValueError, OSError) as error:
            raise ValueError(f'{name}：{error}') from error
    source = Path(intensity_paths[0]).resolve().parent
    times, origin = _recorded_time_axis(stamps)
    dataset = VolumeDataset(images, spacing=first.spacing, unit=first.unit,
                            channel_names=['Intensity'], name=f'{source.name} · FLIM 时间序列',
                            frame_times=times, time_origin=origin,
                            source=str(source), spatial_provenance=first.spatial_provenance)
    return dataset, dict(intensity=dataset.volume(), lifetime=values[0],
                         spacing=dataset.spacing, unit=dataset.unit,
                         scalar_name='Lifetime', scalar_unit=unit,
                         intensity_source=str(source), lifetime_source=str(Path(value_paths[0]).resolve().parent),
                         intensity_paths=list(map(str,intensity_paths)), value_paths=list(map(str,value_paths)),
                         spatial_provenance=dict(dataset.spatial_provenance),
                         time_series=dict(metadata, values=values))


def choose_time_folders(parent):
    from PyQt5 import QtCore, QtWidgets
    from weiview.app.screen_layout import fit_dialog_size
    from weiview.app.widgets import icon, note

    dialog = QtWidgets.QDialog(parent)
    dialog.setWindowTitle('FLIM · 强度与寿命配对')
    dialog.setWindowFlag(QtCore.Qt.WindowContextHelpButtonHint, False)
    layout = QtWidgets.QVBoxLayout(dialog)
    layout.setContentsMargins(16, 14, 16, 14)
    layout.setSpacing(10)
    title = QtWidgets.QLabel('按同名 TIFF 配对到时间轴')
    title.setProperty('sectionTitle', True)
    layout.addWidget(title)
    form = QtWidgets.QFormLayout()
    layout.addLayout(form)
    editors = []
    for label in ('强度文件夹', '寿命文件夹'):
        container = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(container)
        row.setContentsMargins(0,0,0,0)
        field = QtWidgets.QLineEdit()
        field.setPlaceholderText('选择或粘贴文件夹路径')
        field.setAccessibleName(label)
        editors.append(field)
        row.addWidget(field,1)
        button = QtWidgets.QPushButton(icon('folder-open'), '')
        button.setAccessibleName('选择' + label)
        button.setToolTip('选择' + label)
        button.setAutoDefault(False)
        def browse(checked=False, edit=field, title=label):
            path = QtWidgets.QFileDialog.getExistingDirectory(dialog,title,edit.text())
            if path:
                edit.setText(path)
        button.clicked.connect(browse)
        row.addWidget(button)
        form.addRow(label,container)
    instructions = '例如 T0000.tif 与 T0000.tiff 对应同一帧。保留文件内的 Z 层，缺少对应帧时跳过。'
    status = note(instructions)
    status.setTextFormat(QtCore.Qt.PlainText)
    summary = QtWidgets.QHBoxLayout()
    summary.addWidget(status, 1)
    only_missing = QtWidgets.QCheckBox('仅看缺帧')
    summary.addWidget(only_missing)
    layout.addLayout(summary)
    rows = QtWidgets.QListWidget()
    rows.setAccessibleName('时间帧配对预览')
    rows.setUniformItemSizes(True)
    rows.setAlternatingRowColors(True)
    rows.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
    rows.hide()
    layout.addWidget(rows, 1)
    buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Open | QtWidgets.QDialogButtonBox.Cancel)
    confirm = buttons.button(buttons.Open)
    confirm.setProperty('role', 'primary')
    buttons.button(buttons.Cancel).setText('取消')

    selection = None

    def filter_preview(checked):
        if selection is None:
            return
        for index in range(len(selection[0])):
            rows.item(index).setHidden(checked)
        rows.scrollToTop()

    only_missing.toggled.connect(filter_preview)

    def reset_preview():
        nonlocal selection
        selection = None
        only_missing.setChecked(False)
        only_missing.hide()
        status.setText(instructions)
        rows.clear()
        rows.hide()
        confirm.setText('预览配对')
        confirm.setIcon(icon('eye', role='on_accent'))
        confirm.setEnabled(all(edit.text().strip() for edit in editors))

    def advance():
        nonlocal selection
        if selection is not None:
            dialog.accept()
            return
        try:
            plan = scan_time_folders(*(field.text().strip() for field in editors))
        except (OSError, ValueError) as error:
            status.setText(str(error))
            return

        intensity, lifetime, metadata = plan
        missing_lifetime, missing_intensity = metadata['missing_lifetime'], metadata['missing_intensity']
        matched = len(intensity)
        skipped = len(missing_lifetime) + len(missing_intensity)
        status.setText(f'匹配 {matched} 帧，跳过 {skipped} 帧。按文件名顺序导入时间轴。' if matched
                       else '没有同名 TIFF 帧。请核对文件名或重新选择文件夹。')
        rows.addItems([f'匹配 · {a.name} + {b.name}' for a, b in zip(intensity, lifetime)])
        rows.addItems([f'缺寿命 · {name}' for name in missing_lifetime])
        rows.addItems([f'缺强度 · {name}' for name in missing_intensity])
        only_missing.setVisible(bool(matched and skipped))
        rows.setVisible(rows.count() > 0)
        dialog.resize(dialog.width(), max(dialog.height(), 380))
        fit_dialog_size(dialog)
        if matched:
            selection = plan
            confirm.setText(f'导入 {matched} 帧')
            confirm.setIcon(icon('folder-time', role='on_accent'))
        else:
            confirm.setEnabled(False)

    for field in editors:
        field.textChanged.connect(reset_preview)
    reset_preview()
    buttons.accepted.connect(advance)
    buttons.rejected.connect(dialog.reject)
    layout.addWidget(buttons)
    dialog.ensurePolished()
    dialog.resize(530, dialog.sizeHint().height())
    try:
        return selection if dialog.exec_() == dialog.Accepted else None
    finally:
        dialog.deleteLater()


def time_pair_at_frame(dataset, pair, frame):
    values = pair['time_series']['values']
    if type(frame) is not int or not 0 <= frame < len(values):
        raise ValueError('FLIM 配对记录中的帧超出范围。')
    return dict(pair, intensity=dataset.volume(frame), lifetime=values[frame], mask_frame=frame)


def install_time_pair(host, dataset, pair, settings=None, *, frame=0, enabled=True, prepared_result=None,
                      configuration_path=None):
    from PyQt5 import QtCore
    from weiview.data_io.multiple_data import scene_sources, source_entry
    from weiview.data_io.multiple_open import activate_volume

    pair = time_pair_at_frame(dataset, pair, frame)
    entry = source_entry(dataset)
    # The derived time stack cannot be reconstructed as a single Z folder source.
    entry['paths'] = ()
    scene_sources(host).append(entry)
    activate_volume(host, entry, dataset, restore_flim=False)
    host.set_frame(frame)
    host.open_lifetime()
    pane = host.scalar_workspace
    with QtCore.QSignalBlocker(pane.enabled):
        pane.enabled.setChecked(enabled)
    pane.frame = pane.controller.reference_frame = frame
    pane.controller.set_pair(pair, settings, prepared_result=prepared_result)
    host.update_time_label()
    if configuration_path is None:
        host.arena_session.remember_time_pair(dataset.source, pair['lifetime_source'])
    else:
        host.arena_session.remember(configuration_path, scalar_session=True)
    if prepared_result is None:
        pane.controller.apply_display()
    notice = '  '.join(pane.sources_panel.time_notice.text().splitlines())
    host.statusBar().showMessage(notice, 14000)


def _resume_workspace_time_pair(host, groups):
    """Match both ordered source groups, including scenes stored in the project."""
    from weiview.data_io.multiple_data import scene_sources
    from weiview.data_io.multiple_open import open_scene_volume
    from weiview.library.arena_host import resolve_recent_time_groups

    def source_paths(pairs):
        return tuple(tuple(map(Path, group)) for group in pairs)

    sources = source_paths(groups)

    def matches(pair, base=None):
        if not pair or not pair.get('time_series'):
            return False
        candidates = (pair.get('intensity_paths', ()), pair.get('value_paths', ()))
        if base is not None and all(candidates):
            candidates = resolve_recent_time_groups(pair, base)
        return source_paths(candidates) == sources

    if matches(getattr(host.lifetime_dialog, 'data', None)):
        host.return_to_workspace()
        host.statusBar().showMessage('已返回当前 FLIM 时间序列。', 6000)
        return True
    for entry in scene_sources(host):
        saved = entry.get('scene')
        archived = entry.get('project_snapshot')
        in_memory = saved and saved[2] is not None and matches(saved[2][0])
        in_project = archived and matches(archived[2]['state'].get('scalar_display'), archived[0].parent)
        if not (in_memory or in_project):
            continue
        if host.lifetime_dialog and host.lifetime_dialog.running:
            host.statusBar().showMessage('伪彩刷新完成后可切换到已打开的 FLIM 时间序列。', 6000)
        else:
            open_scene_volume(host, entry['id'])
        return True
    return False


def open_recent_time_pair(host, path, metadata):
    from weiview.library.arena_host import resolve_recent_time_groups, restore_recent_calibration

    record = metadata['scalar_display']
    groups = resolve_recent_time_groups(record, Path(path).parent)
    if _resume_workspace_time_pair(host, groups):
        return
    frame = record['frame']

    def read(cancel, progress):
        from weiview.scalar.lifetime_dialog import LifetimeDialog
        dataset, pair = load_time_pairs(*groups, record['time_series'], cancel=cancel, progress=progress)
        dataset = restore_recent_calibration(dataset, metadata)
        pair.update(spacing=dataset.spacing, unit=dataset.unit)
        data = time_pair_at_frame(dataset, pair, frame)
        result = LifetimeDialog.prepare_first_display(data, record['settings'], cancel=cancel, progress=progress)
        return dataset, pair, result

    def done(payload):
        dataset, pair, result = payload
        install_time_pair(host, dataset, pair, frame=frame, enabled=record['enabled'], prepared_result=result)
        return False  # Keep the frame pairing summary in the status bar.

    host.run_open_job('打开 FLIM 时间配对', path, read, done)


def open_time_folders(host, parent=None):
    if host.busy or (host.lifetime_dialog and host.lifetime_dialog.running):
        return
    selection = choose_time_folders(parent or host)
    if selection is None:
        return

    def read(cancel, progress):
        from weiview.scalar.lifetime_dialog import LifetimeDialog
        dataset, pair = load_time_selection(*selection, cancel=cancel, progress=progress)
        result = LifetimeDialog.prepare_first_display(pair,cancel=cancel,progress=progress)
        return dataset, pair, result

    def done(payload):
        dataset, pair, result = payload
        install_time_pair(host, dataset, pair, prepared_result=result)
        return False  # Keep the frame pairing summary in the status bar.

    host.run_open_job('配对时间文件夹', '强度与寿命 TIFF', read, done)
