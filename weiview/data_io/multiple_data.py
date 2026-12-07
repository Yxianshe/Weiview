"""Explicit volume/sequence sources and same-grid overlays; no Qt dependency."""
from dataclasses import replace
from pathlib import Path
import re
import numpy as np
from weiview.data_io.data import (VolumeDataset, _inspect_slice_files, _tiff_layout, calibration_metadata,
    inspect_slice_folder, load_dataset)
from weiview.channels.channel_edit import append_channels
from weiview.measurements.calibration_core import calibration_conflict


_TIFF_EXTENSIONS = ('.tif', '.tiff')


def _tiff_source_info(path):
    """Prefer a unique full volume over strictly smaller single-image previews."""
    import tifffile
    with tifffile.TiffFile(path) as image:
        try:
            shapes = [_tiff_layout(series.shape, series.axes)[1] for series in image.series]
        except ValueError:
            return (0, None) if len(image.series) == 1 else (None, None)
        previews = [series.pages[0].is_reduced or re.search(r'preview|thumbnail', series.name or '', re.I)
                    for series in image.series]
    if len(shapes) == 1:
        return 0, shapes[0]
    volumes = [i for i,shape in enumerate(shapes) if shape[2]>1]
    if len(volumes) == 1:
        index = volumes[0]
        full = shapes[index]
        if all(i==index or (previews[i] and shape[:3]==(1,1,1) and shape[3]<full[3] and shape[4]<full[4])
               for i,shape in enumerate(shapes)):
            return index,full
    return None,None


def _tiff_stem(path):
    stem = path.stem
    return stem[:-4] if stem.casefold().endswith('.ome') else stem


def _z_identity(path):
    return re.fullmatch(r'((?:.*[_ -])?)z(\d+)', _tiff_stem(path), flags=re.IGNORECASE)


def inspect_scene_sources(paths, *, cancel=None, suggest_folders=True):
    """Describe TIFF dimensions and suggest only verified, numbered Z folders."""
    descriptions, folders, contained, checked = {}, {}, {}, {}
    for raw in paths:
        if cancel and cancel():
            raise InterruptedError('已取消检查数据来源。')
        path = Path(raw)
        if path.is_dir():
            report = inspect_slice_folder(path, cancel=cancel)
            volumes = volume_files_in_folder(report) if not report['compatible'] else []
            if volumes:
                contained[raw] = volumes
                descriptions[raw] = f'文件夹 · {len(volumes)} 个多层 TIFF'
            else:
                descriptions[raw] = f'文件夹 · {len(report["files"])} 层 Z' if report['compatible'] else '文件夹 · 切片检查未通过'
        elif path.suffix.lower() in _TIFF_EXTENSIONS:
            try:
                index,shape = _tiff_source_info(path)
            except (OSError, ValueError) as error:
                raise ValueError(f'无法检查 TIFF「{path.name}」：{error}') from error
            if shape is None:
                descriptions[raw] = '多序列 TIFF' if index is None else 'TIFF'
                continue
            t,c,z,y,x = shape
            dimensions = f'{x}×{y}×{z}'
            descriptions[raw] = f'{dimensions} · '+('多层 TIFF' if z>1 else '单层 TIFF')
            if t>1: descriptions[raw] += f' · T={t}'
            if c>1: descriptions[raw] += f' · C={c}'
            if index: descriptions[raw] += f' · 主图序列 {index+1}'
            match = _z_identity(path)
            if not suggest_folders or (t,c,z)!=(1,1,1) or not match:
                continue
            folder = path.resolve().parent
            if folder not in checked:
                report = inspect_slice_folder(folder, cancel=cancel)
                members = [Path(item['path']) for item in report['files']]
                identifiers = [_z_identity(p) if p.suffix.lower() in _TIFF_EXTENSIONS else None for p in members]
                count = len(members)
                checked[folder] = 0
                if report['compatible'] and count>1 and all(identifiers):
                    prefixes = {m[1].casefold() for m in identifiers}
                    indices = sorted(int(m[2]) for m in identifiers)
                    if len(prefixes)==1 and indices==list(range(indices[0],indices[0]+count)):
                        checked[folder] = count
            if checked[folder]:
                folders[raw] = (str(folder),checked[folder])
    return descriptions,folders,contained


def volume_files_in_folder(report):
    """Recognize folders containing independently readable complete TIFF stacks."""
    paths = []
    for row in report['files']:
        path = Path(row['path'])
        if path.suffix.lower() not in _TIFF_EXTENSIONS or row['shape'] is None:
            return []
        _,shape = _tiff_source_info(path)
        if shape is None or shape[2]<=1:
            return []
        paths.append(str(path))
    return paths


def inspect_tiff_sequence(paths, *, cancel=None):
    """Return the first blocking slice issue, without reading image pixels."""
    rows, _ = _inspect_slice_files((Path(path) for path in paths), cancel=cancel)
    return next((f"「{row['name']}」{row['error'].partition('; expected ')[0]}"
                 for row in rows if row['error']), '')


def read_source(paths, *, cancel=None):
    """One path is a volume; an explicitly ordered path list is a Z sequence."""
    paths = [str(paths)] if isinstance(paths, (str, Path)) else list(paths)
    if not paths: raise ValueError('请选择数据来源。')
    if cancel and cancel(): raise InterruptedError('已取消读取。')
    if len(paths) == 1:
        if not Path(paths[0]).is_dir() and Path(paths[0]).suffix.lower() in _TIFF_EXTENSIONS:
            index,_ = _tiff_source_info(paths[0])
            if index is None:
                raise ValueError(f'{Path(paths[0]).name} 含多组图像；请单独打开并选择所需序列。')
            return load_dataset(paths[0], series_index=index, cancel=cancel)
        return load_dataset(paths[0], cancel=cancel)
    slices = []
    first = None
    calibration = None
    for path in paths:
        if cancel and cancel(): raise InterruptedError('已取消读取。')
        try:
            ds = read_source(path, cancel=cancel)
            if ds.n_frames != 1 or ds.n_channels != 1 or ds.shape[2] != 1:
                raise ValueError('需要单层、单通道、单时间点图像。多页 TIFF 请作为独立体数据打开。')
            if first is None:
                first = ds
                calibration = calibration_metadata(ds)
            else:
                if ds.shape != first.shape or ds.data.dtype != first.data.dtype:
                    raise ValueError('切片尺寸和数据类型必须一致。')
                if (first.frame_times is not None and ds.frame_times is not None
                        and (first.frame_times != ds.frame_times or first.time_origin != ds.time_origin)):
                    raise ValueError('切片时间标记不一致，请确认选中的是 Z 切片。')
                issue = calibration_conflict(calibration, calibration_metadata(ds))
                if issue:
                    raise ValueError(issue)
        except (OSError, ValueError) as error:
            raise ValueError(f'切片「{Path(path).name}」：{error}') from error
        slices.append(np.array(ds.volume()[0], copy=True))
    return VolumeDataset(np.stack(slices), spacing=first.spacing, unit=first.unit,
                         name=Path(paths[0]).stem + f' · {len(paths)} 层', source=str(Path(paths[0]).resolve()),
                         spatial_provenance={'calibrated_axes': calibration['calibrated_axes']})


def combine_datasets(datasets, *, target=None, cancel=None):
    """Preserve voxel values and physical grids; never perform registration."""
    datasets = list(datasets)
    if not datasets: raise ValueError('没有待合并数据。')
    current = target
    kept = target.n_channels if target is not None else 0
    for ds in datasets:
        if cancel and cancel(): raise InterruptedError('已取消叠加。')
        names = ds.channel_names or [f'Channel {i+1}' for i in range(ds.n_channels)]
        ds = replace(ds, channel_names=[f'{ds.name or Path(ds.source).stem or "Volume"} · {n}' for n in names])
        if current is None:
            current = replace(ds, data=np.array(ds.data, copy=True))
        else:
            current = append_channels(current, ds, cancel=cancel)['dataset']
    return dict(dataset=current, summary=dict(noop=False, kept_channels=tuple(range(kept)),
        added_channels=tuple(range(kept, current.n_channels))))


def source_entry(dataset, paths=()):
    from uuid import uuid4
    return dict(id=uuid4().hex, name=dataset.name or 'Volume', dataset=dataset,
                paths=tuple(map(str, paths)) or ((str(dataset.source),) if dataset.source else ()))


def source_display_name(entry, *, name_first=False):
    paths = entry['paths']
    parent = Path(paths[0]).parent.name if paths else ''
    name = entry['name']
    if not parent or parent in name:
        return name
    return f'{name} · {parent}' if name_first else f'{parent} · {name}'


def time_pair_source_paths(host, entry):
    """Read the two FLIM folders from a live, retained, or archived scene."""
    if entry['dataset'] is not None and entry['dataset'] is host.dataset:
        binding = getattr(host.lifetime_dialog, 'data', None)
    elif entry.get('scene') is not None:
        binding = entry['scene'][0].get('scalar_display')
    elif entry.get('project_snapshot') is not None:
        binding = entry['project_snapshot'][2]['state'].get('scalar_display')
    else:
        return None
    if binding and binding.get('time_series'):
        intensity = binding.get('intensity_source')
        lifetime = binding.get('lifetime_source') or binding.get('value_source')
        if intensity and lifetime:
            return intensity, lifetime
    return None


def scene_sources(host):
    if not hasattr(host, '_volume_sources'):
        host._volume_sources = [source_entry(host.dataset)] if host.dataset is not None else []
    return host._volume_sources


def active_source_entry(host):
    if host.dataset is not None:
        return next((entry for entry in scene_sources(host) if entry['dataset'] is host.dataset), None)
    return None


def restore_source_catalog(dataset, metadata, base, *, open_sources=(), project=None):
    """Attach the active snapshot to its catalog entry, leaving other sources lazy."""
    entries = [dict(id=entry['id'], name=entry['name'], dataset=None,
                    paths=tuple(str((base / p).resolve()) for p in entry['paths']))
               for entry in metadata.get('volume_sources', ())]
    if project is not None:
        project = Path(project).resolve()
        archive = project.parent / metadata.get('objects_file', 'missing')
        for entry, record in zip(entries, metadata['volume_sources']):
            if 'snapshot' in record:
                entry['project_snapshot'] = (project, archive, record['snapshot'])
    identity = metadata.get('active_volume_id')
    if identity is not None:
        matches = [entry for entry in entries if entry['id'] == identity]
    elif 'active_volume_id' not in metadata and len(open_sources) == 1:
        # Older image-library records identify a single reconstructed source by its full group.
        matches = [entry for entry in entries if entry['paths'] == tuple(open_sources[0])]
    else:
        matches = []
    if len(matches) == 1:
        matches[0]['dataset'] = dataset
    return entries
