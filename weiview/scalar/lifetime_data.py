"""Lossless paired intensity/lifetime IO; display settings never replace raw pixels."""
import json
from pathlib import Path
import numpy as np
import tifffile
from weiview.data_io.data import load_dataset, inspect_slice_folder


def _validate(data):
    i,t=np.asanyarray(data['intensity']),np.asanyarray(data['lifetime'])
    if i.ndim!=3 or i.shape!=t.shape or not all(i.shape) or i.dtype.kind not in 'uif' or t.dtype.kind not in 'uif':
        raise ValueError('强度与寿命必须为相同尺寸的三维实数数组；不会自动重采样。')
    spacing=tuple(float(x) for x in data['spacing'])
    if len(spacing)!=3 or not all(np.isfinite(x) and x>0 for x in spacing):
        raise ValueError('XYZ间距需要为有限正数。')
    scalar_unit=data.get('scalar_unit',data.get('lifetime_unit',''))
    scalar_name=data.get('scalar_name','数值')
    if not isinstance(scalar_unit,str) or not isinstance(scalar_name,str):raise ValueError('数值名称与单位需要为文本。')
    if any(not isinstance(data.get(key),str) for key in ('unit','intensity_source','lifetime_source')):
        raise ValueError('寿命会话缺少有效的空间单位或来源说明。')
    return dict(data,intensity=i,lifetime=t,spacing=spacing,scalar_name=scalar_name,scalar_unit=scalar_unit,lifetime_unit=scalar_unit)


def _paths(path, *, cancel=None):
    path=Path(path)
    if path.is_dir():
        report=inspect_slice_folder(path,cancel=cancel)
        if not report['compatible']:raise ValueError('\n'.join(report['errors']))
        return [Path(row['path']) for row in report['files']]
    return [path]


def _unit_check(paths, *, cancel=None):
    """Read the scalar unit from every selected TIFF or TIFF in a Z folder."""
    unit = ''
    files = (p for source in paths for p in _paths(source, cancel=cancel))
    for p in files:
        if cancel and cancel():
            raise InterruptedError('已取消读取数值单位。')
        if p.suffix.lower() not in ('.tif','.tiff'):continue
        with tifffile.TiffFile(p) as f:
            try:metadata=json.loads(f.pages[0].description or '{}')
            except (ValueError,TypeError):metadata={}
            info=metadata.get('flimlab_metadata',{}) if isinstance(metadata,dict) else {}
            declared=info.get('unit') if isinstance(info,dict) else None
        if declared is not None and str(declared).strip():
            declared = str(declared).strip()
            if unit and unit != declared:
                raise ValueError(f'「{p.name}」的数值单位与其他切片不同（{unit} 与 {declared}），请先换算。')
            unit = declared
    return unit


def _single(path,*,cancel=None):
    ds=load_dataset(path,**(dict(cancel=cancel) if cancel is not None else {}))
    if ds.n_channels!=1 or ds.n_frames!=1:raise ValueError('请选择单通道、单时间点的三维数据。')
    return ds.volume()


def load_pair(intensity_path,lifetime_path,spacing,unit,*,cancel=None):
    paths_i,paths_t=_paths(intensity_path,cancel=cancel),_paths(lifetime_path,cancel=cancel)
    if Path(intensity_path).is_dir() and Path(lifetime_path).is_dir():
        if [p.name for p in paths_i]!=[p.name for p in paths_t]:
            raise ValueError('强度与寿命切片文件名必须逐层相同，不能只按位置配对。')
    if cancel and cancel():raise InterruptedError('已取消读取。')
    scalar_unit=_unit_check(paths_t,cancel=cancel)
    i=_single(intensity_path,cancel=cancel)
    if cancel and cancel():raise InterruptedError('已取消读取。')
    t=_single(lifetime_path,cancel=cancel)
    if cancel and cancel():raise InterruptedError('已取消读取。')
    return _validate(dict(intensity=i,lifetime=t,spacing=spacing,unit=unit,scalar_unit=scalar_unit,
        scalar_name='Lifetime' if scalar_unit=='ns' else 'Scalar',
        intensity_source=str(Path(intensity_path).resolve()),lifetime_source=str(Path(lifetime_path).resolve()),
        slice_names=[p.name for p in paths_t] if Path(lifetime_path).is_dir() else []))


def load_for_reference(lifetime_path,intensity,spacing,unit,source='',*,cancel=None):
    """Capture current intensity at the host boundary; never later read host state."""
    paths_t=_paths(lifetime_path,cancel=cancel)
    if Path(source).is_dir() and Path(lifetime_path).is_dir():
        if [p.name for p in _paths(source,cancel=cancel)]!=[p.name for p in paths_t]:
            raise ValueError('强度与寿命切片文件名必须逐层相同。')
    if cancel and cancel():raise InterruptedError('已取消读取。')
    scalar_unit=_unit_check(paths_t,cancel=cancel);t=_single(lifetime_path,cancel=cancel)
    if cancel and cancel():raise InterruptedError('已取消读取。')
    return _validate(dict(intensity=intensity,lifetime=t,spacing=spacing,unit=unit,scalar_unit=scalar_unit,
        scalar_name='Lifetime' if scalar_unit=='ns' else 'Scalar',
        intensity_source=source,lifetime_source=str(Path(lifetime_path).resolve()),
        slice_names=[p.name for p in paths_t] if Path(lifetime_path).is_dir() else []))


def load_project_scalar(record,dataset,project_dir,*,cancel=None,arrays=None):
    """Reload only the external scalar; the explicitly saved project owns intensity."""
    if not isinstance(record,dict):raise ValueError('工程伪彩绑定必须为映射。')
    frame,channel=record['frame'],record['channel']
    if any(isinstance(v,bool) or not isinstance(v,int) or not 0<=v<n for v,n in ((frame,dataset.n_frames),(channel,dataset.n_channels))):
        raise ValueError('工程伪彩的时间帧或强度通道超出范围。')
    if not isinstance(record['enabled'],bool):raise ValueError('工程伪彩开关必须为布尔值。')
    if 'array_key' in record:
        key=record['array_key']
        if arrays is None or key not in arrays:raise ValueError('项目缺少已保存的寿命／数值体，请检查配套 NPZ 文件。')
        settings=record['settings']
        values=arrays[key]
        series=record.get('time_series')
        if series is not None:
            count=len(series['names'])
            if not frame<count<=dataset.n_frames or values.shape!=(count,*dataset.shape[-3:]):
                raise ValueError('项目中的 FLIM 时间帧与强度体数据不一致。')
            series=dict(series,values=values)
            values=values[frame]
        data=_validate(dict(intensity=dataset.volume(frame,channel),lifetime=values,
            spacing=dataset.spacing,unit=dataset.unit,scalar_name=settings['value_name'],scalar_unit=settings['value_unit'],
            intensity_source=record['intensity_source'],lifetime_source=record['value_source'],
            intensity_paths=record.get('intensity_paths',[]),value_paths=record.get('value_paths',[])))
        if record.get('value_entry_id') is not None:data['value_entry_id']=record['value_entry_id']
        if series is not None:data['time_series']=series
        return data
    if record.get('value_paths'):
        from weiview.scalar.scalar_sources import load_selected_pair
        from weiview.data_io.data import VolumeDataset
        paths=[str(Path(p) if Path(p).is_absolute() else Path(project_dir)/p) for p in record['value_paths']]
        intensity=VolumeDataset(dataset.volume(frame,channel),spacing=dataset.spacing,unit=dataset.unit,
            source=record.get('intensity_source',dataset.source),spatial_provenance=dataset.spatial_provenance)
        _,data=load_selected_pair(intensity,paths,cancel=cancel)
        intensity_paths=[str(Path(p) if Path(p).is_absolute() else Path(project_dir)/p) for p in record.get('intensity_paths',[])]
        data.update(value_paths=paths,intensity_paths=intensity_paths)
        return data
    path=Path(record['value_source'])
    if not path.is_absolute():path=Path(project_dir)/path
    if not path.exists():raise FileNotFoundError('找不到原始 Scalar 数据：'+str(path))
    data=load_for_reference(path,dataset.volume(frame,channel),dataset.spacing,dataset.unit,record.get('intensity_source',dataset.source),cancel=cancel)
    return data


def save_bundle(path,data,settings):
    data=_validate(data)
    metadata={k:v for k,v in data.items() if k not in ('intensity','lifetime')}
    metadata.pop('lifetime_unit',None)
    metadata.update(format='weiview-scalar-1',settings=settings)
    encoded=json.dumps(metadata,ensure_ascii=False,allow_nan=False)
    with Path(path).open('xb') as stream:
        np.savez_compressed(stream,intensity=data['intensity'],scalar=data['lifetime'],metadata=encoded)


def save_reference(path,data,settings,*,overwrite=False,spatial_provenance=None,enabled=True):
    """Save addresses/settings only; reopened pixels always come from source files."""
    from weiview.measurements.calibration_core import validate_spacing

    spacing=validate_spacing(data['spacing'])
    provenance=spatial_provenance if spatial_provenance is not None else data.get('spatial_provenance',{})
    calibration=dict(spacing=spacing,unit=data['unit'],shape_zyx=list(np.shape(data['intensity'])))
    if provenance:
        calibration['spatial_provenance']={key:provenance[key] for key in ('calibration_before','calibrated_axes')
                                           if key in provenance}
    if data.get('intensity_paths') and data.get('value_paths'):
        record=dict(format='weiview-scalar-paths-2',intensity_paths=list(data['intensity_paths']),value_paths=list(data['value_paths']),
            scalar_name=data.get('scalar_name','数值'),scalar_unit=data.get('scalar_unit',''),settings=settings,**calibration)
        if data.get('time_series'):
            record['time_series']={key:value for key,value in data['time_series'].items() if key!='values'}
            record['frame']=data.get('mask_frame',0)
        for source in record['intensity_paths']+record['value_paths']:
            if not Path(source).exists():raise ValueError('找不到原始数据：'+str(source))
    else:
        sources={key:str(Path(data[key]).resolve()) for key in ('intensity_source','lifetime_source')}
        for key,value in sources.items():
            if not data[key] or not Path(value).exists():raise ValueError('找不到原始数据：'+value+'；请先选择源文件或文件夹。')
        record=dict(format='weiview-scalar-paths-1',**sources,**calibration,
                    scalar_name=data.get('scalar_name','数值'),scalar_unit=data.get('scalar_unit',data.get('lifetime_unit','')),settings=settings)
    if type(enabled) is not bool:raise ValueError('FLIM 显示开关必须为布尔值。')
    record['enabled']=enabled
    encoded=json.dumps(record,ensure_ascii=False,allow_nan=False,indent=2)
    target=Path(path)
    if target.suffix.lower()!='.json':target=target.with_name(target.name+'.json')
    if overwrite:
        from tempfile import TemporaryDirectory
        stage_root=target.parent/'temp'
        stage_root.mkdir(exist_ok=True)
        with TemporaryDirectory(prefix='flim-config-',dir=stage_root) as stage:
            pending=Path(stage)/target.name
            pending.write_text(encoded,encoding='utf-8')
            pending.replace(target)
    else:
        with target.open('x',encoding='utf-8') as stream:stream.write(encoded)
    return target


def _reference_calibration(record, intensity, fallback=None):
    """Validate saved geometry against the source grid before overriding its spacing."""
    from weiview.measurements.calibration_core import saved_calibration

    if record.get('shape_zyx',list(intensity.shape))!=list(intensity.shape):
        raise ValueError('源文件尺寸与保存 FLIM 配置时不同，请重新配对并校准。')
    return saved_calibration(record,fallback)


def load_reference(path,*,cancel=None):
    path=Path(path)
    record=json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(record,dict) or record.get('format') not in ('weiview-scalar-paths-1','weiview-scalar-paths-2'):
        raise ValueError('不是维观源路径显示设置。')
    enabled=record.get('enabled',True)
    if type(enabled) is not bool:raise ValueError('FLIM 显示开关必须为布尔值。')
    if record['format']=='weiview-scalar-paths-2':
        from weiview.scalar.scalar_sources import load_selected_pair
        groups=[[str(Path(p) if Path(p).is_absolute() else path.parent/p) for p in record[key]] for key in ('intensity_paths','value_paths')]
        if record.get('time_series'):
            from weiview.scalar.scalar_time_import import load_time_pairs, time_pair_at_frame
            dataset,data=load_time_pairs(*groups,record['time_series'],cancel=cancel)
            data=time_pair_at_frame(dataset,data,record.get('frame',0))
        else:
            dataset,data=load_selected_pair(*groups,cancel=cancel)
        calibration=_reference_calibration(record,data['intensity'],dataset.spatial_provenance)
        data.update(calibration)
        if record.get('time_series'):
            from dataclasses import replace
            data['time_dataset']=replace(dataset,**calibration)
        saved_unit=record.get('scalar_unit','')
        if saved_unit and data['scalar_unit'] and data['scalar_unit']!=saved_unit:raise ValueError('源文件数值单位已改变。')
        data.update(intensity_paths=groups[0],value_paths=groups[1],scalar_name=record.get('scalar_name',data['scalar_name']),
                    scalar_unit=data['scalar_unit'] or saved_unit,lifetime_unit=data['scalar_unit'] or saved_unit,
                    display_enabled=enabled)
        return data,record.get('settings',{})
    sources=[]
    for key in ('intensity_source','lifetime_source'):
        source=Path(record[key])
        if not source.is_absolute():source=path.parent/source
        if not source.exists():raise ValueError('找不到原始数据：'+str(source)+'；请重新选择文件夹。')
        sources.append(source)
    data=load_pair(*sources,record['spacing'],record['unit'],cancel=cancel)
    data.update(_reference_calibration(record,data['intensity']))
    # Keep only this view's RAM snapshot, not a mapping that pins source files
    # or changes underneath the displayed image when predictions are replaced.
    for key in ('intensity','lifetime'):
        owner=data[key]
        while isinstance(owner,np.ndarray):
            if isinstance(owner,np.memmap):
                data[key]=np.array(data[key],copy=True);break
            owner=owner.base
    saved_unit=record.get('scalar_unit','')
    if data['scalar_unit'] and saved_unit and data['scalar_unit']!=saved_unit:raise ValueError('源文件数值单位已改变，请重新设置显示单位和范围。')
    data.update(scalar_name=record.get('scalar_name',data['scalar_name']),
                scalar_unit=data['scalar_unit'] or saved_unit,lifetime_unit=data['scalar_unit'] or saved_unit,
                display_enabled=enabled)
    return data,record.get('settings',{})


def load_bundle(path,*,cancel=None):
    if cancel and cancel():raise InterruptedError('已取消读取。')
    if Path(path).suffix.lower()=='.json':return load_reference(path,cancel=cancel)
    with np.load(path,allow_pickle=False) as f:
        meta=json.loads(str(f['metadata'].item()))
        format_name=meta.pop('format',None)
        if format_name not in ('weiview-lifetime-1','weiview-scalar-1'):raise ValueError('不是维观标量会话。')
        settings=meta.pop('settings',{})
        if format_name=='weiview-lifetime-1':
            settings=dict(settings);settings.setdefault('positive_only',True);settings.setdefault('value_name','寿命')
            meta.setdefault('scalar_name','寿命')
        data=_validate(dict(meta,intensity=f['intensity'],lifetime=f['scalar'] if 'scalar' in f.files else f['lifetime']))
    return data,settings
