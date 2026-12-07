"""Streaming coordinate tables to existing scene/track schemas; no image or GUI IO."""
from copy import deepcopy
import csv
import math
from pathlib import Path
from collections.abc import Mapping
import numpy as np
from weiview.measurements.calibration_core import validate_spacing, convert_spacing
from weiview.tracking.tracking_workflow import bind_tracks

_FIELDS=('x','y','z','id','frame','radius','label','track_id')
_ALIASES={'um':'µm','μm':'µm','pixel':'px','pixels':'px'}
_MAX_ID=2**64-1
_DISPLAY_MAX=float(np.finfo(np.float32).max)


def _check(cancel):
    if cancel is not None and cancel():raise InterruptedError('坐标表导入已取消。')


def _delimiter(value):
    if value not in (',',';','\t'):raise ValueError('分隔符仅支持逗号、分号或制表符。')
    return value


def _headers(values):
    names=[value.strip() for value in values]
    if not names or any(not name for name in names) or len(set(names))!=len(names):
        raise ValueError('CSV表头不能为空或重复。')
    return names


def _records(path,delimiter,cancel):
    _check(cancel)
    with Path(path).open('r',encoding='utf-8-sig',newline='') as stream:
        reader=csv.reader(stream,delimiter=_delimiter(delimiter),strict=True)
        try:
            headers=_headers(next(reader,[]));yield headers
            for values in reader:
                _check(cancel)
                if not values:continue
                if len(values)!=len(headers):raise ValueError(f'CSV第{reader.line_num}行列数与表头不一致。')
                yield reader.line_num,values
        except csv.Error as exc:raise ValueError(f'CSV第{reader.line_num}行格式错误：{exc}') from exc


def read_preview(path,delimiter=',',limit=12,*,cancel=None):
    """Read at most limit+1 records, never count or materialize the whole file."""
    if type(limit) is not int or limit<=0:raise ValueError('预览行数必须为正整数。')
    iterator=_records(path,delimiter,cancel)
    try:
        headers=next(iterator);rows=[];truncated=False
        for _,values in iterator:
            if len(rows)==limit:truncated=True;break
            rows.append(values)
        return dict(path=str(Path(path).resolve()),delimiter=delimiter,headers=headers,rows=rows,truncated=truncated)
    finally:iterator.close()


def _target(metadata):
    shape=metadata['shape']
    if len(shape)!=5 or any(type(n) is not int or n<=0 for n in shape):raise ValueError('需要非空TCZYX图像网格。')
    spacing=validate_spacing(metadata['spacing']);unit=metadata['unit']
    if not isinstance(unit,str) or not unit.strip():raise ValueError('目标图像缺少单位。')
    return shape,spacing,unit.strip()


def _integer(value,name,low,high):
    if type(value) is not int or not low<=value<=high:raise ValueError(f'{name}必须是{low}–{high}的整数。')
    return value


def _positive(value):
    if isinstance(value,(bool,np.bool_)):raise ValueError('半径必须为有限正数。')
    try:value=float(value)
    except (ValueError,TypeError,OverflowError):raise ValueError('半径必须为有限正数。') from None
    if not math.isfinite(value) or value<=0:raise ValueError('半径必须为有限正数。')
    return value


def _factor(source,target):
    if _ALIASES.get(source,source)==_ALIASES.get(target,target):return 1.
    return convert_spacing((1.,1.,1.),source,target)[0]


def normalize_parameters(parameters,headers,target_metadata):
    if not isinstance(parameters,Mapping):raise ValueError('需要坐标导入参数。')
    shape,spacing,unit=_target(target_metadata);headers=_headers(headers)
    kind=parameters.get('kind','spots')
    if kind not in ('spots','tracks'):raise ValueError('只能导入斑点或轨迹。')
    if parameters.get('alignment_confirmed') is not True:raise ValueError('请明确确认坐标原点、方向和时间与当前图像对齐。')
    columns=parameters.get('columns')
    if columns is None:
        # Exact canonical names only; ambiguous case variants require explicit choice.
        columns={field:next((h for h in headers if h.casefold()==field),None) for field in _FIELDS
                 if sum(h.casefold()==field for h in headers)==1}
    if not isinstance(columns,Mapping) or any(k not in _FIELDS for k in columns):raise ValueError('列映射无效。')
    columns={field:columns.get(field) for field in _FIELDS}
    columns['track_id' if kind=='spots' else 'radius']=None
    chosen=[value for value in columns.values() if value is not None]
    if any(value not in headers for value in chosen) or len(set(chosen))!=len(chosen):raise ValueError('映射列缺失或同一列重复使用。')
    required=('x','y','z','frame','track_id') if kind=='tracks' else ('x','y','z')
    if any(columns[field] is None for field in required):raise ValueError('缺少必需的XYZ列；轨迹还必须选择时间帧和轨迹ID列。')
    units=parameters.get('coordinate_units','physical')
    if units not in ('physical','voxel'):raise ValueError('坐标模式须为图像物理坐标或体素索引。')
    source_unit=parameters.get('source_unit',unit) if units=='physical' else unit
    if not isinstance(source_unit,str) or not source_unit.strip():raise ValueError('缺少来源单位。')
    source_unit=source_unit.strip()
    if units=='physical':_factor(source_unit,unit)
    name=parameters.get('name','导入坐标')
    if not isinstance(name,str) or not name.strip():raise ValueError('对象名称不能为空。')
    return dict(kind=kind,columns=columns,coordinate_units=units,source_unit=source_unit,
        coordinate_base=_integer(parameters.get('coordinate_base',0),'体素起始编号',0,1),
        frame_base=_integer(parameters.get('frame_base',0),'时间起始编号',0,1),
        frame=_integer(parameters.get('frame',0),'当前帧',0,shape[0]-1),
        channel=_integer(parameters.get('channel',0),'通道',0,shape[1]-1),radius=_positive(parameters.get('radius',1.)) if kind=='spots' else 1.,
        name=name.strip(),delimiter=_delimiter(parameters.get('delimiter',',')),alignment_confirmed=True)


def _csv_int(text,name,minimum=1,maximum=_MAX_ID):
    text=text.strip()
    if not text or any(c not in '0123456789' for c in text):raise ValueError(f'{name}须为十进制整数，不能使用小数或科学计数法。')
    value=int(text)
    if not minimum<=value<=maximum:raise ValueError(f'{name}超出范围。')
    return value


def prepare_import(path,parameters,target_metadata,*,cancel=None):
    """Validate the complete table before returning any scene append records."""
    delimiter=parameters.get('delimiter',',');iterator=_records(path,delimiter,cancel)
    try:
        headers=next(iterator);p=normalize_parameters(parameters,headers,target_metadata)
        shape,spacing,unit=_target(target_metadata);steps=np.asarray(spacing)
        factor=_factor(p['source_unit'],unit) if p['coordinate_units']=='physical' else 1.
        maximum=(np.asarray(shape[-3:][::-1])-1)*steps
        epsilon=np.maximum(1.,maximum)*np.finfo(float).eps*8
        columns={key:headers.index(name) for key,name in p['columns'].items() if name is not None}
        rows=[];points=[];radii=[];seen=set();by_frame={};by_track={}
        for line,values in iterator:
            try:
                point=np.array([float(values[columns[axis]]) for axis in ('x','y','z')])
                if p['coordinate_units']=='voxel':point=(point-p['coordinate_base'])*steps
                else:point*=factor
                if not np.isfinite(point).all() or np.any(point < -epsilon) or np.any(point > maximum+epsilon):raise ValueError('XYZ坐标超出图像体素中心范围或不是有限数。')
                if p['kind']=='spots':
                    if np.any(np.abs(point)>_DISPLAY_MAX) or np.any((point!=0)&(point.astype(np.float32)==0)):
                        raise ValueError('XYZ坐标超出当前斑点显示支持的数值范围。')
                frame=_csv_int(values[columns['frame']],'时间帧',minimum=p['frame_base'],maximum=shape[0]-1+p['frame_base'])-p['frame_base'] if 'frame' in columns else p['frame']
                identity=_csv_int(values[columns['id']],'观察ID') if 'id' in columns else len(rows)+1
                if identity in seen:raise ValueError('观察ID重复。')
                seen.add(identity)
                row=dict(id=identity,x=float(point[0]),y=float(point[1]),z=float(point[2]),frame=frame,
                    channel=p['channel'],unit=unit,label=values[columns['label']] if 'label' in columns else '',
                    measurement='imported_coordinates',source_csv_line=line)
                index=len(rows)
                if p['kind']=='tracks':
                    tid=_csv_int(values[columns['track_id']],'轨迹ID');row['track_id']=tid
                    by_track.setdefault(tid,[]).append(index)
                else:
                    radius=_positive(values[columns['radius']] if 'radius' in columns else p['radius'])*factor
                    radius=_positive(radius)
                    if not math.isfinite(2*radius):raise ValueError('半径生成的直径超出有限数值范围。')
                    if radius>_DISPLAY_MAX or np.float32(radius)==0:
                        raise ValueError('半径超出当前三维显示支持的正数范围。')
                    row.update(radius=radius,diameter=2*radius);radii.append(radius)
                by_frame.setdefault(frame,[]).append(index)
                points.append(point);rows.append(row)
            except (ValueError,OverflowError) as exc:raise ValueError(f'CSV第{line}行：{exc}') from exc
        _check(cancel)
        if not rows:raise ValueError('坐标表没有数据行。')
        points=np.asarray(points);radii=np.asarray(radii)
        provenance=dict(path=str(Path(path).resolve()),parameters=deepcopy(p),records=len(rows),intensity_remeasured=False)
        if p['kind']=='spots':
            return [dict(kind='spots',channel=p['channel'],frame=frame,name=f'{p["name"]} · T{frame+1}',
                params=dict(coordinate_import=deepcopy(provenance)),result=dict(points=points[indices],radii=radii[indices],rows=[rows[i] for i in indices]))
                for frame,indices in sorted(by_frame.items())]
        edges=[]
        for indices in by_track.values():
            _check(cancel);indices.sort(key=lambda i:rows[i]['frame'])
            for a,b in zip(indices,indices[1:]):
                if rows[a]['frame']==rows[b]['frame']:raise ValueError('同一轨迹在同一时间帧有重复观察。')
                edges.append((a,b))
        names=target_metadata.get('channel_names',[])
        context=dict(source=target_metadata.get('source',''),shape=list(shape[-3:]),spacing=list(spacing),unit=unit,n_frames=shape[0],
            channel=dict(index=p['channel'],name=names[p['channel']] if names else None))
        graph=bind_tracks(dict(points=points,rows=rows,edges=np.asarray(edges,dtype=np.intp).reshape(-1,2)),context)
        graph['track_meta']['coordinate_import']=deepcopy(provenance);_check(cancel)
        return [dict(kind='tracks',channel=p['channel'],frame=-1,name=p['name'],params=dict(coordinate_import=provenance),result=graph)]
    finally:iterator.close()
