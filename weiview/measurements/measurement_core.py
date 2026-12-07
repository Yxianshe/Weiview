"""Qt-free calibrated slice distances, schema and complete CSV exchange."""
import csv
import math
from numbers import Integral,Real

AXES={'XY':(0,1,2),'XZ':(0,2,1),'YZ':(1,2,0)}
FIELDS={'id','name','plane','frame','channels','slice_index','points_xyz','distance','unit','shape_zyx','spacing_xyz','source'}


def _index(value,name,minimum=0):
    if isinstance(value,bool) or not isinstance(value,Integral) or value<minimum:raise ValueError(name+'需要有效整数。')
    return int(value)


def _real(value):
    if isinstance(value,bool) or not isinstance(value,Real):raise ValueError('测量坐标和间距需要有限实数。')
    try:result=float(value)
    except (ValueError,OverflowError) as exc:raise ValueError('测量坐标不可表示。') from exc
    if not math.isfinite(result):raise ValueError('测量坐标和间距需要有限实数。')
    return result


def _unit(unit):
    if not isinstance(unit,str) or not unit.strip():raise ValueError('测量缺少长度单位。')
    value=unit.strip();return {'um':'µm','μm':'µm','pixel':'px','pixels':'px'}.get(value,value)


def _shape(shape,count):
    if len(shape)!=count:raise ValueError('测量图像尺寸无效。')
    return [_index(n,'图像尺寸',1) for n in shape]


def _spacing(spacing):
    if len(spacing)!=3:raise ValueError('需要 XYZ 间距。')
    result=[_real(value) for value in spacing]
    if min(result)<=0:raise ValueError('XYZ 间距必须为正数。')
    return result


def _normalize(record,*,shape=None,spacing=None,unit=None):
    if not isinstance(record,dict) or (set(record)!=FIELDS and set(record)!=FIELDS|{'source_n_channels'}):raise ValueError('测量记录字段不完整或含未知字段。')
    identity=_index(record['id'],'测量 ID',1);plane=record['plane']
    if plane not in AXES:raise ValueError('测量平面必须为 XY、XZ 或 YZ。')
    frame=_index(record['frame'],'时间帧');index=_index(record['slice_index'],'切片')
    channels=[_index(c,'通道') for c in record['channels']]
    if not channels or len(set(channels))!=len(channels):raise ValueError('测量通道不能为空或重复。')
    grid=_shape(record['shape_zyx'],3);steps=_spacing(record['spacing_xyz']);label_unit=_unit(record['unit'])
    target=None
    if shape is not None:
        target=_shape(shape,5)
        if target[-3:]!=grid or frame>=target[0]:raise ValueError('测量记录超出当前图像网格。')
    source_channels=_index(record.get('source_n_channels',target[1] if target is not None else max(channels)+1),'来源通道数',1)
    if max(channels)>=source_channels:raise ValueError('记录通道超出测量时的来源范围。')
    if spacing is not None and _spacing(spacing)!=steps:raise ValueError('测量记录 XYZ 标定不同。')
    if unit is not None and _unit(unit)!=label_unit:raise ValueError('测量记录单位不同。')
    if not isinstance(record['name'],str) or not record['name'].strip():raise ValueError('测量名称不能为空。')
    if not isinstance(record['source'],str):raise ValueError('测量来源需要文字。')
    points=record['points_xyz']
    if len(points)!=2 or any(len(p)!=3 for p in points):raise ValueError('测量需要两个物理 XYZ 端点。')
    xyz=[[_real(value) for value in p] for p in points];a,b,normal=AXES[plane];sizes=grid[::-1]
    if index>=sizes[normal]:raise ValueError('测量切片超出图像。')
    normal_value=index*steps[normal]
    for point in xyz:
        if point[normal]!=normal_value:raise ValueError('测量端点不在记录切片上。')
        for axis in (a,b):
            # Half-voxel support includes continuous edge clicks; centers are integer indices.
            lower=-.5*steps[axis];upper=(sizes[axis]-.5)*steps[axis]
            if point[axis]<lower or point[axis]>upper:raise ValueError('测量端点超出图像像素边界。')
    distance=math.dist(*xyz)
    if not math.isfinite(distance):raise ValueError('测量距离不可表示为有限数值。')
    return dict(id=identity,name=record['name'],plane=plane,frame=frame,channels=channels,slice_index=index,
                points_xyz=xyz,distance=distance,unit=label_unit,shape_zyx=grid,spacing_xyz=steps,source=record['source'],source_n_channels=source_channels)


def make_measurement(*,id,plane,frame,channels,slice_index,points_uv,shape,spacing,unit,name=None,source=''):
    grid=_shape(shape,5);steps=_spacing(spacing)
    if plane not in AXES:raise ValueError('未知切片平面。')
    if len(points_uv)!=2 or any(len(p)!=2 for p in points_uv):raise ValueError('需要两组平面坐标。')
    a,b,normal=AXES[plane];index=_index(slice_index,'切片');points=[]
    for uv in points_uv:
        xyz=[0.,0.,0.];xyz[a]=_real(uv[0])*steps[a];xyz[b]=_real(uv[1])*steps[b];xyz[normal]=index*steps[normal]
        points.append(xyz)
    record=dict(id=id,name=f'距离 {id}' if name is None else name,plane=plane,frame=frame,channels=list(channels),slice_index=index,
                points_xyz=points,distance=0.,unit=unit,shape_zyx=grid[-3:],spacing_xyz=steps,source=source,source_n_channels=grid[1])
    return _normalize(record,shape=grid,spacing=steps,unit=unit)


def validate_records(records,*,shape,spacing,unit):
    result=[];ids=set()
    for record in records:
        checked=_normalize(record,shape=shape,spacing=spacing,unit=unit)
        if checked['id'] in ids:raise ValueError('测量 ID 重复。')
        ids.add(checked['id']);result.append(checked)
    return result


def export_csv(path,records):
    # Validate the entire snapshot before opening a user-selected destination.
    checked=[];ids=set()
    for record in records:
        value=_normalize(record)
        if value['id'] in ids:raise ValueError('测量 ID 重复。')
        ids.add(value['id']);checked.append(value)
    with open(path,'w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['id','name','plane','T','channels','slice_index','distance','unit','A_X','A_Y','A_Z','B_X','B_Y','B_Z','source','source_n_channels'])
        for record in checked:
            writer.writerow([record['id'],record['name'],record['plane'],record['frame']+1,','.join(str(c+1) for c in record['channels']),record['slice_index'],record['distance'],record['unit'],*record['points_xyz'][0],*record['points_xyz'][1],record['source'],record['source_n_channels']])


class MeasurementIndex:
    """Borrow already validated immutable records; slice lookup never scans all rows."""
    def __init__(self,records):
        groups={}
        for record in records:groups.setdefault((record['frame'],record['plane'],record['slice_index']),[]).append(record)
        self._groups={key:tuple(values) for key,values in groups.items()}

    def visible(self,frame,plane,slice_index):return self._groups.get((frame,plane,slice_index),())
