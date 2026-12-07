"""Streaming external SWC topology into existing Filaments; no Qt or image IO."""
from copy import deepcopy
from pathlib import Path
import re
import numpy as np
from weiview.measurements.calibration_core import validate_spacing, convert_spacing

_MAX_ID=np.iinfo(np.int64).max
_ALIASES={'um':'µm','μm':'µm','pixels':'px','pixel':'px'}
_DEFAULTS=dict(source_unit='µm',offset_xyz=[0.,0.,0.],channel=0,frame=0,name='SWC',alignment_confirmed=False,allow_outside=False)


def _check(cancel):
    if cancel is not None and cancel():raise InterruptedError('SWC导入已取消。')


def _lines(path,cancel):
    _check(cancel)
    with Path(path).open('r',encoding='utf-8-sig') as stream:
        for number,line in enumerate(stream,1):
            _check(cancel);text=line.strip()
            if not text:continue
            if text.startswith('#'):yield number,None,text[1:].strip();continue
            yield number,text.split('#',1)[0].split(),None


def read_preview(path,limit=12,*,cancel=None):
    """Bound data rows, not a full-file topology validation or row count."""
    if type(limit) is not int or limit<=0:raise ValueError('预览行数须为正整数。')
    iterator=_lines(path,cancel);rows=[];truncated=False
    try:
        for _,values,_ in iterator:
            if values is None:continue
            if len(rows)==limit:truncated=True;break
            rows.append(values)
    finally:iterator.close()
    return dict(path=str(Path(path).resolve()),rows=rows,truncated=truncated)


def _integer(text,name,minimum=1):
    if not re.fullmatch(r'\+?[0-9]+',text):raise ValueError(f'{name}须为十进制整数。')
    value=int(text)
    if not minimum<=value<=_MAX_ID:raise ValueError(f'{name}超出int64允许范围。')
    return value


def read_swc(path,*,cancel=None):
    ids=[];types=[];parents=[];points=[];radii=[];lines=[];comments=[];indices={}
    for number,values,comment in _lines(path,cancel):
        if values is None:comments.append(dict(line=number,text=comment));continue
        try:
            if len(values)!=7:raise ValueError('每行须有七列：ID 类型 X Y Z 半径 父ID。')
            identity=_integer(values[0],'节点ID');kind=_integer(values[1],'类型',0)
            parent=-1 if values[6]=='-1' else _integer(values[6],'父ID')
            xyz=[float(value) for value in values[2:5]];radius=float(values[5])
            if not np.isfinite(xyz).all() or not np.isfinite(radius) or radius<0:raise ValueError('XYZ及半径须有限，半径不得为负。')
            if identity in indices:raise ValueError('节点ID重复。')
            if identity==parent:raise ValueError('节点不能以自身为父节点。')
        except (ValueError,OverflowError) as exc:raise ValueError(f'SWC第{number}行：{exc}') from None
        indices[identity]=len(ids);ids.append(identity);types.append(kind);parents.append(parent);points.append(xyz);radii.append(radius);lines.append(number)
    if not ids:raise ValueError('SWC没有节点。')
    parent_indices=[];unordered=False
    for i,parent in enumerate(parents):
        _check(cancel)
        if parent!=-1 and parent not in indices:raise ValueError(f'SWC第{lines[i]}行：父ID {parent} 不存在。')
        index=-1 if parent==-1 else indices[parent];parent_indices.append(index);unordered|=index>i
    # Iterative three-color parent walk: each node enters/exits once.
    colors=bytearray(len(ids))
    for start in range(len(ids)):
        _check(cancel)
        if colors[start]:continue
        walk=[];node=start
        while node!=-1 and colors[node]==0:
            if len(walk)%1024==0:_check(cancel)
            colors[node]=1;walk.append(node);node=parent_indices[node]
        if node!=-1 and colors[node]==1:raise ValueError(f'SWC第{lines[node]}行：父连接形成环。')
        for node in walk:colors[node]=2
    parents_index=np.asarray(parent_indices,dtype=np.int64);valid=parents_index>=0
    edges=np.column_stack((parents_index[valid],np.flatnonzero(valid)))
    roots=int(np.count_nonzero(~valid));warnings=[]
    if unordered:warnings.append('父节点出现在子节点之后；保留原节点顺序及ID，不自动重排。')
    if roots>1:warnings.append(f'文件有{roots}个根，按森林导入，不合并根节点。')
    _check(cancel)
    return dict(path=str(Path(path).resolve()),node_ids=np.array(ids,dtype=np.int64),types=np.array(types,dtype=np.int64),parents=np.array(parents,dtype=np.int64),
        points=np.array(points,dtype=np.float64),radii=np.array(radii,dtype=np.float64),edges=edges,line_numbers=lines,comments=comments,warnings=warnings)


def _target(target):
    shape=target['shape']
    if len(shape)!=5 or any(type(n) is not int or n<=0 for n in shape):raise ValueError('目标须为非空TCZYX网格。')
    spacing=validate_spacing(target['spacing']);unit=target['unit']
    if not isinstance(unit,str) or not unit.strip():raise ValueError('目标缺少长度单位。')
    return shape,spacing,unit.strip()


def _factor(source,target):
    a=_ALIASES.get(source,source);b=_ALIASES.get(target,target)
    return 1. if a==b else convert_spacing((1.,1.,1.),a,b)[0]


def normalize_parameters(parameters,target):
    if not isinstance(parameters,dict) or parameters.keys()-_DEFAULTS.keys():raise ValueError('SWC配置字段无效。')
    p=dict(_DEFAULTS,**parameters);shape,_,unit=_target(target)
    if p['alignment_confirmed'] is not True:raise ValueError('请明确确认坐标原点、方向和目标时间与当前图像对齐。')
    if type(p['allow_outside']) is not bool:raise ValueError('图像外坐标须明确开关。')
    for key,size in [('channel',shape[1]),('frame',shape[0])]:
        if type(p[key]) is not int or not 0<=p[key]<size:raise ValueError('目标通道／时间超出范围。')
    for key in ('source_unit','name'):
        if not isinstance(p[key],str) or not p[key].strip():raise ValueError('来源单位和对象名称不得为空。')
        p[key]=p[key].strip()
    try:
        values=list(p['offset_xyz'])
        if len(values)!=3 or any(isinstance(v,(bool,np.bool_)) for v in values):raise ValueError()
        offset=[float(v) for v in values]
        if not np.isfinite(offset).all():raise ValueError()
    except (ValueError,TypeError,OverflowError):raise ValueError('XYZ平移须为三个有限数值。') from None
    p['offset_xyz']=offset;_factor(p['source_unit'],unit)
    return p


def prepare_import(path,parameters,target,*,cancel=None):
    p=normalize_parameters(parameters,target);shape,spacing,unit=_target(target);_check(cancel);tree=read_swc(path,cancel=cancel)
    factor=_factor(p['source_unit'],unit)
    with np.errstate(over='ignore',invalid='ignore',under='ignore'):
        points=tree['points']*factor+np.asarray(p['offset_xyz']);radii=tree['radii']*factor
    for array in (points,radii):
        if not np.isfinite(array).all() or np.any(np.abs(array)>np.finfo(np.float32).max):raise ValueError('SWC坐标／半径超出三维显示的有限范围。')
        with np.errstate(under='ignore'):
            if np.any((array!=0)&(array.astype(np.float32)==0)):raise ValueError('SWC坐标／半径低于三维显示精度。')
    step=np.asarray(spacing);lower=-step/2;upper=(np.asarray(shape[-3:][::-1])-.5)*step
    tolerance=8*np.finfo(float).eps*np.maximum(np.abs(lower),np.abs(upper))
    outside=np.any((points<lower-tolerance)|(points>upper+tolerance),axis=1);outside_count=int(outside.sum())
    if outside_count and not p['allow_outside']:raise ValueError(f'{outside_count}个节点中心在目标图像范围外；请调整平移或明确允许。')
    provenance=dict(path=tree['path'],parameters=deepcopy(p),target=deepcopy(target),intensity_remeasured=False,outside_nodes=outside_count,warnings=tree['warnings'],comments=tree['comments'],
        source_nodes=[[int(i),int(t),int(parent),line] for i,t,parent,line in zip(tree['node_ids'],tree['types'],tree['parents'],tree['line_numbers'])])
    from weiview.filaments.filament_graph import build_graph
    _check(cancel)
    result=build_graph(points,tree['edges'],radii=radii,node_ids=tree['node_ids'],spacing=spacing,volume=None,meta=dict(swc_import=provenance))
    _check(cancel)
    return [dict(kind='filaments',name=p['name'],channel=p['channel'],frame=p['frame'],result=result,
        params=dict(swc_import=dict(path=tree['path'],parameters=deepcopy(p),intensity_remeasured=False)))]
