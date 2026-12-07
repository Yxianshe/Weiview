"""Physical SWC forests and exact identity mapping; no Qt/image access."""
from collections import deque
from copy import deepcopy
import json
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copyfileobj
import numpy as np
from weiview.measurements.calibration_core import convert_spacing
_MAX_ID=np.iinfo(np.int64).max


def _check(cancel,guard=None):
    if cancel is not None and cancel():raise InterruptedError('SWC导出已取消。')
    if guard is not None and not guard():raise ValueError('来源图像、标定或形态已变化，未导出旧结果。')


def prepare_swc(result,context,*,cancel=None):
    _check(cancel)
    points=np.asarray(result['points']);radii=np.asarray(result['radii']);ids=np.asarray(result['node_ids']);edges=np.asarray(result['edges']);n=len(points)
    if not n or points.shape!=(n,3) or points.dtype.kind not in 'uif' or not np.isfinite(points).all():raise ValueError('需要非空有限物理XYZ节点。')
    if radii.shape!=(n,) or radii.dtype.kind not in 'uif' or not np.isfinite(radii).all() or np.any(radii<0):raise ValueError('半径须有限且非负。')
    if ids.shape!=(n,) or ids.dtype.kind not in 'iu' or any(not 0<int(value)<=_MAX_ID for value in ids):raise ValueError('节点ID须为正int64整数。')
    index={int(value):i for i,value in enumerate(ids)}
    if len(index)!=n:raise ValueError('节点ID重复。')
    if edges.ndim!=2 or edges.shape[1]!=2 or edges.dtype.kind not in 'iu' or np.any(edges<0) or np.any(edges>=n):raise ValueError('边须引用已有节点索引。')
    factor=convert_spacing((1.,1.,1.),context['unit'],'µm')[0]
    with np.errstate(over='ignore',under='ignore',invalid='ignore'):
        xyz=points.astype(np.float64,copy=False)*factor;radius=radii.astype(np.float64,copy=False)*factor
    for original,converted in ((points,xyz),(radii,radius)):
        if not np.isfinite(converted).all() or np.any((original!=0)&(converted==0)):raise ValueError('转换为微米后坐标／半径超出float64范围。')
    adjacent=[[] for _ in range(n)];unique=set()
    for i,(a,b) in enumerate(edges):
        if i%1024==0:_check(cancel)
        a,b=int(a),int(b);pair=(min(a,b),max(a,b))
        if a==b or pair in unique:raise ValueError('SWC不允许自连接或重复边。')
        unique.add(pair);adjacent[a].append(b);adjacent[b].append(a)
    components=[];membership=np.full(n,-1,dtype=np.int64)
    for start in range(n):
        if membership[start]!=-1:continue
        component=[];queue=deque([start]);membership[start]=len(components);degree_sum=0
        while queue:
            node=queue.popleft();component.append(node);degree_sum+=len(adjacent[node])
            if len(component)%1024==0:_check(cancel)
            for neighbor in adjacent[node]:
                if membership[neighbor]==-1:membership[neighbor]=membership[start];queue.append(neighbor)
        if degree_sum//2!=len(component)-1:raise ValueError('形态含环，SWC无法无损表示；请保留原生NPZ或明确编辑拓扑后再导出。')
        components.append(component)
    types=np.zeros(n,dtype=np.int64);roots={};source=result.get('filament_meta',{}).get('swc_import',{}).get('source_nodes',[])
    for i,entry in enumerate(source):
        if i%1024==0:_check(cancel)
        identity,kind,parent=entry[:3]
        if any(isinstance(v,(bool,np.bool_)) or not isinstance(v,Integral) for v in (identity,kind,parent)) or not 0<=int(kind)<=_MAX_ID:raise ValueError('原SWC类型／ID来源必须为精确整数。')
        if identity not in index:continue
        node=index[identity];types[node]=kind
        if parent==-1:roots.setdefault(int(membership[node]),node)
    start_id=result.get('filament_meta',{}).get('start_node_id')
    if start_id in index:roots.setdefault(int(membership[index[start_id]]),index[start_id])
    parents=np.full(n,-2,dtype=np.int64);ordered=[]
    for c,component in enumerate(components):
        root=roots.get(c,component[0]);queue=deque([root]);parents[root]=-1;order=[]
        while queue:
            node=queue.popleft();order.append(node)
            if len(order)%1024==0:_check(cancel)
            for neighbor in adjacent[node]:
                if parents[neighbor]==-2:parents[neighbor]=node;queue.append(neighbor)
        ordered.append(order)
    warnings=[]
    if len(components)>1:warnings.append(f'{len(components)}个连通组件分别保存为独立SWC。')
    if np.any(radius==0):warnings.append('零半径原样保留；部分外部软件要求严格正半径。')
    warnings.append('SWC仅保存主图节点／连接；胞体掩膜、种子、棘突头、边注释和完整统计需原生NPZ。')
    _check(cancel)
    return dict(points_um=xyz,radii_um=radius,node_ids=ids.copy(),types=types,parents=parents,components=ordered,
        summary=dict(nodes=n,edges=len(edges),components=len(ordered),source_unit=context['unit'],unit='µm',warnings=warnings),context=deepcopy(context))


def write_swc_bundle(directory,result,context,*,include_native=True,cancel=None,guard=None):
    if type(include_native) is not bool:raise ValueError('原生副本开关须为布尔值。')
    _check(cancel,guard);prepared=prepare_swc(result,context,cancel=cancel);_check(cancel,guard)
    directory=Path(directory);directory.mkdir(exist_ok=False);owned=[];temporary_root=None
    manifest=dict(version=1,kind='weiview_swc_export',unit='µm',context=prepared['context'],components=[],warnings=prepared['summary']['warnings'],native_file='native.npz' if include_native else None)
    try:
        _check(cancel,guard)
        for c,order in enumerate(prepared['components'],1):
            _check(cancel,guard);path=directory/f'component-{c:04d}.swc';mapping={node:i for i,node in enumerate(order,1)};nodes=[]
            with path.open('x',encoding='utf-8',newline='\n') as stream:
                owned.append(path)
                stream.write('# Weiview morphology; XYZ and radius in micrometers\n# id type x y z radius parent\n')
                for i,node in enumerate(order,1):
                    if i%1024==0:_check(cancel,guard)
                    parent=int(prepared['parents'][node]);parent=-1 if parent==-1 else mapping[parent]
                    kind=int(prepared['types'][node]);identity=int(prepared['node_ids'][node]);xyz=prepared['points_um'][node];radius=prepared['radii_um'][node]
                    stream.write(f'{i} {kind} '+ ' '.join(repr(float(v)) for v in (*xyz,radius))+f' {parent}\n')
                    nodes.append(dict(id=i,source_id=identity,type=kind,parent=parent))
            manifest['components'].append(dict(file=path.name,nodes=nodes))
        if include_native:
            _check(cancel,guard)
            from weiview.filaments.filament_io import save_filament
            stage_root=directory/'temp';stage_root.mkdir();temporary_root=stage_root
            with TemporaryDirectory(dir=stage_root,prefix='native-') as staging:
                outputs=save_filament(Path(staging)/'native.npz',result,context)
                for source in outputs:
                    _check(cancel,guard);destination=directory/source.name
                    with source.open('rb') as reader,destination.open('xb') as writer:
                        owned.append(destination);copyfileobj(reader,writer)
            temporary_root.rmdir();temporary_root=None
        _check(cancel,guard);path=directory/'manifest.json'
        with path.open('x',encoding='utf-8') as stream:
            owned.append(path);json.dump(manifest,stream,ensure_ascii=False,allow_nan=False,indent=2)
        _check(cancel,guard)
        return manifest
    except BaseException:
        for path in owned:path.unlink(missing_ok=True)
        if temporary_root is not None:
            try:temporary_root.rmdir()
            except OSError:pass
        try:directory.rmdir()
        except OSError:pass  # Preserve any unrelated file placed here by another actor.
        raise
