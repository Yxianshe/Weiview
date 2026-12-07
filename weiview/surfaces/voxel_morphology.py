"""Bounded exposed-voxel-face morphology; never renderer mesh measurements."""
import math
from numbers import Integral
import numpy as np
from weiview.scene.label_contacts import _chunks, _physical_scales

MORPHOLOGY_FIELDS=('morph_voxel_count','voxel_derived_volume','voxel_face_area','voxel_equivalent_diameter','voxel_sphericity',
    *(f'voxel_bbox_{part}_{axis}' for part in ('min','max','size') for axis in 'xyz'))
MORPHOLOGY_HEADERS={
    'morph_voxel_count':('形态体素数','体素；按当前标签统计'),
    'voxel_derived_volume':('体素推算体积','unit³；体素数 × 单体素体积'),
    'voxel_face_area':('体素面面积','unit²；暴露体素面之和，包含孔洞，不是平滑网格面积'),
    'voxel_equivalent_diameter':('等效球直径','unit；与体素推算体积相等的球直径'),
    'voxel_sphericity':('体素盒球形度','无量纲；等体积球面积 / 体素面面积'),
    **{f'voxel_bbox_{part}_{axis}':(f'盒{title} {axis.upper()}','unit；体素盒外缘范围，原点是第0体素中心')
       for part,title in (('min','最小'),('max','最大'),('size','尺寸')) for axis in 'xyz'}}


def _check(cancel):
    if cancel is not None and cancel():raise InterruptedError('Voxel morphology cancelled')


def measure_morphology(labels,spacing,*,cancel=None):
    _check(cancel);raw=np.asarray(labels);voxel_volume,areas=_physical_scales(spacing);spacing=np.asarray(spacing,dtype=float)
    if raw.ndim!=3 or raw.dtype.kind not in 'bui':raise ValueError('形态统计需要非负整数ZYX标签。')
    if not raw.size:return []
    found=set()
    for block in _chunks(raw):
        _check(cancel);values=np.asarray(block)
        if values.dtype.kind=='i' and np.any(values<0):raise ValueError('标签不可为负数。')
        unique=np.unique(values);found.update(unique[unique>0].tolist())
    ids=np.array(sorted(found),dtype=np.uint64);count=len(ids)
    if not count:return []
    totals=np.zeros(count,np.int64);minimum=np.full((count,3),np.iinfo(np.int64).max,np.int64);maximum=np.zeros((count,3),np.int64);faces=np.zeros((count,3),np.int64)
    offset=0;_,ny,nx=raw.shape
    for block in _chunks(raw):
        _check(cancel);values=np.asarray(block);present=np.flatnonzero(values);position=offset+present;offset+=len(values)
        if not len(present):continue
        index=np.searchsorted(ids,values[present].astype(np.uint64,copy=False));unique,n=np.unique(index,return_counts=True);totals[unique]+=n
        for axis,coordinates in enumerate((position%nx,(position//nx)%ny,position//(nx*ny))):
            np.minimum.at(minimum[:,axis],index,coordinates);np.maximum.at(maximum[:,axis],index,coordinates)
    def add_faces(values,mask,axis):
        if not np.any(mask):return
        unique,n=np.unique(values[mask].astype(np.uint64,copy=False),return_counts=True);index=np.searchsorted(ids,unique);faces[index,axis]+=n
    for axis in range(3):
        for end in (0,raw.shape[axis]-1):
            section=[slice(None)]*3;section[axis]=end
            for block in _chunks(raw[tuple(section)]):
                _check(cancel);values=np.asarray(block);add_faces(values,values>0,axis)
        left=[slice(None)]*3;right=left.copy();left[axis]=slice(None,-1);right[axis]=slice(1,None)
        for a,b in _chunks(raw[tuple(left)],raw[tuple(right)]):
            _check(cancel);a,b=np.asarray(a),np.asarray(b);different=a!=b;add_faces(a,different&(a>0),axis);add_faces(b,different&(b>0),axis)
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
        volume=totals.astype(float)*voxel_volume;area=faces@np.asarray(areas);diameter=np.cbrt(6/math.pi)*np.cbrt(volume);sphericity=np.cbrt(36*math.pi)*np.cbrt(volume)**2/area
        low=(minimum-.5)*spacing;high=(maximum+.5)*spacing;size=(maximum-minimum+1)*spacing
    if not all(np.isfinite(v).all() for v in (volume,area,diameter,sphericity,low,high,size)):raise ValueError('当前标定下的形态数值超出浮点表示范围。')
    rows=[]
    for i,identity in enumerate(ids):
        row=dict(id=int(identity),morph_voxel_count=int(totals[i]),voxel_derived_volume=float(volume[i]),voxel_face_area=float(area[i]),voxel_equivalent_diameter=float(diameter[i]),voxel_sphericity=float(sphericity[i]))
        for part,values in (('min',low),('max',high),('size',size)):
            row.update({f'voxel_bbox_{part}_{axis}':float(values[i,a]) for a,axis in enumerate('xyz')})
        rows.append(row)
    _check(cancel);return rows


def enrich_morphology(result,spacing,*,cancel=None):
    rows=result.get('rows',[]);ids=[]
    for row in rows:
        value=row.get('id')
        if isinstance(value,(bool,np.bool_)) or not isinstance(value,Integral) or value<=0 or value>np.iinfo(np.uint64).max:raise ValueError('统计行需要精确正uint64 ID。')
        ids.append(int(value))
    if len(set(ids))!=len(ids):raise ValueError('统计行ID不可重复。')
    if 'labels' not in result:raise ValueError('体素形态统计需要标签几何。')
    metrics={row['id']:row for row in measure_morphology(result['labels'],spacing,cancel=cancel)}
    if set(ids)!=set(metrics):raise ValueError('标签与统计行ID不一致，未补齐或删除统计行。')
    if all(all(row.get(key)==metrics[identity][key] for key in MORPHOLOGY_FIELDS) for row,identity in zip(rows,ids)):return result
    updated=[{**row,**{key:metrics[identity][key] for key in MORPHOLOGY_FIELDS}} for row,identity in zip(rows,ids)]
    _check(cancel);return dict(result,rows=updated)


def morphology_requested(params):
    if params.get('measure_morphology',False):return True
    config=params.get('classifications') or {}
    return any(rule.get('field') in MORPHOLOGY_FIELDS for group in config.get('groups',[]) if group.get('enabled',True) for rule in group.get('rules',[]))
