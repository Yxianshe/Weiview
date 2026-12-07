"""Append a complete point-selected soma candidate, retaining scientific graph data."""
from copy import deepcopy
from numbers import Integral
import numpy as np
from weiview.filaments.filament_soma import _spacing, _extension, _check_cancel, attach_somas


class SomaCandidateCache:
    """One editor/serialized worker's readonly full-frame candidate preparation."""
    def __init__(self):self.clear()

    def clear(self):self._key=None;self._value=None

    def get(self,volume,*,source_token,spacing,parameters,cancel=None):
        from weiview.filaments.filament_soma import detect_somas
        key=(source_token,volume.shape,volume.dtype.str,tuple(spacing),tuple(sorted(parameters.items())))
        _check_cancel(cancel)
        if key==self._key:return self._value
        value=detect_somas(volume,spacing=spacing,cancel=cancel,**parameters)
        _check_cancel(cancel);self._key=key;self._value=value;return value


def soma_id_floor(graph):
    maximum=graph.get('filament_meta',{}).get('max_soma_id',0)
    if isinstance(maximum,(bool,np.bool_)) or not isinstance(maximum,Integral) or maximum<0:raise ValueError('胞体ID历史无效。')
    ids=graph.get('soma_ids',())
    maximum=max(int(maximum),int(np.max(ids)) if len(ids) else 0)
    if maximum>np.iinfo(np.uint32).max:raise ValueError('胞体ID历史超出uint32标签范围。')
    return maximum


def add_soma_at(graph,candidates,point,spacing,*,source=None,max_distance=0,requested=None,cancel=None):
    _check_cancel(cancel);spacing=_spacing(spacing);point=np.asarray(point,dtype=float)
    selected=_extension(candidates);labels=selected['soma_labels'];upper=np.array(labels.shape[::-1])-1
    if point.shape!=(3,) or not np.isfinite(point).all() or np.any(point<0) or np.any(point>upper*spacing):raise ValueError('胞体点击位置必须为图像内有限的物理XYZ坐标。')
    if not np.array_equal(candidates.get('soma_meta',{}).get('spacing'),spacing):raise ValueError('候选胞体标定与当前图像不一致。')
    voxel=tuple(np.floor(point/spacing+.5).astype(np.intp)[::-1]);identity=int(labels[voxel])
    if not identity:raise ValueError('点击位置没有满足阈值和大小条件的胞体候选。')
    old=_extension(graph) if 'soma_labels' in graph else None
    metadata=graph.get('filament_meta',{});soma_meta=metadata.get('soma',{})
    if old is not None:
        if old['soma_labels'].shape!=labels.shape or not np.array_equal(soma_meta.get('spacing'),spacing):raise ValueError('已有胞体网格或标定不一致。')
        if len(old['soma_ids']) and soma_meta.get('source')!=source:raise ValueError('已有胞体来源不同，请使用原源通道／时间，或先清除旧胞体。')
        if old['soma_labels'][voxel]:raise ValueError('此处已有胞体，不重复添加。')
    mask=labels==identity
    if old is not None and np.any(old['soma_labels'][mask]):raise ValueError('候选与已有胞体重叠，未截断或覆盖；请调整阈值／拆分参数。')
    maximum=soma_id_floor(graph)
    if maximum>=np.iinfo(np.uint32).max:raise ValueError('胞体ID超出uint32标签范围。')
    new_id=maximum+1;position=int(np.flatnonzero(selected['soma_ids']==identity)[0])
    combined=np.zeros(labels.shape,np.uint32) if old is None else old['soma_labels'].copy();combined[mask]=new_id
    row=deepcopy(selected['somas'][position]);row['id']=new_id
    extension=dict(soma_labels=combined,soma_ids=np.append(old['soma_ids'] if old is not None else np.empty(0,np.int64),new_id),
        soma_points=np.concatenate([old['soma_points'] if old is not None else np.empty((0,3)),selected['soma_points'][position:position+1]]),
        soma_radii=np.append(old['soma_radii'] if old is not None else np.empty(0),selected['soma_radii'][position]),
        somas=deepcopy(old['somas'])+[row] if old is not None else [row])
    if 'custom_labels' in soma_meta:extension['soma_meta']={'custom_labels':deepcopy(soma_meta['custom_labels'])}
    _check_cancel(cancel)
    result=attach_somas(graph,extension,spacing=spacing,max_distance=max_distance,source=source)
    result['filament_meta']['max_soma_id']=new_id
    records=result['filament_meta']['soma'].setdefault('manual_selections',[])
    records.append(dict(id=new_id,candidate_id=identity,point=point.tolist(),requested=deepcopy(requested if requested is not None else candidates['soma_meta'])))
    _check_cancel(cancel);return result
