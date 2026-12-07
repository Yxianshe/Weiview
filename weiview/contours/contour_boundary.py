"""Edit current slice-label boundaries through the shared Board raster owner."""
import numpy as np
from skimage.measure import find_contours
from weiview.scene.object_ops import _labels, _integer
from weiview.scene.label_drawing import plane_selection
from weiview.contours.contour_board import normalize_record, prepare_patch, _check_cancel
from weiview.surfaces.surface_box import apply_surface_box_patch


def _scope(labels,plane,index,label_id):
    labels=_labels(labels)
    if plane not in ('XY','XZ','YZ'):raise ValueError('plane must be XY, XZ or YZ')
    axis=('XY','XZ','YZ').index(plane)
    index=_integer(index,'slice',0,labels.shape[axis]-1)
    target=_integer(label_id,'label_id',1,int(np.iinfo(labels.dtype).max))
    return labels,plane_selection(plane,index),target


def extract_boundary(labels,plane,index,label_id,*,cancel=None):
    """Return a detached2D baseline and exact unsimplified half-pixel loops."""
    _check_cancel(cancel);labels,selection,target=_scope(labels,plane,index,label_id)
    baseline=labels[selection].copy();mask=baseline==target
    if not mask.any():raise ValueError('当前切片没有此实例；请选择有信号的切片和实例ID。')
    _check_cancel(cancel)
    boundaries=find_contours(np.pad(mask,1),.5,fully_connected='low');loops=[]
    for boundary in boundaries:
        _check_cancel(cancel)
        if np.array_equal(boundary[0],boundary[-1]):boundary=boundary[:-1]
        loops.append((boundary[:,::-1]-1).tolist())
    record=normalize_record(dict(plane=plane,slice=index,label_id=target,loops=loops,
        source=dict(kind='current_label_boundary')),labels.shape)
    baseline.flags.writeable=False;_check_cancel(cancel)
    return dict(baseline=baseline,record=record)


def prepare_replacement(labels,baseline,records,*,plane,index,label_id,protect=True,cancel=None):
    """Replace one ID/slice, returning an atomic sparse3D patch without writes.

    Only one plane is copied. Empty records explicitly delete this ID on the
    selected plane. Rasterization, odd-even holes and protection reuse Board.
    """
    _check_cancel(cancel);labels,selection,target=_scope(labels,plane,index,label_id)
    current=labels[selection];baseline=np.asarray(baseline)
    if baseline.shape!=current.shape or baseline.dtype!=current.dtype:raise ValueError('边界底图的形状或数据类型已改变。')
    if not np.array_equal(current,baseline):raise ValueError('当前切片已改变，请取消后重新提取边界。')
    normalized=[]
    for record in records:
        _check_cancel(cancel);item=normalize_record(record,labels.shape)
        if (item['plane'],item['slice'],item['label_id'])!=(plane,index,target):raise ValueError('边界替换仅限当前切片、方向和实例ID。')
        normalized.append(item)
    after=current.copy();after[after==target]=0
    local=[dict(item,plane='XY',slice=0) for item in normalized]
    patch=prepare_patch(after[None],local,protect=protect,cancel=cancel)
    _check_cancel(cancel);apply_surface_box_patch(after[None],patch,inplace=True)
    rows,columns=np.nonzero(current!=after)
    coordinates={'XY':(index,rows,columns),'XZ':(rows,index,columns),'YZ':(rows,columns,index)}[plane]
    indices=np.ravel_multi_index(coordinates,labels.shape).astype(np.intp,copy=False)
    before=current[rows,columns];values=after[rows,columns]
    report=dict(changed_voxels=int(indices.size),record_count=len(normalized),target_ids=[target],
        removed_voxels=int(np.count_nonzero((before==target)&(values!=target))))
    for value in (indices,before,values):value.flags.writeable=False
    _check_cancel(cancel)
    return dict(shape=labels.shape,dtype=labels.dtype,indices=indices,before=before,after=values,records=normalized,report=report)
