"""固定初始物理斑点范围内原始强度重心；无 GUI 或全体积浮点副本。"""
from copy import deepcopy
from numbers import Integral

import numpy as np

from weiview.spots.spot_edit import _measure_sphere, _sphere_crop, _measure_ellipsoid


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise InterruptedError('斑点重定位已取消')


def _weights(values,shell,background):
    """Subtract integers before float conversion, or explicitly reject precision loss."""
    if values.dtype.kind in 'bui':
        low,high=int(values.min()),int(values.max())
        # All half-integers in this range are exactly representable in float64.
        if high-low>2**52 or (background=='zero' and max(abs(low),abs(high))>2**53):
            return None,None
        if values.dtype.kind=='b':
            shifted=values.astype(np.uint8)-low
        else:
            unsigned=np.dtype(f'u{values.dtype.itemsize}')
            origin=np.array(low % (1 << (8*values.dtype.itemsize)),dtype=unsigned)
            shifted=values.astype(unsigned,copy=False)-origin
        residual=shifted.astype(np.float64)
        if background=='shell_median':
            offset=float(np.median(residual[shell]))
            whole=int(offset)
            if offset==whole:
                baseline=low+whole
            else:
                # Reported background must be a faithful JSON number as well.
                baseline=low+whole+.5
                if abs(low+whole)>=2**52:
                    return None,None
            residual-=offset
        else:
            baseline=0
            residual+=low
    else:
        residual=values.astype(np.float64)
        baseline=0.
        if background=='shell_median':
            samples=residual[shell];middle=len(samples)//2
            if len(samples)%2:
                baseline=float(np.partition(samples,middle)[middle])
            else:
                ordered=np.partition(samples,(middle-1,middle))
                lower,upper=float(ordered[middle-1]),float(ordered[middle])
                baseline=lower+(upper-lower)/2 if (lower>=0)==(upper>=0) else (lower+upper)/2
        with np.errstate(over='ignore',invalid='ignore'):
            residual-=baseline
        if not np.isfinite(residual).all():
            return None,None
    np.maximum(residual,0,out=residual)
    return residual,baseline


def _centroid(volume,spacing,point,radius,background,shell_fraction,cancel,*,half_axes=None):
    _check_cancel(cancel)
    if half_axes is None:
        crop,distance,axes=_sphere_crop(volume,spacing,point,radius)
        finite=(distance<=radius**2) & np.isfinite(crop)
    else:
        from weiview.spots.spot_geometry import _ellipsoid_crop
        crop,inside,axes,_=_ellipsoid_crop(volume,spacing,point,half_axes)
        finite=inside & np.isfinite(crop)
    count=int(np.count_nonzero(finite))
    _check_cancel(cancel)
    if not count:
        return point,'no_finite_voxels',None,0,0.
    indices=None
    if half_axes is None:shell=distance[finite]>=(shell_fraction*radius)**2
    else:
        indices=np.nonzero(finite)
        metric=sum((axis[index]/half)**2 for axis,index,half in zip(axes,indices,half_axes[::-1]))
        shell=metric>=shell_fraction**2
    if background=='shell_median' and not shell.any():
        return point,'no_shell',None,count,0.
    weights,baseline=_weights(crop[finite],shell,background)
    _check_cancel(cancel)
    if weights is None:
        return point,'unrepresentable_intensity',None,count,None
    with np.errstate(over='ignore',invalid='ignore'):
        mass=float(weights.sum())
    if not np.isfinite(mass):
        return point,'unrepresentable_intensity',baseline,count,None
    if mass<=0:
        return point,'no_positive_mass',baseline,count,0.
    # Offsets avoid a large absolute-coordinate moment and keep the ROI fixed.
    if indices is None:indices=np.nonzero(finite)
    scaled=weights/mass
    delta=np.array([np.dot(scaled,axis[index]) for axis,index in zip(axes,indices)])[::-1]
    new_point=point+delta
    # Suppress only roundoff at the physical coordinate's machine precision.
    tolerance=(8*np.finfo(float).eps*max(float(np.max(np.abs(point))),radius) if half_axes is None
               else 8*np.finfo(float).eps*np.maximum(np.abs(point),np.abs(new_point)))
    if np.all(np.abs(new_point-point)<=tolerance):
        return point,'already_centered',baseline,count,mass
    return new_point,'centroid',baseline,count,mass


def recenter_spots(result,volume,spacing,ids,*,search_scale=1.5,background='shell_median',
                   shell_fraction=.75,cancel=None,progress=None):
    """Return a new result and JSON report for selected, stable positive integer IDs.

    XYZ physical points are weighted by max(raw - background, 0) inside each
    initial center's fixed search_scale * radius sphere or explicit XYZ
    ellipsoid. Only moved rows get manual measurements at their ORIGINAL
    radius/half-axes; untouched rows retain fitted-region statistics. Cancel
    raises InterruptedError, including cancellation in the final progress call.
    See docs/SPOT_RECENTER.md for report fields and numerical limits.
    """
    _check_cancel(cancel)
    volume=np.asarray(volume);spacing=np.asarray(spacing,dtype=float)
    if volume.ndim!=3 or volume.dtype.kind not in 'buif' or 0 in volume.shape:
        raise ValueError('需要非空的 ZYX 数值体数据')
    if spacing.shape!=(3,) or not np.isfinite(spacing).all() or np.any(spacing<=0):
        raise ValueError('XYZ 间距必须是三个有限正数')
    search_scale=float(search_scale);shell_fraction=float(shell_fraction)
    if not np.isfinite(search_scale) or search_scale<=0:
        raise ValueError('搜索半径倍率必须为有限正数')
    if background not in ('shell_median','zero'):
        raise ValueError('背景方法必须是 shell_median 或 zero')
    if not np.isfinite(shell_fraction) or not 0<=shell_fraction<1:
        raise ValueError('外壳内径比例必须在 [0,1) 内')
    points=np.asarray(result['points'],dtype=float);radii=np.asarray(result['radii'],dtype=float)
    axes=None
    if 'radii_xyz' in result:
        from weiview.spots.spot_geometry import axes_for_spots
        axes=axes_for_spots(result)
    rows=result['rows']
    row_ids=[row['id'] for row in rows]
    if (points.shape!=(len(rows),3) or radii.shape!=(len(rows),) or
            any(not isinstance(i,Integral) or isinstance(i,(bool,np.bool_)) or i<=0 for i in row_ids)
            or len(set(row_ids))!=len(row_ids)):
        raise ValueError('斑点数组、统计行与 ID 必须一一对应')
    indices={int(i):index for index,i in enumerate(row_ids)}
    selected=[];seen=set()
    for instance_id in ids:
        if not isinstance(instance_id,Integral) or isinstance(instance_id,(bool,np.bool_)) or instance_id<=0:
            raise ValueError('选中 ID 必须为正整数')
        instance_id=int(instance_id)
        if instance_id not in indices:
            raise ValueError('未找到指定斑点 ID')
        if instance_id not in seen:
            selected.append(instance_id);seen.add(instance_id)
    maximum=(np.asarray(volume.shape)[::-1]-1)*spacing
    for instance_id in selected:
        index=indices[instance_id];point=points[index];radius=float(radii[index])
        if not np.isfinite(point).all() or np.any(point<0) or np.any(point>maximum):
            raise ValueError('斑点中心必须位于原图 XYZ 物理坐标范围内')
        if not np.isfinite(radius) or radius<=0:
            raise ValueError('斑点半径必须为有限正数')
        with np.errstate(over='ignore',under='ignore'):
            if axes is None:
                search_radius=np.float64(radius)*search_scale
                radius_squared=search_radius*search_radius
                valid_search=np.isfinite(radius_squared)
            else:
                search_axes=np.asarray(axes[index],dtype=float)*search_scale
                valid_search=np.isfinite(search_axes).all() and np.all(search_axes>0)
        if not valid_search:raise ValueError('搜索半径超出浮点表示范围')
    _check_cancel(cancel)
    output={**result,'points':points.copy(),'radii':radii.copy(),'rows':deepcopy(rows)}
    if axes is not None:output['radii_xyz']=np.array(axes,dtype=float,copy=True)
    report=dict(parameters=dict(search_scale=search_scale,background=background,shell_fraction=shell_fraction),
                selected_ids=selected,counts=dict(selected=len(selected),moved=0,unchanged=0,skipped=0),rows=[])
    if axes is not None:report['parameters']['geometry']='ellipsoid'
    if progress is not None:progress(0,len(selected),'准备斑点重定位')
    _check_cancel(cancel)
    for done,instance_id in enumerate(selected,1):
        _check_cancel(cancel)
        index=indices[instance_id];point=points[index];radius=float(radii[index])
        search_axes=np.asarray(axes[index],dtype=float)*search_scale if axes is not None else None
        if axes is None:
            new_point,reason,baseline,count,mass=_centroid(volume,spacing,point,radius*search_scale,
                                                          background,shell_fraction,cancel)
        else:
            new_point,reason,baseline,count,mass=_centroid(volume,spacing,point,radius*search_scale,
                                                          background,shell_fraction,cancel,half_axes=search_axes)
        status='unchanged' if reason=='already_centered' else 'moved' if reason=='centroid' else 'skipped'
        if status=='moved':
            if axes is None:output['rows'][index].update(_measure_sphere(volume,spacing,new_point,radius,cancel=cancel))
            else:
                output['rows'][index].pop('fitted_sphere_volume',None)
                output['rows'][index].update(_measure_ellipsoid(volume,spacing,new_point,axes[index],cancel=cancel))
            output['points'][index]=new_point
        shift=float(np.linalg.norm(new_point-point))
        item=dict(id=instance_id,status=status,reason=reason,old_point=point.tolist(),
                  new_point=new_point.tolist(),shift=shift,background=baseline,valid_voxels=count,mass=mass)
        if axes is not None:item.update(radii_xyz=axes[index].tolist(),search_radii_xyz=search_axes.tolist())
        report['rows'].append(item)
        report['counts'][status]+=1
        if progress is not None:progress(done,len(selected),f'已处理斑点 {instance_id}')
        _check_cancel(cancel)
    output['recenter_report']=report
    return output
