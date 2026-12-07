"""Manual spot measurements use bounded raw-data crops, no full-volume copy."""
from copy import deepcopy
from numbers import Integral
import numpy as np


def validate_radius(value):
    """Positive float radius whose squared distance and sphere volume fit."""
    if isinstance(value,(bool,np.bool_)):
        raise ValueError('斑点半径必须为有限正数')
    try:radius=float(value)
    except (TypeError,ValueError,OverflowError):
        raise ValueError('斑点半径必须为有限正数') from None
    if not np.isfinite(radius) or radius<=0:
        raise ValueError('斑点半径必须为有限正数')
    try:
        with np.errstate(over='ignore',under='ignore',invalid='ignore'):
            squared=radius*radius;volume=float(4*np.pi*radius**3/3)
    except OverflowError:
        raise ValueError('半径的平方或球体积超出浮点可表示范围') from None
    if not np.isfinite(squared) or squared<=0 or not np.isfinite(volume) or volume<=0:
        raise ValueError('半径的平方或球体积超出浮点可表示范围')
    return radius


def _sphere_crop(volume,spacing,point,radius):
    """Return a clipped raw-data view, squared physical distances and ZYX axes."""
    center=point[::-1];steps=spacing[::-1]
    lo=np.maximum(0,np.ceil((center-radius)/steps)).astype(np.intp)
    hi=np.minimum(volume.shape,np.floor((center+radius)/steps)+1).astype(np.intp)
    slices=tuple(slice(int(a),int(b)) for a,b in zip(lo,hi))
    axes=[np.arange(a,b)*s-c for a,b,s,c in zip(lo,hi,steps,center)]
    z,y,x=axes
    distance=z[:,None,None]**2+y[None,:,None]**2+x[None,None,:]**2
    return volume[slices],distance,axes


def _measure_sphere(volume,spacing,point,radius,*,cancel=None):
    """Shared manual-sphere schema; callers validate geometry and own copies."""
    if cancel is not None and cancel():raise InterruptedError('斑点重定位已取消')
    crop,distance,_=_sphere_crop(volume,spacing,point,radius)
    values=crop[(distance<=radius**2) & np.isfinite(crop)].astype(np.float64)
    if cancel is not None and cancel():raise InterruptedError('斑点重定位已取消')
    count=len(values)
    return dict(x=float(point[0]),y=float(point[1]),z=float(point[2]),radius=radius,diameter=2*radius,
        voxel_count=count,volume=float(count*np.prod(spacing)),fitted_sphere_volume=float(4*np.pi*radius**3/3),
        mean_intensity=float(values.mean()) if count else None,peak_intensity=float(values.max()) if count else None,
        sum_intensity=float(values.sum()),quality=None,manual=True,measurement='manual_sphere')


def validate_spot_axes(radius, radius_z):
    """Independent positive XY/Z half-axes with representable measured volume."""
    from weiview.spots.spot_geometry import _ellipsoid_volume
    if any(isinstance(value,(bool,np.bool_)) for value in (radius,radius_z)):
        raise ValueError('XY/Z半径必须为有限正数')
    try: half=np.array([float(radius),float(radius),float(radius_z)])
    except (TypeError,ValueError,OverflowError):raise ValueError('XY/Z半径必须为有限正数') from None
    if not np.isfinite(half).all() or np.any(half<=0):raise ValueError('XY/Z半径必须为有限正数')
    with np.errstate(over='ignore'):
        if not np.isfinite(2*half).all():raise ValueError('直径超出浮点可表示范围')
    _ellipsoid_volume(half)
    return half


def _measure_ellipsoid(volume,spacing,point,half,*,cancel=None):
    from weiview.spots.spot_geometry import measure_ellipsoid
    if cancel is not None and cancel():raise InterruptedError('斑点重定位已取消')
    values=measure_ellipsoid(volume,spacing,point,half)
    if cancel is not None and cancel():raise InterruptedError('斑点重定位已取消')
    return dict(values,x=float(point[0]),y=float(point[1]),z=float(point[2]),
                radius=float(half[0]),diameter=float(2*half[0]),radius_z=float(half[2]),diameter_z=float(2*half[2]),
                quality=None,manual=True,measurement='manual_ellipsoid')


def edit_spot(result,volume,spacing,instance_id,*,point=None,radius=None,radius_z=None):
    """Replace one ID's center/radius, or append when instance_id is None.

    Points and spacing are XYZ physical values. Explicit radius_z or existing
    radii_xyz uses a spheroid; otherwise the original sphere path is retained.
    Only the explicitly edited spot is measured from finite original voxels.
    Original detector quality is undefined after a manual edit. Other rows,
    including fitted-region statistics, are preserved exactly.
    """
    volume=np.asarray(volume);spacing=np.asarray(spacing,dtype=float)
    if volume.ndim!=3 or volume.dtype.kind not in 'buif' or 0 in volume.shape:
        raise ValueError('需要非空的 ZYX 数值体数据')
    if spacing.shape!=(3,) or not np.isfinite(spacing).all() or np.any(spacing<=0):
        raise ValueError('XYZ 间距必须是三个有限正数')
    points=np.asarray(result['points'],dtype=float);radii=np.asarray(result['radii'],dtype=float)
    rows=result['rows'];ids=[row['id'] for row in rows]
    axes=None
    if 'radii_xyz' in result or radius_z is not None:
        from weiview.spots.spot_geometry import axes_for_spots
        axes=axes_for_spots(result)
    if (points.shape!=(len(rows),3) or radii.shape!=(len(rows),) or
            len(set(ids))!=len(ids) or any(isinstance(i,(bool,np.bool_)) or not isinstance(i,Integral) or not 0<i<=2**64-1 for i in ids)):
        raise ValueError('斑点数组、统计行与 ID 必须一一对应')
    adding=instance_id is None
    if not adding and (isinstance(instance_id,(bool,np.bool_)) or not isinstance(instance_id,Integral) or not 0<instance_id<=2**64-1):
        raise ValueError('斑点 ID 必须是正 uint64 整数')
    if not adding and instance_id not in ids:raise ValueError('未找到指定斑点 ID')
    if adding and max(ids,default=0)>=2**64-1:raise ValueError('uint64 斑点 ID 已用尽，不能追加新斑点')
    index=len(rows) if adding else ids.index(instance_id)
    point=np.asarray(point if point is not None else (points[index] if not adding else []),dtype=float)
    radius=radius if radius is not None else (radii[index] if not adding else 0)
    if axes is None:radius=validate_radius(radius)
    else:
        z=radius_z if radius_z is not None else (axes[index,2] if not adding else radius)
        half=validate_spot_axes(radius,z);radius=float(half[0])
    maximum=(np.asarray(volume.shape)[::-1]-1)*spacing
    if point.shape!=(3,) or not np.isfinite(point).all() or np.any(point<0) or np.any(point>maximum):
        raise ValueError('斑点中心必须位于原图 XYZ 物理坐标范围内')
    edited=deepcopy(rows[index]) if not adding else {'id':int(max(ids,default=0))+1,'label':''}
    if axes is None:edited.update(_measure_sphere(volume,spacing,point,radius))
    else:
        edited.pop('fitted_sphere_volume',None)
        edited.update(_measure_ellipsoid(volume,spacing,point,half))
    output={**result,'points':points.copy(),'radii':radii.copy(),'rows':deepcopy(rows)}
    if adding:
        output['points']=np.concatenate((points,point[None]),axis=0)
        output['radii']=np.append(radii,radius);output['rows'].append(edited)
    else:
        output['points'][index]=point;output['radii'][index]=radius;output['rows'][index]=edited
    if axes is not None:
        output['radii_xyz']=np.array(axes,dtype=float,copy=True)
        if adding:output['radii_xyz']=np.concatenate((output['radii_xyz'],half[None]),axis=0)
        else:output['radii_xyz'][index]=half
    return output
