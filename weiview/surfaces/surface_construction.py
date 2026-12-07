"""Portable construction geometry beside editable labels (never imported mesh_*).

Resolution changes the actual sampling grid. The plane-adaptive Gaussian rule
is an independent implementation, not a reconstruction of private vendor code.
"""
from collections.abc import Mapping
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import marching_cubes
from weiview.surfaces.surface_mesh import mesh_arrays

ARRAY_KEYS=('surface_vertices','surface_triangles','surface_ids')
RECORD_KEY='surface_construction'


def normalize_settings(parameters):
    if not isinstance(parameters,Mapping) or set(parameters)-{'mode','resolution','preserve_features'}:
        raise ValueError('曲面构建设置需要有效参数映射。')
    mode=parameters.get('mode','auto');value=parameters.get('resolution',100.)
    preserve=parameters.get('preserve_features',True)
    if mode not in ('auto','manual') or isinstance(value,(bool,np.bool_)) or type(preserve) is not bool:
        raise ValueError('曲面构建模式或保留特征设置无效。')
    try:value=float(value)
    except (ValueError,TypeError,OverflowError):raise ValueError('构建分辨率需要1至100%。') from None
    if not np.isfinite(value) or not 1<=value<=100:raise ValueError('构建分辨率需要1至100%。')
    return dict(mode=mode,resolution=value,preserve_features=preserve)


def _spacing(values):
    try:values=np.asarray(values,dtype=float)
    except (ValueError,TypeError,OverflowError):raise ValueError('需要有限正XYZ间距。') from None
    if values.shape!=(3,) or not np.isfinite(values).all() or np.any(values<=0):
        raise ValueError('需要有限正XYZ间距。')
    return values


def contour_spacing(records,spacing):
    """Median nonzero closed contour edge length in physical units; no pixels."""
    spacing=_spacing(spacing);lengths=[]
    for record in records:
        plane=record['plane']
        if plane not in ('XY','XZ','YZ'):raise ValueError('未知轮廓平面。')
        axes={'XY':(0,1),'XZ':(0,2),'YZ':(1,2)}[plane]
        for loop in record['loops']:
            points=np.asarray(loop,dtype=float)
            if points.ndim!=2 or points.shape[1]!=2 or len(points)<3 or not np.isfinite(points).all():
                raise ValueError('轮廓需要至少三个有限平面顶点。')
            edges=np.linalg.norm((np.roll(points,-1,axis=0)-points)*spacing[list(axes)],axis=1)
            lengths.extend(edges[edges>0].tolist())
    return float(np.median(lengths)) if lengths else None


def _check(cancel):
    if cancel is not None and cancel():raise InterruptedError('曲面构建已取消。')


def _bounds(labels,identities,cancel):
    """Single bounded scan, no bins indexed by raw IDs or per-ID volume scans."""
    expected=set(identities);bounds={}
    for start in range(0,labels.size,262144):
        _check(cancel);block=labels.flat[start:start+262144];hits=np.flatnonzero(block)
        if not len(hits):continue
        values,groups=np.unique(block[hits],return_inverse=True)
        if not set(map(int,values))<=expected:raise ValueError('标签ID与实例统计行不对应。')
        positions=hits+start;coordinates=np.unravel_index(positions,labels.shape)
        lower=np.full((len(values),3),np.iinfo(np.intp).max,np.intp);upper=np.zeros((len(values),3),np.intp)
        for axis,coordinate in enumerate(coordinates):
            np.minimum.at(lower[:,axis],groups,coordinate);np.maximum.at(upper[:,axis],groups,coordinate)
        for index,value in enumerate(values):
            identity=int(value);previous=bounds.get(identity)
            bounds[identity]=(lower[index],upper[index]) if previous is None else (
                np.minimum(previous[0],lower[index]),np.maximum(previous[1],upper[index]))
    if set(bounds)!=expected:raise ValueError('实例ID缺少对应标签。')
    return bounds


def _field(mask,spacing,preserve,cancel):
    """Physical isotropic Gaussian or local-thickness plane-adaptive mixture."""
    minimum=float(min(spacing));sigma=.75*minimum/spacing
    if not preserve:return ndi.gaussian_filter(mask.astype(np.float32),sigma,mode='constant')
    result=np.zeros(mask.shape,np.float32)
    for axis in range(3):
        inplane=np.delete(spacing,axis);broad=.75*minimum/inplane;narrow=.25*minimum/inplane
        for index in range(mask.shape[axis]):
            _check(cancel);selection=[slice(None)]*3;selection[axis]=index;selection=tuple(selection)
            plane=mask[selection]
            if not plane.any():continue
            distance=ndi.distance_transform_edt(plane,sampling=inplane)
            thickness=ndi.maximum_filter(distance,size=3,mode='constant')
            weight=np.clip(thickness/minimum-1.,0.,1.).astype(np.float32)
            original=plane.astype(np.float32)
            fine=ndi.gaussian_filter(original,narrow,mode='constant')
            coarse=ndi.gaussian_filter(original,broad,mode='constant')
            result[selection]+=(fine+(coarse-fine)*weight)/3.
    return result


def constructed_mesh(result,spacing=None):
    """Borrow validated construction arrays as a pure mesh adapter, or None."""
    if not any(key in result for key in (*ARRAY_KEYS,RECORD_KEY)):return None
    if not all(key in result for key in (*ARRAY_KEYS,RECORD_KEY)) or 'labels' not in result:
        raise ValueError('构建曲面需要标签、设置和完整三角网格。')
    meta=result[RECORD_KEY]
    if not isinstance(meta,dict) or meta.get('version')!=1 or list(result['labels'].shape)!=meta.get('shape'):
        raise ValueError('构建曲面元数据与标签不对应。')
    normalize_settings(meta.get('settings'));_spacing(meta.get('spacing'))
    if spacing is not None and not np.array_equal(meta['spacing'],spacing):
        raise ValueError('构建曲面间距与源图像标定不一致。')
    adapted=dict(rows=result['rows'],**dict(zip(('mesh_vertices','mesh_triangles','mesh_ids'),(result[k] for k in ARRAY_KEYS))))
    mesh_arrays(adapted)
    return adapted


def construct_surface(result,spacing,settings,*,contour_step=None,cancel=None):
    """Construct one cropped ID at a time; source labels/rows remain borrowed.

    Global voxel-center grid, zero exterior, level0.5. Low resolution may remove
    sub-grid instances, which remain in labels/rows and are reported explicitly.
    """
    from weiview.scene.object_ops import _labels
    _check(cancel);spacing=_spacing(spacing);settings=normalize_settings(settings)
    labels=_labels(result['labels']);rows=result['rows']
    # Reuse the exact-ID mesh validator for the row contract without geometry.
    mesh_arrays(dict(rows=rows,mesh_vertices=np.empty((0,3),float),
        mesh_triangles=np.empty((0,3),np.int64),mesh_ids=np.empty(0,np.uint64)))
    identities=[row['id'] for row in rows]
    if any(value>np.iinfo(labels.dtype).max for value in identities):raise ValueError('实例ID超出标签类型。')
    if contour_step is not None:
        try:contour_step=float(contour_step)
        except (ValueError,TypeError,OverflowError):raise ValueError('轮廓间距需要有限正数。') from None
        if not np.isfinite(contour_step) or contour_step<=0:raise ValueError('轮廓间距需要有限正数。')
    percent=settings['resolution']
    if settings['mode']=='auto':percent=100. if contour_step is None else float(np.clip(200*min(spacing)/contour_step,1,100))
    step=100./percent;grid_spacing=spacing*step
    if not np.isfinite(grid_spacing).all():raise ValueError('构建网格间距溢出。')
    bounds=_bounds(labels,identities,cancel)
    vertices=[];triangles=[];ids=[];missing=[];offset=0;crop_voxels=0
    source_spacing=spacing[::-1]
    for identity in identities:
        _check(cancel);lower,upper=bounds[identity]
        if step>1:
            first=np.ceil(lower/step).astype(np.int64);last=np.floor(upper/step).astype(np.int64)
            if np.any(last<first):missing.append(identity);continue
        else:
            first=lower-5;last=upper+5
        crop=labels[tuple(slice(int(a),int(b)+1) for a,b in zip(lower,upper))]==labels.dtype.type(identity)
        margin=4;mask=np.pad(crop,margin);crop_voxels+=int(mask.size)
        field=_field(mask,source_spacing,settings['preserve_features'],cancel)
        _check(cancel)
        shape=tuple(map(int,last-first+1))
        sampled=ndi.affine_transform(field,np.eye(3)*step,offset=first*step-(lower-margin),
            output_shape=shape,order=1,mode='constant',cval=0.,prefilter=False)
        if step>1:sampled=np.pad(sampled,1)
        if sampled.max(initial=0)<=.5:
            missing.append(identity);continue
        points,faces,_,_=marching_cubes(sampled,level=.5,
            gradient_direction='descent',allow_degenerate=False)
        if step>1:
            # Adjacent zero guard planes bound the occupied support. Nonuniform
            # end intervals avoid distant coarse zeros inflating the geometry.
            axes=[np.r_[lo-1,np.arange(a,b+1)*step,hi+1] for lo,hi,a,b in zip(lower,upper,first,last)]
            points=np.column_stack([np.interp(points[:,axis],np.arange(len(values)),values)*source_spacing[axis]
                for axis,values in enumerate(axes)])[:,::-1]
        else:points=points[:,::-1].astype(np.float64)*spacing+first[::-1]*spacing
        # skimage descent winding becomes outward in the host's XYZ ordering.
        faces=faces.astype(np.int64)+offset
        vertices.append(points);triangles.append(faces);ids.append(np.full(len(faces),identity,np.uint64));offset+=len(points)
    _check(cancel)
    out={k:v for k,v in result.items() if k not in (*ARRAY_KEYS,RECORD_KEY)}
    out.update(zip(ARRAY_KEYS,(np.concatenate(vertices) if vertices else np.empty((0,3),float),
        np.concatenate(triangles) if triangles else np.empty((0,3),np.int64),
        np.concatenate(ids) if ids else np.empty(0,np.uint64))))
    out[RECORD_KEY]=dict(version=1,settings=settings,shape=list(labels.shape),spacing=spacing.tolist(),
        resolution=percent,grid_spacing=grid_spacing.tolist(),contour_step=contour_step,
        filter='plane-adaptive-gaussian-v1' if settings['preserve_features'] else 'isotropic-gaussian-v1',
        missing_ids=missing,crop_voxels=crop_voxels,triangles=len(out['surface_triangles']))
    return out
