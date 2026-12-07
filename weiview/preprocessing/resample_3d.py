"""All-T/C CPU resampling on a first/last voxel-center preserving grid."""
import math
import numpy as np
from scipy import ndimage
from weiview.data_io.data import VolumeDataset, calibration_metadata
from weiview.preprocessing.mask_channel_core import lossless_cast
from weiview.measurements.calibration_core import validate_spacing

__all__=['resample_geometry','resample_dataset']


def _sizes(values,name):
    try:values=tuple(values)
    except TypeError as exc:raise ValueError(name+' must contain three integer sizes') from exc
    if len(values)!=3 or any(isinstance(v,(bool,np.bool_)) or not isinstance(v,(int,np.integer)) or not 1<=v<=2147483647 for v in values):
        raise ValueError(name+' must contain three positive integer sizes (up to 2147483647)')
    return tuple(int(v) for v in values)


def resample_geometry(shape_zyx,spacing_xyz,size_xyz):
    old=_sizes(shape_zyx,'shape_zyx')[::-1];size=_sizes(size_xyz,'size_xyz')
    spacing=validate_spacing(spacing_xyz)
    if any((a==1 and b!=1) or (a>1 and b<2) for a,b in zip(old,size)):
        raise ValueError('单层轴保持1；其它轴至少2个体素，以保留首末体素中心的物理范围。')
    factors=tuple((a-1)/(b-1) if a>1 else 1. for a,b in zip(old,size))
    new_spacing=validate_spacing(tuple(s*f for s,f in zip(spacing,factors)))
    if math.prod(size)>np.iinfo(np.intp).max//8:
        raise ValueError('输出数组尺寸超过当前平台可表示范围。')
    return dict(size_xyz=size,shape_zyx=size[::-1],spacing=new_spacing,
                sigma_xyz=tuple(max(f-1.,0.)/2 for f in factors))


def _check(cancel):
    if cancel is not None and cancel():raise InterruptedError('三维重采样已取消')


def resample_dataset(dataset,size_xyz,*,interpolation='linear',antialias=True,cancel=None):
    """Return a complete derived dataset or raise; never alter the input.

    Linear uses float64 and requires an exact initial cast. Nearest preserves
    the source dtype and selects indices using integer rational rounding.
    Cancellation is checked between volumes/native calls and nearest planes.
    """
    if interpolation not in ('linear','nearest') or type(antialias) is not bool:
        raise ValueError('插值必须为linear或nearest；antialias必须为布尔值。')
    if interpolation=='nearest' and antialias:
        raise ValueError('最近邻不使用Gaussian平滑，请关闭降采样平滑。')
    geometry=resample_geometry(dataset.shape[-3:],dataset.spacing,size_xyz)
    dtype=np.dtype(dataset.data.dtype if interpolation=='nearest' else np.float64)
    shape=tuple(dataset.shape[:2])+geometry['shape_zyx']
    if math.prod(shape)>np.iinfo(np.intp).max//dtype.itemsize:
        raise ValueError('输出数组尺寸超过当前平台可表示范围。')
    summary=dict(geometry,source_shape=tuple(dataset.shape),derived_shape=shape,
        source_spacing=tuple(dataset.spacing),interpolation=interpolation,antialias=antialias,
        dtype=str(dtype),output_bytes=math.prod(shape)*dtype.itemsize,volumes_processed=0,noop=False)
    if not antialias:summary['sigma_xyz']=(0.,0.,0.)
    _check(cancel)
    if tuple(dataset.shape[-3:])==geometry['shape_zyx']:
        summary['noop']=True;return dict(dataset=dataset,summary=summary)
    data=np.empty(shape,dtype=dtype)
    old=tuple(dataset.shape[-3:]);new=geometry['shape_zyx']
    if interpolation=='nearest':
        indices=[np.zeros(1,dtype=np.intp) if a==1 else
                 (np.arange(b,dtype=np.int64)*(a-1)+(b-1)//2)//(b-1) for a,b in zip(old,new)]
    for t in range(dataset.n_frames):
        for c in range(dataset.n_channels):
            _check(cancel);source=dataset.volume(t,c);_check(cancel)
            if interpolation=='nearest':
                for z,iz in enumerate(indices[0]):
                    _check(cancel);data[t,c,z]=source[iz,indices[1][:,None],indices[2]]
            else:
                work=lossless_cast(source,np.float64,cancel=cancel)
                if antialias and any(geometry['sigma_xyz']):
                    ndimage.gaussian_filter(work,geometry['sigma_xyz'][::-1],output=work,mode='reflect',truncate=4.)
                _check(cancel)
                ndimage.zoom(work,tuple(b/a for a,b in zip(old,new)),output=data[t,c],order=1,mode='nearest',prefilter=False,grid_mode=False)
            summary['volumes_processed']+=1
    _check(cancel)
    provenance=dict(dataset.spatial_provenance)
    provenance.setdefault('calibration_before',calibration_metadata(dataset))
    provenance['resampling']=dict(source_shape_tczyx=list(dataset.shape),result_shape_tczyx=list(shape),
        source_spacing_xyz=list(dataset.spacing),result_spacing_xyz=list(geometry['spacing']),
        interpolation=interpolation,antialias=antialias)
    derived=VolumeDataset(data,spacing=geometry['spacing'],unit=dataset.unit,
        channel_names=list(dataset.channel_names),source=dataset.source,name=(dataset.name or 'Volume')+' · 重采样',
        frame_times=dataset.frame_times,time_origin=dataset.time_origin,spatial_provenance=provenance)
    return dict(dataset=derived,summary=summary)
