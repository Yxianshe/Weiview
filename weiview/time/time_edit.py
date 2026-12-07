"""Exact time-axis pixel operations. Physical timestamps are not synthesized."""
import math
import numpy as np
from weiview.data_io.data import VolumeDataset
from weiview.measurements.calibration_core import can_convert_units, convert_spacing, validate_spacing
from weiview.preprocessing.mask_channel_core import lossless_cast


def _check(cancel):
    if cancel is not None and cancel():raise InterruptedError('Time edit cancelled')


def _size(shape,dtype):
    if math.prod(shape)>np.iinfo(np.intp).max//dtype.itemsize:raise ValueError('Time output exceeds platform array limit')


def plan_append_time(target,source,*,align_by_index=False):
    """Metadata-only CZYX/calibration/dtype planning, channel order is positional."""
    if type(align_by_index) is not bool:raise ValueError('align_by_index must be a boolean')
    if tuple(target.shape[1:])!=tuple(source.shape[1:]):raise ValueError('Source and target CZYX must match exactly')
    a=validate_spacing(target.spacing);b=validate_spacing(source.spacing);matches=False
    if can_convert_units(source.unit,target.unit):
        try:b=convert_spacing(b,source.unit,target.unit)
        except ValueError:pass
        else:matches=bool(np.allclose(a,b,rtol=1e-9,atol=0))
    elif source.unit==target.unit:matches=bool(np.allclose(a,b,rtol=1e-9,atol=0))
    if not matches and not align_by_index:raise ValueError('Time calibration differs; explicit align_by_index=True is required')
    shape=(target.shape[0]+source.shape[0],*target.shape[1:]);dtype=np.result_type(target.data.dtype,source.data.dtype)
    _size(shape,dtype)
    return dict(shape=shape,dtype=str(dtype),calibration_overridden=not matches)


def _derive(target,data,times,origin):
    return VolumeDataset(data,spacing=target.spacing,unit=target.unit,channel_names=target.channel_names,
        source=target.source,name=target.name,frame_times=times,time_origin=origin,
        spatial_provenance=target.spatial_provenance)


def append_time(target,source,*,align_by_index=False,append_small_gap=True,cancel=None):
    """Append all source T/C pixels exactly; no scene or time-stamp policy here."""
    plan=plan_append_time(target,source,align_by_index=align_by_index);dtype=np.dtype(plan['dtype'])
    from weiview.time.time_axis import appended_axis
    times,origin=appended_axis(target,source,append_small_gap)
    _check(cancel);data=np.empty(plan['shape'],dtype=dtype);offset=0
    for dataset in (target,source):
        for t in range(dataset.shape[0]):
            for c in range(dataset.shape[1]):
                _check(cancel);volume=dataset.volume(t,c);_check(cancel)
                data[offset+t,c]=volume if volume.dtype==dtype else lossless_cast(volume,dtype,cancel=cancel)
                _check(cancel)
        offset+=dataset.shape[0]
    _check(cancel)
    return dict(dataset=_derive(target,data,times,origin),summary=dict(plan,noop=False,
        kept_frames=tuple(range(target.shape[0])),added_frames=tuple(range(target.shape[0],plan['shape'][0]))))


def delete_time(dataset,remove,*,cancel=None):
    """Delete unique zero-based T indices; empty is a borrowed no-op, all forbidden."""
    try:indices=iter(remove)
    except TypeError as exc:raise ValueError('remove must be an iterable of integer frame indices') from exc
    selected=set();count=dataset.shape[0]
    for value in indices:
        if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)):raise ValueError('Frame indices must be integers excluding booleans')
        value=int(value)
        if not 0<=value<count:raise ValueError('Frame index outside dataset range')
        if value in selected:raise ValueError('Duplicate frame indices')
        selected.add(value)
    if len(selected)==count:raise ValueError('At least one frame must remain')
    kept=tuple(t for t in range(count) if t not in selected);shape=(len(kept),*dataset.shape[1:]);dtype=dataset.data.dtype
    summary=dict(noop=not selected,shape=shape,dtype=str(dtype),kept_frames=kept,removed_frames=tuple(sorted(selected)))
    _check(cancel)
    if not selected:return dict(dataset=dataset,summary=summary)
    from weiview.time.time_axis import validate_time_axis
    times,origin=validate_time_axis(dataset.frame_times,dataset.time_origin,count)
    times=None if times is None else tuple(times[t] for t in kept)
    _size(shape,dtype);data=np.empty(shape,dtype=dtype)
    for new_t,old_t in enumerate(kept):
        for c in range(shape[1]):
            _check(cancel);volume=dataset.volume(old_t,c);_check(cancel);data[new_t,c]=volume;_check(cancel)
    _check(cancel)
    return dict(dataset=_derive(dataset,data,times,origin),summary=summary)


def crop_time(dataset,start,end,*,cancel=None):
    """Retain an inclusive zero-based T interval and its original time values."""
    for value in (start,end):
        if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)):
            raise ValueError('Crop endpoints must be integer frames')
    if not 0<=start<=end<dataset.n_frames:raise ValueError('Invalid inclusive time interval')
    return delete_time(dataset,(t for t in range(dataset.n_frames) if not start<=t<=end),cancel=cancel)


def resample_time(dataset,count,*,cancel=None):
    """Uniform frame-index nearest sampling (half-up), endpoints kept for count>1.

    Values and irregular acquisition seconds are retained, never interpolated.
    A single requested frame selects the first frame. This is an explicit local
    rule; the reference manual does not specify the proprietary sample formula.
    """
    if isinstance(count,(bool,np.bool_)) or not isinstance(count,(int,np.integer)) or not 1<=count<=dataset.n_frames:
        raise ValueError('Requested time count must be 1..source T')
    count=int(count)
    keep={0} if count==1 else {(i*(dataset.n_frames-1)+(count-1)//2)//(count-1) for i in range(count)}
    return delete_time(dataset,(t for t in range(dataset.n_frames) if t not in keep),cancel=cancel)
