"""Detached TCZYX processing; numerical methods belong to image_process_core."""
from copy import deepcopy
import numpy as np
from weiview.data_io.data import VolumeDataset


def _check_cancel(cancel):
    if cancel is not None and cancel():raise InterruptedError('图像处理已取消。')


def _index(value,size):
    if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)) or not 0<=value<size:
        raise ValueError('通道、时间或 ROI 索引无效。')
    return int(value)


def processing_scope(source,parameters,*,channel,frame,bounds=None):
    """One metadata-only C/T and inclusive XYZ ROI owner for image processing."""
    p=parameters
    c=_index(channel,source.n_channels);t=_index(frame,source.n_frames)
    xyz=source.shape[-3:][::-1]
    if p['use_roi']:
        if not isinstance(bounds,(list,tuple)) or len(bounds)!=3:raise ValueError('请指定有效 XYZ ROI。')
        limits=[]
        for pair,size in zip(bounds,xyz):
            if not isinstance(pair,(list,tuple)) or len(pair)!=2:raise ValueError('ROI 须为三个起止索引。')
            lo,hi=(_index(value,size) for value in pair)
            if lo>hi:raise ValueError('ROI 起点不得大于终点。')
            limits.append((lo,hi))
        bounds=tuple(limits)
    else:bounds=tuple((0,size-1) for size in xyz)
    slices=tuple(slice(lo,hi+1) for lo,hi in reversed(bounds))
    channels=list(range(source.n_channels)) if p['channels']=='all' else [c]
    frames=list(range(source.n_frames)) if p['frames']=='all' else [t]
    return channels,frames,bounds,slices


def process_dataset(source,parameters,*,channel,frame,bounds=None,cancel=None):
    from weiview.preprocessing import image_process_core as core
    from weiview.preprocessing.mask_channel_core import lossless_cast
    p=core.normalize_parameters(parameters);_check_cancel(cancel)
    # Validate calibrated axis parameters before copying the complete output.
    core.sigma_zyx(p,source.spacing)
    channels,frames,bounds,slices=processing_scope(source,p,channel=channel,frame=frame,bounds=bounds)
    output=lossless_cast(source.data,np.float64,cancel=cancel)
    summary=dict(method=p['method'],parameters=deepcopy(p),bounds=[list(pair) for pair in bounds],channels=channels,frames=frames,unit=source.unit,
                 source_name=source.name,output_dtype='float64',roi_boundary='reflect',volumes=[],
                 nonfinite_input=0,negative_input=0,valid_pixels=0,invalid_pixels=0,negative_pixels=0,iterations_completed=0,
                 iterations_per_volume=p['iterations'] if p['method']=='deconvolution' else 0)
    counts=('nonfinite_input','negative_input','valid_pixels','invalid_pixels','negative_pixels','iterations_completed')
    for ti in frames:
        for ci in channels:
            _check_cancel(cancel)
            result=core.process_volume(source.volume(ti,ci)[slices],p,spacing=source.spacing,cancel=cancel)
            output[ti,ci][slices]=result['data']
            record=dict(frame=ti,channel=ci,**result['summary']);summary['volumes'].append(record)
            for key in counts:summary[key]+=record[key]
    _check_cancel(cancel)
    derived=VolumeDataset(output,spacing=source.spacing,unit=source.unit,channel_names=list(source.channel_names),source=source.source,name=(source.name or 'Volume')+' · '+p['method'],frame_times=source.frame_times,time_origin=source.time_origin,
                          spatial_provenance=source.spatial_provenance)
    return dict(dataset=derived,parameters=p,summary=summary)
