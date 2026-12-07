"""TCZYX reference mapping and detached flat-field output; no Qt dependencies."""
import math
import numpy as np
from weiview.data_io.data import VolumeDataset


def normalize_parameters(options):
    if not isinstance(options, dict):
        raise ValueError('平场参数必须是字典。')
    result=dict(flat_path='',dark_path='',dark_offset=0.,channels='current',frames='current',broadcast=False,minimum_reference=0.,use_roi=False)
    result.update({key:options[key] for key in result if key in options})
    for key in ('flat_path','dark_path'):
        if not isinstance(result[key],str):raise ValueError('参考图路径必须是文字。')
        result[key]=result[key].strip()
    if not result['flat_path']:raise ValueError('请选择亮场参考图。')
    for key in ('dark_offset','minimum_reference'):
        value=result[key]
        if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,float,np.number)):
            raise ValueError('暗场偏置和最小响应必须是有限数值。')
        original=value.item() if isinstance(value,np.generic) else value
        if np.iscomplexobj(original):raise ValueError('响应参数必须是实数。')
        try:value=float(value)
        except (ValueError,TypeError,OverflowError) as exc:raise ValueError('响应参数无效。') from exc
        if not math.isfinite(value) or key=='minimum_reference' and value<0:raise ValueError('最小响应须为有限非负数，暗场须为有限数值。')
        if value!=original:raise ValueError('响应参数不能无损表示为 float64。')
        result[key]=value
    for key in ('channels','frames'):
        if result[key] not in ('current','all'):raise ValueError('通道／时间范围必须选择当前或全部。')
    for key in ('broadcast','use_roi'):
        if type(result[key]) is not bool:raise ValueError('重复参考与 ROI 必须明确开关。')
    return result


def _check_cancel(cancel):
    if cancel is not None and cancel():raise InterruptedError('平场校正已取消。')


def _index(value,size):
    if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)) or not 0<=value<size:
        raise ValueError('通道或时间索引无效。')
    return int(value)


def _reference_shape(reference,target,broadcast,role):
    if tuple(reference.shape[-2:])!=tuple(target.shape[-2:]):raise ValueError(role+'的 XY 尺寸须与原图一致。')
    for axis,label in enumerate(('T','C','Z')):
        actual,wanted=reference.shape[axis],target.shape[axis]
        if actual!=wanted and not (broadcast and actual==1):
            raise ValueError(f'{role} {label} 尺寸不匹配；单维重复须显式启用。')


def correct_into(source,flat,dark_or_none,parameters,*,channel,frame,out,bounds=None,cancel=None,progress=None):
    """Correct into a prepared float64 copy of the source, returning its summary.

    References map by array indices. Spacing/units do not resample references.
    Normalization uses the full reference even when output is restricted to ROI.
    out must already contain source pixels outside the selected C/T/ROI. It may
    alias source for an explicitly owned pipeline stack, never the references.
    Errors/cancellation may partially update out; callers publish only success.
    """
    from weiview.preprocessing import flatfield_core as core
    p=normalize_parameters(parameters);_check_cancel(cancel)
    c=_index(channel,source.n_channels);t=_index(frame,source.n_frames)
    if bool(p['dark_path'])!=(dark_or_none is not None):raise ValueError('暗场路径与参考图不一致。')
    _reference_shape(flat,source,p['broadcast'],'亮场参考')
    if dark_or_none is not None:_reference_shape(dark_or_none,source,p['broadcast'],'暗场参考')
    if (not isinstance(out,np.ndarray) or out.shape!=source.data.shape
            or out.dtype!=np.dtype('float64') or not out.flags.writeable):
        raise ValueError('平场输出必须为同TCZYX形状的可写float64数组。')
    if np.shares_memory(out,source.data) and (out.dtype!=source.data.dtype or out.strides!=source.data.strides
            or out.__array_interface__['data'][0]!=source.data.__array_interface__['data'][0]):
        raise ValueError('共享平场输出须与源数组具有相同逻辑布局和类型。')
    if any(np.shares_memory(out,ref.data) for ref in (flat,dark_or_none) if ref is not None):
        raise ValueError('平场输出不得与参考图共享像素。')
    xyz=source.shape[:1:-1]
    if p['use_roi']:
        if not isinstance(bounds,(list,tuple)) or len(bounds)!=3:raise ValueError('请指定有效 XYZ ROI。')
        normalized=[]
        for pair,size in zip(bounds,xyz):
            if not isinstance(pair,(list,tuple)) or len(pair)!=2:raise ValueError('ROI 须为 XYZ 起止索引。')
            lo,hi=(_index(value,size) for value in pair)
            if lo>hi:raise ValueError('ROI 起点不得大于终点。')
            normalized.append((lo,hi))
        bounds=tuple(normalized)
    else:bounds=tuple((0,size-1) for size in xyz)
    slices=tuple(slice(lo,hi+1) for lo,hi in reversed(bounds))
    output=out
    channels=range(source.n_channels) if p['channels']=='all' else (c,)
    frames=range(source.n_frames) if p['frames']=='all' else (t,)
    summary=dict(valid_pixels=0,invalid_pixels=0,negative_pixels=0,reference_preparations=0,
                 channels=list(channels),frames=list(frames),bounds=[list(pair) for pair in bounds],
                 formula='(raw-dark)*mean(flat-dark)/(flat-dark)',normalization='full_reference',
                 source_name=source.name,reference_mapping='index',output_dtype='float64',volumes=[])
    last_key=None;prepared=None
    static_time=flat.n_frames==1 and (dark_or_none is None or dark_or_none.n_frames==1)
    outer,inner=(channels,frames) if static_time else (frames,channels)
    for first in outer:
        for second in inner:
            ti,ci=(second,first) if static_time else (first,second)
            _check_cancel(cancel)
            ft,fc=(0 if flat.shape[i]==1 else value for i,value in enumerate((ti,ci)))
            if dark_or_none is not None:
                dt,dc=(0 if dark_or_none.shape[i]==1 else value for i,value in enumerate((ti,ci)))
                dark=dark_or_none.volume(dt,dc)
            else:dt=dc=None;dark=p['dark_offset']
            key=(ft,fc,dt,dc)
            if key!=last_key:
                prepared=core.prepare_reference(flat.volume(ft,fc),dark,minimum_reference=p['minimum_reference'],cancel=cancel)
                last_key=key;summary['reference_preparations']+=1
            region=dict(prepared)
            for name in ('gain','dark'):
                array=np.asarray(prepared[name])
                if array.ndim:
                    zs=slice(None) if array.shape[0]==1 else slices[0]
                    region[name]=array[(zs,*slices[1:])]
            volume=source.volume(ti,ci)[slices];destination=output[ti,ci][slices]
            # The arithmetic owner keeps its disjoint-output contract. An
            # owned in-place stack needs only one ZYX result, not a TCZYX copy.
            aliased=np.shares_memory(volume,destination)
            result=core.correct_volume(volume,prepared=region,out=None if aliased else destination,cancel=cancel)
            _check_cancel(cancel)
            if aliased:destination[...]=result['data']
            record=dict(frame=ti,channel=ci,**result['summary']);summary['volumes'].append(record)
            for name in ('valid_pixels','invalid_pixels','negative_pixels'):summary[name]+=record[name]
            if progress is not None:progress(dict(record))
    _check_cancel(cancel)
    return summary


def correction(source,flat,dark_or_none,parameters,*,channel,frame,bounds=None,cancel=None):
    """Return a detached float64 dataset, preserving unprocessed pixels exactly."""
    from weiview.preprocessing.mask_channel_core import lossless_cast
    p=normalize_parameters(parameters);_check_cancel(cancel)
    output=lossless_cast(source.data,np.float64,cancel=cancel)
    summary=correct_into(source,flat,dark_or_none,p,channel=channel,frame=frame,bounds=bounds,out=output,cancel=cancel)
    derived=VolumeDataset(output,spacing=source.spacing,unit=source.unit,channel_names=list(source.channel_names),source=source.source,name=source.name+' · 平场校正',frame_times=source.frame_times,time_origin=source.time_origin,
                          spatial_provenance=source.spatial_provenance)
    return dict(dataset=derived,parameters=p,summary=summary)
