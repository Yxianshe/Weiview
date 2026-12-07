"""Explicit label C/T mapping; statistics use the original target image."""
from pathlib import Path
import numbers
from weiview.analysis.analysis import measure_labels


def _index(value,size,name):
    if isinstance(value,bool) or not isinstance(value,numbers.Integral) or not 0<=value<size:
        raise ValueError(f'{name} 超出有效范围。')
    return int(value)


def frame_pairs(source,target,*,mode='current',source_frame=0,target_frame=0):
    """Return explicit (source T, target T) pairs; all indices are zero-based."""
    if tuple(source.shape[-3:])!=tuple(target.shape[-3:]):
        raise ValueError('标签 ZYX 尺寸必须与当前图像相同；本入口不配准或重采样。')
    source_frame=_index(source_frame,source.n_frames,'标签源帧')
    target_frame=_index(target_frame,target.n_frames,'目标帧')
    if mode=='current':return [(source_frame,target_frame)]
    if mode=='repeat':return [(source_frame,t) for t in range(target.n_frames)]
    if mode=='series':
        if source.n_frames!=target.n_frames:raise ValueError('逐帧导入要求标签与当前图像的时间帧数相同。')
        return [(t,t) for t in range(target.n_frames)]
    raise ValueError('未知标签时间映射方式。')


def measure_import(source,target,*,label_channel=0,target_channel=0,mode='current',source_frame=0,target_frame=0,cancel=None):
    """Prepare the complete batch before the caller changes its scene.

    Geometry aligns by voxel index. Source calibration is reported by the UI,
    while target calibration and original selected-channel intensity are used.
    The existing measure_labels owner validates dtype, exact uint64 IDs and
    geometry, returning detached labels with bounded measurement temporaries.
    Cancellation also reaches inside one frame. No TCZYX target copy is made.
    """
    def check():
        if cancel is not None and cancel():raise InterruptedError('标签导入已取消。')
    check()
    label_channel=_index(label_channel,source.n_channels,'标签通道')
    target_channel=_index(target_channel,target.n_channels,'统计通道')
    pairs=frame_pairs(source,target,mode=mode,source_frame=source_frame,target_frame=target_frame)
    name=source.name or Path(source.source).stem or '导入标签'
    prepared=[]
    for source_t,target_t in pairs:
        check()
        result=measure_labels(source.volume(source_t,label_channel),target.volume(target_t,target_channel),target.spacing,cancel=cancel)
        check()
        params=dict(imported=str(source.source),label_import=dict(mode=mode,label_channel=label_channel,
            source_frame=source_t,target_frame=target_t,statistics_channel=target_channel,alignment='voxel_index',
            spacing=list(target.spacing),unit=target.unit))
        prepared.append(dict(result=result,frame=target_t,channel=target_channel,params=params,
                             name=f'{name} · 标签 C{label_channel+1} T{source_t+1} → T{target_t+1}'))
    check()
    return prepared
