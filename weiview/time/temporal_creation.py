"""Independent per-frame object creation, with no Qt or full-series conversion."""
import copy
from numbers import Integral
import numpy as np

KINDS=('spots','surface','cells','filaments')


def _index(value,name):
    if isinstance(value,(bool,np.bool_)) or not isinstance(value,Integral) or value<0:raise ValueError(name+'必须为非负整数。')
    return int(value)


def normalize_scope(scope=None):
    if scope is None:return dict(mode='current',first=0,last=0)
    if not isinstance(scope,dict) or set(scope)!= {'mode','first','last'}:raise ValueError('时间范围需要 mode、first、last。')
    if scope['mode'] not in ('current','all','range'):raise ValueError('未知时间范围模式。')
    first=_index(scope['first'],'开始帧');last=_index(scope['last'],'结束帧')
    if scope['mode']=='range' and first>last:raise ValueError('开始帧必须小于等于结束帧。')
    return dict(mode=scope['mode'],first=first,last=last)


def resolve_frames(scope,n_frames,current_frame):
    chosen=normalize_scope(scope);n=_index(n_frames,'帧数');current=_index(current_frame,'当前帧')
    if not n or current>=n:raise ValueError('当前帧超出时间范围。')
    if chosen['mode']=='current':return [current]
    if chosen['mode']=='all':return list(range(n))
    if chosen['last']>=n:raise ValueError('所选结束帧超出图像时间范围。')
    return list(range(chosen['first'],chosen['last']+1))


def create_objects(dataset,kind,params,*,channel,current_frame,scope=None,bounds=None,cancel=None,analyze=None,prepared_spots=None,final_full_image=False):
    """Stage all selected frames; callers own source checks and atomic scene commit.

    Parameters/XYZ ROI are uniform, each frame remains independent. Cancellation
    cannot interrupt a native detection call. Empty results stay in the batch.
    """
    if kind not in KINDS:raise ValueError('此创建入口不支持所选对象类型。')
    if type(final_full_image) is not bool:raise ValueError('最终全图开关须为布尔值。')
    source=dataset.data;shape=source.shape
    c=_index(channel,'通道');frames=resolve_frames(scope,shape[0],current_frame);chosen=normalize_scope(scope)
    if c>=shape[1]:raise ValueError('源通道超出图像范围。')
    spacing=tuple(dataset.spacing);unit=dataset.unit;parameters=copy.deepcopy(params)
    limits=None
    if bounds is not None:
        if len(bounds)!=3 or any(len(pair)!=2 for pair in bounds):raise ValueError('ROI 需要三个 XYZ 端点对。')
        limits=[[_index(value,'ROI') for value in pair] for pair in bounds]
        if any(lo>hi or hi>=size for (lo,hi),size in zip(limits,shape[-3:][::-1])):raise ValueError('ROI 超出图像或端点逆序。')
    if final_full_image and limits is None:raise ValueError('最终全图创建需要明确的调参ROI。')
    tuning_limits=copy.deepcopy(limits) if final_full_image else None
    full_limits=[[0,size-1] for size in shape[-3:][::-1]]
    cache_compatible=not final_full_image or limits==full_limits
    if final_full_image:limits=None
    slices=tuple(slice(lo,hi+1) for lo,hi in limits[::-1]) if limits is not None else (slice(None),)*3
    offset=np.asarray([pair[0] for pair in limits])*np.asarray(spacing) if limits is not None else None
    if analyze is None:
        from weiview.analysis.analysis_dispatch import analyze
    from weiview.analysis.analysis_dispatch import apply_classifications
    def check():
        if cancel is not None and cancel():raise InterruptedError('对象创建已取消。')
    check();batch=[]
    for frame in frames:
        check()
        if kind=='spots' and prepared_spots is not None and frames==[current_frame] and cache_compatible:
            from weiview.analysis.analysis_dispatch import quality_bounds
            from weiview.scene.object_ops import filter_result
            result=copy.deepcopy(prepared_spots);low,high=quality_bounds(parameters)
            if low is not None or high is not None:result=filter_result(result,[dict(field='quality',min=low,max=high)])
        else:result=analyze(kind,source[frame,c][slices],parameters,spacing)
        check();result=dict(result,rows=copy.deepcopy(result.get('rows',[])))
        if limits is not None:
            if 'points' in result:result['points']=result['points']+offset
            if 'labels' in result:
                full=np.zeros(shape[-3:],dtype=result['labels'].dtype);full[slices]=result['labels'];result['labels']=full
            for row in result['rows']:
                for axis,key in enumerate(('x','y','z')):
                    if key in row:row[key]+=float(offset[axis])
        for row in result['rows']:row.update(frame=frame,channel=c,unit=unit)
        result=apply_classifications(result,parameters,spacing=spacing,cancel=cancel);check()
        record=dict(scope=copy.deepcopy(chosen),frames=list(frames),roi=copy.deepcopy(limits))
        if final_full_image:record.update(final_full_image=True,tuning_roi=copy.deepcopy(tuning_limits))
        batch.append(dict(kind=kind,channel=c,frame=frame,params=copy.deepcopy(parameters),result=result,creation_scope=record))
    check();return batch
