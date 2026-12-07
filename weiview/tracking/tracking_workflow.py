"""Dataset-bound tracking creation and import contracts, independent of Qt."""
import copy
from numbers import Real
import numpy as np
from weiview.tracking.tracking_graph import normalize_tracks, filter_track_segments


def dataset_context(dataset,channel):
    names=dataset.channel_names
    return dict(source=dataset.source,shape=list(dataset.shape[-3:]),spacing=list(map(float,dataset.spacing)),
        unit=dataset.unit,n_frames=dataset.n_frames,channel=dict(index=int(channel),name=names[channel] if names else None))


def validate_context(record,current):
    if not isinstance(record,dict):raise ValueError('轨迹文件缺少明确的数据来源。')
    aliases={'um':'µm','μm':'µm','pixel':'px','pixels':'px'}
    for key in ('shape','n_frames','channel','source'):
        if record.get(key)!=current[key]:raise ValueError(f'轨迹来源不匹配：{key}。请打开原数据与源通道。')
    if aliases.get(record.get('unit'),record.get('unit'))!=aliases.get(current['unit'],current['unit']):raise ValueError('轨迹单位与当前数据不同。')
    spacing=np.asarray(record.get('spacing',[]),dtype=float)
    if spacing.shape!=(3,) or not np.allclose(spacing,current['spacing'],rtol=1e-9,atol=0):raise ValueError('轨迹体素间距与当前数据不同。')


def validate_geometry(graph,context):
    shape=np.asarray(context['shape'][::-1]);extent=(shape-1)*np.asarray(context['spacing']);epsilon=np.maximum(1,extent)*np.finfo(float).eps*8
    points=np.asarray(graph['points'])
    if np.any(points < -epsilon) or np.any(points > extent+epsilon):raise ValueError('轨迹坐标超出当前体数据范围。')
    if any(not 0<=row['frame']<context['n_frames'] for row in graph['rows']):raise ValueError('轨迹观测的时间帧超出当前数据范围。')


def bind_tracks(result,context):
    graph=normalize_tracks(result);validate_geometry(graph,context)
    prior=graph['track_meta'].get('dataset')
    if prior is not None:validate_context(prior,context)
    graph['track_meta']['dataset']=copy.deepcopy(context)
    for row in graph['rows']:row.update(channel=context['channel']['index'],unit=context['unit'])
    return graph


def scene_label_frames(dataset,channel,objects):
    """Resolve visible same-channel label objects without guessing conflicts."""
    chosen={}
    for obj in objects:
        if (obj['kind'] not in ('cells','surface') or obj['channel']!=channel
                or not obj.get('visible',True) or 'labels' not in obj['result']):continue
        frame=obj['frame']
        if not 0<=frame<dataset.n_frames:continue
        if frame in chosen:raise ValueError(f'T {frame+1} 有多个可见标签对象；请隐藏不作为来源的对象。')
        labels=obj['result']['labels']
        if labels.shape!=tuple(dataset.shape[-3:]):raise ValueError('场景标签尺寸与当前数据不同。')
        chosen[frame]=(obj,labels)
    missing=[str(i+1) for i in range(dataset.n_frames) if i not in chosen]
    if missing:raise ValueError('场景标签缺少时间帧 T '+', '.join(missing)+'；请补齐或选择重新检测细胞。')
    return [chosen[i] for i in range(dataset.n_frames)]


def _expert_intensities(result,frame):
    """Read only measurements paired with this nominal detection result."""
    message=f'expert frame {frame}: rows must align with points and provide finite real mean_intensity'
    try:
        rows=result['rows'];points=result['points']
        if len(rows)!=len(points):raise ValueError(message)
        values=[]
        for row,point in zip(rows,points):
            value=row['mean_intensity']
            if (isinstance(value,(bool,np.bool_)) or not isinstance(value,Real)
                    or not np.isfinite(value)):raise ValueError(message)
            if all(key in row for key in ('x','y','z')):
                if not np.array_equal([row['x'],row['y'],row['z']],point,equal_nan=True):raise ValueError(message)
            values.append(value)
        return np.asarray(values,dtype=float)
    except (KeyError,TypeError,ValueError,OverflowError) as exc:
        raise ValueError(message) from exc


def build_tracks(dataset,channel,params,analyze,*,label_inputs=None,cancel=None):
    """Stream per-frame detections; preserve the old point-assignment API."""
    from weiview.tracking.tracking import track_points
    from weiview.tracking.tracking_lineage import track_points_lineage, track_label_frames
    def check():
        if cancel is not None and cancel():raise InterruptedError('追踪已取消。')
    check();motion=params.get('track_motion','brownian');context=dataset_context(dataset,channel)
    if dataset.n_frames<2:raise ValueError('轨迹分析需要至少两个时间帧。')
    if motion=='overlap':
        source=params.get('track_label_source','detect')
        if source=='scene' and label_inputs is None:raise ValueError('场景标签模式需要本项目每帧的明确来源对象。')
        def labels():
            for frame in range(dataset.n_frames):
                check()
                if source=='scene':yield label_inputs[frame][1]
                else:
                    if params.get('threshold') is None:raise ValueError('重叠模式需要明确的细胞强度阈值。')
                    result=analyze('cells',dataset.volume(frame,channel),params,dataset.spacing)
                    check();yield result['labels'];del result
        result=track_label_frames(labels(),spacing=dataset.spacing,min_overlap=params.get('track_overlap_min',.5),
            allow_divisions=params.get('track_divisions',True),min_length=params.get('track_min_length',1),
            min_duration=params.get('track_min_duration',0),cancel=cancel)
        result['track_meta']['label_source']=source
        if source=='scene':result['track_meta']['source_objects']=[int(obj['id']) for obj,_ in label_inputs]
    else:
        connected=motion=='connected_components'
        track_params=dict(params) if connected else dict(params,spot_fit_method='nominal')
        def detections():
            for frame in range(dataset.n_frames):
                check();result=analyze('spots',dataset.volume(frame,channel),track_params,dataset.spacing)
                check()
                if connected:
                    if 'radii' not in result:raise ValueError('Connected Components requires detection radii')
                    values=(result['points'],result['radii'])
                    if 'radii_xyz' in result:values=(*values,result['radii_xyz'])
                else:values=(result['points'],_expert_intensities(result,frame)) if motion=='expert' else result['points']
                del result
                yield values
                del values
        options=dict(max_gap=params.get('track_gap',0),min_length=params.get('track_min_length',1))
        if connected:
            from weiview.tracking.tracking_connected import track_connected
            result=track_connected(detections(),min_length=params.get('track_min_length',1),
                min_duration=params.get('track_min_duration',0),cancel=cancel)
        elif motion=='expert':
            from weiview.tracking.tracking_expert import track_points_expert
            result=track_points_expert(detections(),params['track_distance'],**options,
                intensity_weight=params.get('track_intensity_weight',.5),
                min_duration=params.get('track_min_duration',0),cancel=cancel)
        elif motion=='lineage':result=track_points_lineage(detections(),params['track_distance'],**options,
            min_duration=params.get('track_min_duration',0),motion='constant_velocity',cancel=cancel)
        else:
            result=track_points(detections(),params['track_distance'],**options,motion=motion)
            if params.get('track_min_duration',0):result=filter_track_segments(result,min_duration=params['track_min_duration'])
    check();graph=bind_tracks(result,context);graph['track_meta']['parameters']=copy.deepcopy(params)
    graph['track_meta']['display'].setdefault('color_by','lineage' if motion=='connected_components' else 'track');check()
    return graph
