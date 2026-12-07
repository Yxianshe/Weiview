"""Time menu commands over retained same-grid scene owners."""
from copy import deepcopy
from threading import Event
from weiview.channels.channel_host import ChannelUndo


class TimeUndo(ChannelUndo):
    """Same before-scene snapshot; handled by the existing scene undo dispatcher."""


def remap_flim_time(pair,dataset,mapping,current):
    if pair is None:return None
    data=pair['data'];series=data.get('time_series')
    if not series:
        frame=mapping.get(pair['frame'])
        return dict(pair,frame=frame) if frame is not None else None

    kept=[old for old in mapping if old<len(series['names'])]
    if not kept:return None
    old_frame=min(kept,key=lambda old:(abs(old-current),old))
    frame=mapping[old_frame];channel=pair['channel']
    values=series['values'] if len(kept)==len(series['names']) else series['values'][kept]
    data=dict(data,time_series=dict(series,names=[series['names'][old] for old in kept],values=values),
              intensity=dataset.volume(frame,channel),lifetime=values[frame],mask_frame=frame)
    for key in ('intensity_paths','value_paths'):
        if data.get(key):data[key]=[data[key][old] for old in kept]
    settings=dict(pair['settings'],excluded_regions=tuple((mapping[region[0]],*region[1:])
        for region in pair['settings']['excluded_regions'] if region[0] in mapping))
    from weiview.scalar.lifetime_dialog import LifetimeDialog
    result=LifetimeDialog.calculate(data,settings) if pair['result'] is not None else None
    return dict(pair,frame=frame,data=data,settings=settings,result=result)


def plan_time_scene(scene,mapping,target):
    from weiview.time.time_scene_objects import remap_time_objects
    from weiview.time.time_scene_records import remap_time_records
    from weiview.channels.channel_scene_host import RECORD_FIELDS
    mapped=remap_time_objects(scene['objects'],mapping,target)
    def import_binding(obj):
        from weiview.data_io.object_import import _same_import_grid
        result=obj['result'];filament=obj['kind']=='filaments'
        container=result.get('filament_meta',{}) if filament else result
        imported=container.get('imaris_import');source=scene.get('dataset_metadata')
        if (not source or not isinstance(imported,dict)
                or imported.get('parameters',{}).get('alignment_confirmed') is not True
                or not isinstance(imported.get('target'),dict)
                or not _same_import_grid(imported.get('current_target',imported['target']),source)):
            return obj
        container=dict(container,imaris_import=dict(imported,current_target=deepcopy(target)))
        return dict(obj,result=dict(result,filament_meta=container) if filament else container)
    mapped['objects']=[import_binding(obj) for obj in mapped['objects']]
    result=dict(scene,objects=mapped['objects'])
    result.update(remap_time_records({key:scene[key] for key in RECORD_FIELDS},mapping,target,scene['objects'],mapped['objects']))
    kept={obj['id'] for obj in mapped['objects']};old={obj['id']:obj for obj in scene['objects']}
    result['actors']={key:value for key,value in scene['actors'].items() if key in kept}
    result['id_cache']={key:value for key,value in scene['id_cache'].items() if key in kept}
    result['geometry_changed_ids']=mapped['geometry_changed_ids']
    scope=scene.get('creation_scope')
    if scope is not None:
        frames=[t for t in mapping if scope['first']<=t<=scope['last']]
        result['creation_scope']=(dict(scope,first=mapping[min(frames)],last=mapping[max(frames)])
            if frames else dict(mode='current',first=0,last=target['shape'][0]-1))
    def history(obj,entries):
        out=[]
        for version in entries or ():
            annotation=isinstance(version,dict) and version.get('kind') in ('classification','statistics')
            if annotation or isinstance(version,tuple) and len(version)==2:
                body=version['result'] if annotation else version[0];params=version['params'] if annotation else version[1]
                candidates=remap_time_objects([dict(obj,result=body,params=params)],mapping,target)['objects']
                if candidates:
                    value=import_binding(candidates[0]);out.append(dict(version,result=value['result'],params=value['params']) if annotation else (value['result'],value['params']))
            else:out.append(version)
        return out
    result['object_history']={key:history(old[key],entries) for key,entries in scene['object_history'].items() if key in kept}
    result['measurement_undo']=None if scene['measurement_undo'] is None else remap_time_records(
        {'measurement_records':scene['measurement_undo']},mapping,target,scene['objects'],mapped['objects'])['measurement_records']
    return result


def _start(host,calculate,*,finished=None):
    from weiview.channels.channel_scene_host import capture_scene, close_source_tools, apply_channel_scene
    from weiview.data_io.object_import import dataset_metadata
    close_source_tools(host)
    if host.display_timer.isActive():host.apply_display()
    dataset=host.dataset;binding=host.image_processing_binding();scene=capture_scene(host);original_frame=host.current_frame
    scene['dataset_metadata']=dataset_metadata(dataset)
    try:scene['creation_scope']=host.creation_time_scope.options()
    except ValueError:scene['creation_scope']=None
    timeline=(dataset.frame_times,dataset.time_origin)
    guard=tuple((obj['id'],id(obj),id(obj['result'])) for obj in host.objects)
    event=Event();host.tracking_cancel=event
    def current():return host.image_processing_current(binding) and (dataset.frame_times,dataset.time_origin)==timeline
    def work():
        try:
            value=calculate(event.is_set)
            if event.is_set() or not current():return None
            value['mapping']={old:new for new,old in enumerate(value['summary']['kept_frames'])}
            value['scene']=plan_time_scene(scene,value['mapping'],dataset_metadata(value['dataset']))
            if not value['summary']['noop']:
                value['scene']['flim']=remap_flim_time(scene['flim'],value['dataset'],value['mapping'],original_frame)
            return value
        except InterruptedError:return None
    def done(value):
        if value is None or event.is_set() or host._window_closed or not current():return
        if tuple((obj['id'],id(obj),id(obj['result'])) for obj in host.objects)!=guard:
            host.statusBar().showMessage('场景已变化，本次时间编辑未应用。',10000);return
        if value['summary']['noop']:return
        if host.display_timer.isActive():host.apply_display()
        channels=deepcopy(host.channels);channel=host.channel_combo.currentIndex();frame=host.current_frame
        undo=TimeUndo(dataset,deepcopy(channels),channel,frame,scene)
        mapping=value['mapping'];nearest=min(mapping,key=lambda old:(abs(old-frame),old));frame=mapping[nearest]
        prepared=dict(value['scene'],actors=dict(value['scene']['actors']))
        changed=set(prepared['geometry_changed_ids'])
        # Construct changed graphs before touching the current scene; static
        # geometry continues using its original actor and selection cache.
        for obj in prepared['objects']:
            if obj['id'] in changed:
                prepared['actors'][obj['id']]=host.view.make_actor(obj['kind'],obj['result'],value['dataset'].spacing,obj['color'])
        previous=host.edit_history.image_state(undo)
        apply_channel_scene(host,value['dataset'],channels,channel,frame,prepared)
        host.edit_history.record(previous)
        pair=prepared['flim']
        if scene['flim'] is not None and pair is None:message='时间点已更新，已解除 FLIM 配对。'
        elif pair is not None and (series:=pair['data'].get('time_series')) and len(series['values'])<host.dataset.n_frames:
            message='时间点已更新，未配对的时间点仅显示强度。'
        else:message='时间点已更新，保留有效结果。'
        host.statusBar().showMessage(message+' Ctrl+Z 恢复操作前的图像与场景。',15000)
    host.run_job('编辑时间点',work,done,on_finished=finished)


def open_time_selection(host,mode):
    if host.dataset is None or host.busy:return
    from weiview.time.time_dialog import TimeSelectionDialog
    from weiview.time.time_edit import delete_time, crop_time, resample_time
    from PyQt5 import QtWidgets
    source=host.dataset;binding=host.image_processing_binding();dialog=TimeSelectionDialog(source,mode=mode,parent=host)
    try:
        if dialog.exec_()!=QtWidgets.QDialog.Accepted:return
        p=dialog.parameters()
    finally:dialog.deleteLater()
    if host._window_closed or not host.image_processing_current(binding):return
    if mode=='delete':calculate=lambda cancel:delete_time(source,p['remove'],cancel=cancel)
    elif mode=='crop':calculate=lambda cancel:crop_time(source,min(p['keep']),max(p['keep']),cancel=cancel)
    elif mode=='resample':calculate=lambda cancel:resample_time(source,p['count'],cancel=cancel)
    else:raise ValueError('Unknown time mode')
    _start(host,calculate)


def open_add_time(host,path=None):
    if host.dataset is None or host.busy:return
    from weiview.channels.channel_host import _open_add_source
    from weiview.time.time_dialog import AddTimeDialog
    from weiview.time.time_edit import append_time
    _open_add_source(host,path,dialog_type=AddTimeDialog,calculate=append_time,
        start=lambda w,fn,done:_start(w,fn,finished=done),title='追加时间点')


def open_time_information(host):
    """Explicit time calibration only; retain pixel and actor owners in place."""
    if host.dataset is None or host.busy:return
    from dataclasses import replace
    from PyQt5 import QtWidgets
    from weiview.time.time_dialog import TimeAxisDialog
    from weiview.channels.channel_scene_host import close_source_tools, capture_scene
    source=host.dataset;binding=host.image_processing_binding();timeline=(source.frame_times,source.time_origin)
    dialog=TimeAxisDialog(source,parent=host)
    try:
        if dialog.exec_()!=QtWidgets.QDialog.Accepted:return
        values=dialog.parameters()
    finally:dialog.deleteLater()
    if host._window_closed or not host.image_processing_current(binding) or (source.frame_times,source.time_origin)!=timeline:return
    derived=replace(source,**values)
    if (derived.frame_times,derived.time_origin)==timeline:return
    close_source_tools(host)
    if host.display_timer.isActive():host.apply_display()
    scene=capture_scene(host)
    undo=TimeUndo(source,deepcopy(host.channels),host.channel_combo.currentIndex(),host.current_frame,scene)
    previous=host.edit_history.image_state(undo)
    host.dataset=derived;host.original=derived;host.sections.dataset=derived
    if host.scalar_workspace:host.lifetime_dialog.reference=derived
    host._histogram_binding=host._histogram_key(host.channel_combo.currentIndex())
    host.edit_history.record(previous)
    host.update_time_controls();host.refresh_navigation()
    host.statusBar().showMessage('已更新时间信息；历史分析值保持原计算结果，Ctrl+Z可恢复。',15000)
