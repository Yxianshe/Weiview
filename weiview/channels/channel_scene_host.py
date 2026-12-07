"""Same-grid channel bindings over retained scene actors and borrowed results."""
from copy import deepcopy
from weiview.app.widgets import icon

RECORD_FIELDS=('measurement_records','keyframes','coloc_records','relation_records',
               'contact_records','vantage_records','mask_channel_records')


def close_source_tools(host):
    """End source-bound drafts; formal results are retained separately."""
    host.stop_external_tools();host.cancel_creation_preview()
    actions=(('animation_editor','close'),('flatfield_dialog','reject'),('image_process_dialog','reject'),
        ('resample_preview','reject'),('measured_psf_dialog','reject'),('vantage_dialog','discard'),
        ('relation_dialog','discard'),('spot_coloc_dialog','discard'),('contact_dialog','discard'),
        ('coloc_dialog','discard'),('track_dialog','discard'),('filament_dialog','discard'),
        ('pixel_dialog','reject'),('spot_edit_dialog','reject'),('spot_dialog','reject'),
        ('threshold_dialog','reject'),('label_dialog','reject'),('surface_cut_dialog','reject'),
        ('classification_dialog','reject'),('mask_channel_dialog','discard'),('object_dialog','close'),
        ('cell_dialog','reject'))
    for name,method in actions:
        dialog=getattr(host,name,None)
        if dialog is not None:
            getattr(dialog,method)()
            if getattr(host,name,None) is dialog:setattr(host,name,None)
    dialog=host.spot_recenter_dialog
    if dialog:
        if dialog.running:dialog.cancel_job()
        else:dialog.close();host.spot_recenter_dialog=None
    host.play_timer.stop();host.play.setIcon(icon('play'))


def capture_scene(host):
    """Copy small containers only; result bodies/actors stay borrowed."""
    state={key:list(getattr(host,key)) for key in RECORD_FIELDS}
    state.update(objects=[dict((k,v if k=='result' else deepcopy(v)) for k,v in obj.items()) for obj in host.objects],
        actors=dict(host.view.objects),object_history={k:list(v) for k,v in host.object_history.items()},
        id_cache=dict(host._instance_id_cache),
        next_scene_id=host._next_scene_id,next_measurement_id=host._next_measurement_id,
        measurement_undo=host._measurement_undo,selection=host.scene_selection_state(),
        statistics_object_id=host._statistics_object_id,statistics_level=host._statistics_level,
        rows=host.rows,stats_title=getattr(host,'stats_title','对象统计'),
        flim=host.scalar_workspace.capture_channel_binding() if host.scalar_workspace else None,
        analysis_channel_b=host.channel_b.currentIndex(),thresholds=(host.threshold.value(),host.threshold_b.value()))
    return state


def plan_scene(scene,mapping,target_metadata,added_states=()):
    """Prepare metadata without touching Qt or any input object/result."""
    from weiview.channels.channel_scene_objects import remap_objects
    from weiview.channels.channel_scene_records import remap_record_state
    mapped=remap_objects(scene['objects'],mapping,target_metadata)
    records=remap_record_state({k:scene[k] for k in RECORD_FIELDS},mapping,target_metadata,
        scene['objects'],mapped['objects'],added_states=added_states)
    result=dict(scene,objects=mapped['objects']);result.update(records)
    pair=scene.get('flim')
    if pair is not None:
        channel=mapping.get(pair['channel'])
        result['flim']=dict(pair,channel=channel) if channel is not None else None
    kept={o['id'] for o in mapped['objects']};old={o['id']:o for o in scene['objects']}
    result['actors']={k:v for k,v in scene['actors'].items() if k in kept}
    result['id_cache']={k:v for k,v in scene['id_cache'].items() if k in kept}
    def remap_history(obj,versions):
        updated=[]
        for version in versions or ():
            annotation=isinstance(version,dict) and version.get('kind') in ('classification','statistics')
            if annotation or isinstance(version,tuple) and len(version)==2:
                body=version['result'] if annotation else version[0]
                params=version['params'] if annotation else version[1]
                candidate=dict(obj,result=body,params=params)
                value=remap_objects([candidate],mapping,target_metadata)['objects']
                if value:
                    result,params=value[0]['result'],value[0].get('params',{})
                    updated.append(dict(version,result=result,params=params) if annotation else (result,params))
            else:updated.append(version)
        return updated
    result['object_history']={identity:remap_history(old[identity],versions)
        for identity,versions in scene['object_history'].items() if identity in kept}
    result['measurement_undo']=None if scene['measurement_undo'] is None else remap_record_state(
        {'measurement_records':scene['measurement_undo']},mapping,target_metadata,
        scene['objects'],mapped['objects'])['measurement_records']
    second=scene['analysis_channel_b']
    nearest=min(mapping,key=lambda old:(abs(old-second),old))
    result['analysis_channel_b']=mapping.get(second,mapping[nearest])
    return result


def apply_channel_scene(host,dataset,states,channel,frame,scene):
    """Bind the same physical grid once, retaining all surviving actor owners."""
    from weiview.measurements.measurement_core import validate_records
    from weiview.rendering.volume_transfer import profile_for
    for state in states:profile_for(state,host.view.mode)
    validate_records(scene['measurement_records'],shape=dataset.shape,spacing=dataset.spacing,unit=dataset.unit)
    if tuple(dataset.shape[-3:])!=tuple(host.dataset.shape[-3:]) or tuple(dataset.spacing)!=tuple(host.dataset.spacing):
        raise ValueError('通道编辑不能改变空间网格。')
    page=host.pages.currentWidget();tab=host.editor_tabs.currentIndex()
    current={obj['id']:obj for obj in host.objects};wanted={obj['id']:obj for obj in scene['objects']}
    style_keys=('color','opacity','color_by','material','scalar_colors','spot_display','spot_display_scale','external_style')
    for identity in list(host.view.objects):
        if identity not in wanted or host.view.objects[identity] is not scene['actors'][identity]:host.view.remove_object(identity)
    host.dataset=dataset;host.original=dataset;host.channels=states;host.current_frame=frame
    host.objects=list(scene['objects'])
    for key in RECORD_FIELDS:setattr(host,key,list(scene[key]))
    host.object_history={k:list(v) for k,v in scene['object_history'].items()}
    host._instance_id_cache=dict(scene['id_cache']);host._next_scene_id=scene['next_scene_id']
    host._next_measurement_id=scene['next_measurement_id'];host._measurement_undo=scene['measurement_undo']
    host.display_timer.stop();host._display_channel=None;host._opacity_dirty=False;host._histogram_binding=None
    host._building=True
    try:
        host.channel_combo.clear();host.channel_b.clear()
        for c in range(dataset.n_channels):
            name=dataset.channel_names[c] if dataset.channel_names else f'Channel{c+1}'
            label=f'{c+1} · {name}';host.channel_combo.addItem(label);host.channel_b.addItem(label)
        host.channel_combo.setCurrentIndex(channel);host.channel_b.setCurrentIndex(scene['analysis_channel_b'])
        host.time_slider.setRange(0,dataset.n_frames-1);host.time_slider.setValue(frame)
    finally:host._building=False
    host.sections.dataset=dataset;host.sections.states=host.channels;host.sections.t=frame
    if 'flim' in scene:
        if scene['flim'] is not None and host.scalar_workspace is None:host.open_lifetime()
        if host.scalar_workspace:host.scalar_workspace.rebind_channel_scene(dataset,scene['flim'])
    if 'creation_scope' in scene:host.creation_time_scope.set_state(dataset.n_frames,scene['creation_scope'])
    host.channel_selected(channel,reset_thresholds=False)
    host.threshold.setValue(scene['thresholds'][0]);host.threshold_b.setValue(scene['thresholds'][1])
    host.render_data(reset=False)
    for obj in host.objects:
        identity=obj['id'];actor=scene['actors'][identity]
        added=identity not in host.view.objects
        if identity not in host.view.objects:
            host.view.objects[identity]=actor;host.view.renderer.AddActor(actor)
            host.view.selection.register(identity,obj['kind'],obj['result'],dataset.spacing,actor)
        elif not host.view.selection.update_annotations(identity,obj['result']):
            host.view.selection.register(identity,obj['kind'],obj['result'],dataset.spacing,actor)
        before=current.get(identity)
        if added or before is None or any(before.get(k)!=obj.get(k) for k in style_keys):
            from weiview.scene.object_materials import apply_material, default_material
            prop=actor.GetProperty();prop.SetColor(*obj['color'])
            prop.SetOpacity(obj.get('opacity',.85 if obj['kind'] in ('surface','cells') else 1.))
            if obj['kind']!='external':apply_material(actor,obj.get('material',default_material(obj['kind'])))
            if obj['kind']=='spots':
                from weiview.spots.spot_display import apply_spot_scale, apply_spot_display_style
                apply_spot_scale(actor,obj.get('spot_display_scale',1.))
                apply_spot_display_style(actor,obj.get('spot_display'))
            host.restore_object_display(obj)
            if obj['kind'] in ('surface','cells','spots'):
                from weiview.rendering.rendering import color_instances
                key=obj.get('color_by','uniform')
                color_instances(actor,obj['result'].get('rows',[]),key if key in ('uniform','id','classification') else 'statistic',key,settings=obj.get('scalar_colors'))
        host.view.set_object_visible(identity,host.object_visible(obj),refresh_selection=False)
    host._statistics_object_id=scene['statistics_object_id'];host._statistics_level=scene['statistics_level']
    bound=wanted.get(host._statistics_object_id)
    rows=host.scene_rows(bound) if bound is not None else [] if host._statistics_object_id is not None else scene['rows']
    if host._statistics_object_id is not None and bound is None:host._statistics_object_id=None;host._statistics_level=None
    host.rows=rows;host.stats_title=scene['stats_title']
    host._statistics_id_to_row={int(row['id']):i for i,row in enumerate(rows) if 'id' in row} if bound else {}
    if host.stats_model._rows is not rows:host.stats_model.set_rows(rows)
    shape=dataset.shape
    if host.scalar_workspace:host.scalar_workspace.refresh_sources()
    host.refresh_dataset_heading()
    host.metadata.setText(f'XYZ {shape[-1]} × {shape[-2]} × {shape[-3]}\n{dataset.data.dtype} · {dataset.data.nbytes/1024**2:.1f} MB\n体素 {dataset.spacing} {dataset.unit}')
    host.refresh_measurements();host.restore_scene_selection(scene['selection']);host.object_selected();host.filter_stats()
    host.editor_tabs.setCurrentIndex(tab)
    if host.pages.indexOf(page)>=0:host.pages.setCurrentWidget(page)
    if page is host.sections:host.sections.refresh(force=True)
    host.view.scene_text.invalidate();host.view.selection.refresh_visibility();host.refresh_navigation();host.update_time_controls()
    host.refresh_coloc_record_button();host.refresh_channel_metadata();host.update_scene_commands()
