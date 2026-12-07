"""Batch adapter for the existing full cell numerical/scene owners; no GUI/IO."""
from copy import deepcopy
from numbers import Integral


def _check(cancel):
    if cancel is not None and cancel():raise InterruptedError('细胞组合批步骤已取消。')


def execute_cell_step(dataset,recipe,*,name,step_id,first_id=1,objects=(),use_roi=False,cancel=None,progress=None):
    from weiview.cells.cell_recipe import validate_cell_recipe
    from weiview.cells import cell_scene
    _check(cancel);recipe=validate_cell_recipe(recipe)
    if isinstance(first_id,bool) or not isinstance(first_id,Integral) or first_id<1:raise ValueError('first_id须为正整数。')
    bounds=recipe['roi']['bounds'] if use_roi and recipe['roi'] is not None else None
    if use_roi and bounds is None:raise ValueError('启用ROI需要保存XYZ范围。')
    if bounds is not None and any(hi>=size for (_,hi),size in zip(bounds,dataset.shape[-3:][::-1])):raise ValueError('ROI超出当前图像XYZ范围。')
    prior=tuple(objects);created=[];records=[];summaries=[];channels=None
    for frame in range(dataset.n_frames):
        _check(cancel)
        prepared=cell_scene.compute_cell_model(dataset,recipe,frame=frame,use_roi=use_roi,objects=prior)
        _check(cancel);root_id=int(first_id)+len(created)
        if channels is None:channels=dict(body=prepared['body_channel'],nuclei=prepared['nucleus_channel'],vesicles=list(prepared['vesicle_channels']))
        for spec in cell_scene.component_specs(prepared):
            _check(cancel);result=dict(spec['result'])
            result['rows']=[dict(row,frame=frame,channel=spec['channel'],unit=dataset.unit) for row in result.get('rows',[])]
            color=(35,191,157) if spec['role']=='body' else (179,117,236) if spec['role']=='nuclei' else (230,149,42)
            obj=dict(id=int(first_id)+len(created),kind=spec['kind'],result=result,channel=spec['channel'],frame=frame,
                name=name if spec['role']=='body' else name+' / '+spec['name'],step_id=step_id,
                params=dict(pipeline_step=step_id),cell_component=spec['role'],color=[v/255 for v in color])
            if spec['role']=='body':
                obj.update(cell_model=True,cell_recipe=deepcopy(prepared['recipe']),cell_metadata={key:deepcopy(prepared[key]) for key in
                    ('body_channel','nucleus_channel','vesicle_channels','frame','source','spacing','unit','shape','bounds')})
                result['summary']=deepcopy(prepared['model'].get('summary',{}))
            else:
                obj['cell_parent']=root_id
                if spec['role'].startswith('vesicles:'):obj['cell_type']=spec['name']
            created.append(obj)
            for row in result['rows']:
                record=dict(row,component=spec['role'],component_name=spec['name'])
                for type_name,count in row.get('vesicle_counts',{}).items():record['vesicle_count:'+type_name]=count
                records.append(record)
        summaries.append(dict(frame=frame,summary=deepcopy(prepared['model'].get('summary',{}))))
        if progress is not None:progress(dict(stage='frame_done',frame=frame))
        _check(cancel)
    return dict(objects=created,records=records,summary=summaries,channels=channels)
