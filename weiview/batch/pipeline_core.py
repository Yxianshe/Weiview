"""Ordered v1–v5 numerical pipelines; no Qt or direct file/scene access.

TCZYX datasets, XYZ physical spacing and inclusive XYZ ROI bounds. A result is
returned only after every enabled step and time frame has completed.
"""
import copy
import time
from numbers import Integral

import numpy as np

from weiview.analysis.analysis_dispatch import analyze, apply_classifications
from weiview.data_io.data import VolumeDataset
from weiview.analysis.presets import validate_preset, resolve_channels

__all__ = ['validate_pipeline', 'build_pipeline', 'execute_pipeline']
_KINDS = {'process','surface','spots','cells','filaments','tracks','coloc'}


def validate_pipeline(payload):
    """Return a detached normalized pipeline, rejecting nonportable inputs."""
    if not isinstance(payload,dict):raise ValueError('pipeline must be an object')
    version=payload.get('version')
    if isinstance(version,bool) or not isinstance(version,Integral) or version not in (1,2,3,4,5):
        raise ValueError('pipeline version must be integer 1, 2, 3, 4 or 5')
    if payload.get('kind')!='weiview_pipeline':raise ValueError('kind must be weiview_pipeline')
    name=payload.get('name')
    if not isinstance(name,str) or not name.strip():raise ValueError('pipeline name must be nonempty')
    save=payload.get('save_project',True)
    if not isinstance(save,bool):raise ValueError('save_project must be boolean')
    raw=payload.get('steps')
    if not isinstance(raw,list) or not raw:raise ValueError('steps must be a nonempty list')
    steps=[]; ids=set()
    for step in raw:
        if not isinstance(step,dict):raise ValueError('step must be an object')
        identity=step.get('id');title=step.get('name')
        if not isinstance(identity,str) or not identity.strip() or identity in ids:
            raise ValueError('step ids must be unique nonempty strings')
        ids.add(identity)
        if not isinstance(title,str) or not title.strip():raise ValueError('step name must be nonempty')
        enabled=step.get('enabled',True);roi_enabled=step.get('roi_enabled',False)
        if not isinstance(enabled,bool) or not isinstance(roi_enabled,bool):
            raise ValueError('enabled and roi_enabled must be boolean')
        if 'cell_recipe' in step:
            if version<5:raise ValueError('cell_recipe requires pipeline version 5')
            if step.keys()-{'id','name','enabled','roi_enabled','cell_recipe'}:raise ValueError('cell_recipe step cannot mix preset/processing or unknown fields')
            from weiview.cells.cell_recipe import validate_cell_recipe
            recipe=validate_cell_recipe(step['cell_recipe'])
            if roi_enabled and recipe['roi'] is None:raise ValueError('ROI enabled without cell recipe bounds')
            steps.append(dict(id=identity,name=title,enabled=enabled,roi_enabled=roi_enabled,cell_recipe=recipe));continue
        raw_preset=step.get('preset')
        if isinstance(raw_preset,dict):
            extra=raw_preset.keys()-{'version','kind','params','unit','channel','channel_b','roi','time_scope','spatial_scope'}
            if extra:raise ValueError(f'nonportable preset fields: {", ".join(sorted(map(str,extra)))}')
        preset=validate_preset(raw_preset)
        if preset['kind'] not in _KINDS:raise ValueError('crop is not supported in a pipeline')
        if preset['kind']=='tracks' and preset['params'].get('track_motion')=='overlap' and preset['params'].get('track_label_source')=='scene':
            raise ValueError('tracks scene label source is not portable; use detect')
        if roi_enabled and preset['roi'] is None:raise ValueError('ROI enabled without explicit roi bounds')
        normalized=dict(id=identity,name=title,enabled=enabled,roi_enabled=roi_enabled,preset=preset)
        if sum(key in step for key in ('process_parameters','flatfield_parameters','measured_psf_parameters'))>1:
            raise ValueError('process_parameters, flatfield_parameters and measured_psf_parameters are mutually exclusive')
        if 'process_parameters' in step:
            if version<2:raise ValueError('process_parameters requires pipeline version 2, 3 or 4')
            if preset['kind']!='process':raise ValueError('process_parameters is only valid for process steps')
            from weiview.preprocessing.image_process_core import normalize_parameters
            parameters=normalize_parameters(step['process_parameters'])
            if parameters['frames']!='all':raise ValueError('pipeline process_parameters.frames must be all')
            if parameters['use_roi']!=roi_enabled:
                raise ValueError('process_parameters.use_roi must match roi_enabled')
            normalized['process_parameters']=parameters
        if 'flatfield_parameters' in step:
            if version<3:raise ValueError('flatfield_parameters requires pipeline version 3 or 4')
            if preset['kind']!='process':raise ValueError('flatfield_parameters is only valid for process steps')
            if 'process_parameters' in step:raise ValueError('flatfield_parameters and process_parameters are mutually exclusive')
            from weiview.preprocessing.flatfield_workflow import normalize_parameters
            parameters=normalize_parameters(step['flatfield_parameters'])
            if parameters['frames']!='all':raise ValueError('pipeline flatfield_parameters.frames must be all')
            if parameters['use_roi']!=roi_enabled:raise ValueError('flatfield_parameters.use_roi must match roi_enabled')
            normalized['flatfield_parameters']=parameters
        if 'measured_psf_parameters' in step:
            if version<4:raise ValueError('measured_psf_parameters requires pipeline version 4')
            if preset['kind']!='process':raise ValueError('measured_psf_parameters is only valid for process steps')
            from weiview.preprocessing.measured_psf_workflow import normalize_parameters
            parameters=normalize_parameters(step['measured_psf_parameters'])
            if parameters['frames']!='all':raise ValueError('pipeline measured_psf_parameters.frames must be all')
            if parameters['use_roi']!=roi_enabled:raise ValueError('measured_psf_parameters.use_roi must match roi_enabled')
            normalized['measured_psf_parameters']=parameters
        steps.append(normalized)
    return dict(version=int(version),kind='weiview_pipeline',name=name,steps=steps,save_project=save)


def build_pipeline(name, presets):
    """Number presets in order; ROI application always starts disabled."""
    steps=[dict(id=str(i),name=f'{i} · {p.get("kind", "step")}',enabled=True,
                roi_enabled=False,preset=p) for i,p in enumerate(presets,1)]
    return validate_pipeline(dict(version=1,kind='weiview_pipeline',name=name,
                                 steps=steps,save_project=True))


def _check(cancel):
    if cancel is not None and cancel():raise InterruptedError('Pipeline cancelled')


def _roi(step, shape):
    if not step['roi_enabled']:return None
    bounds=step['preset']['roi']['bounds']
    if any(high>=size for (_,high),size in zip(bounds,shape[::-1])):
        raise ValueError('roi bounds are outside the current dataset XYZ shape')
    return tuple(slice(low,high+1) for low,high in bounds[::-1])


def _global_result(result, slices, shape, spacing):
    if slices is None:return result
    offset=np.asarray([s.start for s in slices[::-1]])*spacing
    if 'points' in result:result['points']=result['points']+offset
    if 'labels' in result:
        labels=np.zeros(shape,dtype=result['labels'].dtype)
        labels[slices]=result['labels'];result['labels']=labels
    for row in result.get('rows',[]):
        for key,delta in zip('xyz',offset):
            if key in row:row[key]=float(row[key]+delta)
    return result


def _float_pixels(data):
    """Promote once, requiring exact preservation of *every* integer channel."""
    if data.dtype.kind in 'iu' and data.dtype.itemsize==8:
        # Chunk the check; float->integer round trips need an explicit upper
        # bound because uint64.max/int64.max round outside their dtype range.
        for start in range(0,data.size,65536):
            chunk=data.flat[start:start+65536];converted=chunk.astype(np.float64)
            upper=2.**(64 if data.dtype.kind=='u' else 63)
            if np.any(converted>=upper) or np.any(converted.astype(data.dtype)!=chunk):
                raise ValueError('64-bit integer pixels cannot be represented exactly as float64')
    return data.astype(np.float64,copy=data.dtype!=np.dtype('float64'))


def _dataset(data, source, names=None):
    return VolumeDataset(data,spacing=source.spacing,unit=source.unit,
        channel_names=source.channel_names if names is None else names,
        source=source.source,name=source.name,frame_times=source.frame_times,time_origin=source.time_origin)


def _scalar_rows(rows, frame=None):
    result=[]
    for row in rows:
        clean={}
        for key,value in row.items():
            if isinstance(value,np.generic):value=value.item()
            if value is None or isinstance(value,(str,int,float,bool)):clean[key]=value
        if frame is not None:clean['frame']=int(frame)
        result.append(clean)
    return result


def _metric_rows(frames):
    rows=[]
    for record in frames:
        row=dict(frame=record['frame'])
        def flatten(values,prefix=''):
            for key,value in values.items():
                label=f'{prefix}{key}'
                if isinstance(value,dict):flatten(value,label+'_')
                elif value is None or np.isscalar(value):
                    row[label]=value.item() if isinstance(value,np.generic) else value
        flatten(record['metrics']);rows.append(row)
    return rows


def execute_pipeline(dataset, pipeline, *, cancel=None, progress=None, reference_loader=None):
    """Run all T in order, preserving input pixels, metadata and pipeline.

    Progress dictionaries contain stage/step_index/step_count/name and frame
    when applicable; XYZ process frame_done also identifies the channel for
    each processed volume. Indices are zero-based. Cancellation raises, never
    returns a partially complete result. Callbacks execute in the caller's thread.
    Enabled flat-field/PSF steps require reference_loader(path) -> VolumeDataset;
    the caller owns reference IO/lifetime. Disabled steps never load references.
    """
    _check(cancel);pipeline=validate_pipeline(pipeline)
    current=_dataset(np.array(dataset.data,copy=True),dataset)
    objects=[];completed=[];count=len(pipeline['steps'])
    for index,step in enumerate(pipeline['steps']):
        _check(cancel);started=time.perf_counter();kind='cell_model' if 'cell_recipe' in step else step['preset']['kind']
        report=dict(id=step['id'],name=step['name'],kind=kind,status='skipped',elapsed_s=0.,
                    channel=None,channel_b=None,frames=[],records=[],details={})
        def emit(stage, **extra):
            if progress is not None:progress(dict(stage=stage,step_index=index,step_count=count,name=step['name'],**extra))
            _check(cancel)
        emit('step_start')
        if not step['enabled']:
            report['elapsed_s']=time.perf_counter()-started;completed.append(report);emit('step_skipped');continue
        if kind=='cell_model':
            from weiview.batch.pipeline_cells import execute_cell_step
            def cell_done(event):emit(event['stage'],frame=event['frame'])
            cell=execute_cell_step(current,step['cell_recipe'],name=step['name'],step_id=step['id'],first_id=len(objects)+1,
                objects=objects,use_roi=step['roi_enabled'],cancel=cancel,progress=cell_done)
            _check(cancel);objects.extend(cell['objects'])
            report.update(channel=cell['channels']['body'],frames=list(range(current.n_frames)),records=_scalar_rows(cell['records']),
                details=dict(params=copy.deepcopy(step['cell_recipe']),cell_recipe=copy.deepcopy(step['cell_recipe']),summary=cell['summary'],
                    channels=cell['channels'],unit=current.unit,spacing=list(current.spacing),roi=copy.deepcopy(step['cell_recipe']['roi']['bounds']) if step['roi_enabled'] else None),
                status='ok',elapsed_s=time.perf_counter()-started)
            completed.append(report);emit('step_done');continue
        preset=step['preset']
        # Re-resolve against current metadata on *each* step, including channels
        # produced by earlier colocalization steps.
        flat_parameters=step.get('flatfield_parameters')
        parameters=step.get('process_parameters')
        psf_parameters=step.get('measured_psf_parameters')
        scope_parameters=psf_parameters if psf_parameters is not None else flat_parameters if flat_parameters is not None else parameters
        all_channels=scope_parameters is not None and scope_parameters['channels']=='all'
        # All-C processing has no anchor channel, but still requires the same
        # portable unit check. Resolve a valid unnamed anchor without changing
        # the saved preset or duplicating the existing unit alias policy.
        resolution_preset=dict(preset,channel=dict(index=0,name=None)) if all_channels else preset
        channel,channel_b=resolve_channels(resolution_preset,current)
        if all_channels:channel=None
        slices=_roi(step,current.shape[-3:]);p=preset['params']
        report.update(channel=channel,channel_b=channel_b,frames=list(range(current.n_frames)))
        report['details']=dict(params=copy.deepcopy(p),unit=current.unit,spacing=list(current.spacing),
            roi=copy.deepcopy(preset['roi']['bounds']) if slices is not None else None,
            channel_name=current.channel_names[channel] if channel is not None and current.channel_names else None)
        if parameters is not None:
            channels=list(range(current.n_channels)) if all_channels else [channel]
            report['details'].update(params=copy.deepcopy(parameters),
                process_parameters=copy.deepcopy(parameters),channels=channels)
        def add_object(result,frame):
            objects.append(dict(kind=kind,result=result,channel=channel,frame=frame,
                params=copy.deepcopy(p),name=step['name'],step_id=step['id']))
        if kind=='process':
            # current is already detached from the input. Once promoted, keep
            # the same owned float64 stack across scalar and XYZ process steps.
            if current.data.dtype!=np.dtype('float64'):
                current=_dataset(_float_pixels(current.data),current)
            if psf_parameters is not None:
                if reference_loader is None:raise ValueError('PSF steps require reference_loader(path)')
                from weiview.preprocessing.measured_psf_workflow import process_into
                _check(cancel);psf=reference_loader(psf_parameters['psf_path']);_check(cancel)
                def psf_done(record):emit('frame_done',frame=record['frame'],channel=record['channel'])
                summary=process_into(current,psf,psf_parameters,channel=0 if all_channels else channel,frame=0,
                    bounds=preset['roi']['bounds'] if slices is not None else None,out=current.data,cancel=cancel,progress=psf_done)
                records=_scalar_rows(summary['volumes'])
                for row,volume in zip(records,summary['volumes']):
                    for key,prefix in [('psf_shape_zyx','psf_shape'),('origin_zyx','psf_origin'),('fft_shape','fft_shape')]:
                        for axis,value in zip('zyx',volume[key]):row[prefix+'_'+axis]=int(value)
                report.update(kind='measured_psf',records=records)
                report['details'].update(params=copy.deepcopy(psf_parameters),measured_psf_parameters=copy.deepcopy(psf_parameters),
                    summary=summary,channels=summary['channels'])
            elif flat_parameters is not None:
                if reference_loader is None:raise ValueError('flat-field steps require reference_loader(path)')
                from weiview.preprocessing.flatfield_workflow import correct_into
                _check(cancel);flat=reference_loader(flat_parameters['flat_path']);_check(cancel)
                dark=reference_loader(flat_parameters['dark_path']) if flat_parameters['dark_path'] else None
                _check(cancel)
                def volume_done(record):
                    emit('frame_done',frame=record['frame'],channel=record['channel'])
                summary=correct_into(current,flat,dark,flat_parameters,channel=0 if all_channels else channel,
                    frame=0,bounds=preset['roi']['bounds'] if slices is not None else None,
                    out=current.data,cancel=cancel,progress=volume_done)
                report.update(kind='flatfield',records=summary['volumes'])
                report['details'].update(params=copy.deepcopy(flat_parameters),
                    flatfield_parameters=copy.deepcopy(flat_parameters),summary=summary,
                    channels=summary['channels'])
            elif parameters is not None:
                from weiview.preprocessing.image_process_core import process_volume
                for frame in range(current.n_frames):
                    for selected_channel in channels:
                        _check(cancel);volume=current.volume(frame,selected_channel)
                        region=volume if slices is None else volume[slices]
                        result=process_volume(region,parameters,spacing=current.spacing,cancel=cancel)
                        _check(cancel);region[...]=result['data']
                        summary=dict(result['summary'])
                        sigma_z,sigma_y,sigma_x=summary.pop('sigma_zyx')
                        report['records'].append(dict(frame=frame,channel=selected_channel,
                            voxel_sigma_z=sigma_z,voxel_sigma_y=sigma_y,voxel_sigma_x=sigma_x,**summary))
                        emit('frame_done',frame=frame,channel=selected_channel)
            else:
                from weiview.analysis.analysis import preprocess
                for frame in range(current.n_frames):
                    _check(cancel);volume=current.volume(frame,channel)
                    region=volume if slices is None else volume[slices]
                    region[...]=preprocess(region,p['method'],p['sigma'],p['iterations'])
                    report['records'].append(dict(frame=frame,channel=channel,method=p['method'],voxels=int(region.size)))
                    emit('frame_done',frame=frame)
        elif kind=='tracks':
            from weiview.tracking.tracking_workflow import build_tracks
            frame_count=0
            def detect(detection_kind,volume,params,spacing):
                nonlocal frame_count
                _check(cancel)
                # Overlap detection uses the portable Cells numerical defaults;
                # reuse their owner rather than define a second parameter set.
                if detection_kind=='cells':
                    params=validate_preset(dict(preset,kind='cells',params=params))['params']
                result=analyze(detection_kind,volume if slices is None else volume[slices],params,spacing)
                result=_global_result(result,slices,current.shape[-3:],spacing)
                emit('frame_done',frame=frame_count);frame_count+=1
                return result
            result=build_tracks(current,channel,p,detect,cancel=cancel)
            add_object(result,0);report['records']=_scalar_rows(result['rows'])
        elif kind=='coloc':
            from weiview.colocalization.coloc_workflow import build_coloc
            result=build_coloc(current,dict(channel_a=channel,channel_b=channel_b,
                threshold_a=p['threshold'],threshold_b=p['threshold_b'],threshold_mode='manual',
                frames='all',roi=preset['roi']['bounds'] if slices is not None else None),cancel=cancel)
            _check(cancel);add_object(result,0);report['records']=_metric_rows(result['frames'])
            # The existing numeric dtype accommodates binary 0/1 exactly. Do not
            # cast original channels merely to append a mask.
            pixels=np.concatenate((current.data,result['coloc'][:,None].astype(current.data.dtype)),axis=1)
            names=current.channel_names or [None]*current.n_channels
            new_name=f'Coloc {step["name"]}';suffix=2;base=new_name
            while new_name in names:new_name=f'{base} ({suffix})';suffix+=1
            report['details'].update(output_channel=current.n_channels,output_channel_name=new_name)
            current=_dataset(pixels,current,[*names,new_name])
            for frame in range(current.n_frames):emit('frame_done',frame=frame)
        else:
            for frame in range(current.n_frames):
                _check(cancel);volume=current.volume(frame,channel)
                result=analyze(kind,volume if slices is None else volume[slices],p,current.spacing)
                result=_global_result(result,slices,current.shape[-3:],current.spacing)
                result=apply_classifications(result,p,spacing=current.spacing,cancel=cancel)
                add_object(result,frame);report['records'].extend(_scalar_rows(result['rows'],frame))
                emit('frame_done',frame=frame)
        _check(cancel);report.update(status='ok',elapsed_s=time.perf_counter()-started)
        completed.append(report);emit('step_done')
    _check(cancel)
    return dict(dataset=current,objects=objects,steps=completed)
