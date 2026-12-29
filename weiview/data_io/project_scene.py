"""Encode or validate the scientific state of one project scene."""

from copy import deepcopy
from math import isfinite

from weiview.rendering.render_modes import DEFAULT_RENDER_MODE
from weiview.scene.scene_results import RESULT_ARRAY_KEYS, RESULT_RECORD_KEYS
from weiview.surfaces.surface_mesh import is_mesh_result


def encode_project_scene(dataset, state, results, pair=None):
    """Capture one scene without copying its immutable scientific arrays."""
    from weiview.animation.animation_coloring import validate_keyframe_colorings
    from weiview.animation.animation_text import normalize_text_keys
    from weiview.surfaces.surface_construction import constructed_mesh

    state = deepcopy(state)
    records = state['objects']
    results = tuple(results)
    validate_keyframe_colorings([dict(record, result=result) for record, result in zip(records, results)], state['keyframes'])
    normalize_text_keys(state['keyframes'])
    arrays = {}
    if 'scalar_display' in state:
        arrays['flim_scalar'] = pair['time_series']['values'] if pair.get('time_series') else pair['lifetime']
        state['scalar_display']['array_key'] = 'flim_scalar'
    for record, result in zip(records, results):
        constructed_mesh(result, dataset.spacing)
        if is_mesh_result(result) or record['kind'] == 'external':
            from weiview.data_io.object_import import _validate_result, dataset_metadata
            _validate_result(record, result, dataset_metadata(dataset))
        if 'radii_xyz' in result:
            if record['kind'] != 'spots':
                raise ValueError('XYZ斑点半轴只能属于斑点对象。')
            from weiview.spots.spot_geometry import axes_for_spots
            axes_for_spots(result)
        record['rows'] = deepcopy(result.get('rows', []))
        for key in RESULT_RECORD_KEYS:
            if key != 'rows' and key in result:
                record[key] = deepcopy(result[key])
        prefix = f'{record["id"]}_'
        for key in RESULT_ARRAY_KEYS:
            if key in result:
                arrays[prefix + key] = result[key]
        if 'classifier_model' in result:
            from weiview.classification.pixel_classifier import model_arrays
            for key, value in model_arrays(result['classifier_model']).items():
                arrays[prefix + 'classifier_' + key] = value
            if 'classifier_annotations' in result:
                arrays[prefix + 'classifier_annotations'] = result['classifier_annotations']
    return state, arrays


def prepare_project_scalar(state, scalar, *, cancel, progress):
    """Build the saved FLIM view before replacing the current scene."""
    if scalar is None:
        return None
    from weiview.scalar.lifetime_dialog import LifetimeDialog
    pair, settings = scalar
    frame = state['scalar_display']['frame'] if pair.get('time_series') else 0
    return LifetimeDialog.prepare_first_display(dict(pair, mask_frame=frame), settings,
                                                cancel=cancel, progress=progress)


def decode_project_scene(ds, state, arrays, project_dir, *, cancel=None):
    """Use the same validation for the active scene and archived volumes."""
    scalar=None
    if 'scalar_display' in state:
        from weiview.scalar.lifetime_data import load_project_scalar
        from weiview.scalar.lifetime_dialog import display_config
        pair=load_project_scalar(state['scalar_display'],ds,project_dir,arrays=arrays,cancel=cancel)
        scalar=(pair,display_config(pair,state['scalar_display']['settings']))
    from weiview.rendering.render_modes import validate_render_mode
    state['render_mode']=validate_render_mode(state.get('render_mode',DEFAULT_RENDER_MODE))
    from weiview.rendering.volume_transfer import normalize_profiles
    for channels in [state.get('channels',[])]+[key.get('channels',[]) for key in state.get('keyframes',[])]:
        for channel in channels:
            if 'volume_transfer' in channel:normalize_profiles(channel['volume_transfer'])
    from weiview.scene.scene_appearance import normalize_scene_appearance
    state['scene_appearance']=normalize_scene_appearance(state.get('scene_appearance'))
    from weiview.scene.scene_text_core import normalize_settings as normalize_scene_text
    state['scene_text']=normalize_scene_text(state.get('scene_text'))
    from weiview.scene.object_materials import validate_material
    for record in state.get('objects',[]):
        if 'material' in record:record['material']=validate_material(record['material'])
        if 'scalar_colors' in record:
            from weiview.scene.object_scalar_colors import normalize_settings
            if record.get('kind') not in ('surface','cells','spots'):raise ValueError('统计色带仅适用于Surface、Cells或Spots。')
            record['scalar_colors']=normalize_settings(record['scalar_colors'])
        if 'spot_display_scale' in record:
            from weiview.spots.spot_display import validate_spot_scale
            if record.get('kind')!='spots':raise ValueError('显示直径比例仅适用于斑点。')
            record['spot_display_scale']=validate_spot_scale(record['spot_display_scale'])
        if 'spot_display' in record:
            from weiview.spots.spot_display import validate_spot_display
            if record.get('kind')!='spots':raise ValueError('斑点显示模式仅适用于斑点。')
            record['spot_display']=validate_spot_display(record['spot_display'])
    from weiview.scene.roi_box_core import read_regions, validate_bounds, world_edges
    full_roi=tuple((0,n-1) for n in ds.shape[-3:][::-1])
    state['roi']=validate_bounds(state.get('roi',full_roi),ds.shape[-3:])
    state['saved_regions'] = read_regions(state.get('saved_regions', ()), ds.shape[-3:])
    world_edges(state['roi'],ds.shape[-3:],ds.spacing)
    view=state.get('workspace_view')
    if view is not None:
        if not isinstance(view,dict) or view.get('mode') not in ('3d','slice','section') or view.get('plane') not in ('XY','XZ','YZ'):
            raise ValueError('工程中的工作区视图或切片方向无效。')
        indices=view.get('indices')
        if (not isinstance(indices,(list,tuple)) or len(indices)!=3
                or any(type(i) is not int or not 0<=i<n for i,n in zip(indices,ds.shape[-3:][::-1]))):
            raise ValueError('工程中的切片位置超出图像范围。')
        viewports = view.get('viewports', {})
        if not isinstance(viewports, dict):
            raise ValueError('工程中的切片缩放设置无效。')
        for plane, viewport in viewports.items():
            if plane not in ('XY','XZ','YZ') or not isinstance(viewport, dict):
                raise ValueError('工程中的切片缩放设置无效。')
            scale, center = viewport.get('scale'), viewport.get('center')
            if (type(scale) not in (int,float) or not isfinite(scale) or scale <= 0
                    or not isinstance(center,(list,tuple)) or len(center) != 2
                    or any(type(value) not in (int,float) or not isfinite(value) for value in center)):
                raise ValueError('工程中的切片缩放比例或中心坐标无效。')
    from weiview.measurements.measurement_core import validate_records
    state['measurement_records']=validate_records(state.get('measurement_records',[]),shape=ds.shape,spacing=ds.spacing,unit=ds.unit)
    maximum=max((r['id'] for r in state['measurement_records']),default=0)
    identity=state.get('measurement_next_id',maximum+1)
    if type(identity) is not int or identity<=maximum:raise ValueError('测量下一个 ID 无效。')
    state['measurement_next_id']=identity
    from weiview.time.temporal_creation import normalize_scope, resolve_frames
    scope=normalize_scope(state.get('creation_time_scope'))
    if type(state.get('creation_full_image_final',False)) is not bool:raise ValueError('完成时全图选项必须为布尔值。')
    resolve_frames(scope,ds.n_frames,max(0,min(state.get('frame',0),ds.n_frames-1)))
    state['creation_time_scope']=scope
    from weiview.preprocessing.flatfield_workflow import normalize_parameters as normalize_flatfield
    field=state.get('flatfield_parameters')
    state['flatfield_parameters']=normalize_flatfield(field) if field is not None else None
    from weiview.preprocessing.image_process_core import normalize_parameters as normalize_processing
    processing=state.get('image_process_parameters')
    state['image_process_parameters']=normalize_processing(processing) if processing is not None else None
    from weiview.preprocessing.measured_psf_workflow import normalize_parameters as normalize_psf
    measured=state.get('measured_psf_parameters')
    state['measured_psf_parameters']=normalize_psf(measured) if measured is not None else None
    from weiview.classification.classifications import normalize_config
    profiles=state.get('classification_profiles',{})
    if not isinstance(profiles,dict) or any(k not in ('spots','surface','cells') for k in profiles):raise ValueError('Invalid classification profiles')
    state['classification_profiles']={k:normalize_config(v,portable=True) for k,v in profiles.items()}
    enabled=state.get('classification_enabled_kinds',[])
    if not isinstance(enabled,list) or any(k not in profiles for k in enabled):raise ValueError('Invalid enabled classification profiles')
    records=state.get('mask_channel_records',[])
    if not isinstance(records,list) or any(not isinstance(r,dict) or isinstance(r.get('channel'),bool) or not isinstance(r.get('channel'),int) or not 0<=r['channel']<ds.n_channels or not isinstance(r.get('source_object'),dict) for r in records):raise ValueError('Invalid mask channel records')
    if records:
        from weiview.preprocessing.mask_channel_core import normalize_parameters
        for record in records:record['parameters']=normalize_parameters(record['parameters'])
    from weiview.scene.scene_results import decode_result
    from weiview.filaments.filament_annotations import validate_labels
    prepared=[]
    for obj in state.get('objects',[]):
        result=decode_result(obj,arrays)
        if is_mesh_result(result) or obj['kind'] in ('surface','cells','external'):
            from weiview.data_io.object_import import _validate_result, dataset_metadata
            _validate_result(obj,result,dataset_metadata(ds))
        if obj['kind']=='filaments' and 'filament_meta' in result:validate_labels(result)
        prepared.append((obj,result))
    from weiview.animation.animation_coloring import validate_keyframe_colorings
    styles=validate_keyframe_colorings([dict(obj,result=result) for obj,result in prepared],state.get('keyframes',[]))
    from weiview.animation.animation_text import normalize_text_keys
    text_settings=normalize_text_keys(state.get('keyframes',[]))
    for key,text in zip(state.get('keyframes',[]),text_settings):
        if text is not None:key['scene_text']=text
    for key,appearance in zip(state.get('keyframes',[]),styles):
        if appearance is not None:key['object_appearance']=appearance
    return ds,state,prepared,scalar
