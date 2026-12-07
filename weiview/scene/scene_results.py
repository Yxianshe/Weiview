"""One project-result decoder shared by reopening and selected-object import."""
import copy
from weiview.filaments.filament_io import ARRAY_KEYS, RECORD_KEYS, OPTIONAL_ARRAY_KEYS, OPTIONAL_RECORD_KEYS, SEED_ARRAY_KEYS, SPINE_ARRAY_KEYS
from weiview.surfaces.surface_mesh import ARRAY_KEYS as MESH_ARRAY_KEYS
from weiview.surfaces.surface_construction import ARRAY_KEYS as CONSTRUCTION_ARRAY_KEYS
from weiview.scene.external_objects import ARRAY_KEYS as EXTERNAL_ARRAY_KEYS, RECORD_KEYS as EXTERNAL_RECORD_KEYS

RESULT_ARRAY_KEYS=tuple(dict.fromkeys(('labels','radii_xyz',*ARRAY_KEYS,*OPTIONAL_ARRAY_KEYS,*SEED_ARRAY_KEYS,*SPINE_ARRAY_KEYS,*MESH_ARRAY_KEYS,*CONSTRUCTION_ARRAY_KEYS,*EXTERNAL_ARRAY_KEYS)))
RESULT_RECORD_KEYS=tuple(dict.fromkeys((*RECORD_KEYS,*OPTIONAL_RECORD_KEYS,'track_meta','lineage','spot_partition','spot_colocalization','imaris_import','summary','surface_construction',*EXTERNAL_RECORD_KEYS)))


def decode_result(record, arrays):
    """Read only this object's members; NumPy archives disallow pickle upstream."""
    result={'rows':copy.deepcopy(record.get('rows',[]))}
    for key in RESULT_RECORD_KEYS:
        if key in record:result[key]=copy.deepcopy(record[key])
    prefix=f'{record["id"]}_'
    available=set(arrays.files if hasattr(arrays,'files') else arrays)
    for key in RESULT_ARRAY_KEYS:
        if prefix+key in available:result[key]=arrays[prefix+key]
    if record.get('kind')=='external' or 'external_meta' in result or 'external_source' in result:
        if record.get('kind')!='external' or result['rows']:raise ValueError('外部来源不能用作科学实例结果。')
        from weiview.scene.external_objects import restore_external
        from weiview.scene.external_rendering import prepare_external_display
        result=restore_external(result)
        result['_external_display']=prepare_external_display(result)
    if prefix+'classifier_metadata' in available:
        from weiview.classification.pixel_classifier import model_from_arrays, ARRAY_KEYS as CLASSIFIER_KEYS
        result['classifier_model']=model_from_arrays({key:arrays[prefix+'classifier_'+key] for key in ('metadata',*CLASSIFIER_KEYS)})
        if prefix+'classifier_annotations' in available:
            result['classifier_annotations']=arrays[prefix+'classifier_annotations']
    return result
