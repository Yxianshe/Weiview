"""Qt-free object-relation composition, selection and portable metadata IO."""
import copy,csv,json
from collections.abc import Mapping
from pathlib import Path
import numpy as np


def validate_parameters(parameters):
    mode=parameters.get('mode','center');distance=float(parameters.get('max_distance',0.));contacts=parameters.get('contacts',True)
    if mode not in ('center','boundary','filament_centerline','filament_boundary','spots_in_labels'):raise ValueError('请选择有效的对象距离定义。')
    if not np.isfinite(distance) or distance<0:raise ValueError('邻近距离须为有限非负数。')
    if not isinstance(contacts,(bool,np.bool_)):raise ValueError('接触计算选项须为布尔值。')
    if mode=='spots_in_labels':return dict(mode=mode,max_distance=0.,contacts=False)
    return dict(mode=mode,max_distance=distance,contacts=bool(contacts) if not mode.startswith('filament_') else False)


def eligible(obj):
    kind=obj.get('kind');result=obj.get('result',{})
    return kind in ('surface','cells','spots') and ('labels' in result or kind=='spots' and 'points' in result) or kind=='filaments' and all(k in result for k in ('points','edges','radii','node_ids','edge_ids','segment_ids','node_component_ids'))


def check_sources(a,b,parameters=None):
    if not eligible(a) or not eligible(b):raise ValueError('请选择有效的 Spots、标签对象或 Filament 主图。')
    mode=(parameters or {}).get('mode','center')
    if mode=='spots_in_labels':
        if (a['kind']!='spots' or b['kind'] not in ('surface','cells') or 'labels' not in b['result']
                or 'labels' in a['result'] or 'edges' in a['result'] or 'edges' in b['result']):
            raise ValueError('表面内 Spots 分组需要 A 为 Spots、B 为标签表面或 Cells 组件。')
        if a is b or a.get('id')==b.get('id') or a.get('scene_uid') and a.get('scene_uid')==b.get('scene_uid'):
            raise ValueError('Spots 与标签来源必须不同。')
        if any(isinstance(obj['frame'],(bool,np.bool_)) or not isinstance(obj['frame'],(int,np.integer)) for obj in (a,b)):
            raise ValueError('来源 A/B 必须属于同一非负整数时间帧。')
    elif mode.startswith('filament_'):
        if a['kind']!='spots' or b['kind']!='filaments':raise ValueError('Filament 距离需要 A 为 Spots、B 为 Filament 主图。')
    elif a['kind']=='filaments' or b['kind']=='filaments':raise ValueError('Filament 主图请使用专用中心线距离或带半径实体间距。')
    if a['frame']<0 or a['frame']!=b['frame']:raise ValueError('来源 A/B 必须属于同一时间帧。')


def object_context(obj):
    context={key:copy.deepcopy(obj[key]) for key in ('id','name','kind','frame','channel')}
    if obj.get('scene_uid'):context['scene_uid']=obj['scene_uid']
    return context


def record_source(objects,saved):
    identity=saved.get('scene_uid')
    matches=[obj for obj in objects if identity and obj.get('scene_uid')==identity and all(obj[key]==saved[key] for key in ('kind','frame','channel'))]
    return matches[0] if len(matches)==1 else None


def _validate_spot_geometry(result,arrays,cancel=None):
    """Check catalog geometry without float-casting or copying caller arrays."""
    from weiview.scene.object_ops import _number
    points,radii=arrays['points'],arrays['radii']
    for start in range(0,len(points),65536):
        if cancel is not None and cancel():raise InterruptedError('已取消。')
        stop=start+65536
        if not np.isfinite(points[start:stop]).all() or not np.isfinite(radii[start:stop]).all() or np.any(radii[start:stop]<0):
            raise ValueError('Spots points/radii must be finite, nonnegative and row-aligned')
        for row,point in zip(result['rows'][start:stop],points[start:stop]):
            if any(_number(row.get(axis),'row '+axis)!=value for axis,value in zip('xyz',point.tolist())):
                raise ValueError('Spots points must agree with row XYZ coordinates')


def _label_row_ids(result,cancel=None):
    """Validate only metadata IDs; Core already scanned/counts the labels."""
    from weiview.scene.object_ops import _integer
    rows=result.get('rows')
    if not isinstance(rows,(list,tuple)):raise ValueError('Target rows must contain label IDs')
    ids=set()
    for index,row in enumerate(rows):
        if index%65536==0 and cancel is not None and cancel():raise InterruptedError('已取消。')
        if not isinstance(row,Mapping):raise ValueError('Target rows must contain label IDs')
        ident=_integer(row.get('id'),'target row id',1,2**64-1)
        if ident in ids:raise ValueError('Target row IDs must be unique')
        ids.add(ident)
    return ids


def build_relations(source,target,spacing,parameters,*,same=False,cancel=None):
    from weiview.colocalization.object_relations import nearest_relations
    from weiview.scene.label_contacts import label_contacts
    p=validate_parameters(parameters)
    if cancel and cancel():raise InterruptedError('已取消。')
    if p['mode']=='spots_in_labels':
        from weiview.scene.object_ops import _result_arrays
        from weiview.spots.spot_label_membership import split_spots_by_labels
        if same or source is target:raise ValueError('Spots 与标签来源必须不同。')
        if 'labels' in source or 'edges' in source or 'labels' not in target or 'edges' in target or 'points' in target:
            raise ValueError('表面内 Spots 分组需要 Spots 和标签数组。')
        arrays,ids=_result_arrays(source)
        _validate_spot_geometry(source,arrays,cancel)
        result=split_spots_by_labels(arrays['points'],ids,target['labels'],spacing,cancel=cancel)
        if _label_row_ids(target,cancel)!={group['id_b'] for group in result['groups']}:
            raise ValueError('Nonzero target label IDs must exactly match target row IDs')
        if cancel and cancel():raise InterruptedError('已取消。')
        return dict(parameters=p,rows=result['rows'],contacts=[],groups=result['groups'],
                    summary=dict(result['summary'],mode=p['mode'],contacts_available=False,contact_pairs=0))
    if p['mode'].startswith('filament_'):
        from weiview.filaments.filament_proximity import filament_proximity
        values=np.asarray(spacing)
        if values.shape!=(3,) or values.dtype.kind not in 'uif' or not np.isfinite(values).all() or np.any(values<=0):raise ValueError('spacing必须为三个有限正XYZ值。')
        if same:raise ValueError('Spots与Filament来源必须不同。')
        result=filament_proximity(source,target,mode=p['mode'].removeprefix('filament_'),max_distance=p['max_distance'],cancel=cancel)
        return dict(parameters=p,rows=result['rows'],contacts=[],summary=dict(result['summary'],mode=p['mode'],contacts_available=False,contact_pairs=0))
    result=nearest_relations(source,target,spacing,mode=p['mode'],max_distance=p['max_distance'],same=same,cancel=cancel)
    contacts=[];available='labels' in source and 'labels' in target
    if p['contacts'] and available:contacts=label_contacts(source['labels'],target['labels'],spacing,same=same,cancel=cancel)
    if cancel and cancel():raise InterruptedError('已取消。')
    return dict(parameters=p,rows=result['rows'],contacts=contacts,summary=dict(result['summary'],contacts_available=available,contact_pairs=len(contacts)))


def copy_source(result,ids):
    from weiview.scene.object_ops import select_result
    return select_result(result,ids)


def _json(value):
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,np.ndarray):return value.tolist()
    raise TypeError(type(value).__name__)


def save_parameters(path,parameters,context):
    payload=dict(version=1,kind='object_relations',parameters=validate_parameters(parameters),context=context)
    Path(path).write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False,default=_json)+'\n',encoding='utf-8')


def load_parameters(path):
    payload=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if payload.get('version')!=1 or payload.get('kind')!='object_relations':raise ValueError('不是支持的对象关系参数文件。')
    payload['parameters']=validate_parameters(payload['parameters'])
    return payload


def resolve_parameters(objects,payload,unit):
    from weiview.analysis.presets import _unit_key
    context=payload['context']
    if _unit_key(unit)!=_unit_key(context['unit']):raise ValueError('距离参数单位不同，需明确调整后再应用。')
    chosen=[]
    for side in ('a','b'):
        saved=context[side]
        matches=[obj for obj in objects if eligible(obj) and all(obj[key]==saved[key] for key in ('name','kind','frame'))]
        if len(matches)!=1:raise ValueError('无法唯一匹配来源 '+side.upper()+'，请按名称/类型/时间重新选择。')
        chosen.append(matches[0])
    parameters=validate_parameters(payload['parameters']);check_sources(*chosen,parameters)
    return chosen[0]['id'],chosen[1]['id'],parameters


def _write_csv(path,rows,defaults,metadata):
    columns=[*metadata,*(list(dict.fromkeys(key for row in rows for key in row)) or defaults)]
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader()
        for row in rows:writer.writerow(dict(metadata,**row))


def export_results(path,result,context):
    path=Path(path);partition=result['parameters']['mode']=='spots_in_labels'
    files=[path.with_suffix('.json'),path.with_suffix('.csv'),path.with_name(path.stem+('-groups.csv' if partition else '-contacts.csv'))]
    payload=dict(version=1,kind='object_relations_result',context=context,**{key:result[key] for key in ('parameters','summary','rows','contacts')})
    if partition:payload['groups']=result['groups']
    text=json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False,default=_json)+'\n'
    metadata=dict(frame=context['a']['frame'],source_a=context['a']['name'],source_b=context['b']['name'],length_unit=context['unit'])
    row_metadata=dict(metadata,mode=result['parameters']['mode'],max_distance=result['parameters']['max_distance'])
    if partition:row_metadata['distance_role']='containment_witness'
    files[0].write_text(text,encoding='utf-8');_write_csv(files[1],result['rows'],['id','target_id','distance','within_distance'],row_metadata)
    if partition:
        _write_csv(files[2],result['groups'],['id_b','spot_count','voxel_count','volume','density'],dict(metadata,volume_unit=context['unit']+'^3',density_unit='1/'+context['unit']+'^3'))
    else:
        _write_csv(files[2],result['contacts'],['id_a','id_b','overlap_voxels','overlap_volume','shared_face_area'],dict(metadata,area_unit=context['unit']+'^2',volume_unit=context['unit']+'^3'))
    return files
