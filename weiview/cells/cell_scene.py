"""Qt-free cell-model execution, calibrated placement and lossless bundles."""
import copy
import csv
import json
from pathlib import Path
import numpy as np


def resolve_cell_recipe(*args,**kwargs):
    from weiview.cells.cell_recipe import resolve_cell_recipe as resolve
    return resolve(*args,**kwargs)


def segment_cell_model(*args,**kwargs):
    from weiview.cells.cell_model import segment_cell_model as segment
    return segment(*args,**kwargs)


def _placed_result(result,shape,bounds,spacing):
    if 'radii_xyz' in result:
        from weiview.spots.spot_geometry import axes_for_spots
        axes_for_spots(result)
    placed={key:copy.deepcopy(value) for key,value in result.items() if key not in ('labels','points','radii')}
    offset=np.array([p[0] for p in bounds],float)*np.asarray(spacing) if bounds else np.zeros(3)
    if 'labels' in result:
        labels=result['labels']
        if bounds:
            expected=tuple(b-a+1 for a,b in bounds[::-1])
            if labels.shape!=expected:raise ValueError('ROI 标签尺寸与范围不一致。')
            labels=np.zeros(shape,dtype=labels.dtype)
            labels[tuple(slice(a,b+1) for a,b in bounds[::-1])]=result['labels']
        placed['labels']=labels
    if 'points' in result:
        placed['points']=np.asarray(result['points'])+offset
        placed['radii']=np.array(result['radii'],copy=True)
    for row in placed.get('rows',[]):
        for axis,key in enumerate(('x','y','z')):
            if key in row and row[key] is not None:row[key]=float(row[key])+float(offset[axis])
    return placed


def place_cell_model(model,shape,bounds=None,spacing=(1,1,1)):
    shape=tuple(int(v) for v in shape)
    if len(shape)!=3 or min(shape)<=0:raise ValueError('模型需非空 ZYX 输出尺寸。')
    if bounds:
        if len(bounds)!=3 or any(not 0<=a<=b<n for (a,b),n in zip(bounds,shape[::-1])):raise ValueError('ROI 超出图像范围。')
    result=dict(cells=_placed_result(model['cells'],shape,bounds,spacing),nuclei=None,vesicles=[],summary=copy.deepcopy(model.get('summary',{})))
    if model.get('nuclei') is not None:result['nuclei']=_placed_result(model['nuclei'],shape,bounds,spacing)
    result['vesicles']=[dict(name=item['name'],result=_placed_result(item['result'],shape,bounds,spacing)) for item in model.get('vesicles',[])]
    return result


def _local_spots(result,bounds,spacing,shape):
    axes=None
    if 'radii_xyz' in result:
        from weiview.spots.spot_geometry import axes_for_spots
        axes=axes_for_spots(result)
    points=np.asarray(result['points'],dtype=float)
    offset=np.array([a for a,b in bounds],float)*np.asarray(spacing) if bounds else np.zeros(3)
    local=points-offset
    upper=(np.asarray(shape)[::-1]-1)*np.asarray(spacing)
    tolerance=8*np.finfo(float).eps*np.maximum(1,np.maximum(np.abs(points),np.maximum(np.abs(offset),upper)))
    keep=np.all((local>=-tolerance)&(local<=upper+tolerance),axis=1)
    local=np.clip(local,0,upper)
    rows=[copy.deepcopy(row) for row,selected in zip(result['rows'],keep) if selected]
    for row,point in zip(rows,local[keep]):
        row.update(zip(('x','y','z'),map(float,point)))
    output=dict(points=local[keep].copy(),radii=np.asarray(result['radii'])[keep].copy(),rows=rows)
    if axes is not None:output['radii_xyz']=axes[keep].copy()
    return output


def compute_cell_model(dataset,recipe,*,frame=0,use_roi=False,objects=()):
    resolved=resolve_cell_recipe(recipe,dataset,objects=objects,frame=frame)
    recipe=resolved['recipe'];body=recipe['body'];nuclei=recipe.get('nuclei')
    bounds=resolved['roi_bounds'] if use_roi else None
    selection=tuple(slice(a,b+1) for a,b in bounds[::-1]) if bounds else (slice(None),)*3
    source=dataset.volume(frame,resolved['body_channel'])[selection]
    kwargs=dict(spacing=dataset.spacing,body_mode=body['mode'],body_threshold=body['threshold'],body_sigma=body['sigma'],
        body_background_sigma=body['background_sigma'],body_seed_distance=body['seed_distance'],min_cell_voxels=body['min_voxels'])
    body_object=resolved.get('body_object')
    if body_object is not None:kwargs['body_labels']=body_object['result']['labels'][selection]
    if resolved['nucleus_channel'] is not None:
        kwargs.update(nucleus=dataset.volume(frame,resolved['nucleus_channel'])[selection],nucleus_threshold=nuclei['threshold'],
            nucleus_sigma=nuclei['sigma'],nucleus_background_sigma=nuclei['background_sigma'],
            nucleus_split_distance=nuclei['split_distance'],min_nucleus_voxels=nuclei['min_voxels'])
        if resolved['nucleus_object'] is not None:kwargs['nucleus_labels']=resolved['nucleus_object']['result']['labels'][selection]
    types=[]
    for item in resolved['vesicles']:
        spec={key:item[key] for key in ('name','diameter','threshold','background_sigma')}
        spec['volume']=dataset.volume(frame,item['channel'])[selection]
        if item.get('object') is not None:spec['result']=_local_spots(item['object']['result'],bounds,dataset.spacing,source.shape)
        types.append(spec)
    kwargs['vesicles']=types
    model=segment_cell_model(source,**kwargs)
    if body_object is not None:
        annotations={int(row['id']):{key:row[key] for key in ('label','custom_label') if key in row}
                     for row in body_object['result'].get('rows',[])}
        for row in model['cells']['rows']:row.update(annotations.get(row['id'],{}))
    model=place_cell_model(model,dataset.shape[-3:],bounds,dataset.spacing)
    return dict(model=model,recipe=recipe,body_channel=resolved['body_channel'],nucleus_channel=resolved['nucleus_channel'],
        vesicle_channels=[item['channel'] for item in resolved['vesicles']],frame=frame,source=dataset.source,
        spacing=tuple(dataset.spacing),unit=dataset.unit,shape=tuple(dataset.shape[-3:]),bounds=bounds,dataset=dataset)


def component_specs(prepared):
    model=prepared['model']
    result=[dict(role='body',kind='cells',name='胞体',channel=prepared['body_channel'],result=model['cells'])]
    if model.get('nuclei') is not None:
        result.append(dict(role='nuclei',kind='surface',name='细胞核',channel=prepared['nucleus_channel'],result=model['nuclei']))
    for i,item in enumerate(model.get('vesicles',[])):
        result.append(dict(role=f'vesicles:{i}',kind='spots',name=item['name'],channel=prepared['vesicle_channels'][i],result=item['result']))
    return result


def _json_value(value):
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,(tuple,list)):return [_json_value(v) for v in value]
    if isinstance(value,dict):return {str(k):_json_value(v) for k,v in value.items()}
    return value


def _write_rows(path,rows):
    fields=list(dict.fromkeys(['id',*(key for row in rows for key in row)]))
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def export_cell_model_bundle(path,prepared):
    path=Path(path)
    if path.suffix.lower()!='.npz':path=Path(str(path)+'.npz')
    model=prepared['model'];arrays={'cells':np.asarray(model['cells']['labels'])}
    meta={key:_json_value(prepared[key]) for key in ('recipe','body_channel','nucleus_channel','vesicle_channels','frame','source','spacing','unit','shape','bounds')}
    meta.update(format='weiview.cell_model',version=1,cells_rows=_json_value(model['cells']['rows']),
                nuclei_rows=None,vesicles=[],summary=_json_value(model.get('summary',{})))
    if 'scene_components' in prepared:meta['scene_components']=_json_value(prepared['scene_components'])
    if model.get('nuclei') is not None:
        arrays['nuclei']=np.asarray(model['nuclei']['labels']);meta['nuclei_rows']=_json_value(model['nuclei']['rows'])
    for i,item in enumerate(model.get('vesicles',[])):
        arrays[f'vesicles_{i}_points']=np.asarray(item['result']['points'])
        arrays[f'vesicles_{i}_radii']=np.asarray(item['result']['radii'])
        component=dict(name=item['name'],rows=_json_value(item['result']['rows']))
        if 'radii_xyz' in item['result']:
            from weiview.spots.spot_geometry import axes_for_spots
            arrays[f'vesicles_{i}_radii_xyz']=axes_for_spots(item['result'])
            component['geometry']='z_ellipsoid'
            # Version 1 readers reject this instead of silently dropping the Z axis.
            meta['version']=2
        meta['vesicles'].append(component)
    encoded=json.dumps(meta,ensure_ascii=False,allow_nan=False,indent=2)
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,metadata=np.array(encoded),**arrays)
    manifest=path.with_suffix('.json');manifest.write_text(encoded,encoding='utf-8')
    outputs=[path,manifest]
    root=path.with_suffix('')
    for suffix,result in [('cells',model['cells']),('nuclei',model.get('nuclei'))]:
        if result is not None:
            table=Path(str(root)+f'.{suffix}.csv');_write_rows(table,result['rows']);outputs.append(table)
    for i,item in enumerate(model.get('vesicles',[])):
        table=Path(str(root)+f'.vesicles-{i+1}.csv');_write_rows(table,item['result']['rows']);outputs.append(table)
    return outputs


def load_cell_model_bundle(path):
    try:
        with np.load(path,allow_pickle=False) as archive:
            meta=json.loads(str(archive['metadata'].item()))
            if meta.get('format')!='weiview.cell_model' or meta.get('version') not in (1,2):raise ValueError('不是受支持的 Cells 模型文件。')
            shape=tuple(meta['shape']);labels=archive['cells']
            if len(shape)!=3 or labels.shape!=shape or labels.dtype.kind not in 'ui':raise ValueError('Cells 标签尺寸或类型不一致。')
            model=dict(cells=dict(labels=labels,rows=meta['cells_rows']),nuclei=None,vesicles=[],summary=meta['summary'])
            if meta['nuclei_rows'] is not None:
                nuclei=archive['nuclei']
                if nuclei.shape!=shape or nuclei.dtype.kind not in 'ui':raise ValueError('细胞核标签尺寸或类型不一致。')
                model['nuclei']=dict(labels=nuclei,rows=meta['nuclei_rows'])
            for i,item in enumerate(meta['vesicles']):
                points=archive[f'vesicles_{i}_points'];radii=archive[f'vesicles_{i}_radii']
                if points.shape!=(len(item['rows']),3) or radii.shape!=(len(item['rows']),):raise ValueError('囊泡数组与统计行未对齐。')
                if not np.isfinite(points).all() or not np.isfinite(radii).all() or np.any(radii<0):raise ValueError('囊泡中心或半径无效。')
                result=dict(points=points,radii=radii,rows=item['rows'])
                geometry=item.get('geometry','sphere');key=f'vesicles_{i}_radii_xyz'
                if geometry=='z_ellipsoid' and meta['version']==2:
                    from weiview.spots.spot_geometry import axes_for_spots
                    result['radii_xyz']=archive[key]
                    axes_for_spots(result)
                elif geometry!='sphere' or key in archive.files:
                    raise ValueError('囊泡几何类型与半轴数组不一致。')
                model['vesicles'].append(dict(name=item['name'],result=result))
    except (KeyError,TypeError,json.JSONDecodeError) as exc:raise ValueError('Cells 模型文件缺少必需数据或元数据。') from exc
    prepared={key:meta[key] for key in ('recipe','body_channel','nucleus_channel','vesicle_channels','frame','source','spacing','unit','shape','bounds')}
    prepared['model']=model
    if 'scene_components' in meta:prepared['scene_components']=meta['scene_components']
    return prepared


def independent_component_result(obj,dataset):
    """Conversion produces ordinary editable objects, preserving frozen inputs."""
    source=obj['result']
    if 'labels' in source:
        from weiview.analysis.analysis import measure_labels
        result=measure_labels(source['labels'],dataset.volume(obj['frame'],obj['channel']),dataset.spacing)
        names={row['id']:row.get('label','') for row in source['rows']}
        for row in result['rows']:row['label']=names.get(row['id'],'')
        return result
    result=copy.deepcopy(source)
    for row in result['rows']:
        for field in ('cell_id','nucleus_id','location'):row.pop(field,None)
    return result
