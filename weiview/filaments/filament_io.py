"""Lossless filament graph arrays and portable geometry/provenance exports."""
import csv
import json
from pathlib import Path
import numpy as np
from weiview.filaments.filament_spines import SPINE_ARRAY_KEYS


ARRAY_KEYS=('points','edges','radii','node_ids','edge_ids','edge_types','segment_ids','node_degrees','node_component_ids')
RECORD_KEYS=('rows','branches','filament_meta')
SOMA_ARRAY_KEYS=('soma_labels','soma_points','soma_radii','soma_ids','node_soma_ids')
SEED_ARRAY_KEYS=('seed_points','seed_radii','seed_ids','seed_scores','seed_manual','seed_labels','seed_predictions','seed_features')
OPTIONAL_ARRAY_KEYS=SOMA_ARRAY_KEYS  # Preserve the 0.7 public soma-only contract.
OPTIONAL_RECORD_KEYS=('somas',)


def _json(value):
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,dict):return {str(k):_json(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [_json(v) for v in value]
    return value


def _check_soma(result,context):
    """Validate only the optional extension; never add defaults to old graphs."""
    keys=(*SOMA_ARRAY_KEYS,*OPTIONAL_RECORD_KEYS)
    present=[key in result for key in keys]
    if not any(present):return
    if not all(present):raise ValueError('soma extension must contain all optional arrays and records')
    labels=np.asarray(result['soma_labels']);ids=np.asarray(result['soma_ids'])
    if ids.ndim!=1:raise ValueError('soma_ids must be a one-dimensional int64 array')
    s=len(ids)
    if labels.dtype!=np.dtype('uint32') or labels.shape!=tuple(context['shape']):
        raise ValueError('soma_labels must be uint32 with the source ZYX shape')
    if ids.dtype!=np.dtype('int64') or ids.shape!=(s,) or np.any(ids<=0) or len(np.unique(ids))!=s:
        raise ValueError('soma_ids must be unique positive int64 IDs')
    label_ids=np.unique(labels);label_ids=label_ids[label_ids!=0]
    if not np.array_equal(label_ids,np.sort(ids)):
        raise ValueError('soma_labels and soma_ids must reference the same somas')
    for key,shape in (('soma_points',(s,3)),('soma_radii',(s,))):
        values=np.asarray(result[key])
        if values.dtype!=np.dtype('float64') or values.shape!=shape or not np.isfinite(values).all():
            raise ValueError(f'{key} must be aligned finite float64 data')
    if np.any(result['soma_radii']<0):raise ValueError('soma_radii must be nonnegative')
    associated=np.asarray(result['node_soma_ids'])
    if associated.dtype!=np.dtype('int64') or associated.shape!=(len(result['points']),) or not np.isin(associated,np.r_[0,ids]).all():
        raise ValueError('node_soma_ids must align with nodes and reference soma_ids or zero')
    try:
        rows=result['somas']
        if not isinstance(rows,list) or len(rows)!=s:raise ValueError('somas rows must align with soma_ids')
        row_ids=[row['id'] for row in rows]
        if any(isinstance(i,(bool,np.bool_)) or not isinstance(i,(int,np.integer)) for i in row_ids) or sorted(row_ids)!=sorted(ids.tolist()):
            raise ValueError('somas rows must have unique matching soma IDs')
        meta=result['filament_meta']['soma'];spacing=np.asarray(meta['spacing'],dtype=float)
        if spacing.shape!=(3,) or not np.isfinite(spacing).all() or np.any(spacing<=0) or not np.allclose(spacing,context['spacing'],rtol=1e-12,atol=0):
            raise ValueError('soma spacing must match positive source XYZ calibration')
        if 'shape' in meta and tuple(meta['shape'])!=tuple(context['shape']):
            raise ValueError('soma source shape must match the source volume')
        # attach_somas stores provenance in meta.source. Also check older
        # top-level fields when supplied, without changing their serialization.
        for source in (meta,meta.get('source',{})):
            if not isinstance(source,dict):raise ValueError('soma source must be a provenance dictionary')
            if 'unit' in source and source['unit']!=context['unit']:
                raise ValueError('soma unit must match source calibration')
            if 'frame' in source:
                frame=source['frame']
                if isinstance(frame,(bool,np.bool_)) or not isinstance(frame,(int,np.integer)) or frame!=context['frame']:
                    raise ValueError('soma frame must match the source volume')
            # Detection may deliberately use a different channel from the graph.
            if 'channel' in source:
                channel=source['channel'];index=channel['index']
                if isinstance(index,(bool,np.bool_)) or not isinstance(index,(int,np.integer)) or index<0 or (channel.get('name') is not None and not isinstance(channel['name'],str)):
                    raise ValueError('soma source channel is invalid')
    except (KeyError,TypeError,IndexError) as exc:
        raise ValueError('soma extension needs ID rows and source spacing metadata') from exc


def _check(result,context):
    try:
        points=np.asarray(result['points']);edges=np.asarray(result['edges']);n=len(points);m=len(edges)
        if points.shape!=(n,3) or points.dtype.kind not in 'uif' or not np.isfinite(points).all():raise ValueError('节点必须为有限物理 XYZ 坐标。')
        if edges.shape!=(m,2) or edges.dtype.kind not in 'iu' or np.any(edges<0) or np.any(edges>=n):raise ValueError('边引用了不存在的节点。')
        for key,size in (('node_ids',n),('edge_ids',m)):
            ids=np.asarray(result[key])
            if ids.shape!=(size,) or ids.dtype.kind not in 'iu' or np.any(ids<=0) or len(np.unique(ids))!=size:raise ValueError('节点和边必须具有唯一正 ID。')
        radii=np.asarray(result['radii']);types=np.asarray(result['edge_types']);segments=np.asarray(result['segment_ids'])
        if radii.shape!=(n,) or radii.dtype.kind not in 'uif' or not np.isfinite(radii).all() or np.any(radii<0):raise ValueError('节点半径必须有限且非负。')
        if types.shape!=(m,) or types.dtype.kind not in 'iu' or np.any((types!=0)&(types!=1)):raise ValueError('边类型必须为 0 或 1。')
        if segments.shape!=(m,) or segments.dtype.kind not in 'iu' or np.any(segments<=0):raise ValueError('分支 ID 与边不对应。')
        for key in ('node_degrees','node_component_ids'):
            values=np.asarray(result[key])
            if values.shape!=(n,) or values.dtype.kind not in 'iu' or np.any(values<0):raise ValueError('节点拓扑数组与节点不对应。')
        if not isinstance(result['rows'],list) or not isinstance(result['branches'],list) or result['filament_meta']['version']!=1:raise ValueError('缺少图统计或版本信息。')
        if set(int(r['id']) for r in result['branches'])!=set(map(int,np.unique(segments))):raise ValueError('分支统计与图数组不对应。')
        shape=context['shape'];spacing=context['spacing']
        if len(shape)!=3 or any(isinstance(v,bool) or int(v)!=v or v<=0 for v in shape):raise ValueError('源数据必须具有非空 ZYX 尺寸。')
        if len(spacing)!=3 or not np.isfinite(spacing).all() or min(spacing)<=0:raise ValueError('源数据需要正 XYZ 间距。')
        if not isinstance(context['unit'],str) or not context['unit'].strip():raise ValueError('缺少长度单位。')
        if isinstance(context['frame'],bool) or int(context['frame'])!=context['frame'] or context['frame']<0:raise ValueError('时间帧无效。')
        channel=context['channel']
        if isinstance(channel['index'],bool) or int(channel['index'])!=channel['index'] or channel['index']<0:raise ValueError('源通道索引无效。')
        if channel['name'] is not None and not isinstance(channel['name'],str):raise ValueError('源通道名称无效。')
    except (KeyError,TypeError,IndexError) as exc:raise ValueError('丝状图缺少必需数组、统计或标定。') from exc
    _check_soma(result,context)
    _check_seeds(result,context)
    _check_spines(result,context)
    from weiview.filaments.filament_annotations import validate_labels
    validate_labels(result)


def _check_spines(result,context):
    present=[key in result for key in SPINE_ARRAY_KEYS]
    if not any(present):return
    if not all(present):raise ValueError('棘突候选缺少头部或连接数组。')
    from weiview.filaments.filament_spines import attach_spines
    meta=attach_spines(dict(points=np.empty((0,3)),filament_meta=dict(version=1)),result)['filament_meta']['spines']
    source=meta.get('source',{})
    for data in (meta,source):
        if 'shape' in data and tuple(data['shape'])!=tuple(context['shape']):raise ValueError('棘突源尺寸不一致。')
        if 'spacing' in data and not np.allclose(data['spacing'],context['spacing'],rtol=1e-12,atol=0):raise ValueError('棘突源体素间距不一致。')
    if 'frame' in source and source['frame']!=context['frame']:raise ValueError('棘突时间帧不一致。')
    if 'unit' in source and source['unit']!=context['unit']:raise ValueError('棘突长度单位不一致。')
    if source.get('source') and context.get('source') and source['source']!=context['source']:raise ValueError('棘突原始数据来源与导出来源不同。')
    if 'channel' in source:
        channel=source['channel'];index=channel['index']
        if isinstance(index,bool) or not isinstance(index,(int,np.integer)) or index<0 or (channel.get('name') is not None and not isinstance(channel['name'],str)):raise ValueError('棘突源通道记录无效。')
    if 'classifier' in meta:
        from weiview.classification.object_classifier import predict_classifier
        model=meta['classifier'];predict_classifier(model,np.empty((0,6)),feature_names=meta['feature_names'])
        if model['metadata'].get('kind','spines')!='spines':raise ValueError('棘突模型类型不一致。')


def _check_seeds(result,context):
    present=[key in result for key in SEED_ARRAY_KEYS]
    if not any(present):return
    if not all(present):raise ValueError('种子云缺少必需数组。')
    from weiview.filaments.filament_seeds import attach_seeds
    # One core validation owner; attachment only shares/copies this cloud and
    # does not remeasure, filter or alter the serialized result.
    checked=attach_seeds(dict(points=np.empty((0,3)),filament_meta=dict(version=1)),result)
    meta=checked['filament_meta']['seeds'];source=meta.get('source',{})
    for data in (meta,source):
        if 'shape' in data and tuple(data['shape'])!=tuple(context['shape']):raise ValueError('种子源尺寸不一致。')
        if 'spacing' in data and not np.allclose(data['spacing'],context['spacing'],rtol=1e-12,atol=0):raise ValueError('种子源体素间距不一致。')
    if 'unit' in source and source['unit']!=context['unit']:raise ValueError('种子长度单位不一致。')
    if 'frame' in source and source['frame']!=context['frame']:raise ValueError('种子时间帧不一致。')
    if source.get('source') and context.get('source') and source['source']!=context['source']:raise ValueError('种子原始数据来源与导出来源不同，请重新检测当前图像。')
    if 'channel' in source:
        a,b=source['channel'],context['channel']
        mismatch=a.get('name')!=b.get('name') if a.get('name') is not None and b.get('name') is not None else a.get('index')!=b.get('index')
        if mismatch:raise ValueError('种子源通道与导出通道不同。')
    if 'classifier' in meta:
        from weiview.classification.object_classifier import predict_classifier
        predict_classifier(meta['classifier'],np.empty((0,6)),feature_names=meta['feature_names'])


def _table(path,rows,fields=()):
    columns=list(dict.fromkeys([*fields,*(key for row in rows for key in row)])) or ['id']
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(rows)


def save_filament(path,result,context):
    _check(result,context)
    path=Path(path)
    if path.suffix.lower()!='.npz':path=Path(str(path)+'.npz')
    array_keys=(*ARRAY_KEYS,*(key for key in (*OPTIONAL_ARRAY_KEYS,*SEED_ARRAY_KEYS,*SPINE_ARRAY_KEYS) if key in result))
    record_keys=(*RECORD_KEYS,*(key for key in OPTIONAL_RECORD_KEYS if key in result))
    metadata=dict(format='weiview.filament',version=1,context=_json(context),records={k:_json(result[k]) for k in record_keys})
    text=json.dumps(metadata,ensure_ascii=False,allow_nan=False,indent=2)
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path,metadata=np.array(text),**{k:result[k] for k in array_keys})
    manifest=path.with_suffix('.json');manifest.write_text(text,encoding='utf-8');files=[path,manifest]
    prefix=str(path.with_suffix(''))
    from weiview.filaments.filament_annotations import custom_rows
    for name,rows in (('components',result['rows']),('branches',custom_rows(result['branches'],result,'branch'))):
        output=Path(prefix+f'.{name}.csv');_table(output,rows);files.append(output)
    rows=[dict(id=int(i),x=float(p[0]),y=float(p[1]),z=float(p[2]),radius=float(r))
          for i,p,r in zip(result['node_ids'],result['points'],result['radii'])]
    output=Path(prefix+'.nodes.csv');_table(output,custom_rows(rows,result,'node'),('id','x','y','z','radius'));files.append(output)
    edges=result['edges'];points=result['points'];ids=result['node_ids']
    lengths=np.linalg.norm(points[edges[:,1]]-points[edges[:,0]],axis=1)
    rows=[dict(id=int(i),source=int(ids[e[0]]),target=int(ids[e[1]]),segment_id=int(s),type=int(t),length=float(length))
          for i,e,s,t,length in zip(result['edge_ids'],edges,result['segment_ids'],result['edge_types'],lengths)]
    output=Path(prefix+'.edges.csv');_table(output,custom_rows(rows,result,'edge'),('id','source','target','segment_id','type','length'));files.append(output)
    if 'somas' in result:
        stats={int(row['id']):row for row in result['somas']}
        rows=[dict(stats[int(i)],id=int(i),x=float(p[0]),y=float(p[1]),z=float(p[2]),radius=float(r))
              for i,p,r in zip(result['soma_ids'],result['soma_points'],result['soma_radii'])]
        from weiview.filaments.filament_annotations import custom_rows
        output=Path(prefix+'.somas.csv');_table(output,custom_rows(rows,result,'soma'),('id','x','y','z','radius'));files.append(output)
    if 'seed_ids' in result:
        from weiview.filaments.filament_seeds import seed_rows
        output=Path(prefix+'.seeds.csv');_table(output,seed_rows(result),('id','x','y','z','label','prediction'));files.append(output)
    if 'spine_seed_ids' in result:
        from weiview.filaments.filament_spines import spine_rows
        output=Path(prefix+'.spines.csv');_table(output,spine_rows(result),('id','x','y','z','label','prediction'));files.append(output)
    return files


def load_filament(path):
    try:
        with np.load(path,allow_pickle=False) as archive:
            metadata=json.loads(str(archive['metadata'].item()))
            if metadata.get('format')!='weiview.filament' or metadata.get('version')!=1:raise ValueError('不是受支持的丝状图文件。')
            result={key:archive[key] for key in ARRAY_KEYS}
            result.update({key:metadata['records'][key] for key in RECORD_KEYS})
            result.update({key:archive[key] for key in (*OPTIONAL_ARRAY_KEYS,*SEED_ARRAY_KEYS,*SPINE_ARRAY_KEYS) if key in archive})
            result.update({key:metadata['records'][key] for key in OPTIONAL_RECORD_KEYS if key in metadata['records']})
            context=metadata['context']
    except (KeyError,TypeError,json.JSONDecodeError) as exc:raise ValueError('丝状图文件缺少必需数据。') from exc
    _check(result,context)
    return dict(result=result,context=context)
