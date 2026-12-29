"""Qt-free Vantage catalogs, view preparation and portable metadata exports."""
import copy,csv,json
from itertools import chain
from numbers import Real,Integral
from pathlib import Path
import numpy as np


def check(cancel):
    if cancel and cancel():raise InterruptedError('已取消。')


def eligible(obj):return obj.get('kind') in ('spots','surface','cells','filaments','tracks') and isinstance(obj.get('result'),dict)


def _track_reference(rows,*,centers=False,cancel=None):
    """One metadata pass, independent of table order and geometry arrays."""
    references={}
    for i,row in enumerate(rows):
        if i%4096==0:check(cancel)
        key=(row['frame'],row['id']);tid=row['track_id']
        entry=references.get(tid)
        if entry is None:
            point=(float(row['x']),float(row['y']),float(row['z']))
            references[tid]=dict(first=key,last=key,start=point,end=point,total=list(point) if centers else None,count=1)
            continue
        if key<entry['first']:
            entry.update(first=key,start=(float(row['x']),float(row['y']),float(row['z'])))
        elif key>entry['last']:
            entry.update(last=key,end=(float(row['x']),float(row['y']),float(row['z'])))
        if centers:
            total=entry['total'];total[0]+=row['x'];total[1]+=row['y'];total[2]+=row['z']
            entry['count']+=1
    return references


def _validate_filament_level(level):
    # Keep the old default/import path independent of graph dependencies.
    if level=='filament':return
    from weiview.scene.graph_selection import FILAMENT_LEVELS
    if level not in FILAMENT_LEVELS:raise ValueError('不支持的视图参数：filament_level')


def _require_filament_graph(result,level):
    required=('points','edges','radii','node_ids','edge_ids','edge_types',
        'segment_ids','node_degrees','node_component_ids','rows','branches')
    if result.get('filament_meta',{}).get('version')!=1 or any(k not in result for k in required):
        raise ValueError(f'Filament {level} 层级需要规范 canonical graph；旧行表仅支持 filament。')


def _filament_rows(result,level,cancel=None):
    """Adapt indexed rows, adding missing display XYZ only on detached rows."""
    if level=='filament':return result.get('rows',[])
    _require_filament_graph(result,level)
    from weiview.scene.graph_selection import GraphSelectionIndex
    check(cancel);index=GraphSelectionIndex('filaments',result);raw_rows=index.rows(level);check(cancel)
    rows=[];positions=None
    for i,raw in enumerate(raw_rows):
        if i%4096==0:check(cancel)
        row=raw
        if level in ('edge','branch') and any(k not in raw for k in 'xyz'):
            if positions is None:positions={ident:i for i,ident in enumerate(index.node_ids)}
            members=index.members(level,[raw['id']])['node_ids']
            if members:
                center=index.points[[positions[ident] for ident in members]].mean(axis=0)
                row=dict(raw,**{k:float(value) for k,value in zip('xyz',center) if k not in raw})
        rows.append(row)
    return rows


def _filament_field_rows(result,level):
    if level not in ('seed','spine_head'):return _filament_rows(result,level)
    _require_filament_graph(result,level)
    # Candidate rows have the owner's fixed numeric schema. One detached row
    # discovers its columns; full validation and all rows belong to the catalog.
    from weiview.filaments.filament_seeds import SEED_KEYS, seed_rows
    prefix='' if level=='seed' else 'spine_'
    sample=dict(result)
    for key in SEED_KEYS:
        name=prefix+key
        if name in result:sample[name]=result[name][:1]
    if level=='seed':return seed_rows(sample)
    from weiview.filaments.filament_spines import spine_rows
    return spine_rows(sample)


def field_title(key, kinds):
    """说明轨迹的物理量，统计表和参数仍用原字段名。"""
    if key == '_v_timepoint':
        return '时间 T（从 1 开始）'
    if kinds == {'tracks'}:
        return {
            'distance': '轨迹路程',
            'displacement': '起点位移',
            'length': '轨迹观测数',
            'displacement_x': '位移 X',
            'displacement_y': '位移 Y',
            'displacement_z': '位移 Z',
        }.get(key, key)
    return {'mean_intensity': '平均强度', 'peak_intensity': '峰值强度', 'quality': '检测质量'}.get(key, key)


def available_fields(objects, *, filament_level='filament', level='instances'):
    _validate_filament_level(filament_level)
    keys=[]
    has_frame = False
    for obj in objects:
        result=obj['result'];filament=obj.get('kind')=='filaments'
        rows=_filament_field_rows(result,filament_level) if filament else result.get('rows',[])
        if level == 'instances' and rows and (obj.get('kind') == 'tracks' or obj.get('frame', -1) >= 0):
            has_frame = True
        summaries=result.get('summary',[]) if not filament or filament_level=='filament' else []
        for row in chain(rows,summaries):
            for key,value in row.items():
                if not key.startswith('_v_') and key not in ('id','frame','channel','point_index') and not key.endswith('_id') and isinstance(value,Real) and not isinstance(value,(bool,np.bool_)) and key not in keys:keys.append(key)
        if obj.get('kind')=='tracks' and result.get('rows'):
            for key in ('displacement_x','displacement_y','displacement_z','elapsed_frames'):
                if key not in keys:keys.append(key)
    if has_frame:
        keys.append('_v_timepoint')
    return keys


def build_catalog(objects,selected=None,*,level='instances',filament_level='filament',group_by='source',unit='px',cancel=None):
    if level not in ('instances','tracks') or group_by not in ('source','channel','kind'):raise ValueError('统计层级或分组方式不支持。')
    _validate_filament_level(filament_level)
    rows=[]
    for index in (range(len(objects)) if selected is None else selected):
        check(cancel);obj=objects[index]
        if not eligible(obj) or level=='tracks' and obj['kind']!='tracks':continue
        result=obj['result'];tracking=obj['kind']=='tracks'
        if tracking and ('track_meta' not in result or 'summary' not in result):
            from weiview.tracking.tracking_graph import normalize_tracks
            result=normalize_tracks(result)
        typed=obj['kind']=='filaments' and level=='instances' and filament_level!='filament'
        raw_rows=_filament_rows(result,filament_level,cancel) if typed else result.get('summary' if level=='tracks' else 'rows',[])
        references=_track_reference(result['rows'],centers=level=='tracks',cancel=cancel) if tracking else {}
        group=(obj['name']+f' · #{obj["id"]}') if group_by=='source' else f'C{obj["channel"]+1}' if group_by=='channel' else obj['kind']
        for i,raw in enumerate(raw_rows):
            if i%4096==0:check(cancel)
            row=dict(raw);ident=row.get('track_id') if level=='tracks' else row.get('id',i+1);frame=None if level=='tracks' else row.get('frame',obj['frame'])
            if level=='tracks':
                row['id']=ident
                if ident in references:
                    entry=references[ident];row.update(zip('xyz',(value/entry['count'] for value in entry['total'])))
            if tracking and row.get('track_id') in references:
                entry=references[row['track_id']];point=entry['end'] if level=='tracks' else tuple(row[k] for k in 'xyz')
                row.update(zip(('displacement_x','displacement_y','displacement_z'),(value-origin for value,origin in zip(point,entry['start']))))
                row['elapsed_frames']=(entry['last'][0] if level=='tracks' else row['frame'])-entry['first'][0]
            actual_level='track' if level=='tracks' else 'observation' if tracking else filament_level if typed else 'instance'
            row.update(_v_source=index,_v_id=int(ident),_v_level=actual_level,_v_group=group,_v_name=obj['name'],_v_frame=frame,
                _v_kind=obj['kind'],_v_unit=unit,_v_key=f'{obj.get("scene_uid",obj["id"])}|{actual_level}|{ident}|{frame}')
            if frame is not None and frame >= 0:
                row['_v_timepoint'] = int(frame) + 1
            rows.append(row)
    check(cancel);return rows


def validate_parameters(raw):
    p=dict(mode='1d',scatter_mode='scatter',track_lines=False,selected=[],level='instances',filament_level='filament',group_by='source',x='x',y='volume',z='z',color=None,size=None,sort=None,bins=32,hist_type='histogram',
        time_traces=False,objects_layout='xyz',columns=6,frame=None,spatial_a=None,spatial_b=None,spatial_mode='boundary',use_roi=False,simulations=1000,seed=0,radius_max=0.)
    p.update({k:v for k,v in raw.items() if k in p})
    _validate_filament_level(p['filament_level'])
    if not isinstance(p['track_lines'],(bool,np.bool_)):raise ValueError('轨迹连线参数须为布尔值：track_lines')
    p['track_lines']=bool(p['track_lines'])
    for key,values in dict(mode=('1d','2d','time','spatial','objects'),scatter_mode=('scatter','scatter3d'),level=('instances','tracks'),group_by=('source','channel','kind'),hist_type=('histogram','box'),objects_layout=('xyz','gallery','time','scatter'),spatial_mode=('center','boundary')).items():
        if p[key] not in values:raise ValueError('不支持的视图参数：'+key)
    for key,lo,hi in (('bins',1,512),('columns',1,32),('simulations',1,10000),('seed',0,2**63-1)):
        value=p[key]
        if isinstance(value,(bool,np.bool_)) or not isinstance(value,Integral) or not lo<=value<=hi:raise ValueError('整数参数范围无效：'+key)
        p[key]=int(value)
    p['radius_max']=float(p['radius_max'])
    if not np.isfinite(p['radius_max']) or p['radius_max']<0:raise ValueError('距离轴上限须为有限非负数；0为自动。')
    p['selected']=list(dict.fromkeys(p['selected']))
    if any(isinstance(i,bool) or not isinstance(i,Integral) or i<0 for i in p['selected']):raise ValueError('来源索引无效。')
    for key in ('spatial_a','spatial_b','frame'):
        if p[key] is not None and (isinstance(p[key],bool) or not isinstance(p[key],Integral) or p[key]<0):raise ValueError('来源或时间无效。')
    return p


def window_bounds(shape,spacing,roi=None):
    lengths=np.asarray(shape)[::-1];spacing=np.asarray(spacing,float)
    if lengths.shape!=(3,) or np.any(lengths<=0) or spacing.shape!=(3,) or not np.isfinite(spacing).all() or np.any(spacing<=0):raise ValueError('窗口尺寸或校准无效。')
    bounds=[[0,int(n)-1] for n in lengths] if roi is None else roi
    if len(bounds)!=3 or any(len(pair)!=2 or not 0<=pair[0]<=pair[1]<n for pair,n in zip(bounds,lengths)):raise ValueError('XYZ选区超出数据范围。')
    return [[float((pair[0]-.5)*s),float((pair[1]+.5)*s)] for pair,s in zip(bounds,spacing)]


def source_context(objects,selected,unit):
    return dict(unit=unit,sources=[dict(index=i,**{k:copy.deepcopy(objects[i].get(k)) for k in ('id','scene_uid','name','kind','frame','channel')}) for i in selected])


def resolve_history(objects,context):
    indices=[]
    for saved in context['sources']:
        found=[i for i,o in enumerate(objects) if saved.get('scene_uid') and o.get('scene_uid')==saved['scene_uid'] and all(o[k]==saved[k] for k in ('kind','frame','channel'))]
        if len(found)!=1:return None
        indices.append(found[0])
    return indices


def _map_parameters(p,context,indices):
    mapping={saved['index']:i for saved,i in zip(context['sources'],indices)};p=copy.deepcopy(p)
    p['selected']=[mapping[i] for i in p['selected']]
    for key in ('spatial_a','spatial_b'):p[key]=mapping.get(p[key])
    return validate_parameters(p)


def resolve_parameters(objects,payload,unit):
    from weiview.analysis.presets import _unit_key
    context=payload['context']
    if _unit_key(unit)!=_unit_key(context['unit']):raise ValueError('参数单位不同，请明确调整后再复用。')
    indices=[]
    for saved in context['sources']:
        found=[i for i,o in enumerate(objects) if all(o[k]==saved[k] for k in ('name','kind','frame','channel'))]
        if len(found)!=1:raise ValueError('无法唯一匹配来源，请重新选择。')
        indices.append(found[0])
    p=_map_parameters(payload['parameters'],context,indices);p['use_roi']=False;return p


def prepare_view(objects,parameters,unit,*,spacing=(1,1,1),bounds=None,cancel=None):
    from weiview.measurements.vantage_stats import summarize, time_summary
    p=validate_parameters(parameters);selected=p['selected']
    if not selected or any(i>=len(objects) for i in selected):raise ValueError('请选择有效分析对象来源。')
    rows=build_catalog(objects,selected,level=p['level'],filament_level=p['filament_level'],group_by=p['group_by'],unit=unit,cancel=cancel)
    if not rows:
        if p['level']=='instances' and p['filament_level']!='filament' and any(objects[i]['kind']=='filaments' for i in selected):
            raise ValueError(f'Filament {p["filament_level"]} 层级没有记录；请检查来源是否包含对应附件或图结构。')
        raise ValueError('当前层级没有记录；轨迹统计层仅适用于Tracks。')
    result=dict(parameters=p,rows=rows,summary=[],time_rows=[],spatial=None,comparison=None,context=source_context(objects,selected,unit))
    if p['mode']=='spatial':
        from weiview.measurements.vantage_spatial import csr_analysis
        if p['spatial_a'] is None or p['spatial_b'] is None:raise ValueError('请选择空间点来源和固定目标。')
        a,b=objects[p['spatial_a']],objects[p['spatial_b']]
        if a is b or a['kind']!='spots' or b['kind'] not in ('spots','surface','cells') or a['frame']!=b['frame'] or a['frame']<0:raise ValueError('空间统计需要同T的Spots和独立Spots/标签目标。')
        radii=np.linspace(0,p['radius_max'],128) if p['radius_max'] else None
        result['spatial']=csr_analysis(a['result']['points'],b['result'],spacing,bounds,simulations=p['simulations'],seed=p['seed'],mode=p['spatial_mode'],radii=radii,cancel=cancel)
        result['spatial']['length_unit']=unit
        inside=np.all((a['result']['points']>=np.array(bounds)[:,0])&(a['result']['points']<=np.array(bounds)[:,1]),axis=1)
        source_rows=build_catalog(objects,[p['spatial_a']],unit=unit,cancel=cancel);result['rows']=[dict(row,distance_to_target=float(distance)) for row,distance in zip((r for r,keep in zip(source_rows,inside) if keep),result['spatial']['distances'])]
    else:
        needed=[p['y']]
        if p['mode']=='2d':
            needed=[p['x'],p['y']]
            if p['scatter_mode']=='scatter3d':needed.append(p['z'])
        elif p['mode']=='objects' and p['objects_layout']=='scatter':needed=[p['x'],p['y'],p['z']]
        if any(not key or not any(isinstance(r.get(key),Real) and not isinstance(r[key],(bool,np.bool_)) for r in rows) for key in needed):raise ValueError('所选统计列不存在，请重新选择变量。')
        if 'length' in needed and {'tracks','filaments'}.issubset({r['_v_kind'] for r in rows}):raise ValueError('Tracks的length为观测数，Filaments为物理长度，请分开查看。')
        result['summary']=summarize(rows,p['y'])
        if p['mode']=='time':
            if p['level']=='tracks':raise ValueError('时间视图使用实例/观察点层级，不能把整段统计当逐T观测。')
            result['time_rows']=time_summary(rows,p['y'],trajectories=p['time_traces'])
            kinds={r['_v_kind'] for r in rows}
            for row in result['time_rows']:row.update({p['y']:row['value'],'_v_unit':unit,'_v_kind':next(iter(kinds)) if len(kinds)==1 else 'mixed'})
    check(cancel);return result


def _json(value):
    if isinstance(value,np.generic):return value.item()
    if isinstance(value,np.ndarray):return value.tolist()
    raise TypeError(type(value).__name__)


def json_ready(value):
    if isinstance(value,dict):return {k:json_ready(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)):return [json_ready(v) for v in value]
    if isinstance(value,(float,np.floating)) and not np.isfinite(value):return None
    return value.item() if isinstance(value,np.generic) else value


def save_parameters(path,p,context):Path(path).write_text(json.dumps(dict(version=1,kind='vantage',parameters=validate_parameters(p),context=context),ensure_ascii=False,indent=2,default=_json,allow_nan=False)+'\n',encoding='utf-8')


def load_parameters(path):
    payload=json.loads(Path(path).read_text('utf-8-sig'))
    if payload.get('version')!=1 or payload.get('kind')!='vantage':raise ValueError('不是支持的Vantage参数。')
    payload['parameters']=validate_parameters(payload['parameters']);return payload


def _csv(path,rows):
    columns=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns);writer.writeheader();writer.writerows(rows)


def export_results(path,result):
    path=Path(path);files=[path.with_suffix('.json'),path.with_suffix('.csv')]
    payload=json_ready(result);files[0].write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');_csv(files[1],payload['rows'])
    tables=dict(summary=result['summary'],time=result['time_rows'],tests=[result['comparison']] if result.get('comparison') else [])
    if result.get('spatial') is not None:
        s=result['spatial'];tables['cdf']=[dict(length_unit=result['context']['unit'],**dict(zip(('radius','observed','mean','lower','upper'),v))) for v in zip(s['radii'],s['observed_cdf'],s['mean_cdf'],s['lower_cdf'],s['upper_cdf'])]
        tables['simulations']=[dict(simulation=i,mean_distance=v,length_unit=result['context']['unit'],seed=s['seed']) for i,v in enumerate(s['random_means'])]
    for name,rows in tables.items():
        if rows:
            target=path.with_name(path.stem+'-'+name+'.csv');_csv(target,rows);files.append(target)
    return files
