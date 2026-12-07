"""Namespaced filament text, independent of geometry and training labels."""
from collections.abc import Mapping
from numbers import Integral

FIELDS={'soma':('soma','soma'),'seed':('seed','seeds'),'spine_head':('spine_seed','spines')}
GRAPH_FIELDS={'node':('node','nodes'),'edge':('edge','edges'),'branch':(None,'branches')}


def _field(graph,level):
    fields={**FIELDS,**GRAPH_FIELDS}
    if level not in fields:raise ValueError('此层级不支持独立自定义标签。')
    prefix,key=fields[level]
    ids=(row['id'] for row in graph['branches']) if level=='branch' else graph.get(prefix+'_ids',())
    child=graph.get('filament_meta',{}).get(key,{})
    if not isinstance(child,Mapping):raise ValueError('文字标签元数据须为映射。')
    return ids,key,child


def normalize_custom_labels(value,ids):
    if not isinstance(value,Mapping):raise ValueError('自定义标签须为ID到文字的映射。')
    result={}
    for key,text in value.items():
        if not isinstance(key,str) or not key.isdecimal() or str(int(key))!=key or not 0<int(key)<=2**63-1:
            raise ValueError('自定义标签ID须为规范正整数文字。')
        if not isinstance(text,str):raise ValueError('自定义标签须为文字。')
        if text:result[key]=text
    # intersection consumes the source iterator without constructing a full ID set.
    available=set(map(int,result)).intersection(map(int,ids))
    return {key:text for key,text in result.items() if int(key) in available}


def prune_custom_labels(meta,ids):
    result=dict(meta)
    if 'custom_labels' in result:
        labels=normalize_custom_labels(result['custom_labels'],ids)
        if labels:result['custom_labels']=labels
        else:result.pop('custom_labels')
    return result


def _labels_for(graph,level,*,rebuilding=False):
    ids,_,child=_field(graph,level)
    if 'custom_labels' not in child:return {}
    labels=normalize_custom_labels(child['custom_labels'],ids)
    if level!='branch' or not labels:return labels
    members=child.get('members')
    if not isinstance(members,Mapping):raise ValueError('分支文字缺少成员边记录。')
    current={str(int(row['id'])):sorted(map(int,row['edge_ids'])) for row in graph['branches'] if str(int(row['id'])) in labels}
    retained={}
    for identity,text in labels.items():
        edges=members.get(identity)
        if (not isinstance(edges,(list,tuple)) or not edges
            or any(isinstance(e,bool) or not isinstance(e,Integral) or not 0<int(e)<=2**63-1 for e in edges)
            or list(edges)!=sorted(set(map(int,edges)))):
            raise ValueError('分支文字成员须为排序且唯一的精确边ID。')
        if list(edges)==current[identity]:retained[identity]=text
        elif not rebuilding:raise ValueError('分支文字成员与当前分支不一致。')
    return retained


def labels_for(graph,level):
    return _labels_for(graph,level)


def validate_labels(graph):
    """Validate imported text against canonical IDs and actual edge membership."""
    for level in (*FIELDS,*GRAPH_FIELDS):
        labels=labels_for(graph,level)
        if level!='branch' or not labels:continue
        try:edge_ids,segments=graph['edge_ids'],graph['segment_ids']
        except KeyError:raise ValueError('分支文字缺少实际边数组。') from None
        if (edge_ids.ndim!=1 or segments.shape!=edge_ids.shape
            or edge_ids.dtype.kind not in 'iu' or segments.dtype.kind not in 'iu'):
            raise ValueError('分支文字需要对应的精确边ID与分支ID。')
        grouped={int(identity):[] for identity in labels}
        for edge,segment in zip(edge_ids,segments):
            if int(segment) in grouped:grouped[int(segment)].append(int(edge))
        members=graph['filament_meta']['branches']['members']
        if any(sorted(edges)!=members[str(identity)] for identity,edges in grouped.items()):
            raise ValueError('分支文字成员与实际边数组不一致。')


def reconcile_graph_labels(graph):
    """Prune deleted IDs and changed paths on a newly built graph snapshot."""
    metadata=graph['filament_meta']
    for level,(_,key) in GRAPH_FIELDS.items():
        if key not in metadata:continue
        labels=_labels_for(graph,level,rebuilding=True)
        child=dict(metadata[key]);child.pop('custom_labels',None)
        if level=='branch':
            members=child.pop('members',{})
            if labels:child['members']={identity:members[identity] for identity in labels}
        if labels:child['custom_labels']=labels
        if child:metadata[key]=child
        else:metadata.pop(key)
    return graph


def custom_rows(rows,graph,level):
    labels=labels_for(graph,level)
    return [dict(row,custom_label=labels[str(int(row['id']))]) if str(int(row['id'])) in labels else row for row in rows] if labels else rows


def annotate_accessories(graph,level,ids,text):
    if level not in FIELDS:raise ValueError('仅胞体、种子和棘突头支持独立自定义标签。')
    return annotate_filament(graph,level,ids,text)


def annotate_filament(graph,level,ids,text):
    """Copy only text metadata; identical requests preserve snapshot identity."""
    if not isinstance(text,str):raise ValueError('自定义标签须为文字。')
    if isinstance(ids,(str,bytes)):raise ValueError('请选择整数ID。')
    try:requested=list(ids)
    except TypeError:raise ValueError('请选择整数ID。') from None
    if any(isinstance(identity,bool) or not isinstance(identity,Integral) or not 0<int(identity)<=2**63-1 for identity in requested):raise ValueError('所选结构ID无效。')
    available_ids,meta_key,existing=_field(graph,level);wanted=set(map(int,requested))
    if wanted.intersection(map(int,available_ids))!=wanted:raise ValueError('所选结构ID无效。')
    previous=labels_for(graph,level);labels=dict(previous)
    for identity in requested:
        if text:labels[str(int(identity))]=text
        else:labels.pop(str(int(identity)),None)
    if labels==previous:return graph
    metadata=dict(graph['filament_meta']);child=dict(existing)
    if labels:child['custom_labels']=labels
    else:child.pop('custom_labels',None)
    if level=='branch':
        child.pop('members',None)
        if labels:
            child['members']={str(int(row['id'])):sorted(map(int,row['edge_ids'])) for row in graph['branches'] if str(int(row['id'])) in labels}
    metadata[meta_key]=child
    return dict(graph,filament_meta=metadata)
