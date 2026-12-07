"""Strict adoption of verified static MegaSurfaces; no image reads or Qt."""
from copy import deepcopy
import re

import numpy as np

from weiview.data_io.imaris_scene import _check
from weiview.data_io.imaris_scene_common import _parameters, _declared_unit, _archive, _unarchive, _plain, map_geometry
from weiview.data_io.imaris_surface_geometry import decode_blocks

RELATIVE_TOLERANCE = 5e-6
_FIELDS = {
    'SurfaceModel': ('ID','ID_Time','NumberOfLevels','DataCountPerChildNode','Threshold',
                     'LevelInfoBegin','LevelInfoEnd','BlockInfoBegin','BlockInfoEnd',
                     'SizeX','SizeY','SizeZ','ExtendMinX','ExtendMinY','ExtendMinZ','ExtendMaxX','ExtendMaxY','ExtendMaxZ'),
    'SurfaceModelInfo': ('Area','Volume','NumberOfTriangles','LevelCount','BlockCount'),
    'LevelInfo': ('SamplingX','SamplingY','SamplingZ'),
    'BlockInfo': ('ParentBlockIndex','RelativeBlockPathBegin','RelativeBlockPathEnd',
                  'SplitOffsetsBegin','SplitOffsetsEnd','NodeBegin','NodeEnd','LeafBegin','LeafEnd'),
}


def support_error(obj):
    path = obj['source_path']
    if not re.fullmatch(r'Scene8/Content/MegaSurfaces[0-9]+',path):
        return '当前仅支持已验证的静态 Scene8 MegaSurfaces 编码；该表面类型尚未映射。'
    tables = obj['datasets']
    for name, fields in _FIELDS.items():
        table = tables.get(name)
        if table is None or table['record_count'] is None or not set(fields) <= set(table['fields']):
            return '来源缺少已验证的静态表面字段：'+name
    count = tables['SurfaceModel']['record_count']
    if (not count or count != tables['SurfaceModelInfo']['record_count']
            or not {'BlockData','BlockPath','SplitOffset'} <= tables.keys()):
        return '表面模型、统计及编码数据不完整。'
    return None


def validate_source_metrics(area, volume, triangle_count, source_info):
    """Unchanged acceptance threshold, never a correction to reconstructed data."""
    count = source_info['NumberOfTriangles']
    if isinstance(count,(bool,np.bool_)) or not isinstance(count,(int,np.integer)) or int(count) != triangle_count:
        raise ValueError('原始表面三角形数量校验未通过。')
    for label, measured, field in (('面积',area,'Area'),('体积',volume,'Volume')):
        original = float(source_info[field])
        if not np.isfinite([measured,original]).all() or min(measured,original) < 0:
            raise ValueError('原始表面'+label+'需要有限非负数值。')
        if abs(measured-original) > abs(original)*RELATIVE_TOLERANCE:
            raise ValueError(f'原始表面{label}校验未通过：重建 {measured:.17g}，来源 {original:.17g}；相对容差5e-6，未导入任何对象。')


def _measure(vertices, faces, cancel):
    _check(cancel)
    if not len(faces):
        return 0., 0., None
    edges = np.concatenate((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]))
    _, inverse, counts = np.unique(np.sort(edges,axis=1),axis=0,return_inverse=True,return_counts=True)
    signs = np.where(edges[:,0] < edges[:,1],1.,-1.)
    if np.any(counts != 2) or np.any(np.bincount(inverse,weights=signs) != 0):
        raise ValueError('原始表面不是已验证的闭合有向网格，不能导入。')
    _check(cancel)
    origin = vertices.mean(axis=0)
    triangle = vertices[faces]-origin
    cross = np.cross(triangle[:,1]-triangle[:,0],triangle[:,2]-triangle[:,0])
    areas = np.linalg.norm(cross,axis=1)/2
    signed = np.einsum('ij,ij->i',triangle[:,0],np.cross(triangle[:,1],triangle[:,2]))
    total = signed.sum()
    if not np.isfinite(areas).all() or np.any(areas == 0) or not np.isfinite(total) or total == 0:
        raise ValueError('原始表面含退化几何，不能作为已验证实体导入。')
    center = origin+(signed[:,None]*triangle.sum(axis=1)).sum(axis=0)/(4*total)
    return float(areas.sum()), float(abs(total)/6), center


def _slice(table, begin, end):
    if (isinstance(begin,(bool,np.bool_)) or isinstance(end,(bool,np.bool_))
            or not isinstance(begin,(int,np.integer)) or not isinstance(end,(int,np.integer))
            or not 0 <= int(begin) <= int(end) <= len(table)):
        raise ValueError('原始表面表范围无效。')
    return table[int(begin):int(end)]


def source_tables(result):
    return _unarchive(result['imaris_import']['source_tables_npz'])


def prepare_import(path, source_path, parameters, target, *, cancel=None):
    from weiview.data_io.imaris_scene_workflow import inspect_import_scene, prepare_selection
    _check(cancel)
    return prepare_selection(inspect_import_scene(path,cancel=cancel),[source_path],parameters,target,cancel=cancel)


def _prepare_from_catalog(catalog, source_path, parameters, target, *, cancel=None):
    p, spacing, unit = _parameters(parameters,target)
    obj = next((obj for obj in catalog['objects'] if obj['source_path'] == source_path),None)
    if obj is None or obj['kind'] != 'surface':
        raise ValueError('请选择目录中已验证的原始表面对象。')
    reason = support_error(obj)
    if reason:
        raise ValueError(reason)
    p['source_unit'] = _declared_unit(obj['unit'],p['source_unit'],'场景对象单位')
    import h5py
    tables = {}
    with h5py.File(catalog['path'],'r') as file:
        group = file[source_path]
        def visit(name,node):
            _check(cancel)
            if isinstance(node,h5py.Dataset):
                if node.dtype.hasobject:
                    raise ValueError('来源表含未支持的可变对象类型，不能以pickle保存。')
                tables[name] = node[...]
                tables[name].setflags(write=False)
        group.visititems(visit)
        attributes = {name:_plain(group.attrs[name]) for name in group.attrs}
    models, info = tables['SurfaceModel'], tables['SurfaceModelInfo']
    if len(models) != len(info) or not len(models):
        raise ValueError('原始表面模型与统计行不对应。')
    source_ids = list(map(int,models['ID']))
    times = set(map(int,models['ID_Time']))
    if len(set(source_ids)) != len(source_ids) or any(value < 0 or value > 2**64-1 for value in source_ids):
        raise ValueError('原始表面ID无效或重复。')
    if len(times) != 1 or min(times) < 0:
        raise ValueError('多时间表面尚未映射，不能折叠导入。')
    body = tables['BlockData']
    if body.dtype.kind not in 'iu' or body.dtype.itemsize != 8:
        raise ValueError('未知原始表面编码数据类型。')
    body = body.reshape(-1)
    vertices, triangles, identifiers, rows = [], [], [], []
    validation = []
    offset = 0
    outside_total = 0
    for index, (model, original) in enumerate(zip(models,info)):
        _check(cancel)
        levels = _slice(tables['LevelInfo'],model['LevelInfoBegin'],model['LevelInfoEnd'])
        blocks = _slice(tables['BlockInfo'],model['BlockInfoBegin'],model['BlockInfoEnd'])
        if (len(blocks) != len(levels) or len(levels) != int(model['NumberOfLevels'])
                or len(blocks) != int(original['BlockCount']) or len(levels) != int(original['LevelCount'])):
            raise ValueError('该表面含尚未通过正式导入校验的多块路由，未导入任何对象。')
        nodes = [_slice(body,row['NodeBegin'],row['NodeEnd']) for row in blocks]
        leaves = [_slice(body,row['LeafBegin'],row['LeafEnd']) for row in blocks]
        mesh = decode_blocks(model,levels,blocks,tables['BlockPath'],tables['SplitOffset'],nodes,leaves,cancel=cancel)
        points, faces = mesh['vertices'], mesh['triangles']
        area, volume, _ = _measure(points,faces,cancel)
        validate_source_metrics(area,volume,len(faces),original)
        points, _, factor, center_offset, outside = map_geometry(catalog,p,target,spacing,unit,points,np.zeros(len(points)))
        outside_total += outside
        mapped_area, mapped_volume, center = _measure(points,faces,cancel)
        scaled = dict(Area=float(original['Area'])*factor**2,Volume=float(original['Volume'])*factor**3,
                      NumberOfTriangles=original['NumberOfTriangles'])
        validate_source_metrics(mapped_area,mapped_volume,len(faces),scaled)
        row = dict(id=index+1,source_id=source_ids[index],frame=p['frame'],surface_area=mapped_area,
                   volume=mapped_volume,triangle_count=len(faces))
        if center is not None:
            row.update(zip(('x','y','z'),map(float,center)))
        rows.append(row)
        vertices.append(points)
        triangles.append(faces+offset)
        identifiers.append(np.full(len(faces),index+1,np.uint64))
        validation.append(dict(source_id=source_ids[index],area=area,volume=volume,triangles=len(faces)))
        offset += len(points)
    _check(cancel)
    arrays = dict(mesh_vertices=np.concatenate(vertices),mesh_triangles=np.concatenate(triangles),mesh_ids=np.concatenate(identifiers))
    for array in arrays.values():
        array.setflags(write=False)
    encoded, dtype_metadata = _archive(tables,cancel)
    details = dict(path=catalog['path'],source_path=source_path,source_id=obj['source_id'],parameters=deepcopy(p),intensity_remeasured=False)
    provenance = dict(details,target=dict(deepcopy(target),spacing=list(spacing)),source_time_id=next(iter(times)),
                      source_attributes=attributes,source_dtype_metadata=dtype_metadata,source_tables_npz=encoded,
                      source_archive_encoding='npz-base64',outside_nodes=outside_total,unit_factor=factor,
                      source_center_offset_xyz=center_offset.tolist(),mesh_validation=validation,relative_tolerance=RELATIVE_TOLERANCE,
                      instance_id_mapping='positive host id = source model row ordinal + 1; exact original model ID is rows.source_id',
                      source_snapshot='original import, separate from current mesh and computed metrics')
    result = dict(arrays,rows=rows,imaris_import=provenance)
    return [dict(kind='surface',name=p['name'] or obj['name'],channel=p['channel'],frame=p['frame'],result=result,params=dict(imaris_import=details))]
