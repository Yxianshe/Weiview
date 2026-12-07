"""Verified static Scene8 Filaments into existing calibrated graph snapshots.

Original typed tables/statistics remain a separate import-time archive. This
does not decode other scene classes, soma meshes or unverified multi-time layouts.
"""
from copy import deepcopy

import numpy as np

from weiview.data_io.imaris_scene import inspect_scene, _check, _attribute
from weiview.data_io.imaris_scene_common import _parameters, _declared_unit, _factor, _plain, _archive, _unarchive, map_geometry

__all__ = ['prepare_import', 'source_tables']

def _ints(table, field, minimum=0):
    if table.ndim != 1 or table.dtype.names is None or field not in table.dtype.names:
        raise ValueError('来源表缺少整数列：' + field)
    values = table[field]
    if values.dtype.kind not in 'iu' or (values.size and
            (int(values.min()) < minimum or int(values.max()) > np.iinfo(np.int64).max)):
        raise ValueError('来源索引列必须为有效整数：' + field)
    return values.astype(np.int64, copy=False)


def _validate_layout(tables):
    required = ('Vertex', 'Edge', 'Time', 'VertexTimeOffset', 'EdgeTimeOffset',
                'Filament', 'DendriteSegmentEdge', 'SpineEdge')
    if any(name not in tables for name in required):
        raise ValueError('来源缺少已验证 Scene8 丝状布局的数据表。')
    times = _ints(tables['Time'], 'ID')
    if len(times) != 1:
        raise ValueError('多时间场景的索引映射尚待验证，不能丢弃其它时间。')
    time_id = int(times[0]); n, m = len(tables['Vertex']), len(tables['Edge'])
    for name, count in [('VertexTimeOffset', n), ('EdgeTimeOffset', m)]:
        offset = tables[name]
        if (len(offset) != 1 or _ints(offset, 'ID').tolist() != [time_id]
                or _ints(offset, 'IndexBegin').tolist() != [0]
                or _ints(offset, 'IndexEnd').tolist() != [count]):
            raise ValueError('来源时间范围不是当前已验证的完整静态布局。')
    edges = np.column_stack([_ints(tables['Edge'], key) for key in ('VertexA', 'VertexB')])
    if edges.size and int(edges.max()) >= n:
        raise ValueError('来源连接引用了不存在的顶点。')
    filaments = tables['Filament']
    if np.any(_ints(filaments, 'ID_Time') != time_id):
        raise ValueError('来源丝状记录含其它时间，不能折叠导入。')
    if 'ID' not in (filaments.dtype.names or ()) or filaments['ID'].dtype.kind not in 'iu':
        raise ValueError('来源丝状ID须为精确整数。')
    source_ids = filaments['ID']
    if len(np.unique(source_ids)) != len(source_ids) or (source_ids.size and int(source_ids.min()) < 0):
        raise ValueError('来源丝状ID无效或重复。')
    ranges = [_ints(filaments, field) for field in
              ('IndexVertexBegin', 'IndexVertexEnd', 'IndexEdgeBegin', 'IndexEdgeEnd')]
    roots = _ints(filaments, 'IndexVertexRoot', -1)
    vertex_owners = np.full(n, -1, dtype=np.int64); edge_owners = np.full(m, -1, dtype=np.int64)
    for index, (v0, v1, e0, e1, root) in enumerate(zip(*ranges, roots)):
        if not (0 <= v0 <= v1 <= n and 0 <= e0 <= e1 <= m):
            raise ValueError('来源丝状半开索引范围无效。')
        if (np.any(vertex_owners[v0:v1] != -1) or np.any(edge_owners[e0:e1] != -1)
                or (root != -1 and not v0 <= root < v1)):
            raise ValueError('来源丝状范围重叠或根索引不一致。')
        part = edges[e0:e1]
        if part.size and (part.min() < v0 or part.max() >= v1):
            raise ValueError('来源连接跨越了所属丝状顶点范围。')
        vertex_owners[v0:v1] = index; edge_owners[e0:e1] = index
    if np.any(vertex_owners < 0) or np.any(edge_owners < 0):
        raise ValueError('来源丝状范围未覆盖所有顶点/连接。')
    trunk = _ints(tables['DendriteSegmentEdge'], 'IndexEdge')
    spines = _ints(tables['SpineEdge'], 'IndexEdge')
    if not np.array_equal(np.sort(np.r_[trunk, spines]), np.arange(m)):
        raise ValueError('来源连接分类没有形成完整互斥覆盖。')
    types = np.zeros(m, dtype=np.uint8); types[spines] = 1
    return edges, types, time_id


def source_tables(result):
    """Return detached readonly original import tables, not the edited graph."""
    return _unarchive(result['filament_meta']['imaris_import']['source_tables_npz'])


def prepare_import(path, source_path, parameters, target, *, cancel=None):
    """Map the complete verified static Filaments object, preserving source data."""
    _parameters(parameters, target); _check(cancel)
    catalog = inspect_scene(path, cancel=cancel)
    return _prepare_from_catalog(catalog, source_path, parameters, target, cancel=cancel)


def _prepare_from_catalog(catalog, source_path, parameters, target, *, cancel=None):
    """Batch friend: reuse the already inspected and externally bound catalog."""
    p, spacing, unit = _parameters(parameters, target); _check(cancel)
    obj = next((o for o in catalog['objects'] if o['source_path'] == source_path), None)
    if obj is None or obj['kind'] != 'filaments':
        raise ValueError('请选择目录中已验证的 Filaments 对象。')
    p['source_unit'] = _declared_unit(obj['unit'], p['source_unit'], '场景对象单位')
    import h5py
    tables = {}
    with h5py.File(catalog['path'], 'r') as file:
        group = file[source_path]
        for name in ('Soma/Surface', 'Soma/SurfaceModel', 'SomaTable'):
            node = group.get(name)
            if isinstance(node, h5py.Dataset) and node.size:
                raise ValueError('该对象含尚未映射的胞体网格，不能静默丢弃。')
        def visit(name, node):
            _check(cancel)
            if isinstance(node, h5py.Dataset):
                if node.dtype.hasobject: raise ValueError('来源表含未支持的可变对象类型，不能以pickle保存。')
                tables[name] = node[...]
                _check(cancel)
        group.visititems(visit)
        attributes = {name: _plain(group.attrs[name]) for name in group.attrs}
    edges, types, time_id = _validate_layout(tables)
    vertices = tables['Vertex']; points = np.empty((len(vertices), 3), dtype=float)
    for axis, name in enumerate(('PositionX', 'PositionY', 'PositionZ')):
        if name not in (vertices.dtype.names or ()) or vertices[name].dtype.kind not in 'uif':
            raise ValueError('来源顶点坐标字段无效。')
        points[:, axis] = vertices[name]
    if 'Radius' not in vertices.dtype.names or vertices['Radius'].dtype.kind not in 'uif':
        raise ValueError('来源顶点缺少数值半径。')
    radii = vertices['Radius'].astype(float)
    points, radii, factor, center_offset, outside = map_geometry(catalog, p, target, spacing, unit, points, radii)
    encoded, dtype_metadata = _archive(tables, cancel)
    details = dict(path=catalog['path'], source_path=source_path, source_id=obj['source_id'],
                   parameters=deepcopy(p), intensity_remeasured=False)
    provenance = dict(details, target=dict(deepcopy(target), spacing=list(spacing)),
                      source_time_id=time_id, outside_nodes=outside, unit_factor=factor,
                      source_center_offset_xyz=center_offset.tolist(),
                      source_attributes=attributes, source_dtype_metadata=dtype_metadata,
                      source_tables_npz=encoded, source_archive_encoding='npz-base64',
                      source_indices='for original imported nodes/edges only, canonical id minus1 is source index; added IDs have no original index',
                      source_snapshot='original import, separate from current graph and computed metrics')
    from weiview.filaments.filament_graph import build_graph
    _check(cancel)
    result = build_graph(points, edges, radii=radii, edge_types=types, spacing=spacing,
                         volume=None, meta=dict(imaris_import=provenance))
    _check(cancel)
    return [dict(kind='filaments', name=p['name'] or obj['name'], channel=p['channel'], frame=p['frame'],
                 result=result, params=dict(imaris_import=details))]
