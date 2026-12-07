"""Physical triangle Surface results, independent of Qt, VTK and voxel labels.

mesh_ids are the host's positive instance IDs. Original identities, including
zero, belong in rows' source_id and the unmodified source archive.
"""
import numpy as np

ARRAY_KEYS=('mesh_vertices','mesh_triangles','mesh_ids')


def is_mesh_result(result):
    return any(key in result for key in ARRAY_KEYS)


def mesh_arrays(result):
    """Validate the complete result and borrow its arrays without changing it.

    Rows may retain an empty source instance, but every triangle must refer to
    a row. This checks representation, not source-codec or scientific accuracy.
    """
    if not all(key in result for key in ARRAY_KEYS):
        raise ValueError('三角网格需要完整顶点、三角形和实例ID数组。')
    if any(key in result for key in ('labels','points','radii','radii_xyz','edges')):
        raise ValueError('三角网格不能与标签体积或点图几何混合。')
    vertices,triangles,ids=(np.asarray(result[key]) for key in ARRAY_KEYS)
    if (vertices.ndim!=2 or vertices.shape[1]!=3 or vertices.dtype.kind!='f'
            or vertices.dtype.itemsize!=8 or not np.isfinite(vertices).all()):
        raise ValueError('网格顶点需要有限float64物理XYZ数组。')
    if (triangles.ndim!=2 or triangles.shape[1]!=3 or triangles.dtype.kind not in 'iu'
            or np.any(triangles<0) or (triangles.size and int(triangles.max())>=len(vertices))):
        raise ValueError('网格三角形需要有效的整数顶点索引。')
    if ids.shape!=(len(triangles),) or ids.dtype.kind not in 'iu' or np.any(ids<=0):
        raise ValueError('每个三角形需要一个精确的正整数实例ID。')
    rows=result.get('rows')
    if not isinstance(rows,list):raise ValueError('网格需要实例统计行。')
    row_ids=[]
    for row in rows:
        value=row.get('id') if isinstance(row,dict) else None
        if type(value) is not int or not 0<value<=np.iinfo(np.uint64).max:
            raise ValueError('网格内部实例ID需要uint64范围的正整数。')
        row_ids.append(value)
    if len(set(row_ids))!=len(row_ids):raise ValueError('网格实例统计ID重复。')
    if not set(map(int,np.unique(ids)))<=set(row_ids):
        raise ValueError('网格实例ID与统计行不对应。')
    return vertices,triangles,ids
