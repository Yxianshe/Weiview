"""Verified MegaSurfaces sparse geometry and model-local block routing.

No file, image, source-statistic, Qt or VTK access. ``decode_model`` keeps the
single-block contract; ``decode_blocks`` assembles a complete routed model.
Other encodings and unsupported subtrees remain errors, never partial success.
"""
from functools import lru_cache
from bisect import bisect_right
from dataclasses import dataclass
from math import prod
from struct import pack,unpack
from itertools import product

import numpy as np

__all__ = ['decode_model', 'decode_blocks', 'BlockRoute', 'prepare_blocks', 'route_children', 'invariant_cell_faces']

_CORNERS = np.array([[(child >> axis) & 1 for axis in range(3)] for child in range(8)], dtype=np.int64)
_EDGES = np.array([(a, a | (1 << axis)) for axis in range(3)
                   for a in range(8) if not a & (1 << axis)], dtype=np.int64)
_CORNER_TUPLES = tuple(tuple(map(int, row)) for row in _CORNERS)
_EDGE_TUPLES = tuple(tuple(map(int, row)) for row in _EDGES)


def _check(cancel):
    if cancel is not None and cancel():
        raise InterruptedError('原始表面几何解码已取消。')


@lru_cache(maxsize=1)
def _classic_cases():
    """Derive the tiny topology table once through a public dependency API."""
    from skimage.measure import marching_cubes
    middle = (_CORNERS[_EDGES[:, 0]] + _CORNERS[_EDGES[:, 1]]) / 2
    cases = [np.empty((0, 3), dtype=np.int8)]
    for mask in range(1, 255):
        field = np.array([-1. if mask & (1 << corner) else 1. for corner in range(8)])
        vertices, faces, _, _ = marching_cubes(field.reshape(2, 2, 2), 0., method='lorensen')
        xyz = vertices[:, ::-1]
        matches = np.all(xyz[:, None, :] == middle[None, :, :], axis=2)
        edge_indices = np.argmax(matches, axis=1)
        cases.append(edge_indices[faces].astype(np.int8))
    cases.append(np.empty((0, 3), dtype=np.int8))
    # Calibrate only global handedness after reversing the API's ZYX axes.
    # Case 1 encloses corner 0: outward points away from that corner.
    triangle = middle[cases[1][0]]
    if np.dot(np.cross(triangle[1]-triangle[0], triangle[2]-triangle[0]), triangle.mean(axis=0)) < 0:
        cases = [faces[:, [0, 2, 1]] for faces in cases]
    return tuple(cases)


def _integer(model, key):
    try:
        value = model[key]
    except (KeyError, ValueError, IndexError):
        raise ValueError('表面模型缺少字段：' + key) from None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError('表面模型整数无效：' + key)
    return int(value)


def invariant_cell_faces(codes):
    """Return only MC faces fixed by eight raw 13-bit codes or unknown None.

    Unknown signs are exhaustively completed. A returned oriented edge triple
    must survive every completion and use only edges with two known endpoints.
    This is a scalar-MC constraint, not a claim about the vendor's native mesh.
    No missing distance, edge intersection or source statistic is invented.
    """
    if isinstance(codes,(str,bytes,dict)):raise ValueError('需要八个原始角点数值或None。')
    try:codes=list(codes)
    except TypeError:raise ValueError('需要八个原始角点数值或None。') from None
    if len(codes)!=8 or any(value is not None and (isinstance(value,(bool,np.bool_))
            or not isinstance(value,(int,np.integer)) or not 0<=value<=8191) for value in codes):
        raise ValueError('角点须为0–8191整数或未知None。')
    unknown=[i for i,value in enumerate(codes) if value is None]
    base=sum(1<<i for i,value in enumerate(codes) if value is not None and value>=4096)
    def canonical(face):
        face=tuple(map(int,face))
        return min(face,face[1:]+face[:1],face[2:]+face[:2])
    cases=_classic_cases();first=cases[base]
    allowed={canonical(face) for face in first
             if all(codes[a] is not None and codes[b] is not None for edge in face for a,b in (_EDGE_TUPLES[int(edge)],))}
    for signs in product((False,True),repeat=len(unknown)):
        if not allowed:break
        mask=base|sum(1<<i for i,inside in zip(unknown,signs) if inside)
        allowed.intersection_update(map(canonical,cases[mask]))
    out=np.array([face for face in first if canonical(face) in allowed],dtype=np.int8).reshape(-1,3)
    out.setflags(write=False)
    return out


def _words(block):
    array = np.asarray(block)
    if array.ndim != 1 or array.dtype.kind not in 'iu' or array.dtype.itemsize != 8:
        raise ValueError('表面节点和叶块须为一维原始64位整数。')
    return array.astype('<u8', copy=False)


@dataclass(frozen=True)
class BlockRoute:
    index: int
    parent: int | None
    level: int
    children: tuple
    split_ends: tuple
    low: tuple
    high: tuple
    node_size: tuple
    node_count: int
    leaf_count: int


def _column(table, field):
    try:
        column = np.asarray(table[field])
    except (KeyError, ValueError, IndexError, TypeError):
        raise ValueError('原始块路由表缺少整数列：' + field) from None
    if column.ndim != 1 or column.dtype.kind not in 'iu' or np.any(column < 0):
        raise ValueError('原始块路由列须为非负整数：' + field)
    return column


def _range(begin, end, size):
    begin, end = int(begin), int(end)
    if not 0 <= begin <= end <= size:
        raise ValueError('原始块路由的半开范围无效。')
    return begin, end


def prepare_blocks(model, level_info, block_info, block_path, split_offsets):
    """Prepare immutable model-local routes from original object-wide tables.

    LevelInfo/BlockInfo are already sliced for this model. BlockPath and
    SplitOffset retain original global Data indices. Split offsets terminate
    parent-node segments; child node references are local to the selected block.
    Empty partition rows remain part of the routing, unlike stored BlockCount.
    """
    count = _integer(model, 'NumberOfLevels')
    size = tuple(_integer(model, 'Size'+axis) for axis in 'XYZ')
    if (not count or min(size) <= 0 or len(level_info) != count
            or _integer(model, 'LevelInfoEnd')-_integer(model, 'LevelInfoBegin') != count
            or _integer(model, 'BlockInfoEnd')-_integer(model, 'BlockInfoBegin') != len(block_info)
            or not len(block_info)):
        raise ValueError('模型层/块范围与提供的完整切片不一致。')
    steps = np.column_stack([_column(level_info, 'Sampling'+axis) for axis in 'XYZ'])
    if np.any((steps != 1) & (steps != 2)):
        raise ValueError('该逐轴块采样尚未验证。')
    node_sizes = [tuple(prod(int(value) for value in steps[level:, axis]) for axis in range(3))
                  for level in range(count)]
    if max(node_sizes[0]) > np.iinfo(np.int64).max or any(a > b for a, b in zip(size, node_sizes[0])):
        raise ValueError('模型大小或块网格超出已声明范围。')
    names = ('ParentBlockIndex','RelativeBlockPathBegin','RelativeBlockPathEnd',
             'SplitOffsetsBegin','SplitOffsetsEnd','NodeBegin','NodeEnd','LeafBegin','LeafEnd')
    columns = {name: _column(block_info, name) for name in names}
    paths, ends = _column(block_path, 'Data'), _column(split_offsets, 'Data')
    if np.any(paths > 7):
        raise ValueError('原始块空间路径包含未验证的方向。')
    children = [[] for _ in block_info]
    depth = [0]*len(block_info)
    node_counts, leaf_counts, bounds, path_depths = [], [], [], []
    for index in range(len(block_info)):
        parent = int(columns['ParentBlockIndex'][index])
        if (index == 0 and parent != 0) or (index and not 0 <= parent < index):
            raise ValueError('块父索引不是此前的模型内块。')
        if index:
            children[parent].append(index)
            depth[index] = depth[parent]+1
        if depth[index] >= count:
            raise ValueError('块层级超过模型声明。')
        n0, n1 = int(columns['NodeBegin'][index]), int(columns['NodeEnd'][index])
        l0, l1 = int(columns['LeafBegin'][index]), int(columns['LeafEnd'][index])
        if n0 > n1 or l0 > l1:
            raise ValueError('原始节点/叶数据范围倒置。')
        node_counts.append(n1-n0); leaf_counts.append(l1-l0)
        start, stop = _range(columns['RelativeBlockPathBegin'][index], columns['RelativeBlockPathEnd'][index], len(paths))
        if index == 0:
            if start != stop or node_counts[0] != 1:
                raise ValueError('当前块路由要求一个已验证的根节点。')
            low, high = (0, 0, 0), node_sizes[0]
            path_depth = 0
        else:
            low, high = bounds[parent]
            path_depth = path_depths[parent]
            for code in paths[start:stop]:
                if path_depth >= count:
                    raise ValueError('空间路径超过模型的逐轴采样层。')
                sampling = steps[path_depth]
                if any(int(code) & (1 << axis) and sampling[axis] == 1 for axis in range(3)):
                    raise ValueError('空间路径在未细分轴上选择了不存在的半区。')
                middle = tuple((a+b)//2 for a, b in zip(low, high))
                low, high = (tuple(middle[axis] if sampling[axis] == 2 and int(code) & (1 << axis) else low[axis] for axis in range(3)),
                             tuple(middle[axis] if sampling[axis] == 2 and not int(code) & (1 << axis) else high[axis] for axis in range(3)))
                path_depth += 1
        bounds.append((low, high))
        path_depths.append(path_depth)
    if max(depth)+1 != count:
        raise ValueError('块树没有覆盖模型声明的所有层。')
    result = []
    for index in range(len(block_info)):
        start, stop = _range(columns['SplitOffsetsBegin'][index], columns['SplitOffsetsEnd'][index], len(ends))
        boundaries = tuple(int(value) for value in ends[start:stop])
        if (len(boundaries) != len(children[index])
                or any(a > b for a, b in zip((0,)+boundaries, boundaries))
                or (boundaries and boundaries[-1] != node_counts[index])):
            raise ValueError('块分割表不是完整的父节点分段结束边界。')
        previous = 0
        for child, boundary in zip(children[index], boundaries):
            if node_counts[child] > 8*(boundary-previous):
                raise ValueError('子块节点数超过所属父节点分段的可能数量。')
            previous = boundary
        low, high = bounds[index]
        result.append(BlockRoute(index, None if index == 0 else int(columns['ParentBlockIndex'][index]),
                                 depth[index], tuple(children[index]), boundaries,
                                 low, high, node_sizes[depth[index]], node_counts[index], leaf_counts[index]))
    return tuple(result)


def route_children(layout, index, positions, nodes, *, cancel=None):
    """Route one actual node block; no file reads or partial successful result."""
    _check(cancel)
    if isinstance(index, (bool, np.bool_)) or not isinstance(index, (int, np.integer)) or not 0 <= index < len(layout):
        raise ValueError('块索引超出当前模型。')
    spec = layout[int(index)]
    points = np.asarray(positions)
    words = _words(nodes)
    if points.shape != (spec.node_count, 3) or points.dtype.kind not in 'iu' or len(words) != spec.node_count:
        raise ValueError('原始节点和整数位置数量/形状不一致。')
    points = points.astype(np.int64, copy=False)
    if np.any(points < spec.low) or np.any(points > np.asarray(spec.high)-spec.node_size):
        raise ValueError('节点位置超出原块空间路径。')
    result = {child: np.full((layout[child].node_count, 3), -1, np.int64) for child in spec.children}
    for row, word in enumerate(words):
        if row % 64 == 0:
            _check(cancel)
        word = int(word); mask = (word >> 24) & 255
        if not mask:
            continue
        if not spec.children:
            raise ValueError('末层节点仍引用不存在的子块。')
        child = spec.children[bisect_right(spec.split_ends, row)]
        target = result[child]; scale = np.asarray(layout[child].node_size)
        start = word & 0xffffff
        for corner in range(8):
            if not mask & (1 << corner):
                continue
            reference = start + (mask & ((1 << corner)-1)).bit_count()
            if reference >= len(target) or target[reference, 0] >= 0:
                raise ValueError('子块内节点引用越界或重复。')
            target[reference] = points[row] + _CORNERS[corner]*scale
    for child, target in result.items():
        block = layout[child]
        if (np.any(target < 0) or np.any(target < block.low)
                or np.any(target > np.asarray(block.high)-block.node_size)):
            raise ValueError('子块节点没有完整覆盖或不符合原始空间路径。')
        target.setflags(write=False)
    return result


def _geometry_parameters(model):
    source_id, frame = _integer(model, 'ID'), _integer(model, 'ID_Time')
    count = _integer(model, 'NumberOfLevels')
    size = np.array([_integer(model, 'Size'+axis) for axis in 'XYZ'])
    if not count or np.any(size <= 0) or _integer(model, 'DataCountPerChildNode') != 8:
        raise ValueError('当前几何核心要求完整层及8个原始角点。')
    if float(model['Threshold']) != float(np.float32(4096/8191)):
        raise ValueError('该表面阈值编码尚未验证，不能静默采用其它零值。')
    low = np.array([model['ExtendMin'+axis] for axis in 'XYZ'], dtype=float)
    high = np.array([model['ExtendMax'+axis] for axis in 'XYZ'], dtype=float)
    if not np.isfinite([low, high]).all() or np.any(high <= low):
        raise ValueError('原表面物理范围须有限且为正。')
    return source_id, frame, count, size, low, high


class _MeshBuilder:
    """One lattice-edge cache for the whole model, shared by both decoders."""
    def __init__(self):
        self.cases = _classic_cases()
        self.vertices, self.triangles, self.vertex_index = [], [], {}
        self.corner_signs = {}

    def add_cell(self, origin, q, mask):
        # Uniform cells also constrain neighboring shared corners. Their
        # distance magnitudes may be saturated; only inside/outside must agree.
        x,y,z=map(int,origin)
        for corner,(dx,dy,dz) in enumerate(_CORNER_TUPLES):
            key = pack('<qqq',x+dx,y+dy,z+dz)
            inside = bool(q[corner] >= 4096)
            previous = self.corner_signs.get(key)
            if previous is not None and previous != inside:
                raise ValueError('相邻最细单元共享角点的内外标记不一致。')
            self.corner_signs[key] = inside
        if mask in (0, 255):
            return
        # Fixed UNORM midpoint, not the first-inside code stored as Threshold.
        distance = q.astype(float)-4095.5
        field = distance*np.abs(distance)
        cell_vertices = {}
        for face in self.cases[mask]:
            triangle = []
            for edge in face:
                edge = int(edge)
                if edge not in cell_vertices:
                    first, last = _EDGE_TUPLES[edge]
                    dx,dy,dz = _CORNER_TUPLES[first]
                    corner = (x+dx,y+dy,z+dz)
                    axis = edge//4
                    key = pack('<qqqB',*corner,axis)
                    fraction = field[first]/(field[first]-field[last])
                    if key not in self.vertex_index:
                        point = list(map(float,corner))
                        point[axis] += float(fraction)
                        self.vertex_index[key] = len(self.vertices)
                        self.vertices.append(tuple(point))
                    vertex = self.vertex_index[key]
                    # Inside/outside was already checked at every shared corner,
                    # including uniform cells; retain exact edge-position checks.
                    if self.vertices[vertex][axis] != float(corner[axis])+fraction:
                        raise ValueError('相邻单元共享边的位置或内外方向不一致。')
                    cell_vertices[edge] = vertex
                triangle.append(cell_vertices[edge])
            self.triangles.append(tuple(triangle))

    def result(self, source_id, frame, size, low, high):
        # All joins are checked. Release construction-only caches before
        # allocating contiguous output arrays, avoiding their overlapping peaks.
        self.corner_signs.clear(); self.vertex_index.clear()
        vertices = np.asarray(self.vertices, dtype=np.float64).reshape(-1, 3)
        if np.any(vertices < 0) or np.any(vertices > size):
            raise ValueError('原表面几何超出声明的模型网格。')
        vertices = vertices*((high-low)/size)+low
        triangles = np.asarray(self.triangles, dtype=np.int64).reshape(-1, 3)
        vertices.setflags(write=False); triangles.setflags(write=False)
        return dict(id=source_id, frame=frame, vertices=vertices, triangles=triangles)


def decode_model(model, level_info, node_blocks, leaf_blocks, *, cancel=None):
    """Existing single-block-per-level decoder; no source statistics or IO."""
    _check(cancel)
    source_id, frame, count, size, low, high = _geometry_parameters(model)
    if count != len(node_blocks) or count != len(leaf_blocks) or count != len(level_info):
        raise ValueError('当前几何核心要求每层一个完整块。')
    try:
        steps = np.column_stack([level_info['Sampling'+axis] for axis in 'XYZ'])
    except (KeyError, ValueError, IndexError, TypeError):
        raise ValueError('表面层表缺少 SamplingXYZ。') from None
    if steps.dtype.kind not in 'iu' or np.any((steps != 1) & (steps != 2)):
        raise ValueError('该逐轴细分采样尚未验证。')
    nodes = [_words(block) for block in node_blocks]
    leaves = [_words(block).view('<u2') for block in leaf_blocks]
    if len(nodes[0]) != 1:
        raise ValueError('当前几何核心尚未支持多个根块。')

    mesh = _MeshBuilder()
    positions = np.zeros((1, 3), dtype=np.int64)
    for level, (block, values) in enumerate(zip(nodes, leaves)):
        _check(cancel)
        if len(block) != len(positions):
            raise ValueError('原始节点数量与可达子树不一致。')
        scale = steps[level+1:].prod(axis=0) if level+1 < count else np.ones(3, dtype=np.int64)
        following = np.full((len(nodes[level+1]), 3), -1, dtype=np.int64) if level+1 < count else None
        for index, word in enumerate(block):
            if index % 64 == 0:
                _check(cancel)
            word = int(word)
            children, data_mask = (word >> 24) & 255, word >> 56
            child_offset, value_offset = word & 0xffffff, (word >> 32) & 0xffffff
            for child in range(8):
                origin = positions[index] + _CORNERS[child] * scale
                subdivided = bool(children & (1 << child))
                if subdivided:
                    child_index = child_offset + (children & ((1 << child)-1)).bit_count()
                    if (following is None or child_index >= len(following)
                            or np.any(following[child_index] >= 0)):
                        raise ValueError('原始子节点引用无效、重复或超过层级。')
                    following[child_index] = origin
                if not data_mask & (1 << child):
                    continue
                start = value_offset*2 + 16*(data_mask & ((1 << child)-1)).bit_count()
                if start+16 > len(values):
                    raise ValueError('原始叶角点包已截断。')
                q = values[start:start+8] & 8191
                mask = sum((1 << corner) for corner in range(8) if q[corner] >= 4096)
                if following is not None:
                    if mask not in (0, 255) and not subdivided:
                        raise ValueError('尚未支持未细分的跨零粗单元，不能省略其几何。')
                    continue
                mesh.add_cell(origin, q, mask)
        if following is not None:
            if np.any(following < 0):
                raise ValueError('来源含无法从当前块到达的节点，不能丢弃。')
            positions = following
    _check(cancel)
    return mesh.result(source_id, frame, size, low, high)


def decode_blocks(model, level_info, block_info, block_path, split_offsets,
                  node_blocks, leaf_blocks, *, cancel=None):
    """Decode every block of one model, welding across all finest block faces.

    Arrays are per-block original64-bit words; tables follow prepare_blocks.
    Referenced cached leaf packets are checked; only finest cells emit faces.
    Unsupported missing coarse geometry raises instead of silently omitting.
    """
    _check(cancel)
    source_id, frame, count, size, low, high = _geometry_parameters(model)
    if len(node_blocks) != len(block_info) or len(leaf_blocks) != len(block_info):
        raise ValueError('必须提供所选模型的全部节点和叶块。')
    layout = prepare_blocks(model, level_info, block_info, block_path, split_offsets)
    steps = np.column_stack([level_info['Sampling'+axis] for axis in 'XYZ'])
    pending = {0: np.zeros((1, 3), dtype=np.int64)}
    mesh = _MeshBuilder()
    for index, spec in enumerate(layout):
        _check(cancel)
        nodes, values = _words(node_blocks[index]), _words(leaf_blocks[index]).view('<u2')
        if len(nodes) != spec.node_count or len(values) != spec.leaf_count*4:
            raise ValueError('原节点/叶数据长度与块表不一致。')
        positions = pending.pop(index)
        pending.update(route_children(layout, index, positions, nodes, cancel=cancel))
        scale = np.asarray(spec.node_size)//steps[spec.level]
        for row, word in enumerate(nodes):
            if row % 64 == 0:
                _check(cancel)
            word = int(word); children, data_mask = (word >> 24) & 255, word >> 56
            offset = (word >> 32) & 0xffffff
            for child in range(8):
                if not data_mask & (1 << child):
                    continue
                start = offset*2+16*(data_mask & ((1 << child)-1)).bit_count()
                if start+16 > len(values):
                    raise ValueError('原始叶角点包已截断。')
                q = values[start:start+8] & 8191
                mask = sum(1 << corner for corner in range(8) if q[corner] >= 4096)
                if spec.level+1 < count:
                    if mask not in (0, 255) and not children & (1 << child):
                        raise ValueError('尚未支持未细分的跨零粗单元，不能省略其几何。')
                    continue
                mesh.add_cell(positions[row]+_CORNERS[child]*scale, q, mask)
    _check(cancel)
    _complete_sparse_faces(mesh,layout,steps,node_blocks,leaf_blocks,size,cancel)
    return mesh.result(source_id, frame, size, low, high)


class _SparseCells:
    """Point queries on already validated raw blocks; no additional file IO."""
    def __init__(self,layout,steps,nodes,leaves,cancel):
        self.layout,self.steps,self.nodes,self.leaves=layout,np.asarray(steps,dtype=np.int64),nodes,leaves
        self.cancel=cancel;self.cache={}

    def at(self,cell):
        cell=tuple(map(int,cell))
        if cell in self.cache:return self.cache[cell]
        target=np.asarray(cell);index=row=0;position=np.zeros(3,np.int64)
        while True:
            _check(self.cancel)
            spec=self.layout[index];scale=np.asarray(spec.node_size)//self.steps[spec.level]
            bits=(self.steps[spec.level]==2)&(target>=position+scale)
            child=sum(int(bits[axis])<<axis for axis in range(3))
            origin=position+_CORNERS[child]*scale
            word=int(self.nodes[index][row]);children=(word>>24)&255;data_mask=(word>>56)&255
            if spec.level+1==len(self.steps) or not children&(1<<child):
                packet=None
                if data_mask&(1<<child):
                    start=((word>>32)&0xffffff)*2+16*(data_mask&((1<<child)-1)).bit_count()
                    # At most five original64-bit words for a possibly half-word
                    # aligned packet; never convert/copy the whole leaf block.
                    begin,offset=divmod(start,4);end=begin+(offset+19)//4
                    packet=_words(self.leaves[index][begin:end]).view('<u2')[offset:offset+16]
                    if len(packet)!=16:raise ValueError('原始叶角点包已截断。')
                result=(spec.level,tuple(map(int,origin)),packet)
                self.cache[cell]=result;return result
            next_index=spec.children[bisect_right(spec.split_ends,row)]
            row=(word&0xffffff)+(children&((1<<child)-1)).bit_count()
            index=next_index;position=origin

    def codes(self,origin):
        wanted={tuple(np.asarray(origin)+corner):i for i,corner in enumerate(_CORNERS)}
        codes=[None]*8
        for delta in product((-1,0,1),repeat=3):
            cell=tuple(a+b for a,b in zip(origin,delta))
            if any(value<0 or value>=bound for value,bound in zip(cell,self.layout[0].node_size)):continue
            level,position,packet=self.at(cell)
            if level+1!=len(self.steps) or packet is None:continue
            for slot,corner in enumerate(_CORNER_TUPLES):
                point=tuple(a+b for a,b in zip(position,corner))
                if point not in wanted:continue
                i=wanted[point];q=int(packet[slot]&8191)
                if codes[i] is not None and (codes[i]>=4096)!=(q>=4096):
                    raise ValueError('相邻最细单元共享角点的内外标记不一致。')
                codes[i]=q
        return codes


def _complete_sparse_faces(mesh,layout,steps,nodes,leaves,size,cancel):
    """Recover only unavoidable finest-cell faces on existing source edges.

    This is not a generic boundary cap: the source must omit that exact finest
    packet, every possible unknown sign must retain the face, all intersections
    must already exist, and its oriented edges must pair with single mesh edges.
    """
    if not mesh.triangles:return
    # All stored cells have already passed their shared-sign checks. Point
    # queries below re-read only local raw packets, so release this large cache
    # before allocating the temporary edge-index buffer.
    mesh.corner_signs.clear()
    triangles=np.asarray(mesh.triangles,dtype=np.int64);count=len(triangles);factor=len(mesh.vertices)
    if factor>2**32:raise ValueError('原表面顶点数量超出精确边索引范围。')
    keys=np.empty(3*count,np.uint64);scratch=np.empty(count,np.uint64)
    for group,(a,b) in enumerate(((0,1),(1,2),(2,0))):
        _check(cancel);part=keys[group*count:(group+1)*count]
        np.minimum(triangles[:,a],triangles[:,b],out=part,casting='unsafe')
        part*=np.uint64(factor)
        np.maximum(triangles[:,a],triangles[:,b],out=scratch,casting='unsafe')
        part+=scratch
    del scratch,triangles
    keys.sort();_check(cancel)
    single=np.ones(len(keys),bool)
    single[1:]&=keys[1:]!=keys[:-1];single[:-1]&=keys[:-1]!=keys[1:]
    boundary={divmod(int(key),factor) for key in keys[single]}
    del keys,single
    if not boundary:return
    directions={}
    for row,face in enumerate(mesh.triangles):
        if row%64==0:_check(cancel)
        for a,b in ((face[0],face[1]),(face[1],face[2]),(face[2],face[0])):
            key=(min(a,b),max(a,b))
            if key in boundary:directions[key]=(a,b)
        if len(directions)==len(boundary):break
    wanted={index for edge in boundary for index in edge};lattice={}
    for row,(key,index) in enumerate(mesh.vertex_index.items()):
        if row%64==0:_check(cancel)
        if index in wanted:
            lattice[index]=unpack('<qqqB',key);wanted.remove(index)
            if not wanted:break
    def cells(edge):
        point=edge[:3];axis=edge[3];other=[i for i in range(3) if i!=axis]
        return {tuple(point[i]-(bits[other.index(i)] if i in other else 0) for i in range(3))
                for bits in product((0,1),repeat=2)}
    candidates=set()
    for row,(a,b) in enumerate(boundary):
        if row%64==0:_check(cancel)
        candidates.update(cells(lattice[a])&cells(lattice[b]))
    _check(cancel)
    source=_SparseCells(layout,steps,nodes,leaves,cancel)
    for origin in sorted(candidates):
        _check(cancel)
        if any(a<0 or a>=bound for a,bound in zip(origin,size)):continue
        level,position,packet=source.at(origin)
        if level+1!=len(steps) or position!=origin or packet is not None:continue
        for face in invariant_cell_faces(source.codes(origin)):
            indices=[]
            for edge in face:
                first,_=_EDGE_TUPLES[int(edge)];corner=_CORNER_TUPLES[first]
                key=pack('<qqqB',*(a+b for a,b in zip(origin,corner)),int(edge)//4)
                index=mesh.vertex_index.get(key)
                if index is None:break
                indices.append(index)
            if len(indices)!=3:continue
            pairs=list(zip(indices,indices[1:]+indices[:1]))
            if not all(directions.get((min(a,b),max(a,b)))==(b,a) for a,b in pairs):continue
            mesh.triangles.append(tuple(indices))
            for a,b in pairs:directions.pop((min(a,b),max(a,b)))
