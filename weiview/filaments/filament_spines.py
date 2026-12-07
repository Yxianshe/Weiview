"""CPU-only independent spine heads, calibrated connections and batch append.

XYZ physical geometry / ZYX volumes. No classifier, Qt or rendering dependency.
See docs/FILAMENT_SPINES_CORE.md for statuses and snapshot semantics.
"""
from copy import deepcopy

import numpy as np
from scipy.spatial import cKDTree

from weiview.filaments import filament_seeds as seeds
from weiview.filaments.filament_path import trace_path

HEAD_KEYS = tuple('spine_' + key for key in seeds.SEED_KEYS)
PREPARED_KEYS = ('spine_path_points', 'spine_path_offsets', 'spine_root_edge_ids',
                 'spine_root_parameters', 'spine_lengths', 'spine_status')
SPINE_ARRAY_KEYS = HEAD_KEYS + PREPARED_KEYS
__all__ = ['HEAD_KEYS', 'SPINE_ARRAY_KEYS', 'detect_spines', 'prepare_spines',
           'append_spines', 'attach_spines', 'invalidate_spines', 'spine_rows',
           'add_spine_head', 'remove_spine_heads', 'label_spine_heads']


def _meta(graph):
    return deepcopy(graph.get('filament_meta', {}).get('spines', {}))


def _cancel(cancel):
    if cancel is not None and cancel():
        raise InterruptedError('spine operation canceled')


def _empty_paths(count):
    return dict(zip(PREPARED_KEYS, (np.empty((0, 3)), np.zeros(count+1, np.int64),
        np.zeros(count, np.int64), np.full(count, -1.), np.full(count, -1.),
        np.zeros(count, np.uint8))))


def _head_alias(graph):
    meta = _meta(graph)
    if 'spine_seed_points' not in graph:
        return seeds._empty(meta)
    return {**{key: graph['spine_' + key] for key in seeds.SEED_KEYS},
            'seed_meta': meta, 'filament_meta': {'seeds': meta}}


def _paths(extension, count):
    present = [key in extension for key in PREPARED_KEYS]
    if not any(present):
        return _empty_paths(count)
    if not all(present):
        raise ValueError('all six prepared spine arrays are required')
    points = np.asarray(extension['spine_path_points'])
    if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
        raise ValueError('spine_path_points must be finite Px3')
    offsets = np.asarray(extension['spine_path_offsets'])
    roots = np.asarray(extension['spine_root_edge_ids'])
    status = np.asarray(extension['spine_status'])
    for values, shape, name in ((offsets, (count+1,), 'offsets'),
                                (roots, (count,), 'root IDs'), (status, (count,), 'status')):
        if values.shape != shape or values.dtype.kind not in 'iu':
            raise ValueError(f'invalid spine {name}')
    if (offsets[0] != 0 or int(offsets[-1]) != len(points)
            or np.any(offsets[1:] < offsets[:-1]) or np.any(status > 5)
            or np.any(roots < 0) or (roots.size and int(roots.max()) > seeds._ID_MAX)):
        raise ValueError('invalid spine offsets, roots or status')
    parameters = np.asarray(extension['spine_root_parameters'], dtype=np.float64)
    lengths = np.asarray(extension['spine_lengths'], dtype=np.float64)
    if (parameters.shape != (count,) or lengths.shape != (count,)
            or not np.isfinite(parameters).all() or not np.isfinite(lengths).all()
            or np.any((parameters != -1) & ((parameters < 0) | (parameters > 1)))
            or np.any((lengths != -1) & (lengths < 0))):
        raise ValueError('invalid spine root parameters or lengths')
    for i in range(count):
        size = int(offsets[i+1]) - int(offsets[i])
        if status[i] == 1 or (status[i] == 5 and size):
            if size < 2 or roots[i] == 0 or parameters[i] < 0 or lengths[i] <= 0:
                raise ValueError('ready/applied spine must have a rooted nonzero path')
        elif size:
            raise ValueError('unprepared or failed spine must have an empty path')
    return dict(zip(PREPARED_KEYS, (np.asarray(points, np.float64),
        np.asarray(offsets, np.int64), np.asarray(roots, np.int64), parameters,
        lengths, np.asarray(status, np.uint8))))


def attach_spines(graph, extension):
    """Attach an immutable head/path snapshot; accepts extension or whole graph."""
    heads = seeds._extension({key: extension['spine_' + key] for key in seeds.SEED_KEYS})
    arrays = {'spine_' + key: value for key, value in heads.items()}
    arrays.update(_paths(extension, len(heads['seed_ids'])))
    result = seeds._snapshot({key: value for key, value in graph.items()
                             if key not in (*SPINE_ARRAY_KEYS, 'spine_meta')})
    meta = _meta(extension)
    meta.update(deepcopy(extension.get('spine_meta', {})))
    if tuple(meta.get('feature_names', seeds.FEATURE_NAMES)) != seeds.FEATURE_NAMES:
        raise ValueError('spine feature_names must match six head features')
    meta['feature_names'] = list(seeds.FEATURE_NAMES)
    meta.setdefault('source', {})
    minimum = int(heads['seed_ids'].max())+1 if len(heads['seed_ids']) else 1
    next_id = seeds._integer(meta.get('next_seed_id', minimum), 'next_seed_id')
    if next_id < minimum:
        raise ValueError('next_seed_id would reuse an existing head ID')
    meta['next_seed_id'] = next_id
    meta.setdefault('prepared', False)
    meta.setdefault('stale', True)
    result.update({key: value if seeds._stable(value) else seeds._freeze(value)
                   for key, value in arrays.items()})
    from weiview.filaments.filament_annotations import prune_custom_labels
    result.setdefault('filament_meta', {})['spines'] = prune_custom_labels(meta,heads['seed_ids'])
    return result


def _bounds(bounds, shape):
    upper = np.asarray(shape[::-1], dtype=np.int64)-1
    if bounds is None:
        return np.stack((np.zeros(3, np.int64), upper))
    box = np.asarray(bounds, dtype=np.float64)
    if (box.shape != (2, 3) or not np.isfinite(box).all()
            or np.any(box != np.floor(box)) or np.any(box[0] < 0)
            or np.any(box[1] > upper) or np.any(box[0] > box[1])):
        raise ValueError('bounds must be inclusive integer XYZ voxel pairs')
    return box.astype(np.int64)


def _calibration(meta, raw, spacing, source=None):
    if 'spacing' in meta and not np.array_equal(meta['spacing'], spacing):
        raise ValueError('spine source spacing conflicts with cloud')
    if 'shape' in meta and list(meta['shape']) != list(raw.shape):
        raise ValueError('spine source shape conflicts with cloud')
    if source is not None:
        if not isinstance(source, dict):
            raise ValueError('source must be a metadata dict')
        if 'source' in meta and meta['source'] != source:
            raise ValueError('spine source conflicts with cloud')
    declared = source if source is not None else meta.get('source', {})
    if 'shape' in declared and list(declared['shape']) != list(raw.shape):
        raise ValueError('declared source shape conflicts with volume')
    if 'spacing' in declared and not np.array_equal(declared['spacing'], spacing):
        raise ValueError('declared source spacing conflicts with volume')


def detect_spines(graph, volume, *, spacing=(1, 1, 1), diameter=1, threshold=0,
                  response_threshold=0, min_distance=None, max_length=5,
                  max_candidates=1000, source=None, bounds=None, cancel=None,
                  intensity_weight=8, path_threshold=None, max_expansions=200000):
    """Replace the head cloud, then prepare once with independent path settings."""
    raw, spacing = seeds._volume(volume), seeds._spacing(spacing)
    source = {} if source is None else source
    _calibration({}, raw, spacing, source)
    box = _bounds(bounds, raw.shape)
    lo, hi = box
    crop = raw[lo[2]:hi[2]+1, lo[1]:hi[1]+1, lo[0]:hi[0]+1]
    prior = _meta(graph)
    minimum = int(graph['spine_seed_ids'].max())+1 if len(graph.get('spine_seed_ids', [])) else 1
    first = max(minimum, seeds._integer(prior.get('next_seed_id', minimum), 'next_seed_id'))
    detected = seeds.detect_seeds(crop, spacing=spacing, diameters=(diameter,),
        threshold=threshold, response_threshold=response_threshold, min_distance=min_distance,
        max_candidates=max_candidates, first_id=first, cancel=cancel)
    arrays = {'spine_' + key: value for key, value in detected.items() if key in seeds.SEED_KEYS}
    arrays['spine_seed_points'] = detected['seed_points'] + lo*spacing if np.any(lo) else detected['seed_points']
    # Features use the full source even when detection filtering was explicitly cropped.
    features=detected['seed_features']
    if np.any(lo) or crop.shape!=raw.shape:
        features = np.empty_like(detected['seed_features'])
        for i, point in enumerate(arrays['spine_seed_points']):
            _cancel(cancel)
            index = np.floor(point/spacing+.5).astype(np.intp)[::-1]
            features[i] = seeds._local_features(raw, index, spacing,
                detected['seed_radii'][i], detected['seed_scores'][i])
    arrays['spine_seed_features'] = features
    meta = deepcopy(detected['seed_meta'])
    meta.update(source=deepcopy(source), shape=list(raw.shape), bounds=box.tolist(),
                diameter=float(diameter), prepared=False, stale=True,
                history=deepcopy(prior.get('history', [])),
                applied_seed_ids=list(prior.get('applied_seed_ids', [])))
    arrays['spine_meta'] = meta
    cloud = attach_spines(graph, arrays)
    return prepare_spines(cloud, raw, spacing=spacing, max_length=max_length,
        intensity_weight=intensity_weight, threshold=path_threshold,
        max_expansions=max_expansions, bounds=bounds, cancel=cancel)


def _shaft_index(graph):
    indices = np.flatnonzero(graph['edge_types'] == 0)
    edges = graph['edges'][indices]
    starts = graph['points'][edges[:, 0]]
    vectors = graph['points'][edges[:, 1]]-starts
    lengths = np.linalg.norm(vectors, axis=1)
    centers = starts + vectors*.5
    return (indices, starts, vectors, lengths,
            cKDTree(centers) if len(indices) else None,
            float(lengths.max())*.5 if len(indices) else 0.)


def _root(graph, index, head, maximum):
    indices, starts, vectors, lengths, tree, maximum_half_length = index
    if tree is None:
        return None, 'no_root'
    # Any segment within L has center distance <= L + its half length.
    # Query one head at a time; never allocate a heads x edges distance matrix.
    candidates = np.asarray(tree.query_ball_point(head,
        np.nextafter(maximum + maximum_half_length, np.inf)), dtype=np.intp)
    if not len(candidates):
        return None, 'too_long'
    delta = head - starts[candidates]
    denominator = lengths[candidates]**2
    parameters = np.divide(np.einsum('ij,ij->i', delta, vectors[candidates]),
                           denominator, out=np.zeros(len(candidates)), where=denominator > 0)
    parameters = np.clip(parameters, 0, 1)
    projected = starts[candidates] + parameters[:, None]*vectors[candidates]
    distances = np.linalg.norm(projected-head, axis=1)
    valid = np.flatnonzero(distances <= maximum)
    if not len(valid):
        return None, 'too_long'
    # lexsort is deterministic for exact distance ties and preserves int64 IDs.
    winner = valid[np.lexsort((graph['edge_ids'][indices[candidates[valid]]], distances[valid]))[0]]
    edge = int(indices[candidates[winner]])
    return (edge, float(parameters[winner]), projected[winner]), None


def _binding(graph, edge):
    nodes = graph['edges'][edge]
    return dict(edge_id=int(graph['edge_ids'][edge]),
                node_ids=graph['node_ids'][nodes].tolist(), points=graph['points'][nodes].tolist())


def prepare_spines(graph, volume, *, spacing, max_length, intensity_weight=8,
                   threshold=None, max_expansions=200000, bounds=None, cancel=None):
    """Recompute current shaft bindings atomically; per-head failures stay empty."""
    raw, spacing = seeds._volume(volume), seeds._spacing(spacing)
    maximum = seeds._number(max_length, 'max_length', positive=True)
    weight = seeds._number(intensity_weight, 'intensity_weight', minimum=0)
    limit = seeds._integer(max_expansions, 'max_expansions')
    threshold = None if threshold is None else seeds._number(threshold, 'threshold')
    if cancel is not None and not callable(cancel):
        raise ValueError('cancel must be callable or None')
    meta = _meta(graph)
    _calibration(meta, raw, spacing)
    box = _bounds(bounds, raw.shape)
    _cancel(cancel)
    cloud = attach_spines(graph, graph)
    count = len(cloud['spine_seed_ids'])
    arrays = {key: cloud[key] for key in HEAD_KEYS}
    prepared = _empty_paths(count)
    paths, offsets, bindings, failures = [], [0], {}, {}
    index = _shaft_index(graph)
    applied = set(meta.get('applied_seed_ids', []))
    for i, (seed_id, head) in enumerate(zip(cloud['spine_seed_ids'], cloud['spine_seed_points'])):
        _cancel(cancel)
        path = np.empty((0, 3))
        if int(seed_id) in applied or cloud['spine_status'][i] == 5:
            prepared['spine_status'][i] = 5
            # Preserve historical applied path and root; never append it again.
            a, b = cloud['spine_path_offsets'][i:i+2]
            path = cloud['spine_path_points'][a:b]
            for key in ('spine_root_edge_ids', 'spine_root_parameters', 'spine_lengths'):
                prepared[key][i] = cloud[key][i]
        else:
            root, reason = _root(graph, index, head, maximum)
            if root is None:
                prepared['spine_status'][i] = 2 if reason == 'no_root' else 3
            else:
                edge, parameter, point = root
                prepared['spine_root_edge_ids'][i] = graph['edge_ids'][edge]
                prepared['spine_root_parameters'][i] = parameter
                # A polyline of length <= L cannot leave root +/- L in any axis.
                # floor/ceil plus one voxel includes endpoint rounding and grid steps.
                lower = np.maximum(box[0], np.floor((point-maximum)/spacing).astype(np.int64)-1)
                upper = np.minimum(box[1], np.ceil((point+maximum)/spacing).astype(np.int64)+1)
                try:
                    traced = trace_path(raw, point, head, spacing=spacing,
                        intensity_weight=weight, threshold=threshold, max_expansions=limit,
                        bounds=(lower, upper), cancel=cancel)
                    grid = traced['points']
                    path = np.vstack((point, grid[1:], head))
                    path = path[np.r_[True, np.any(np.diff(path, axis=0) != 0, axis=1)]]
                    length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
                    if length > maximum:
                        reason = 'too_long'
                        prepared['spine_status'][i] = 3
                    elif length <= 0:
                        reason = 'no_path'
                        prepared['spine_status'][i] = 4
                    else:
                        prepared['spine_status'][i] = 1
                        prepared['spine_lengths'][i] = length
                        bindings[str(int(seed_id))] = _binding(graph, edge)
                except (ValueError, RuntimeError) as exc:
                    reason = 'budget' if 'expansion limit' in str(exc) else 'no_path'
                    prepared['spine_status'][i] = 4
                if prepared['spine_status'][i] != 1:
                    path = np.empty((0, 3))
            if reason:
                failures[str(int(seed_id))] = reason
        paths.append(path)
        offsets.append(offsets[-1]+len(path))
    prepared['spine_path_points'] = np.concatenate(paths) if paths else np.empty((0, 3))
    prepared['spine_path_offsets'] = np.asarray(offsets, np.int64)
    meta.update(prepared=True, stale=False, spacing=spacing.tolist(), shape=list(raw.shape),
        max_length=maximum, root_bindings=bindings, failures=failures,
        preparation=dict(max_length=maximum, intensity_weight=weight, threshold=threshold,
                         max_expansions=limit, bounds=box.tolist(),
                         crop='root_plus_minus_max_length_with_one_voxel_rounding_margin'))
    arrays.update(prepared, spine_meta=meta)
    _cancel(cancel)
    return attach_spines(graph, arrays)


def invalidate_spines(graph):
    """Keep head-local features/classification, discard unapplied root bindings."""
    if 'spine_seed_points' not in graph:
        return seeds._snapshot(graph)
    meta = _meta(graph)
    arrays = {key: graph[key] for key in HEAD_KEYS}
    prepared = _empty_paths(len(graph['spine_seed_ids']))
    offsets, paths = [0], []
    for i, status in enumerate(graph['spine_status']):
        a, b = graph['spine_path_offsets'][i:i+2]
        path = graph['spine_path_points'][a:b] if status == 5 else np.empty((0, 3))
        if status == 5:
            for key in PREPARED_KEYS[2:]:
                prepared[key][i] = graph[key][i]
        offsets.append(offsets[-1]+len(path))
        paths.append(path)
    prepared['spine_path_points'] = np.concatenate(paths) if paths else np.empty((0, 3))
    prepared['spine_path_offsets'] = np.asarray(offsets, np.int64)
    meta.update(prepared=False, stale=True, root_bindings={}, failures={})
    arrays.update(prepared, spine_meta=meta)
    return attach_spines(graph, arrays)


def _from_alias(graph, alias, *, reset):
    meta = deepcopy(alias.get('filament_meta', {}).get('seeds', alias.get('seed_meta', {})))
    arrays = {'spine_' + key: alias[key] for key in seeds.SEED_KEYS}
    if reset:
        arrays.update(_empty_paths(len(alias['seed_ids'])))
        applied = set(meta.get('applied_seed_ids', []))
        arrays['spine_status'][[int(value) in applied for value in alias['seed_ids']]] = 5
        meta.update(prepared=False, stale=True, root_bindings={}, failures={})
    else:
        arrays.update({key: graph[key] for key in PREPARED_KEYS})
    arrays['spine_meta'] = meta
    return attach_spines(graph, arrays)


def add_spine_head(graph, point, volume, *, spacing=(1, 1, 1), radius=1, source=None):
    """Manual snapped head; reuse the seed cloud's six full-source features."""
    raw, spacing = seeds._volume(volume), seeds._spacing(spacing)
    _calibration(_meta(graph), raw, spacing, source)
    alias = seeds.add_seed(_head_alias(graph), point, raw, spacing=spacing, radius=radius)
    if source is not None:
        alias['filament_meta']['seeds']['source'] = deepcopy(source)
    return _from_alias(graph, alias, reset=True)


def remove_spine_heads(graph, ids):
    """Remove heads without recycling IDs; clear prepared connections/model."""
    return _from_alias(graph, seeds.remove_seeds(_head_alias(graph), ids), reset=True)


def label_spine_heads(graph, ids, label):
    """0 unlabeled, 1 Keep, 2 Discard; preserve paths, invalidate head model."""
    return _from_alias(graph, seeds.label_seeds(_head_alias(graph), ids, label), reset=False)


def append_spines(graph, seed_ids, *, allow_branched=False, radius=1,
                  spacing=(1, 1, 1), volume=None, cancel=None):
    """Batch split shafts and add independent paths or a same-root prefix trie."""
    from weiview.filaments.filament_graph import build_graph

    spacing = seeds._spacing(spacing)
    radius = seeds._number(radius, 'radius', positive=True)
    if not isinstance(allow_branched, (bool, np.bool_)):
        raise ValueError('allow_branched must be bool')
    if cancel is not None and not callable(cancel):
        raise ValueError('cancel must be callable or None')
    _cancel(cancel)
    cloud = attach_spines(graph, graph)
    meta = _meta(cloud)
    requested = list(seed_ids)
    selected_ids = [seeds._integer(value, 'seed ID') for value in requested]
    if len(set(selected_ids)) != len(selected_ids):
        raise ValueError('duplicate selected spine IDs')
    rows = {int(value): i for i, value in enumerate(cloud['spine_seed_ids'])}
    if not set(selected_ids).issubset(rows):
        raise ValueError('unknown spine IDs')
    if any(value in set(meta.get('applied_seed_ids', [])) or cloud['spine_status'][rows[value]] == 5
           for value in selected_ids):
        raise ValueError('spine head already applied')
    if not selected_ids:
        return cloud
    if meta.get('stale', True) or not meta.get('prepared', False):
        raise ValueError('spine connections stale; prepare connections first')
    if not np.array_equal(meta.get('spacing', spacing), spacing):
        raise ValueError('append spacing conflicts with prepared spine spacing')
    selected = [rows[value] for value in sorted(selected_ids)]
    edges_by_id = {int(value): i for i, value in enumerate(graph['edge_ids'])}
    roots, selected_paths = {}, {}
    for i in selected:
        _cancel(cancel)
        if cloud['spine_status'][i] != 1:
            raise ValueError('only ready heads can be appended')
        sid = str(int(cloud['spine_seed_ids'][i]))
        edge_id = int(cloud['spine_root_edge_ids'][i])
        edge = edges_by_id.get(edge_id)
        if (edge is None or graph['edge_types'][edge] != 0
                or meta.get('root_bindings', {}).get(sid) != _binding(graph, edge)):
            raise ValueError('stale spine root binding; prepare connections first')
        t = float(cloud['spine_root_parameters'][i])
        a, b = graph['edges'][edge]
        point = graph['points'][a]+t*(graph['points'][b]-graph['points'][a])
        start, end = cloud['spine_path_offsets'][i:i+2]
        path = cloud['spine_path_points'][start:end]
        length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        if (not np.array_equal(path[0], point)
                or not np.array_equal(path[-1], cloud['spine_seed_points'][i])
                or length > meta['max_length'] or length != cloud['spine_lengths'][i]):
            raise ValueError('stale or inconsistent prepared path binding')
        roots.setdefault(edge_id, set()).add(t)
        selected_paths[i] = path

    points, radii = graph['points'].tolist(), graph['radii'].tolist()
    node_ids = [int(value) for value in graph['node_ids']]
    next_node = int(graph['filament_meta']['next_node_id'])
    next_edge = int(graph['filament_meta']['next_edge_id'])
    generated, spine_edges, head_edges = [], [], {}

    def node(point, value):
        nonlocal next_node
        if next_node > seeds._ID_MAX:
            raise ValueError('stable node ID capacity exhausted')
        index = len(points)
        points.append(list(point)); radii.append(value); node_ids.append(next_node)
        next_node += 1
        return index

    def edge_id():
        nonlocal next_edge
        if next_edge > seeds._ID_MAX:
            raise ValueError('stable edge ID capacity exhausted')
        value = next_edge
        next_edge += 1
        generated.append(value)
        return value

    root_nodes = {}
    # Allocate root nodes in stable edgeID and increasing oriented parameter order.
    for eid in sorted(roots):
        _cancel(cancel)
        a, b = graph['edges'][edges_by_id[eid]]
        for t in sorted(roots[eid]):
            root_nodes[eid, t] = (int(a) if t == 0 else int(b) if t == 1 else node(
                graph['points'][a]+t*(graph['points'][b]-graph['points'][a]),
                float(graph['radii'][a]+t*(graph['radii'][b]-graph['radii'][a]))))
    edges, edge_ids, types = [], [], []
    for e, eid_value in enumerate(graph['edge_ids']):
        _cancel(cancel)
        eid = int(eid_value)
        a, b = map(int, graph['edges'][e])
        interior = sorted(t for t in roots.get(eid, ()) if 0 < t < 1)
        chain = [a] + [root_nodes[eid, t] for t in interior] + [b]
        for j, (u, v) in enumerate(zip(chain, chain[1:])):
            edges.append([u, v]); edge_ids.append(eid if j == 0 else edge_id())
            types.append(int(graph['edge_types'][e]))
    # Keys include the parent node. Diverged paths never rejoin, even at identical
    # later coordinates; distinct root nodes never merge into shafts or cycles.
    trie = {}
    for i in selected:
        _cancel(cancel)
        eid, t = int(cloud['spine_root_edge_ids'][i]), float(cloud['spine_root_parameters'][i])
        parent = root_nodes[eid, t]
        route = []
        for point in selected_paths[i][1:]:
            _cancel(cancel)
            key = (parent, tuple(point))
            if allow_branched and key in trie:
                child, generated_id = trie[key]
            else:
                child = node(point, radius)
                generated_id = edge_id()
                edges.append([parent, child]); edge_ids.append(generated_id); types.append(1)
                spine_edges.append(generated_id)
                if allow_branched:
                    trie[key] = (child, generated_id)
            route.append(generated_id)
            parent = child
        head_edges[str(int(cloud['spine_seed_ids'][i]))] = route
    filament_meta = deepcopy(graph['filament_meta'])
    filament_meta.pop('branch_classification', None)
    filament_meta.update(next_node_id=next_node, next_edge_id=next_edge)
    _cancel(cancel)
    result = build_graph(points, edges, radii=radii, node_ids=np.asarray(node_ids, np.int64),
        edge_ids=np.asarray(edge_ids, np.int64), edge_types=types, meta=filament_meta,
        spacing=spacing, volume=volume)
    if 'soma_labels' in graph:
        from weiview.filaments.filament_soma import attach_somas
        soma = graph['filament_meta'].get('soma', {})
        result = attach_somas(result, graph, spacing=soma.get('spacing', spacing),
                              max_distance=soma.get('max_distance', 0))
    if 'seed_points' in graph:
        result = seeds.attach_seeds(result, graph)
    arrays = {key: cloud[key] for key in SPINE_ARRAY_KEYS}
    status = cloud['spine_status'].copy()
    status[selected] = 5
    arrays['spine_status'] = status
    meta['applied_seed_ids'] = sorted(set(meta.get('applied_seed_ids', [])) | set(selected_ids))
    meta.setdefault('history', []).append(dict(seed_ids=sorted(selected_ids),
        source=deepcopy(meta.get('source', {})), generated_edge_ids=generated,
        spine_edge_ids=spine_edges, head_edge_ids=head_edges,
        allow_branched=bool(allow_branched), radius=radius,
        split_roots=[dict(edge_id=eid, parameter=t, node_id=node_ids[root_nodes[eid, t]])
                     for eid in sorted(roots) for t in sorted(roots[eid])]))
    arrays['spine_meta'] = meta
    result = invalidate_spines(attach_spines(result, arrays))
    _cancel(cancel)
    return result


def spine_rows(graph):
    """Detached export rows: head-local features plus connection state."""
    if graph is None or 'spine_seed_points' not in graph:
        return []
    rows = seeds.seed_rows(_head_alias(graph))
    stale = bool(_meta(graph).get('stale', True))
    for i, row in enumerate(rows):
        row.update(root_edge_id=int(graph['spine_root_edge_ids'][i]),
                   root_parameter=float(graph['spine_root_parameters'][i]),
                   length=float(graph['spine_lengths'][i]),
                   status=int(graph['spine_status'][i]), stale=stale)
    return rows
