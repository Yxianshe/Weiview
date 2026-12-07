"""Immutable array snapshots for calibrated, undirected filament editing.

Points and radii are physical XYZ quantities; spacing only maps a ZYX volume to
those coordinates. Spine types are annotations. This independently defined graph
model does not implement a proprietary tracer or infer biological structures.
See docs/FILAMENT_GRAPH.md for statistics, terminal and voxel conventions.
"""

from copy import deepcopy
from numbers import Integral

import numpy as np
from scipy import ndimage as ndi

__all__ = ["build_graph", "delete_edges", "delete_nodes", "cut_edge_at", "connect_nodes", "append_path",
           "set_edge_type", "prune_terminal_branches", "refit_radii"]

_ID_MAX = np.iinfo(np.int64).max


def _spacing(spacing):
    result = np.asarray(spacing, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all() or np.any(result <= 0):
        raise ValueError("spacing must contain three finite positive XYZ values")
    return result


def _number(value, name):
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _integers(values, shape, name):
    array = np.asarray(values)
    if array.size == 0 and shape[0] == 0:
        array = np.empty(shape, dtype=np.int64)
    if array.shape != shape or array.dtype.kind not in "iu":
        raise ValueError(f"{name} must be an integer array of shape {shape}")
    if array.size and (array.min() < 0 or int(array.max()) > _ID_MAX):
        raise ValueError(f"{name} must be nonnegative and fit int64")
    return np.array(array, dtype=np.int64, copy=True)


def _points(points):
    array = np.array(points, dtype=float, copy=True)
    if array.shape == (0,):
        array = array.reshape(0, 3)
    if array.ndim != 2 or array.shape[1] != 3 or not np.isfinite(array).all():
        raise ValueError("points must be a finite Nx3 physical XYZ array")
    return array


def _ids(values, count, name):
    array = (np.arange(1, count + 1, dtype=np.int64) if values is None
             else _integers(values, (count,), name))
    if np.any(array <= 0) or len(np.unique(array)) != count:
        raise ValueError(f"{name} must be unique positive IDs")
    return array


def _edge_type(value):
    value = _integer(value, "edge_type", 0)
    if value not in (0, 1):
        raise ValueError("edge_type must be 0 (segment) or 1 (spine annotation)")
    return value


def _metadata(meta, node_ids, edge_ids):
    result = {} if meta is None else deepcopy(meta)
    version = _integer(result.get("version", 1), "version")
    if version != 1:
        raise ValueError("unsupported filament graph version")
    result["version"] = version
    for key, ids in (("next_node_id", node_ids), ("next_edge_id", edge_ids)):
        minimum = int(ids.max()) + 1 if len(ids) else 1
        value = _integer(result.get(key, minimum), key)
        if value < minimum:
            raise ValueError(f"{key} would reuse an existing ID")
        result[key] = value
    return result


def _volume(volume):
    data = np.asarray(volume)
    if data.ndim != 3 or data.dtype.kind not in "buif" or any(n == 0 for n in data.shape):
        raise ValueError("volume must be a nonempty real numeric ZYX array")
    return data


def _sample(data, points, spacing):
    """Sample only node locations; no whole-volume finite mask or copy."""
    coordinates = points / spacing
    upper = np.asarray(data.shape[::-1]) - 1
    tolerance = 8*np.finfo(float).eps*np.maximum(1,np.maximum(np.abs(coordinates),upper))
    inside = ((coordinates >= -tolerance) & (coordinates <= upper+tolerance)).all(axis=1)
    indices = np.floor(np.clip(coordinates[inside],0,upper) + 0.5).astype(np.intp)
    values = np.full(len(points), np.nan)
    values[inside] = data[indices[:, 2], indices[:, 1], indices[:, 0]]
    values[~np.isfinite(values)] = np.nan
    return values


def _statistics(nodes, edges, points, radii, lengths, tubes, samples):
    nodes = np.asarray(nodes, dtype=np.intp)
    edges = np.asarray(edges, dtype=np.intp)
    values = samples[nodes]
    values = values[np.isfinite(values)]
    center = points[nodes].mean(axis=0)
    return dict(node_count=len(nodes), edge_count=len(edges),
                x=float(center[0]), y=float(center[1]), z=float(center[2]),
                length=float(lengths[edges].sum()), tube_volume=float(tubes[edges].sum()),
                mean_radius=float(radii[nodes].mean()),
                min_radius=float(radii[nodes].min()), max_radius=float(radii[nodes].max()),
                centerline_sample_count=len(values),
                centerline_mean_intensity=float(values.mean()) if len(values) else None,
                centerline_min_intensity=float(values.min()) if len(values) else None,
                centerline_max_intensity=float(values.max()) if len(values) else None,
                centerline_sum_intensity=float(values.sum()) if len(values) else None)


def _topology(count, edges, node_ids):
    adjacent = [[] for _ in range(count)]
    for index, (a, b) in enumerate(edges):
        adjacent[a].append(index)
        adjacent[b].append(index)
    degrees = np.fromiter(map(len, adjacent), dtype=np.int64, count=count)
    component_ids = np.zeros(count, dtype=np.int64)
    visited = np.zeros(count, dtype=bool)
    components = []
    for root in range(count):
        if visited[root]:
            continue
        stack, nodes, members = [root], [], []
        visited[root] = True
        while stack:
            node = stack.pop()
            nodes.append(node)
            for edge in adjacent[node]:
                a, b = edges[edge]
                if node == a:
                    members.append(edge)
                other = b if node == a else a
                if not visited[other]:
                    visited[other] = True
                    stack.append(other)
        component_id = int(node_ids[nodes].min())
        component_ids[nodes] = component_id
        components.append((component_id, nodes, members))
    return adjacent, degrees, component_ids, components


def _branch_walks(edges, edge_types, node_ids, edge_ids, adjacent, degrees):
    """Every edge visited once, stopping at physical or annotation boundaries."""
    through = np.array([degrees[n] == 2 and edge_types[a[0]] == edge_types[a[1]]
                        for n, a in enumerate(adjacent)], dtype=bool)
    used = np.zeros(len(edges), dtype=bool)

    def walk(start, edge):
        nodes, members = [start], []
        node = start
        while not used[edge]:
            used[edge] = True
            members.append(edge)
            a, b = edges[edge]
            node = int(b if node == a else a)
            nodes.append(node)
            if not through[node]:
                break
            a, b = adjacent[node]
            edge = b if edge == a else a
        return nodes, members

    def canonical(nodes, members):
        if nodes[0] == nodes[-1]:
            # A loop attached to a junction keeps that junction as its start.
            if through[nodes[0]]:
                offset = min(range(len(members)), key=lambda i: node_ids[nodes[i]])
                nodes = nodes[offset:-1] + nodes[:offset] + [nodes[offset]]
                members = members[offset:] + members[:offset]
            if edge_ids[members[-1]] < edge_ids[members[0]]:
                nodes = nodes[::-1]
                members = members[::-1]
        elif node_ids[nodes[-1]] < node_ids[nodes[0]]:
            nodes = nodes[::-1]
            members = members[::-1]
        return nodes, members

    for node, incident in enumerate(adjacent):
        if not through[node]:
            for edge in incident:
                if not used[edge]:
                    yield canonical(*walk(node, edge))
    # Unvisited edges now belong to all-degree-two homogeneous rings.
    for edge in range(len(edges)):
        if not used[edge]:
            yield canonical(*walk(int(edges[edge, 0]), edge))


def build_graph(points, edges, *, spacing=(1, 1, 1), volume=None, radii=None,
                node_ids=None, edge_ids=None, edge_types=None, meta=None):
    """Build an owned snapshot and recompute calibrated geometry/statistics."""
    points = _points(points)
    spacing = _spacing(spacing)
    count = len(points)
    raw_edges = np.asarray(edges)
    edge_count = len(raw_edges) if raw_edges.ndim else 0
    edges = _integers(edges, (edge_count, 2), "edges")
    if edges.size and (edges.max() >= count or np.any(edges[:, 0] == edges[:, 1])):
        raise ValueError("edges must reference distinct existing node indices")
    if len(np.unique(np.sort(edges, axis=1), axis=0)) != edge_count:
        raise ValueError("duplicate undirected edges")
    radii = np.ones(count) if radii is None else np.array(radii, dtype=float, copy=True)
    if radii.shape != (count,) or not np.isfinite(radii).all() or np.any(radii < 0):
        raise ValueError("radii must be finite nonnegative physical node radii")
    node_ids = _ids(node_ids, count, "node_ids")
    edge_ids = _ids(edge_ids, edge_count, "edge_ids")
    edge_types = (np.zeros(edge_count, dtype=np.int64) if edge_types is None else
                  _integers(edge_types, (edge_count,), "edge_types"))
    if np.any(edge_types > 1):
        raise ValueError("edge_types must contain only segment=0 or spine annotation=1")
    edge_types = edge_types.astype(np.uint8)
    meta = _metadata(meta, node_ids, edge_ids)
    samples = np.full(count, np.nan) if volume is None else _sample(_volume(volume), points, spacing)
    lengths = np.linalg.norm(points[edges[:, 1]] - points[edges[:, 0]], axis=1)
    r0, r1 = radii[edges[:, 0]], radii[edges[:, 1]]
    tubes = np.pi * lengths * (r0 * r0 + r0 * r1 + r1 * r1) / 3
    adjacent, degrees, component_ids, components = _topology(count, edges, node_ids)
    segment_ids = np.empty(edge_count, dtype=np.int64)
    branches = []
    branch_counts = {}
    for nodes, members in _branch_walks(edges, edge_types, node_ids, edge_ids, adjacent, degrees):
        branch_id = int(edge_ids[members].min())
        segment_ids[members] = branch_id
        closed = nodes[0] == nodes[-1]
        unique_nodes = nodes[:-1] if closed else nodes
        terminal_ids = sorted(int(node_ids[n]) for n in (nodes[0], nodes[-1])
                              if degrees[n] == 1) if not closed else []
        component_id = int(component_ids[nodes[0]])
        branch_counts[component_id] = branch_counts.get(component_id, 0) + 1
        branches.append(dict(
            id=branch_id, component_id=component_id, edge_type=int(edge_types[members[0]]),
            node_ids=[int(node_ids[n]) for n in nodes], edge_ids=[int(edge_ids[e]) for e in members],
            start_node_id=int(node_ids[nodes[0]]), end_node_id=int(node_ids[nodes[-1]]),
            is_cycle=closed, is_terminal=bool(terminal_ids), terminal_node_ids=terminal_ids,
            **_statistics(unique_nodes, members, points, radii, lengths, tubes, samples)))
    rows = [dict(id=component_id, branch_count=branch_counts.get(component_id, 0),
                 endpoint_count=int(np.count_nonzero(degrees[nodes] == 1)),
                 junction_count=int(np.count_nonzero(degrees[nodes] > 2)),
                 cycle_rank=len(members) - len(nodes) + 1,
                 **_statistics(nodes, members, points, radii, lengths, tubes, samples))
            for component_id, nodes, members in components]
    result = dict(points=points, edges=edges, radii=radii, node_ids=node_ids,
                  edge_ids=edge_ids, edge_types=edge_types, segment_ids=segment_ids,
                  node_degrees=degrees, node_component_ids=component_ids,
                  rows=sorted(rows, key=lambda r: r["id"]),
                  branches=sorted(branches, key=lambda r: r["id"]), filament_meta=meta)
    from weiview.filaments.filament_annotations import reconcile_graph_labels
    reconcile_graph_labels(result)
    for value in result.values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    return result


def _rebuild(graph, *, spacing, volume, **changes):
    arguments = {key: graph[key] for key in
                 ("points", "edges", "radii", "node_ids", "edge_ids", "edge_types")}
    arguments["meta"] = graph["filament_meta"]
    arguments.update(changes)
    result = build_graph(**arguments, spacing=spacing, volume=volume)
    result["filament_meta"].pop("branch_classification", None)
    if "soma_labels" in graph:
        from weiview.filaments.filament_soma import attach_somas

        soma_meta = graph["filament_meta"].get("soma", {})
        result = attach_somas(result, graph, spacing=soma_meta.get("spacing", spacing),
                              max_distance=soma_meta.get("max_distance", 0))
    if "seed_points" in graph:
        from weiview.filaments.filament_seeds import attach_seeds

        result = attach_seeds(result, graph)
    if "spine_seed_points" in graph:
        from weiview.filaments.filament_spines import attach_spines, invalidate_spines

        result = invalidate_spines(attach_spines(result, graph))
    return result


def _selection(existing, requested, name):
    requested = list(requested)
    requested = _integers(requested, (len(requested),), name)
    if not set(map(int, requested)).issubset(set(map(int, existing))):
        raise ValueError(f"unknown {name}")
    return np.isin(existing, requested)


def _node_index(graph, node_id):
    node_id = _integer(node_id, "node ID")
    found = np.flatnonzero(graph["node_ids"] == node_id)
    if not len(found):
        raise ValueError(f"unknown node ID: {node_id}")
    return int(found[0])


def _allocate(first, count):
    if count and first + count - 1 > _ID_MAX:
        raise ValueError("stable ID capacity exhausted")
    return np.arange(count, dtype=np.int64) + first if count else np.empty(0, dtype=np.int64)


def delete_edges(graph, edge_ids, *, spacing=(1, 1, 1), volume=None):
    """Cut named edges; remove newly orphaned nodes, preserving prior isolates."""
    keep = ~_selection(graph["edge_ids"], edge_ids, "edge IDs")
    edges = graph["edges"][keep]
    used = np.zeros(len(graph["points"]), dtype=bool)
    used[edges.ravel()] = True
    used |= graph["node_degrees"] == 0
    reindex = np.full(len(used), -1, dtype=np.int64)
    reindex[used] = np.arange(np.count_nonzero(used))
    return _rebuild(graph, spacing=spacing, volume=volume,
                    points=graph["points"][used], radii=graph["radii"][used],
                    node_ids=graph["node_ids"][used], edges=reindex[edges],
                    edge_ids=graph["edge_ids"][keep], edge_types=graph["edge_types"][keep])


def cut_edge_at(graph, edge_id, fraction, *, spacing=(1, 1, 1), volume=None):
    """Disconnect at an edge fraction, preserving both sides and linear radii.

    Interior cuts create two coincident, disconnected endpoints. An exact shared
    endpoint is duplicated for this edge only. Isolated endpoints cannot be cut.
    Existing identities remain; new identities use the persistent counters.
    """
    edge_id=_integer(edge_id,'edge ID')
    if isinstance(fraction,(bool,np.bool_)):raise ValueError('fraction must be between 0 and 1')
    try:fraction=float(fraction)
    except (TypeError,ValueError,OverflowError):raise ValueError('fraction must be between 0 and 1') from None
    if not np.isfinite(fraction) or not 0<=fraction<=1:raise ValueError('fraction must be between 0 and 1')
    found=np.flatnonzero(graph['edge_ids']==edge_id)
    if not len(found):raise ValueError(f'unknown edge ID: {edge_id}')
    index=int(found[0]);a,b=map(int,graph['edges'][index]);count=len(graph['points']);interior=0<fraction<1
    point=graph['points'][a]*(1-fraction)+graph['points'][b]*fraction
    radius=graph['radii'][a]*(1-fraction)+graph['radii'][b]*fraction
    if interior:
        if np.array_equal(point,graph['points'][a]) or np.array_equal(point,graph['points'][b]):raise ValueError('cut position is indistinguishable from an endpoint')
    elif graph['node_degrees'][a if fraction==0 else b]<=1:raise ValueError('cannot cut an isolated endpoint')
    meta=deepcopy(graph['filament_meta']);new_nodes=_allocate(meta['next_node_id'],2 if interior else 1)
    new_edges=_allocate(meta['next_edge_id'],1 if interior else 0)
    edges=graph['edges'].copy()
    if interior:
        edges[index]=[a,count];edges=np.concatenate((edges,[[count+1,b]]))
    else:edges[index,0 if fraction==0 else 1]=count
    meta['next_node_id']+=len(new_nodes);meta['next_edge_id']+=len(new_edges)
    meta['last_point_cut']=dict(edge_id=edge_id,fraction=fraction,point=point.tolist(),node_ids=new_nodes.tolist(),edge_ids=new_edges.tolist())
    result=_rebuild(graph,spacing=spacing,volume=volume,meta=meta,
        points=np.concatenate((graph['points'],np.repeat(point[None],len(new_nodes),axis=0))),
        radii=np.concatenate((graph['radii'],np.full(len(new_nodes),radius))),node_ids=np.concatenate((graph['node_ids'],new_nodes)),
        edges=edges,edge_ids=np.concatenate((graph['edge_ids'],new_edges)),
        edge_types=np.concatenate((graph['edge_types'],np.full(len(new_edges),graph['edge_types'][index],np.uint8))))
    # Keep manual examples only where branch membership/geometry did not change.
    old=graph['filament_meta'].get('branch_classification',{});labels=dict(zip(old.get('ids',[]),old.get('labels',[])))
    affected=int(graph['segment_ids'][index])
    unchanged={tuple(sorted(row['edge_ids'])):labels.get(row['id'],0) for row in graph['branches'] if row['id']!=affected}
    if old:
        result['filament_meta']['branch_classification']=dict(ids=[row['id'] for row in result['branches']],
            labels=[unchanged.get(tuple(sorted(row['edge_ids'])),0) for row in result['branches']],predictions=[-1.]*len(result['branches']))
    return result


def delete_nodes(graph, node_ids, *, spacing=(1, 1, 1), volume=None):
    """Remove named nodes and incident edges, retaining every other node.

    Never bridge gaps. Reuse rebuild's calibrated statistics and attachment
    reassociation/invalidation, preserving the persistent next-ID counters.
    """
    keep = ~_selection(graph["node_ids"], node_ids, "node IDs")
    retained_edges = keep[graph["edges"]].all(axis=1)
    reindex = np.full(len(keep), -1, dtype=np.int64)
    reindex[keep] = np.arange(np.count_nonzero(keep))
    return _rebuild(graph, spacing=spacing, volume=volume,
                    points=graph["points"][keep], radii=graph["radii"][keep],
                    node_ids=graph["node_ids"][keep],
                    edges=reindex[graph["edges"][retained_edges]],
                    edge_ids=graph["edge_ids"][retained_edges],
                    edge_types=graph["edge_types"][retained_edges])


def connect_nodes(graph, start_id, end_id, *, radius=None, edge_type=0,
                  spacing=(1, 1, 1), volume=None):
    """Join explicit stable node IDs; optional radius changes both shared nodes."""
    start, end = _node_index(graph, start_id), _node_index(graph, end_id)
    if start == end:
        raise ValueError("cannot connect a node to itself")
    radii = graph["radii"].copy()
    if radius is not None:
        radii[[start, end]] = _number(radius, "radius")
    edge_type = _edge_type(edge_type)
    meta = deepcopy(graph["filament_meta"])
    edge_id = _allocate(meta["next_edge_id"], 1)
    meta["next_edge_id"] += 1
    return _rebuild(graph, spacing=spacing, volume=volume, radii=radii, meta=meta,
                    edges=np.vstack((graph["edges"], [start, end])),
                    edge_ids=np.concatenate((graph["edge_ids"], edge_id)),
                    edge_types=np.append(graph["edge_types"], edge_type))


def append_path(graph, path, *, start_id=None, end_id=None, radius=1,
                edge_type=0, spacing=(1, 1, 1), volume=None):
    """Append a physical polyline, pinning only explicitly named endpoints."""
    path = _points(path)
    if len(path) < 2:
        raise ValueError("path must contain at least two points")
    radius, edge_type = _number(radius, "radius"), _edge_type(edge_type)
    indices = np.full(len(path), -1, dtype=np.int64)
    if start_id is not None:
        indices[0] = _node_index(graph, start_id)
    if end_id is not None:
        indices[-1] = _node_index(graph, end_id)
    new = indices < 0
    count = int(np.count_nonzero(new))
    indices[new] = np.arange(len(graph["points"]), len(graph["points"]) + count)
    meta = deepcopy(graph["filament_meta"])
    node_ids = _allocate(meta["next_node_id"], count)
    edge_ids = _allocate(meta["next_edge_id"], len(path) - 1)
    meta["next_node_id"] += count
    meta["next_edge_id"] += len(path) - 1
    return _rebuild(graph, spacing=spacing, volume=volume, meta=meta,
                    points=np.vstack((graph["points"], path[new])),
                    radii=np.concatenate((graph["radii"], np.full(count, radius))),
                    node_ids=np.concatenate((graph["node_ids"], node_ids)),
                    edges=np.vstack((graph["edges"], np.column_stack((indices[:-1], indices[1:])))),
                    edge_ids=np.concatenate((graph["edge_ids"], edge_ids)),
                    edge_types=np.concatenate((graph["edge_types"],
                                               np.full(len(edge_ids), edge_type, dtype=np.uint8))))


def set_edge_type(graph, edge_ids, edge_type, *, spacing=(1, 1, 1), volume=None):
    """Set segment/spine annotations and recompute homogeneous paths."""
    selected = _selection(graph["edge_ids"], edge_ids, "edge IDs")
    types = graph["edge_types"].copy()
    types[selected] = _edge_type(edge_type)
    return _rebuild(graph, spacing=spacing, volume=volume, edge_types=types)


def prune_terminal_branches(graph, min_length, *, spacing=(1, 1, 1), volume=None):
    """Simultaneously remove original terminal branches shorter than min_length."""
    min_length = _number(min_length, "min_length")
    removed = [edge for branch in graph["branches"]
               if branch["is_terminal"] and branch["length"] < min_length
               for edge in branch["edge_ids"]]
    return delete_edges(graph, removed, spacing=spacing, volume=volume)


def refit_radii(graph, volume, threshold, spacing=(1, 1, 1)):
    """Sample a padded physical EDT of finite, strictly above-threshold voxels."""
    data, spacing = _volume(volume), _spacing(spacing)
    threshold = float(threshold)
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    mask = np.pad(np.isfinite(data) & (data > threshold), 1, constant_values=False)
    distance = ndi.distance_transform_edt(mask, sampling=spacing[::-1])[1:-1, 1:-1, 1:-1]
    radii = _sample(distance, graph["points"], spacing)
    radii[~np.isfinite(radii)] = 0
    meta = deepcopy(graph["filament_meta"])
    meta["radius_refit"] = dict(method="padded_physical_edt", threshold=threshold,
                                spacing=spacing.tolist(), boundary="background_voxel_centers")
    return _rebuild(graph, spacing=spacing, volume=data, radii=radii, meta=meta)
