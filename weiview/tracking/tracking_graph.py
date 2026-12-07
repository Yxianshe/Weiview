"""CPU-only directed track snapshots and explicit observation edits.

Physical XYZ arrays and row-index edges are owned and read-only. Stable IDs
live in rows, never in render indices. The default tree has one parent and at
most two children. Explicit overlap_network graphs also allow merges and any
finite degree. Segments end at forks and immediately before merges.
"""
from numbers import Integral

import numpy as np

__all__ = ["normalize_tracks", "link_observations", "unlink_observations",
           "add_observation", "move_observation", "delete_observations",
           "filter_track_segments"]


def _integer(value, name, minimum=1):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
            or value < minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _json_copy(value):
    """Detach JSON records, including NumPy scalar provenance and sparse labels."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and np.isfinite(value):
        return value
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [_json_copy(v) for v in value]
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        return {k: _json_copy(v) for k, v in value.items()}
    raise ValueError("records and metadata must contain finite JSON-compatible values")


def _points(values, count):
    try:
        array = np.asarray(values)
        if count == 0 and array.shape == (0,):
            array = np.empty((0, 3))
        if array.shape != (count, 3) or array.dtype.kind not in "iuf":
            raise ValueError
        array = np.array(array, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("points must be an aligned real Nx3 physical XYZ array") from exc
    if not np.isfinite(array).all():
        raise ValueError("physical XYZ positions must be finite")
    return array


def _edges(values, count):
    try:
        array = np.asarray(values)
        if array.shape == (0,):
            array = np.empty((0, 2), dtype=np.intp)
        if array.ndim != 2 or array.shape[1] != 2 or array.dtype.kind not in "iu":
            raise ValueError
        if array.size and (np.any(array < 0) or np.any(array >= count)):
            raise ValueError
        return np.array(array, dtype=np.intp, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("edges must be integer Mx2 pairs of existing row indices") from exc


def _metadata(value, rows, source):
    meta = _json_copy(value)
    if not isinstance(meta, dict):
        raise ValueError("track_meta must be a dictionary")
    if "topology" in meta and meta["topology"] != "overlap_network":
        raise ValueError("unsupported tracking topology")
    if _integer(meta.get("version", 1), "version") != 1:
        raise ValueError("unsupported tracking graph version")
    meta["version"] = 1
    for key, field in (("next_observation_id", "id"), ("next_track_id", "track_id")):
        minimum = max((r.get(field, 0) for r in rows), default=0) + 1
        value = _integer(meta.get(key, minimum), key)
        if value < minimum:
            raise ValueError(f"{key} would reuse an existing stable ID")
        meta[key] = value
    if source is not None:
        meta["source"] = _json_copy(source)
    meta.setdefault("source", None)
    meta.setdefault("display", {})
    return meta


def _weak_lineages(rows, edges, membership, assigned):
    """Weak-component identity is the earliest observation's segment ID."""
    parents = list(range(len(rows)))
    sizes = [1] * len(rows)

    def find(node):
        while parents[node] != node:
            parents[node] = parents[parents[node]]
            node = parents[node]
        return node

    for a, b in edges:
        a, b = find(int(a)), find(int(b))
        if a != b:
            if sizes[a] < sizes[b]:
                a, b = b, a
            parents[b] = a
            sizes[a] += sizes[b]
    first = {}
    for i, row in enumerate(rows):
        group = find(i)
        previous = first.get(group)
        if previous is None or (row['frame'], row['id']) < (
                rows[previous]['frame'], rows[previous]['id']):
            first[group] = i
    return [assigned[int(membership[first[find(i)]])] for i in range(len(rows))]


def normalize_tracks(result, *, source=None):
    """Validate, detach and derive segment/lineage records from sparse topology.

    Row order and observation IDs survive. Points override stale row XYZ values;
    edges override stale metrics, summaries and lineage records. Existing track
    IDs are preferences, with unchanged segments reserved first. Remaining starts
    are processed by (frame, observation ID), using an unused preferred ID before
    allocating from the persistent next_track_id counter. See docs/TRACK_GRAPH.md.
    """
    try:
        rows = _json_copy(result["rows"])
        if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
            raise ValueError("rows must be a list of observation dictionaries")
        count = len(rows)
        points = _points(result["points"], count)
        edges = _edges(result["edges"], count)
    except (KeyError, TypeError) as exc:
        raise ValueError("tracking graph requires rows, points and edges") from exc
    ids = set()
    old_counts = {}
    for row in rows:
        row["id"] = _integer(row.get("id"), "observation ID")
        row["frame"] = _integer(row.get("frame"), "frame", 0)
        row["point_index"] = _integer(row.get("point_index", -1), "point_index", -1)
        if row["id"] in ids:
            raise ValueError("observation IDs must be unique")
        ids.add(row["id"])
        if "track_id" in row:
            tid = _integer(row["track_id"], "track ID")
            row["track_id"] = tid
            old_counts[tid] = old_counts.get(tid, 0) + 1
    meta = _metadata(result.get("track_meta", {}), rows, source)
    network = meta.get("topology") == "overlap_network"

    incoming = np.full(count, -1, dtype=np.intp)
    all_incoming = [[] for _ in rows] if network else None
    outgoing = [[] for _ in rows]
    links = set()
    for a, b in edges:
        a, b = int(a), int(b)
        if (a, b) in links:
            raise ValueError("duplicate observation link")
        links.add((a, b))
        if rows[a]["frame"] >= rows[b]["frame"]:
            raise ValueError("links must strictly increase frame")
        if incoming[b] >= 0 and not network:
            raise ValueError("an observation may have at most one incoming link")
        incoming[b] = a
        if network:
            all_incoming[b].append(a)
        outgoing[a].append(b)
        if len(outgoing[a]) > 2 and not network:
            raise ValueError("an observation may have at most two outgoing links")

    def is_start(i):
        if network:
            return len(all_incoming[i]) != 1 or len(outgoing[all_incoming[i][0]]) != 1
        return incoming[i] < 0 or len(outgoing[incoming[i]]) == 2

    starts = sorted((i for i in range(count) if is_start(i)),
                    key=lambda i: (rows[i]["frame"], rows[i]["id"]))
    segments = []
    membership = np.empty(count, dtype=np.intp)
    for start in starts:
        path, node = [], start
        while True:
            membership[node] = len(segments)
            path.append(node)
            if len(outgoing[node]) != 1:
                break
            child = outgoing[node][0]
            if network and len(all_incoming[child]) != 1:
                break
            node = child
        segments.append(path)

    # Reserve exact surviving old segments so a changed segment cannot steal an
    # unchanged segment's ID. Every membership and preference is visited O(N).
    preferred = [list(dict.fromkeys(rows[i]["track_id"] for i in path
                                   if "track_id" in rows[i])) for path in segments]
    assigned, used = {}, set()
    for s, path in enumerate(segments):
        if len(preferred[s]) == 1:
            tid = preferred[s][0]
            if (old_counts[tid] == len(path)
                    and all(rows[i].get("track_id") == tid for i in path)):
                assigned[s] = tid
                used.add(tid)
    for s in range(len(segments)):
        if s in assigned:
            continue
        tid = next((t for t in preferred[s] if t not in used), None)
        if tid is None:
            tid = meta["next_track_id"]
            meta["next_track_id"] += 1
        assigned[s] = tid
        used.add(tid)

    network_lineages = _weak_lineages(rows, edges, membership, assigned) if network else None
    summary, lineage, roots = [], [], {}
    for s, path in enumerate(segments):
        tid = assigned[s]
        first, last = path[0], path[-1]
        parent = int(incoming[first])
        if network:
            parent_nodes = sorted(all_incoming[first], key=lambda i: rows[i]['id'])
            parent_tids = sorted({assigned[int(membership[i])] for i in parent_nodes})
            parent_tid = parent_tids[0] if len(parent_tids) == 1 else None
            roots[s] = network_lineages[first]
        else:
            parent_nodes = [parent] if parent >= 0 else []
            parent_tid = assigned[int(membership[parent])] if parent >= 0 else None
            roots[s] = roots[int(membership[parent])] if parent >= 0 else tid
        duration = rows[last]["frame"] - rows[first]["frame"]
        daughters = len(outgoing[last]) if len(outgoing[last]) >= 2 else 0
        distance, missing = 0., 0
        previous = first
        for i in path:
            interval = rows[i]["frame"] - rows[previous]["frame"]
            step = float(np.hypot.reduce(points[i] - points[previous]))
            displacement = float(np.hypot.reduce(points[i] - points[first]))
            gap = max(0, interval - 1)
            distance += step
            missing += gap
            rows[i].update(track_id=tid, x=float(points[i, 0]), y=float(points[i, 1]),
                           z=float(points[i, 2]), length=len(path), duration=duration,
                           distance=distance, displacement=displacement,
                           step_distance=step, speed=step/interval if interval else 0.,
                           frame_interval=interval, gap=gap, missing=missing,
                           parent_track_id=parent_tid, lineage_id=roots[s],
                           daughter_count=daughters)
            if network:
                rows[i]['parent_track_ids'] = list(parent_tids)
            previous = i
        summary.append(dict(track_id=tid, length=len(path), duration=duration,
                            start_frame=rows[first]["frame"], end_frame=rows[last]["frame"],
                            distance=distance, displacement=displacement, missing=missing,
                            speed=distance/duration if duration else 0.,
                            parent_track_id=parent_tid, lineage_id=roots[s],
                            daughter_count=daughters))
        if network:
            summary[-1]['parent_track_ids'] = list(parent_tids)
        for parent_node in parent_nodes:
            lineage.append(dict(parent_track_id=assigned[int(membership[parent_node])], child_track_id=tid,
                                parent_observation_id=rows[parent_node]["id"],
                                child_observation_id=rows[first]["id"],
                                frame=rows[first]["frame"]))
    points.setflags(write=False)
    edges.setflags(write=False)
    return dict(rows=rows, points=points, edges=edges,
                summary=sorted(summary, key=lambda r: r["track_id"]),
                lineage=lineage, track_meta=meta)


def _index(result, observation_id):
    observation_id = _integer(observation_id, "observation ID")
    for i, row in enumerate(result["rows"]):
        if row["id"] == observation_id:
            return i
    raise ValueError(f"unknown observation ID: {observation_id}")


def link_observations(result, source_id, target_id, *, division=False, merge=False):
    """Link explicit stable IDs without replacing any existing link.

    Ordinary links require source outdegree zero and target indegree zero.
    division=True permits a second outgoing link in a tree, or further outgoing
    links in an explicit network. merge=True permits another incoming link and
    upgrades the detached draft to overlap_network. Both intents are required
    when a new link simultaneously branches and merges. Input is never changed.
    """
    graph = normalize_tracks(result)
    if not isinstance(division, (bool, np.bool_)):
        raise ValueError("division must be boolean")
    if not isinstance(merge, (bool, np.bool_)):
        raise ValueError("merge must be boolean")
    a, b = _index(graph, source_id), _index(graph, target_id)
    edges = graph["edges"]
    network = graph['track_meta'].get('topology') == 'overlap_network' or merge
    limit = None if network and division else (2 if division else 1)
    if limit is not None and np.count_nonzero(edges[:, 0] == a) >= limit:
        raise ValueError("source has no free outgoing link; division must be explicit")
    if np.any(edges[:, 1] == b) and not merge:
        raise ValueError("target already has an incoming link")
    if merge:
        graph['track_meta']['topology'] = 'overlap_network'
    graph["edges"] = np.vstack((edges, [a, b]))
    return normalize_tracks(graph)


def unlink_observations(result, source_id, target_id):
    """Remove only the specified directed link; keep all observations."""
    graph = normalize_tracks(result)
    a, b = _index(graph, source_id), _index(graph, target_id)
    selected = (graph["edges"][:, 0] == a) & (graph["edges"][:, 1] == b)
    if not selected.any():
        raise ValueError("the specified observation link does not exist")
    graph["edges"] = graph["edges"][~selected]
    return normalize_tracks(graph)


def add_observation(result, frame, point, *, point_index=-1):
    """Append an isolated physical XYZ observation using fresh monotonic IDs."""
    frame = _integer(frame, "frame", 0)
    point_index = _integer(point_index, "point_index", -1)
    point = _points([point], 1)
    graph = normalize_tracks(result)
    meta = graph["track_meta"]
    graph["rows"].append(dict(id=meta["next_observation_id"], frame=frame,
                              point_index=point_index))
    meta["next_observation_id"] += 1
    graph["points"] = np.vstack((graph["points"], point))
    return normalize_tracks(graph)


def move_observation(result, observation_id, point, *, frame=None):
    """Move one observation; reject changes that would reverse an existing link."""
    point = _points([point], 1)
    graph = normalize_tracks(result)
    index = _index(graph, observation_id)
    if frame is not None:
        graph["rows"][index]["frame"] = _integer(frame, "frame", 0)
    graph["points"] = graph["points"].copy()
    graph["points"][index] = point[0]
    return normalize_tracks(graph)


def _keep_rows(graph, keep):
    remap = np.full(len(keep), -1, dtype=np.intp)
    remap[keep] = np.arange(np.count_nonzero(keep))
    edges = graph["edges"]
    retained = keep[edges].all(axis=1)
    graph["edges"] = remap[edges[retained]]
    graph["points"] = graph["points"][keep]
    graph["rows"] = [r for r, retain in zip(graph["rows"], keep) if retain]
    return normalize_tracks(graph)


def delete_observations(result, ids):
    """Remove selected stable IDs and incident links without bridging gaps."""
    graph = normalize_tracks(result)
    try:
        selected = {_integer(i, "observation ID") for i in ids}
    except TypeError as exc:
        raise ValueError("ids must be an iterable of observation IDs") from exc
    existing = {r["id"] for r in graph["rows"]}
    if not selected.issubset(existing):
        raise ValueError("unknown observation IDs")
    keep = np.array([r["id"] not in selected for r in graph["rows"]], dtype=bool)
    return _keep_rows(graph, keep)


def filter_track_segments(result, *, min_observations=1, min_duration=0):
    """Retain whole original segments meeting both inclusive frame/count gates.

    No observations are interpolated. Remaining topology is normalized, so a
    surviving parent/daughter link becomes ordinary if its other daughter was
    removed; a daughter whose parent was removed becomes a new lineage root.
    """
    min_observations = _integer(min_observations, "min_observations")
    min_duration = _integer(min_duration, "min_duration", 0)
    graph = normalize_tracks(result)
    retained = {s["track_id"] for s in graph["summary"]
                if s["length"] >= min_observations and s["duration"] >= min_duration}
    keep = np.array([r["track_id"] in retained for r in graph["rows"]], dtype=bool)
    return _keep_rows(graph, keep)
