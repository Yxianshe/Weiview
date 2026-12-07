"""Independent CPU association heuristics returning canonical track graphs.

Point lineage augments the unchanged sparse point tracker. Label association
uses containment overlap, not IoU. Neither method establishes biological truth.
See docs/TRACK_ASSOCIATION.md for gates, objectives and memory boundaries.
"""
from collections import defaultdict
from numbers import Integral, Real

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching

from weiview.tracking.tracking import _match, track_points
from weiview.tracking.tracking_graph import filter_track_segments, normalize_tracks

__all__ = ["track_points_lineage", "track_label_frames"]

_BLOCK_VOXELS = 262144


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("tracking association canceled")


def _options(min_length, min_duration, cancel):
    for name, value, minimum in (("min_length", min_length, 1),
                                  ("min_duration", min_duration, 0)):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
                or value < minimum):
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if cancel is not None and not callable(cancel):
        raise ValueError("cancel must be callable or None")
    _check_cancel(cancel)


def _frames(values, cancel):
    try:
        iterator = iter(values)
    except TypeError as exc:
        raise ValueError("frames must be an iterable of arrays") from exc
    while True:
        _check_cancel(cancel)
        try:
            frame = next(iterator)
        except StopIteration:
            break
        _check_cancel(cancel)
        yield frame
        del frame


def _finish(result, source, min_length, min_duration, cancel):
    _check_cancel(cancel)
    graph = normalize_tracks(result, source=source)
    _check_cancel(cancel)
    if min_length > 1 or min_duration > 0:
        graph = filter_track_segments(graph, min_observations=min_length,
                                      min_duration=min_duration)
    _check_cancel(cancel)
    return graph


def track_points_lineage(frames, max_distance, *, max_gap=0, min_length=1,
                         min_duration=0, motion="constant_velocity", cancel=None):
    """Augment base point associations with one possible extra daughter.

    A parent must already have a link to frame t+1. Only an unmatched base birth
    in that same frame can be added, within the inclusive prediction-error gate.
    Eligible parents compete globally per frame, maximizing added link count
    before minimizing summed Euclidean prediction error. No base link is moved.
    Filters apply to the resulting nonbranching segments. Cancellation raises
    InterruptedError and returns no partial result. Coordinates are physical XYZ.
    """
    _options(min_length, min_duration, cancel)
    base = track_points(_frames(frames, cancel), max_distance,
                        max_gap=max_gap, min_length=1, motion=motion)
    _check_cancel(cancel)
    rows, points = base["rows"], base["points"]
    incoming = np.full(len(rows), -1, dtype=np.intp)
    parents = defaultdict(list)
    for a, b in base["edges"]:
        incoming[b] = a
        if rows[b]["frame"] == rows[a]["frame"] + 1:
            parents[rows[b]["frame"]].append(int(a))
    births = defaultdict(list)
    for index, row in enumerate(rows):
        if incoming[index] < 0:
            births[row["frame"]].append(index)

    extra = []
    for frame, sources in parents.items():
        _check_cancel(cancel)
        targets = births.get(frame, [])
        if not targets:
            continue
        predictions = points[sources].copy()
        if motion == "constant_velocity":
            for slot, index in enumerate(sources):
                prior = incoming[index]
                if prior >= 0:
                    interval = rows[index]["frame"] - rows[prior]["frame"]
                    predictions[slot] += (points[index] - points[prior]) / interval
        pairs = _match(predictions, points[targets], float(max_distance))
        extra.extend((sources[a], targets[b]) for a, b in pairs)
        _check_cancel(cancel)
    if extra:
        base["edges"] = np.vstack((base["edges"], np.asarray(extra, dtype=np.intp)))
    source = dict(method="point_lineage", motion=motion,
                  max_distance=float(max_distance), max_gap=int(max_gap),
                  rule="Independent heuristic: one extra new-birth daughter within "
                       "the inclusive prediction gate, only beside an existing "
                       "consecutive-frame link; no shape or biological truth.")
    return _finish(base, source, min_length, min_duration, cancel)


def _spacing(values):
    try:
        items = tuple(values)
    except TypeError as exc:
        raise ValueError("spacing must contain three finite positive XYZ values") from exc
    if len(items) != 3 or any(
            isinstance(v, (bool, np.bool_)) or not isinstance(v, Real)
            or not np.isfinite(v) or v <= 0 for v in items):
        raise ValueError("spacing must contain three finite positive XYZ values")
    return np.asarray(items, dtype=np.float64)


def _label_frame(values, shape):
    try:
        labels = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError("label frames must be same-shape 3D nonnegative integer arrays") from exc
    if (labels.ndim != 3 or labels.dtype.kind not in "iu"
            or (shape is not None and labels.shape != shape)):
        raise ValueError("label frames must be same-shape 3D nonnegative integer arrays")
    return labels


def _label_stats(labels, spacing, cancel):
    """Accumulate per-label counts and XYZ sums with bounded voxel scratch."""
    stats = {}
    ny, nx = labels.shape[1:]
    for start in range(0, labels.size, _BLOCK_VOXELS):
        _check_cancel(cancel)
        # flat slicing copies only this block, including for strided/memmap data.
        block = labels.flat[start:start + _BLOCK_VOXELS]
        if labels.dtype.kind == "i" and np.any(block < 0):
            raise ValueError("label frames must be nonnegative")
        nonzero = np.flatnonzero(block)
        if not len(nonzero):
            continue
        ids, inverse, counts = np.unique(block[nonzero], return_inverse=True,
                                         return_counts=True)
        indices = nonzero + start
        sums = [np.bincount(inverse, weights=coordinate, minlength=len(ids))
                for coordinate in (indices % nx, (indices // nx) % ny,
                                   indices // (nx * ny))]
        for slot, label_id in enumerate(ids):
            total = stats.setdefault(int(label_id), [0, 0., 0., 0.])
            total[0] += int(counts[slot])
            for axis in range(3):
                total[axis + 1] += float(sums[axis][slot])
    ids = np.asarray(sorted(stats), dtype=labels.dtype)
    counts = np.asarray([stats[int(i)][0] for i in ids], dtype=np.intp)
    centers = np.asarray([[s / stats[int(i)][0] for s in stats[int(i)][1:]]
                          for i in ids], dtype=np.float64).reshape(-1, 3)
    centers *= spacing
    return ids, counts, centers


def _intersections(previous, current, parent_ids, child_ids, cancel):
    """Count only observed nonzero pairs; never pack or multiply raw label IDs."""
    counts = defaultdict(int)
    for start in range(0, current.size, _BLOCK_VOXELS):
        _check_cancel(cancel)
        parent = previous.flat[start:start + _BLOCK_VOXELS]
        child = current.flat[start:start + _BLOCK_VOXELS]
        keep = (parent != 0) & (child != 0)
        if not keep.any():
            continue
        # Dense indices refer to sorted observed IDs, not max(label) tables.
        # Separate searchsorted calls preserve mixed int64/uint64 raw IDs.
        pairs = np.column_stack((np.searchsorted(parent_ids, parent[keep]),
                                 np.searchsorted(child_ids, child[keep])))
        pairs, frequency = np.unique(pairs, axis=0, return_counts=True)
        for (a, b), count in zip(pairs, frequency):
            counts[int(a), int(b)] += int(count)
    return counts


def _overlap_matches(intersections, parent_sizes, child_sizes, threshold, capacity):
    if not intersections:
        return []
    pairs = np.asarray(sorted(intersections), dtype=np.intp)
    scores = np.asarray([intersections[tuple(pair)] for pair in pairs], dtype=np.float64)
    scores /= np.minimum(parent_sizes[pairs[:, 0]], child_sizes[pairs[:, 1]])
    valid = scores >= threshold
    pairs, scores = pairs[valid], scores[valid]
    if not len(pairs):
        return []

    # Each parent has one or two indistinguishable slots. A child has one slot.
    # Private dummies make unmatched slots legal. All arrays remain O(P+C+E).
    slots = len(parent_sizes) * capacity
    children = len(child_sizes)
    source = (pairs[:, 0, None] * capacity + np.arange(capacity)).ravel()
    target = np.repeat(pairs[:, 1], capacity)
    costs = np.repeat(2. - scores, capacity)
    transposed = slots > children
    left, right = (target, source) if transposed else (source, target)
    small, large = sorted((slots, children))
    dummy = np.arange(small)
    # Real costs are in [1,2]; dummy costs small+2. Losing one real link costs
    # more than all score improvements combined, enforcing cardinality first.
    graph = csr_matrix((np.concatenate((costs, np.full(small, small + 2.))),
                        (np.concatenate((left, dummy)),
                         np.concatenate((right, large + dummy)))),
                       shape=(small, large + small))
    graph.sort_indices()
    left, right = min_weight_full_bipartite_matching(graph)
    real = right < large
    left, right = left[real], right[real]
    source, target = (right, left) if transposed else (left, right)
    return sorted((int(a) // capacity, int(b)) for a, b in zip(source, target))


def track_label_frames(frames, *, spacing=(1, 1, 1), min_overlap=.5,
                       allow_divisions=True, min_length=1, min_duration=0,
                       cancel=None):
    """Stream ZYX labels and associate consecutive frames by containment overlap.

    Score = intersection/min(parent_volume, child_volume), with an inclusive
    threshold. Assignment maximizes cardinality, then summed score. Parent
    capacity is two when divisions are enabled, otherwise one; child capacity
    is always one. Label zero is background; sparse uint64 IDs are supported.
    Centroids are physical XYZ using XYZ spacing. No gaps or mergers are inferred.
    Only previous/current label frames and bounded voxel blocks are held, plus
    observation output and sparse pair/label statistics. Inputs are never changed.
    cancel is an optional callable; a true return raises InterruptedError.
    """
    _options(min_length, min_duration, cancel)
    spacing = _spacing(spacing)
    if (isinstance(min_overlap, (bool, np.bool_)) or not isinstance(min_overlap, Real)
            or not np.isfinite(min_overlap) or not 0 <= min_overlap <= 1):
        raise ValueError("min_overlap must be a finite real scalar in [0, 1]")
    if not isinstance(allow_divisions, (bool, np.bool_)):
        raise ValueError("allow_divisions must be boolean")
    rows, points, edges = [], [], []
    previous = None
    shape = None
    for frame, values in enumerate(_frames(frames, cancel)):
        current = _label_frame(values, shape)
        shape = current.shape
        ids, sizes, centers = _label_stats(current, spacing, cancel)
        offset = len(rows)
        for point_index, (label_id, voxel_count, center) in enumerate(zip(ids, sizes, centers)):
            rows.append(dict(id=len(rows) + 1, frame=frame, point_index=point_index,
                             label_id=int(label_id), voxel_count=int(voxel_count)))
            points.append(center)
        if previous is not None:
            intersections = _intersections(previous, current, previous_ids, ids, cancel)
            _check_cancel(cancel)
            matches = _overlap_matches(intersections, previous_sizes, sizes,
                                       float(min_overlap), 2 if allow_divisions else 1)
            edges.extend((previous_offset + a, offset + b) for a, b in matches)
        _check_cancel(cancel)
        previous, previous_ids, previous_sizes, previous_offset = current, ids, sizes, offset
        del values, current
    result = dict(rows=rows, points=np.asarray(points, dtype=np.float64).reshape(-1, 3),
                  edges=np.asarray(edges, dtype=np.intp).reshape(-1, 2))
    source = dict(method="label_overlap", spacing=spacing.tolist(),
                  min_overlap=float(min_overlap), allow_divisions=bool(allow_divisions),
                  rule="Independent containment overlap: intersection/min(parent_volume, "
                       "child_volume), inclusive gate; consecutive frames only; "
                       "splits are candidates, not confirmed biological divisions.")
    return _finish(result, source, min_length, min_duration, cancel)
