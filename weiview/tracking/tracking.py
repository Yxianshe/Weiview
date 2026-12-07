"""Sparse, CPU-only point tracking in physical XYZ coordinates.

See docs/TRACKING.md for the exact contract and matching objective. This module
has no dependency on analysis, Qt, VTK, or GPU libraries.
"""
from numbers import Integral, Real

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree

__all__ = ["track_points"]


def _match(predictions, points, max_distance):
    """Return (track index, detection index) pairs without a dense cost matrix."""
    if not len(predictions) or not len(points):
        return []
    # Query an enclosing cube, then gate with the Euclidean norm below. This
    # avoids losing inclusive spherical-boundary points to tree norm roundoff.
    # Sorted neighbors and CSR indices give repeatable ties in a fixed runtime.
    neighbors = cKDTree(points).query_ball_point(
        predictions, max_distance, p=np.inf, return_sorted=True)
    counts = np.fromiter((len(n) for n in neighbors), dtype=np.intp,
                         count=len(predictions))
    if not counts.any():
        return []
    source = np.repeat(np.arange(len(predictions)), counts)
    target = np.concatenate(neighbors).astype(np.intp, copy=False)
    distances = np.hypot.reduce(predictions[source] - points[target], axis=1)
    valid = distances <= max_distance  # Inclusive exact gate after tree lookup.
    source, target, distances = source[valid], target[valid], distances[valid]
    if not len(source):
        return []

    scale = float(distances.max()) or 1.
    return _assign_sparse(source, target, distances / scale,
                          len(predictions), len(points))


def _assign_sparse(source, target, costs, source_count, target_count):
    """Assign candidate costs in [0,1], cardinality first, using private dummies."""
    if not len(source):
        return []
    transposed = source_count > target_count
    left, right = (target, source) if transposed else (source, target)
    small, large = sorted((source_count, target_count))
    dummy = np.arange(small)
    # Before the +1 offset: real costs in [0,1], dummy cost small+1.
    # Losing one match costs more than ALL real costs can save. The same +1
    # offset on every edge preserves the objective and keeps zero-distance
    # edges nonzero (required by SciPy's sparse solver).
    weights = np.concatenate((1. + costs,
                              np.full(small, small + 2.)))
    graph = csr_matrix((weights, (np.concatenate((left, dummy)),
                                 np.concatenate((right, large + dummy)))),
                       shape=(small, large + small))
    graph.sort_indices()
    left, right = min_weight_full_bipartite_matching(graph)
    real = right < large
    left, right = left[real], right[real]
    source, target = (right, left) if transposed else (left, right)
    return zip(source.tolist(), target.tolist())


def _frame_points(values):
    try:
        points = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError("each frame must be a real numeric Nx3 XYZ array") from exc
    if points.ndim != 2 or points.shape[1] != 3 or points.dtype.kind not in "iuf":
        raise ValueError("each frame must be a real numeric Nx3 XYZ array")
    points = np.asarray(points, dtype=np.float64)
    indices = np.flatnonzero(np.isfinite(points).all(axis=1))
    return points[indices], indices


def track_points(frames, max_distance, max_gap=0, min_length=1, motion="brownian") -> dict:
    """Link observations with maximum-cardinality, minimum-distance assignment.

    Parameters
    ----------
    frames : iterable of (N, 3) real numeric arrays
        Physical XYZ observations, one array per frame (including empty frames).
        NaN/Inf rows are omitted, retaining original zero-based point_index.
    max_distance : finite nonnegative real scalar
        Inclusive Euclidean prediction-error gate, in physical units. It does
        not grow with elapsed time. Zero permits only identical predictions.
    max_gap : nonnegative integer, default 0
        Maximum missing frames between successive observations of one track.
    min_length : positive integer, default 1
        Keep tracks with at least this many observations after all linking.
    motion : {"brownian", "constant_velocity"}
        Last position, or extrapolation from the last two observations using
        their actual frame interval. A single observation uses last position.

    Returns
    -------
    dict
        rows: frame/input-ordered observation dictionaries; length is the final
        track observation count, distance/displacement are cumulative/current,
        speed is step_distance/frame_interval, gap is missing frames on that
        step. Birth step fields are zero. id and track_id start at 1 and are
        not renumbered by min_length.
        points: float64 (N,3), aligned with rows and independent of the inputs.
        edges: integer (M,2), zero-based row/point indices between successive
        observations, including gap links (no interpolated observations).
        summary: track-ID-ordered dictionaries with track_id, length, distance,
        displacement, start_frame, end_frame, missing.

    Inputs are never mutated. Assignment is global within each incoming frame,
    not an offline optimization over future frames; no lineage is inferred.
    """
    if (isinstance(max_distance, (bool, np.bool_))
            or not isinstance(max_distance, Real)
            or not np.isfinite(max_distance) or max_distance < 0):
        raise ValueError("max_distance must be a finite nonnegative real scalar")
    max_distance = float(max_distance)
    for name, value, minimum in (("max_gap", max_gap, 0), ("min_length", min_length, 1)):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
                or value < minimum):
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if not isinstance(motion, str) or motion not in ("brownian", "constant_velocity"):
        raise ValueError("motion must be 'brownian' or 'constant_velocity'")
    try:
        frames = iter(frames)
    except TypeError as exc:
        raise ValueError("frames must be an iterable of Nx3 arrays") from exc

    # Observation = (frame, original point_index, physical position).
    observations = []
    histories = []  # History index + 1 is the permanent track ID.
    active = {}  # Track ID -> same history list, in ascending birth/ID order.
    for frame, values in enumerate(frames):
        points, indices = _frame_points(values)
        active = {tid: history for tid, history in active.items()
                  if frame - observations[history[-1]][0] <= max_gap + 1}
        active_ids = list(active)
        predictions = []
        for history in active.values():
            last_frame, _, last = observations[history[-1]]
            prediction = last
            if motion == "constant_velocity" and len(history) > 1:
                previous_frame, _, previous = observations[history[-2]]
                velocity = (last - previous) / (last_frame - previous_frame)
                prediction = last + velocity * (frame - last_frame)
            predictions.append(prediction)
        predictions = np.asarray(predictions, dtype=np.float64).reshape(-1, 3)
        matched = {target: active_ids[source]
                   for source, target in _match(predictions, points, max_distance)}
        for target, (point, point_index) in enumerate(zip(points, indices)):
            tid = matched.get(target)
            if tid is None:
                histories.append([])
                tid = len(histories)
                active[tid] = histories[-1]
            active[tid].append(len(observations))
            observations.append((frame, int(point_index), point))

    # Materialize only retained tracks; observation IDs survive the filter.
    row_slots = [None] * len(observations)
    summary = []
    for tid, history in enumerate(histories, 1):
        length = len(history)
        if length < min_length:
            continue
        start_frame, _, origin = observations[history[0]]
        distance = 0.
        missing = 0
        previous_frame, previous = start_frame, origin
        for index in history:
            frame, point_index, point = observations[index]
            interval = frame - previous_frame
            step = float(np.hypot.reduce(point - previous))
            displacement = float(np.hypot.reduce(point - origin))
            gap = max(0, interval - 1)
            distance += step
            missing += gap
            row_slots[index] = dict(
                id=index + 1, track_id=tid, frame=frame, point_index=point_index,
                x=float(point[0]), y=float(point[1]), z=float(point[2]),
                length=length, distance=distance, displacement=displacement,
                step_distance=step, speed=step / interval if interval else 0.,
                frame_interval=interval, gap=gap)
            previous_frame, previous = frame, point
        summary.append(dict(track_id=tid, length=length, distance=distance,
                            displacement=displacement, start_frame=start_frame,
                            end_frame=previous_frame, missing=missing))

    rows = [row for row in row_slots if row is not None]
    points = np.array([[r["x"], r["y"], r["z"]] for r in rows],
                      dtype=np.float64).reshape(-1, 3)
    edges = []
    previous_indices = {}
    for index, row in enumerate(rows):
        tid = row["track_id"]
        if tid in previous_indices:
            edges.append((previous_indices[tid], index))
        previous_indices[tid] = index
    return dict(rows=rows, points=points,
                edges=np.asarray(edges, dtype=np.intp).reshape(-1, 2), summary=summary)

