"""Qt-free constant-velocity/source-intensity point association.

This independent per-frame heuristic returns a canonical sparse track graph.
It does not establish biological lineage or equivalence to an external tracker.
See docs/TRACKING_EXPERT_CORE.md for the cost and row provenance.
"""
from numbers import Integral, Real

import numpy as np
from scipy.spatial import cKDTree

from weiview.tracking.tracking import _assign_sparse, _frame_points, _match
from weiview.tracking.tracking_graph import filter_track_segments, normalize_tracks

__all__ = ["track_points_expert"]


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("expert tracking canceled")


def _intensity_distance(a, b):
    """Symmetric signed distance without subtracting/summing extreme inputs."""
    scale = np.maximum(np.abs(a), np.abs(b))
    a = np.divide(a, scale, out=np.zeros_like(scale), where=scale != 0)
    b = np.divide(b, scale, out=np.zeros_like(scale), where=scale != 0)
    denominator = np.abs(a) + np.abs(b)
    return np.divide(np.abs(a - b), denominator, out=np.zeros_like(scale),
                     where=denominator != 0)


def _match_expert(predictions, points, source_intensity, intensity, gate, weight):
    # Keep the original cost scaling and sorted sparse solver path, including
    # ties and very close distances under a huge gate, exactly at weight zero.
    if weight == 0:
        return _match(predictions, points, gate)
    if not len(predictions) or not len(points):
        return []
    neighbors = cKDTree(points).query_ball_point(
        predictions, gate, p=np.inf, return_sorted=True)
    counts = np.fromiter((len(n) for n in neighbors), dtype=np.intp,
                         count=len(predictions))
    if not counts.any():
        return []
    source = np.repeat(np.arange(len(predictions)), counts)
    target = np.concatenate(neighbors).astype(np.intp, copy=False)
    distances = np.hypot.reduce(predictions[source] - points[target], axis=1)
    valid = distances <= gate
    source, target, distances = source[valid], target[valid], distances[valid]
    if not len(source):
        return []
    motion_cost = distances / gate if gate else np.zeros_like(distances)
    intensity_cost = _intensity_distance(source_intensity[source], intensity[target])
    # A common offset on every real edge cannot change the minimum for a fixed
    # maximum cardinality. Remove each component's common part before adding
    # them, then scale the residual costs before the solver adds its +1. This
    # preserves tiny geometric/intensity contrasts beside a constant penalty.
    motion_cost -= motion_cost.min()
    intensity_cost -= intensity_cost.min()
    costs = (1 - weight) * motion_cost + weight * intensity_cost
    scale = float(costs.max())
    if scale:
        costs /= scale
    return _assign_sparse(source, target, costs, len(predictions), len(points))


def _frame(values):
    try:
        raw_points, raw_intensity = values
    except (TypeError, ValueError) as exc:
        raise ValueError("each frame must be a (points[N,3], intensities[N]) pair") from exc
    try:
        raw_points = np.asarray(raw_points)
        intensity = np.asarray(raw_intensity)
    except (TypeError, ValueError) as exc:
        raise ValueError("each frame requires real numeric XYZ and intensity arrays") from exc
    points, indices = _frame_points(raw_points)
    if intensity.shape != (len(raw_points),) or intensity.dtype.kind not in "iuf":
        raise ValueError("intensities must be a real numeric N-vector aligned with input XYZ")
    # Advanced indexing detaches both arrays, even if input views own an image.
    intensity = np.asarray(intensity[indices], dtype=np.float64)
    if not np.isfinite(intensity).all():
        raise ValueError("intensities belonging to finite XYZ must be finite real numbers")
    return points, indices, intensity


def _frames(values, cancel):
    try:
        iterator = iter(values)
    except TypeError as exc:
        raise ValueError("frames must be an iterable of (points, intensities) pairs") from exc
    while True:
        _check_cancel(cancel)
        try:
            values = next(iterator)
        except StopIteration:
            break
        _check_cancel(cancel)
        parsed = _frame(values)
        del values  # Release caller-owned views before the next source request.
        yield parsed


def track_points_expert(frames, max_distance, *, intensity_weight=.5, max_gap=0,
                        min_length=1, min_duration=0, cancel=None) -> dict:
    """Associate one single-pass stream of physical XYZ/source-intensity pairs.

    The inclusive Euclidean constant-velocity prediction gate does not grow
    across gaps. Last-two-observation velocity uses actual frame intervals;
    one observation predicts its last position. Candidate cost is
    ``(1-w)*distance/max_distance + w*abs(a-b)/(abs(a)+abs(b))``, with zero
    motion cost for a zero gate and zero intensity cost for two zeros.
    Intensities are the latest source observation and incoming measurement.
    Maximum cardinality precedes minimum total cost. Weight zero is exactly
    the legacy constant-velocity assignment, including its runtime ties.

    Invalid XYZ rows are omitted with original point_index preserved; aligned
    intensities on retained rows must be finite real numbers. Inputs are not
    mutated or retained. Rows carry float64-converted source mean_intensity;
    integer values beyond float64's exact range may round. Whole
    tracks are filtered by inclusive observation count and elapsed-frame
    duration. Cancellation raises InterruptedError without a partial graph.
    """
    for name, value, minimum, maximum in (
            ("max_distance", max_distance, 0, np.inf),
            ("intensity_weight", intensity_weight, 0, 1)):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                or not np.isfinite(value) or value < minimum or value > maximum):
            raise ValueError(f"{name} must be a finite real scalar in [{minimum}, {maximum}]")
    max_distance, intensity_weight = float(max_distance), float(intensity_weight)
    for name, value, minimum in (("max_gap", max_gap, 0),
                                  ("min_length", min_length, 1),
                                  ("min_duration", min_duration, 0)):
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
                or value < minimum):
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if cancel is not None and not callable(cancel):
        raise ValueError("cancel must be callable or None")
    _check_cancel(cancel)

    # Observations contain only detached XYZ and scalar measurements, no images.
    observations, rows, edges = [], [], []
    active = {}  # Track ID -> last one/two observation indices, in birth order.
    next_track_id = 1
    for frame, (points, indices, intensity) in enumerate(_frames(frames, cancel)):
        active = {tid: history for tid, history in active.items()
                  if frame - observations[history[-1]][0] <= max_gap + 1}
        active_ids = list(active)
        predictions, source_intensity = [], []
        for history in active.values():
            last_frame, last, measurement = observations[history[-1]]
            prediction = last
            if len(history) > 1:
                previous_frame, previous, _ = observations[history[-2]]
                velocity = (last - previous) / (last_frame - previous_frame)
                prediction = last + velocity * (frame - last_frame)
            predictions.append(prediction)
            source_intensity.append(measurement)
        predictions = np.asarray(predictions, dtype=np.float64).reshape(-1, 3)
        _check_cancel(cancel)
        matched = {target: active_ids[source] for source, target in _match_expert(
            predictions, points, np.asarray(source_intensity), intensity,
            max_distance, intensity_weight)}
        _check_cancel(cancel)
        for target, (point, point_index) in enumerate(zip(points, indices)):
            tid = matched.get(target)
            if tid is None:
                tid = next_track_id
                next_track_id += 1
                active[tid] = ()
            index = len(observations)
            if active[tid]:
                edges.append((active[tid][-1], index))
            active[tid] = (*active[tid][-1:], index)
            measurement = float(intensity[target])
            observations.append((frame, point, measurement))
            rows.append(dict(id=index + 1, track_id=tid, frame=frame,
                             point_index=int(point_index), mean_intensity=measurement))

    source = dict(
        method="point_expert", motion="constant_velocity",
        max_distance=max_distance, max_gap=int(max_gap),
        intensity_weight=intensity_weight, min_length=int(min_length),
        min_duration=int(min_duration), intensity_field="mean_intensity",
        intensity_reference="last_observed_source_intensity",
        objective="maximum_cardinality_then_minimum_total_cost",
        cost=dict(total="(1-w)*dm+w*di", motion="distance/max_distance; zero for zero gate",
                  intensity="abs(a-b)/(abs(a)+abs(b)); both zero -> 0; scaled evaluation"),
        gate="inclusive Euclidean prediction error; independent of weight and gap",
        rule="Independent per-frame heuristic; no divisions or future-frame optimization.")
    result = dict(rows=rows,
                  points=np.asarray([o[1] for o in observations], dtype=np.float64).reshape(-1, 3),
                  edges=np.asarray(edges, dtype=np.intp).reshape(-1, 2),
                  track_meta=dict(source=source, next_observation_id=len(rows) + 1,
                                  next_track_id=next_track_id))
    _check_cancel(cancel)
    graph = normalize_tracks(result)
    _check_cancel(cancel)
    if min_length > 1 or min_duration > 0:
        graph = filter_track_segments(graph, min_observations=min_length,
                                      min_duration=min_duration)
    _check_cancel(cancel)
    return graph
