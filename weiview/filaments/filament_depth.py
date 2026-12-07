"""CPU depth following along a physical projected stroke on a ZYX volume.

Independent intensity/continuity dynamic programming, not proprietary AutoDepth.
See docs/FILAMENT_DEPTH_CORE.md for the objective, window, ties and failures.
"""

from decimal import Decimal, ROUND_HALF_UP, localcontext
from math import floor, hypot, isfinite
from operator import index

import numpy as np


_CHUNK = 4096
_AXES = {"XY": (0, 1, 2), "XZ": (0, 2, 1), "YZ": (1, 2, 0)}


def _quantize(coordinates, spacing):
    """Nearest nonnegative centers; resolve decimal halves before binary drift.

    Only near-half values need decimal arithmetic. In particular .15/.1 must
    select 2, while the representable value immediately below .15 selects 1.
    """
    coordinates, spacing = np.broadcast_arrays(coordinates, spacing)
    ratios = coordinates / spacing
    lower = np.floor(ratios)
    result = np.asarray(np.floor(ratios + .5), dtype=np.intp)
    near = np.abs(ratios - lower - .5) <= 4 * np.finfo(float).eps * np.maximum(1, ratios)
    with localcontext() as context:
        context.prec = 80
        for position in zip(*np.nonzero(near)) if near.ndim else ([()] if near else []):
            result[position] = int((Decimal(str(float(coordinates[position]))) /
                                    Decimal(str(float(spacing[position])))).to_integral_value(
                                        rounding=ROUND_HALF_UP))
    return result


def _real_array(value, name):
    try:
        array = np.asarray(value)
        if array.dtype.kind not in "buif":
            raise ValueError
        return np.asarray(array, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must contain real numeric values") from None


def _scalar(value, name, *, nonnegative=False):
    array = _real_array(value, name)
    if array.shape != () or not np.isfinite(array):
        raise ValueError(f"{name} must be a finite scalar")
    result = float(array)
    if nonnegative and result < 0:
        raise ValueError(f"{name} must be nonnegative")
    return result


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("depth following canceled")


def _finite_cost(cost):
    if not np.isfinite(cost).all():
        raise ValueError("nonfinite depth path cost; reduce spacing or cost weights")


def _above_raw_threshold(values, threshold):
    """Avoid NumPy scalar promotion rounding a threshold onto a raw value."""
    if values.dtype.kind in "bui":
        cutoff = floor(threshold)
        limits = (0, 1) if values.dtype.kind == 'b' else (
            np.iinfo(values.dtype).min, np.iinfo(values.dtype).max)
        if cutoff < limits[0]:
            return np.ones(values.shape, dtype=bool)
        if cutoff >= limits[1]:
            return np.zeros(values.shape, dtype=bool)
        return values > cutoff
    cutoff = np.float64(threshold)  # Strong scalar promotes float16/32 safely.
    # An integer can lie just below the next float64; >= that float then means
    # strictly > the integer. Python's float/int comparison preserves this fact.
    if isinstance(threshold, int) and float(cutoff) > threshold:
        return values >= cutoff
    return values > cutoff


def follow_depth(volume, stroke, *, plane='XY', spacing=(1, 1, 1),
                 start_depth=None, end_depth=None, depth_bounds=None, max_depth_step=2,
                 intensity_weight=8, smoothness=1, threshold=None,
                 cancel=None) -> dict:
    """Return globally minimum-cost depths, retaining every gesture sample.

    ``stroke`` is Nx2 physical coordinates in XY, XZ or YZ; ``spacing`` is
    physical XYZ and ``volume`` is ZYX. Nearest centers use half-up rounding.
    ``start_depth``/``end_depth`` anchor the first/last physical normal coordinate;
    inclusive ``depth_bounds`` and ``max_depth_step`` use normal voxel indices.

    Nonfinite voxels and raw values <= threshold are blocked. Invalid input
    raises ValueError, infeasibility RuntimeError, cancellation InterruptedError.
    Source data is never changed; failures never return partial/fallback paths.
    """
    raw = np.asarray(volume)
    if raw.ndim != 3 or not raw.size or raw.dtype.kind not in "buif":
        raise ValueError("volume must be a nonempty real numeric ZYX array")
    if not isinstance(plane, str) or plane not in _AXES:
        raise ValueError("plane must be XY, XZ or YZ")
    u, v, normal = _AXES[plane]
    spacing = _real_array(spacing, "spacing")
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("spacing must contain three finite positive XYZ values")
    sn = float(spacing[normal])
    weight = _scalar(intensity_weight, "intensity_weight", nonnegative=True)
    smoothness = _scalar(smoothness, "smoothness", nonnegative=True)
    if threshold is not None:
        _scalar(threshold, "threshold")
        threshold = np.asarray(threshold).item()  # Preserve exact integer cutoffs.
    try:
        jump = index(max_depth_step)
    except TypeError:
        raise ValueError("max_depth_step must be a nonnegative integer") from None
    if isinstance(max_depth_step, (bool, np.bool_)) or jump < 0:
        raise ValueError("max_depth_step must be a nonnegative integer")
    if cancel is not None and not callable(cancel):
        raise ValueError("cancel must be callable or None")

    shape_xyz = raw.shape[::-1]
    normal_size = shape_xyz[normal]
    if depth_bounds is None:
        low, high = 0, normal_size - 1
    else:
        bounds = _real_array(depth_bounds, "depth_bounds")
        if (bounds.shape != (2,) or not np.isfinite(bounds).all()
                or np.any(bounds != np.floor(bounds)) or bounds[0] < 0
                or bounds[1] >= normal_size or bounds[0] > bounds[1]):
            raise ValueError("depth_bounds must be inclusive in-volume integer indices")
        low, high = map(int, bounds)

    stroke = _real_array(stroke, "stroke")
    if (stroke.ndim != 2 or stroke.shape[1] != 2 or not len(stroke)
            or not np.isfinite(stroke).all()):
        raise ValueError("stroke must be a nonempty Nx2 array of finite physical positions")
    projected_spacing = spacing[[u, v]]
    with np.errstate(over="ignore", invalid="ignore"):
        extent = np.array([shape_xyz[u] - 1, shape_xyz[v] - 1]) * projected_spacing
    if np.any(stroke < 0) or np.any(stroke > extent):
        raise ValueError("stroke is outside the volume's voxel-center extent")
    # Extent checks precede the integer conversion (no clipping/edge relocation).
    projected = _quantize(stroke, projected_spacing)
    anchors = []
    for name, value in (("start_depth", start_depth), ("end_depth", end_depth)):
        anchor_value = None
        if value is not None:
            value = _scalar(value, name)
            if value < 0 or value > (normal_size - 1) * sn:
                raise ValueError(f"{name} is outside the volume's voxel-center extent")
            anchor_value = int(_quantize(value, sn))
            if not low <= anchor_value <= high:
                raise RuntimeError(f"no feasible depth path: {name} voxel is outside depth_bounds")
        anchors.append(anchor_value)
    anchor, end_anchor = anchors
    _check_cancel(cancel)

    count = len(projected)
    depth_count = high - low + 1
    jump = min(jump, depth_count - 1)

    def column(sample, begin, end):
        # Basic slicing only: this is a source view, never a full-volume mask.
        xyz = [0, 0, 0]
        xyz[u], xyz[v] = map(int, projected[sample])
        xyz[normal] = slice(low + begin, low + end)
        return raw[tuple(xyz[::-1])]

    minimum, maximum = float('inf'), -float('inf')
    for sample in range(count):
        for begin in range(0, depth_count, _CHUNK):
            _check_cancel(cancel)
            values = column(sample, begin, min(begin + _CHUNK, depth_count))
            finite = np.isfinite(values)
            if finite.any():
                measured = values[finite]
                minimum = min(minimum, float(measured.min()))
                maximum = max(maximum, float(measured.max()))
    if not isfinite(minimum):
        raise RuntimeError("no feasible depth path: candidate window has no finite intensity")
    span = maximum - minimum
    scale = max(abs(minimum), abs(maximum))

    def penalties(sample):
        result = np.full(depth_count, np.inf, dtype=np.float64)
        for begin in range(0, depth_count, _CHUNK):
            _check_cancel(cancel)
            end = min(begin + _CHUNK, depth_count)
            values = column(sample, begin, end)
            allowed = np.isfinite(values)
            if threshold is not None:
                allowed &= _above_raw_threshold(values, threshold)
            if not allowed.any():
                continue
            response = values[allowed].astype(np.float64)
            with np.errstate(under="ignore"):
                if span == 0:
                    response.fill(1)
                elif isfinite(span):
                    response -= minimum
                    response /= span
                else:
                    response /= scale
                    response -= minimum / scale
                    response /= maximum / scale - minimum / scale
                np.clip(response, 0, 1, out=response)
                result[begin:end][allowed] = 1 + weight * (1 - response)
        return result

    # The only NxD storage is an integer predecessor table. Costs and penalties
    # roll over two rows; each bounded-band transition uses <= _CHUNK elements.
    previous_penalty = penalties(0)
    previous = np.full(depth_count, np.inf, dtype=np.float64)
    for begin in range(0, depth_count, _CHUNK):
        _check_cancel(cancel)
        end = min(begin + _CHUNK, depth_count)
        allowed = np.isfinite(previous_penalty[begin:end])
        depths = np.arange(begin, end)
        if anchor is not None:
            allowed &= depths == anchor - low
        with np.errstate(over="ignore", invalid="ignore"):
            costs = sn * previous_penalty[begin:end][allowed]
        _finite_cost(costs)
        previous[begin:end][allowed] = costs
    if not np.isfinite(previous).any():
        raise RuntimeError("no feasible depth path: first sample or anchor is blocked")
    _check_cancel(cancel)
    # Only reachable states are written/read; no NxD initialization sweep.
    predecessor = np.empty((count, depth_count), dtype=np.intp)

    for sample in range(1, count):
        current_penalty = penalties(sample)
        current = np.full(depth_count, np.inf, dtype=np.float64)
        dx = float(int(projected[sample, 0]) - int(projected[sample - 1, 0])) * float(spacing[u])
        dy = float(int(projected[sample, 1]) - int(projected[sample - 1, 1])) * float(spacing[v])
        projected_length = hypot(dx, dy)
        # Ascending offset means ascending predecessor depth for every target.
        # Strict improvement preserves the lower predecessor on exact ties.
        for offset in range(-jump, jump + 1):
            begin_limit, end_limit = max(0, -offset), min(depth_count, depth_count - offset)
            for begin in range(begin_limit, end_limit, _CHUNK):
                _check_cancel(cancel)
                end = min(begin + _CHUNK, end_limit)
                allowed = (np.isfinite(previous[begin + offset:end + offset])
                           & np.isfinite(current_penalty[begin:end]))
                if not allowed.any():
                    continue
                target = np.flatnonzero(allowed) + begin
                source = target + offset
                dz = float(offset) * sn
                length = hypot(projected_length, dz)
                bend = smoothness * dz * dz
                with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                    edge = length * (0.5 * previous_penalty[source]
                                     + 0.5 * current_penalty[target]) + bend
                    costs = previous[source] + edge
                _finite_cost(costs)
                better = costs < current[target]
                chosen = target[better]
                current[chosen] = costs[better]
                predecessor[sample, chosen] = source[better]
        if not np.isfinite(current).any():
            raise RuntimeError(f"no feasible depth path: sample {sample} is unreachable")
        previous, previous_penalty = current, current_penalty

    _check_cancel(cancel)
    if end_anchor is not None:
        terminal_cost = previous[end_anchor - low]
        previous[:] = np.inf
        previous[end_anchor - low] = terminal_cost
        if not np.isfinite(terminal_cost):
            raise RuntimeError("no feasible depth path: end_depth is blocked or unreachable")
    terminal = int(np.argmin(previous))  # Ascending depths break terminal ties.
    cost = float(previous[terminal])
    depths = np.empty(count, dtype=np.intp)
    depths[-1] = terminal + low
    for sample in range(count - 1, 0, -1):
        if sample % _CHUNK == 0:
            _check_cancel(cancel)
        terminal = int(predecessor[sample, terminal])
        depths[sample - 1] = terminal + low
    points = np.empty((count, 3), dtype=np.float64)
    for begin in range(0, count, _CHUNK):
        _check_cancel(cancel)
        end = min(begin + _CHUNK, count)
        points[begin:end, u] = projected[begin:end, 0] * spacing[u]
        points[begin:end, v] = projected[begin:end, 1] * spacing[v]
        points[begin:end, normal] = depths[begin:end] * sn
        _finite_cost(points[begin:end])
    _check_cancel(cancel)
    return {"points": points, "depths": depths, "cost": cost, "plane": plane,
            "depth_bounds": (low, high), "intensity_window": (minimum, maximum)}
