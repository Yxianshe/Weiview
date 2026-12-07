"""CPU A* on a bounded ZYX volume; physical coordinates and spacing are XYZ.

This independently defined intensity-guided grid search is not vendor Autopath.
See docs/FILAMENT_PATH.md for costs, voxel rounding and failure semantics.
"""

from heapq import heappop, heappush
from itertools import product
from math import hypot, isfinite
from operator import index

import numpy as np


def trace_path(volume, start, end, *, spacing=(1, 1, 1), threshold=None,
               intensity_weight=8, bounds=None, max_expansions=2000000,
               cancel=None) -> dict:
    """Return an optimal 26-neighbor path within inclusive XYZ voxel bounds.

    ``volume`` is a nonempty real ZYX array, never modified. ``start`` and
    ``end`` are physical XYZ, mapped to nearest voxel centers (half up).
    Invalid or blocked endpoints raise ValueError, not a seed relocation.
    RuntimeError reports no path or an expansion limit; InterruptedError
    reports cancellation. No failure returns a partial/direct fallback.
    """
    raw = np.asarray(volume)
    if raw.ndim != 3 or not raw.size or raw.dtype.kind not in "buif":
        raise ValueError("volume must be a nonempty real numeric ZYX array")
    spacing = np.asarray(spacing, dtype=np.float64)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("spacing must contain three finite positive XYZ values")
    weight = float(intensity_weight)
    if not isfinite(weight) or weight < 0:
        raise ValueError("intensity_weight must be finite and nonnegative")
    if threshold is not None:
        threshold = float(threshold)
        if not isfinite(threshold):
            raise ValueError("threshold must be finite or None")
    try:
        limit = index(max_expansions)
    except TypeError:
        raise ValueError("max_expansions must be a positive integer") from None
    if isinstance(max_expansions, (bool, np.bool_)) or limit <= 0:
        raise ValueError("max_expansions must be a positive integer")
    if cancel is not None and not callable(cancel):
        raise ValueError("cancel must be callable or None")

    shape_xyz = np.array(raw.shape[::-1])
    if bounds is None:
        lower = np.zeros(3, dtype=np.intp)
        upper = shape_xyz - 1
    else:
        box = np.asarray(bounds, dtype=np.float64)
        if (box.shape != (2, 3) or not np.isfinite(box).all()
                or np.any(box != np.floor(box)) or np.any(box[0] < 0)
                or np.any(box[1] >= shape_xyz) or np.any(box[0] > box[1])):
            raise ValueError("bounds must be inclusive in-volume integer XYZ voxel pairs")
        lower, upper = box.astype(np.intp)
    box_xyz = (tuple(map(int, lower)), tuple(map(int, upper)))

    endpoints = []
    for name, point in (("start", start), ("end", end)):
        point = np.asarray(point, dtype=np.float64)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError(f"{name} must contain three finite physical XYZ values")
        with np.errstate(over="ignore", invalid="ignore"):
            voxel_float = point / spacing
        if (not np.isfinite(voxel_float).all() or np.any(point < 0)
                or np.any(point > (shape_xyz - 1) * spacing)):
            raise ValueError(f"{name} is outside the volume's voxel-center extent")
        voxel = np.floor(voxel_float + 0.5).astype(np.intp)
        if np.any(voxel < lower) or np.any(voxel > upper):
            raise ValueError(f"{name} voxel is outside bounds")
        value = raw[tuple(voxel[::-1])]
        if not np.isfinite(value) or (threshold is not None and value <= threshold):
            raise ValueError(f"{name} voxel must be finite and strictly above threshold")
        endpoints.append(tuple(map(int, voxel)))
    start_voxel, end_voxel = endpoints
    if cancel is not None and cancel():
        raise InterruptedError("path search canceled")

    result = {"bounds": box_xyz, "start_voxel": start_voxel, "end_voxel": end_voxel}
    if start_voxel == end_voxel:
        result.update(points=np.array([start_voxel], dtype=np.float64) * spacing,
                      cost=0.0, expanded=0)
        return result

    # Slice first: all subsequent voxel-sized allocations belong to this crop.
    crop = raw[lower[2]:upper[2] + 1, lower[1]:upper[1] + 1, lower[0]:upper[0] + 1]
    valid = np.isfinite(crop)
    density = np.array(crop, dtype=np.float64, order="C", copy=True)
    lo = float(np.min(density, where=valid, initial=np.inf))
    hi = float(np.max(density, where=valid, initial=-np.inf))
    density[~valid] = lo
    if hi == lo:
        density.fill(1)  # Constant finite response is 1: no contrast penalty.
    else:
        span = hi - lo
        if isfinite(span):
            density -= lo
            density /= span
        else:
            # Scaling first also handles finite ranges spanning -/+1e308.
            scale = max(abs(lo), abs(hi))
            density /= scale
            density -= lo / scale
            density /= hi / scale - lo / scale
        np.clip(density, 0, 1, out=density)
        density *= -1
        density += 1
        density *= weight
        density += 1
    if threshold is not None:
        valid &= crop > threshold
    if cancel is not None and cancel():
        raise InterruptedError("path search canceled")

    nz, ny, nx = crop.shape
    plane = nx * ny
    count = crop.size
    sx, sy, sz = map(float, spacing)
    offsets = [(dx, dy, dz, dx + nx * dy + plane * dz,
                hypot(dx * sx, dy * sy, dz * sz))
               for dz, dy, dx in product((-1, 0, 1), repeat=3)
               if dx or dy or dz]
    if not isfinite(hypot(sx, sy, sz) * (1 + weight)):
        raise ValueError("spacing and intensity_weight produce nonfinite edge costs")

    # Flat dense arrays, one int8 predecessor direction per voxel. Python heap
    # tuples are made only for the discovered frontier, never for every voxel.
    distance = memoryview(np.full(count, np.inf, dtype=np.float64))
    predecessor = memoryview(np.full(count, -1, dtype=np.int8))
    closed = memoryview(np.zeros(count, dtype=np.bool_))
    allowed = memoryview(valid.ravel(order="C"))
    penalty = memoryview(density.ravel())
    ax, ay, az = (int(v - origin) for v, origin in zip(start_voxel, lower))
    tx, ty, tz = (int(v - origin) for v, origin in zip(end_voxel, lower))
    source = ax + nx * ay + plane * az
    target = tx + nx * ty + plane * tz
    distance[source] = 0.0
    queue = [(hypot((ax - tx) * sx, (ay - ty) * sy, (az - tz) * sz), 0.0, source)]
    expanded = 0

    while queue:
        if cancel is not None and cancel():
            raise InterruptedError("path search canceled")
        _, cost, current = heappop(queue)
        if closed[current] or cost > distance[current]:
            continue
        if current == target:
            break
        if expanded >= limit:
            raise RuntimeError(f"path search expansion limit reached ({limit}); expanded={expanded}")
        closed[current] = True
        expanded += 1
        z, remainder = divmod(current, plane)
        y, x = divmod(remainder, nx)
        half_penalty = 0.5 * penalty[current]
        for direction, (dx, dy, dz, delta, length) in enumerate(offsets):
            xx, yy, zz = x + dx, y + dy, z + dz
            if not (0 <= xx < nx and 0 <= yy < ny and 0 <= zz < nz):
                continue
            neighbor = current + delta
            if closed[neighbor] or not allowed[neighbor]:
                continue
            candidate = cost + length * (half_penalty + 0.5 * penalty[neighbor])
            if not isfinite(candidate):
                raise ValueError("path cost overflow; reduce spacing or intensity_weight")
            if candidate < distance[neighbor]:
                distance[neighbor] = candidate
                predecessor[neighbor] = direction
                heuristic = hypot((xx - tx) * sx, (yy - ty) * sy, (zz - tz) * sz)
                heappush(queue, (candidate + heuristic, candidate, neighbor))
    else:
        raise RuntimeError(f"no path within bounds; expanded={expanded}")

    path = []
    current = target
    while True:
        if cancel is not None and cancel():
            raise InterruptedError("path search canceled")
        z, remainder = divmod(current, plane)
        y, x = divmod(remainder, nx)
        path.append((x + lower[0], y + lower[1], z + lower[2]))
        if current == source:
            break
        current -= offsets[predecessor[current]][3]
    result.update(points=np.array(path[::-1], dtype=np.float64) * spacing,
                  cost=float(distance[target]), expanded=expanded)
    return result
