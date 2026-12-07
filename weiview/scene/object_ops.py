"""Immutable, Qt-independent object operations on integer ZYX labels.

Zero is background. IDs are never compacted. See docs/OBJECT_OPERATIONS.md for
cut boundaries, displayed brush coordinates, fill casting and growth barriers.
"""

from collections.abc import Mapping
from copy import deepcopy
from numbers import Integral, Real

import numpy as np

__all__ = ["filter_result", "matching_ids", "select_result", "edit_labels", "paint_labels",
           "mask_volume", "grow_region"]

_BLOCK = 262144
_FLOOD_MAX_WORKING = 8_388_608
_FLOOD_MAX_ELIGIBLE = 4_194_304
_AXES = {"z": 0, "y": 1, "x": 2}
_CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)


def _integer(value, name, minimum=0, maximum=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} is outside the supported range")
    return value


def _number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    # Python integers retain all 64 ID bits in comparisons; float64 does not.
    if isinstance(value, Integral):
        return int(value)
    if not np.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return value.item() if isinstance(value, np.generic) else value


def _labels(labels):
    array = np.asarray(labels)
    if array.ndim != 3 or array.dtype.kind not in "ui":
        raise ValueError("labels must be a nonnegative integer ZYX array (not bool)")
    if array.dtype.kind == "i" and array.size and array.min() < 0:
        raise ValueError("labels must be nonnegative")
    return array


def _volume(volume):
    array = np.asarray(volume)
    if array.ndim != 3 or array.dtype.kind not in "buif":
        raise ValueError("volume must be a real numeric ZYX array")
    return array


def _ids(ids):
    if isinstance(ids, (str, bytes)):
        raise ValueError("ids must be an iterable of positive integers")
    try:
        values = [_integer(i, "id", 1, np.iinfo(np.uint64).max) for i in ids]
    except TypeError as exc:
        raise ValueError("ids must be an iterable of positive integers") from exc
    return np.array(sorted(set(values)), dtype=np.uint64)


def _typed_ids(ids, dtype):
    # Out-of-range selection IDs cannot be present. Never wrap on conversion.
    return ids[ids <= int(np.iinfo(dtype).max)].astype(dtype, copy=False)


def _lookup(array, keys, replacements, preserve=False, out=None):
    """Sorted keys -> values, with bounded dense LUT or chunk-local unique LUTs.

    All key/value comparisons use the label dtype, including uint64. Sparse
    temporary inverse arrays are at most _BLOCK entries, never max(label) sized.
    ``out`` may be a strided view of an independently owned result.
    """
    dtype = array.dtype if preserve else replacements.dtype
    if not array.size or not keys.size:
        if out is None:
            return array.copy() if preserve else np.zeros(array.shape, dtype=dtype)
        out[...] = array if preserve else 0
        return out
    maximum = int(array.max())
    dense = maximum < min(_BLOCK, max(1024, 2 * array.size))
    if dense:
        table = np.arange(maximum + 1, dtype=dtype) if preserve else np.zeros(maximum + 1, dtype=dtype)
        present = keys <= maximum
        table[keys[present]] = replacements[present]
        if out is None:
            return table[array]
    if out is None:
        out = np.empty(array.shape, dtype=dtype)
    for start in range(0, array.size, _BLOCK):
        stop = min(start + _BLOCK, array.size)
        values = array.flat[start:stop]
        if dense:
            out.flat[start:stop] = table[values]
            continue
        unique, inverse = np.unique(values, return_inverse=True)
        positions = np.searchsorted(keys, unique)
        np.minimum(positions, keys.size - 1, out=positions)
        present = keys[positions] == unique
        table = unique.copy() if preserve else np.zeros(unique.size, dtype=dtype)
        table[present] = replacements[positions[present]]
        out.flat[start:stop] = table[inverse]
    return out


def _row_ids(rows):
    if not isinstance(rows, (list, tuple)) or any(not isinstance(row, Mapping) or "id" not in row for row in rows):
        raise ValueError("result rows must contain object IDs")
    row_ids = [_integer(row["id"], "row id", 1, np.iinfo(np.uint64).max) for row in rows]
    if len(set(row_ids)) != len(row_ids):
        raise ValueError("result row IDs must be unique")
    return np.array(row_ids, dtype=np.uint64)


def _result_arrays(result):
    if not isinstance(result, Mapping):
        raise ValueError("result must be a mapping with rows and object arrays")
    if "edges" in result:
        raise NotImplementedError("Filament selection/filtering is unsupported")
    row_ids = _row_ids(result.get("rows"))
    rows = result["rows"]
    from weiview.surfaces.surface_mesh import is_mesh_result, mesh_arrays
    if is_mesh_result(result):
        from weiview.surfaces.surface_mesh import ARRAY_KEYS
        arrays=dict(zip(ARRAY_KEYS,mesh_arrays(result)))
    elif "labels" in result:
        if "points" in result or "radii" in result or "radii_xyz" in result:
            raise ValueError("result must contain either labels or spots")
        arrays = {"labels": _labels(result["labels"])}
    elif "points" in result and "radii" in result:
        points, radii = np.asarray(result["points"]), np.asarray(result["radii"])
        if (points.shape != (len(rows), 3) or radii.shape != (len(rows),)
                or points.dtype.kind not in "uif" or radii.dtype.kind not in "uif"):
            raise ValueError("spot points/radii must be numeric and row-aligned")
        arrays = {"points": points, "radii": radii}
        if 'radii_xyz' in result:
            from weiview.spots.spot_geometry import axes_for_spots
            arrays['radii_xyz'] = axes_for_spots(result)
    else:
        raise ValueError("result must contain labels or row-aligned points and radii")
    return arrays, row_ids


def _copy_selection(result, arrays, row_ids, selected):
    from weiview.surfaces.surface_construction import ARRAY_KEYS as CONSTRUCTED, constructed_mesh
    construction=constructed_mesh(result)
    excluded=(*CONSTRUCTED,'surface_construction') if construction is not None else ()
    copied = {key: deepcopy(value) for key, value in result.items() if key not in arrays and key != "rows" and key not in excluded}
    copied["rows"] = [deepcopy(row) for row, keep in zip(result["rows"], selected) if keep]
    if 'mesh_vertices' in arrays:
        if not np.any(selected):
            copied.update(mesh_vertices=np.empty((0,3),arrays['mesh_vertices'].dtype),
                          mesh_triangles=np.empty((0,3),arrays['mesh_triangles'].dtype),
                          mesh_ids=np.empty(0,arrays['mesh_ids'].dtype))
        elif np.all(selected):copied.update({key:array.copy() for key,array in arrays.items()})
        else:
            mask=np.isin(arrays['mesh_ids'].astype(np.uint64,copy=False),row_ids[selected],kind='sort')
            triangles=arrays['mesh_triangles'][mask]
            used,inverse=np.unique(triangles,return_inverse=True)
            copied.update(mesh_vertices=arrays['mesh_vertices'][used].copy(),
                          mesh_triangles=inverse.reshape(-1,3).astype(triangles.dtype,copy=False),
                          mesh_ids=arrays['mesh_ids'][mask].copy())
    elif "labels" in arrays:
        labels = arrays["labels"]
        ids = _typed_ids(np.sort(row_ids[selected]), labels.dtype)
        copied["labels"] = _lookup(labels, ids, ids)
    else:
        copied.update({key: array[selected].copy() for key, array in arrays.items()})
    if construction is not None:
        geometry=select_result(construction,list(map(int,row_ids[selected])))
        copied.update(zip(CONSTRUCTED,(geometry[k] for k in ('mesh_vertices','mesh_triangles','mesh_ids'))))
        meta=deepcopy(result['surface_construction']);kept=set(map(int,row_ids[selected]))
        meta['missing_ids']=[identity for identity in meta['missing_ids'] if identity in kept]
        meta['triangles']=len(copied['surface_triangles']);copied['surface_construction']=meta
    return copied


def select_result(result, ids, keep=True):
    """Select/exclude original row IDs; copy aligned labels or spot arrays.

    Row order and measurements are retained. Unknown IDs are ignored; an empty
    keep selects nothing, an empty exclusion copies everything. Filaments raise
    NotImplementedError. Rows are authoritative for label membership.
    """
    arrays, row_ids = _result_arrays(result)
    ids = _ids(ids)
    if not isinstance(keep, (bool, np.bool_)):
        raise ValueError("keep must be boolean")
    selected = np.isin(row_ids, ids, kind="sort")
    if not keep:
        selected = ~selected
    return _copy_selection(result, arrays, row_ids, selected)


def filter_result(result, rules):
    """Apply inclusive numeric field/min/max rules with AND; preserve row IDs.

    At least one finite bound is required per rule; absent/None bounds are open.
    None/NaN/Inf row values fail that rule. Missing/nonnumeric fields and invalid
    rules raise ValueError. Empty rules select all rows. Filaments are unsupported.
    """
    arrays, row_ids = _result_arrays(result)
    return _copy_selection(result, arrays, row_ids, _filter_mask(result["rows"], rules))


def matching_ids(rows, rules):
    """Return exact ordered matching IDs using rows only; no geometry copies."""
    row_ids = _row_ids(rows)
    return tuple(map(int, row_ids[_filter_mask(rows, rules)]))


def _filter_mask(rows, rules):
    if not isinstance(rules, (list, tuple)):
        raise ValueError("rules must be a list of field/min/max mappings")
    selected = np.ones(len(rows), dtype=bool)
    for rule in rules:
        if not isinstance(rule, Mapping) or not isinstance(rule.get("field"), str):
            raise ValueError("each rule must specify a field")
        field = rule["field"]
        low, high = rule.get("min"), rule.get("max")
        if low is None and high is None:
            raise ValueError("each rule must have a min or max bound")
        low = _number(low, "min") if low is not None else None
        high = _number(high, "max") if high is not None else None
        if low is not None and high is not None and low > high:
            raise ValueError("min must not exceed max")
        for i, row in enumerate(rows):
            if field not in row:
                raise ValueError(f"missing row field: {field}")
            value = row[field]
            if value is None or (isinstance(value, Real) and not isinstance(value, Integral) and not np.isfinite(value)):
                selected[i] = False
                continue
            value = _number(value, field)
            selected[i] &= (low is None or value >= low) and (high is None or value <= high)
    return selected


def edit_labels(labels, operation, ids, *, axis=None, index=None):
    """Return a copy after remove/keep/merge/cut, retaining dtype and other IDs.

    Merge target is min(requested IDs). Cut: 1 <= index < axis length, < index
    retains each crossing object's ID, >= index receives a new ID. New IDs are
    max(labels)+1 onward in ascending original-ID order. Single-sided objects
    remain unchanged; dtype exhaustion raises OverflowError. See the API guide.
    """
    labels = _labels(labels)
    ids = _ids(ids)
    keys = _typed_ids(ids, labels.dtype)
    if operation == "remove":
        return _lookup(labels, keys, np.zeros(keys.size, dtype=labels.dtype), preserve=True)
    if operation == "keep":
        return _lookup(labels, keys, keys)
    if operation == "merge":
        if not ids.size:
            raise ValueError("merge requires at least one ID")
        target = _integer(int(ids[0]), "merge target", 1, np.iinfo(labels.dtype).max)
        return _lookup(labels, keys, np.full(keys.size, target, dtype=labels.dtype), preserve=True)
    if operation != "cut":
        raise ValueError("operation must be remove, keep, merge or cut")
    if not isinstance(axis, str) or axis.lower() not in _AXES:
        raise ValueError("cut axis must be x, y or z")
    dimension = _AXES[axis.lower()]
    index = _integer(index, "cut index", 1, labels.shape[dimension] - 1)
    lower = [slice(None)] * 3
    upper = lower.copy()
    lower[dimension], upper[dimension] = slice(None, index), slice(index, None)
    lower, upper = tuple(lower), tuple(upper)
    if keys.size:
        crossing = np.intersect1d(np.unique(labels[lower]), keys, assume_unique=True)
        crossing = np.intersect1d(crossing, np.unique(labels[upper]), assume_unique=True)
    else:
        crossing = keys
    maximum = int(labels.max()) if labels.size else 0
    if maximum + crossing.size > np.iinfo(labels.dtype).max:
        raise OverflowError("cut IDs exceed label dtype capacity")
    result = labels.copy()
    if crossing.size:
        new_ids = np.arange(1, crossing.size + 1, dtype=labels.dtype) + labels.dtype.type(maximum)
        _lookup(labels[upper], crossing, new_ids, preserve=True, out=result[upper])
    return result


def paint_labels(labels, plane, slice_index, points_xy, radius, label_id):
    """Stamp closed voxel-radius disks on one XY/XZ/YZ slice; return a copy.

    Display (horizontal, vertical) is (x,y)/(x,z)/(y,z). Points may be fractional
    or outside the image; disks clip to the image. No stroke interpolation or
    physical calibration is implicit. Explicit painting overwrites labels;
    label_id=0 erases. Radius zero paints only exact voxel-center hits.
    """
    labels = _labels(labels)
    plane = str(plane).upper()
    if plane not in ("XY", "XZ", "YZ"):
        raise ValueError("plane must be XY, XZ or YZ")
    dimension = {"XY": 0, "XZ": 1, "YZ": 2}[plane]
    slice_index = _integer(slice_index, "slice index", 0, labels.shape[dimension] - 1)
    radius = _number(radius, "radius")
    if radius < 0:
        raise ValueError("radius must be nonnegative")
    label_id = _integer(label_id, "label_id", 0, np.iinfo(labels.dtype).max)
    points = np.asarray(points_xy)
    if points.shape == (0,):
        points = points.reshape(0, 2)
    if points.ndim != 2 or points.shape[1] != 2 or points.dtype.kind not in "uif" or not np.isfinite(points).all():
        raise ValueError("points_xy must be finite numeric Nx2 displayed voxel coordinates")
    result = labels.copy()
    position = [slice(None)] * 3
    position[dimension] = slice_index
    view = result[tuple(position)]
    height, width = view.shape
    for x, y in points:
        x, y = float(x), float(y)
        if x + radius < 0 or y + radius < 0 or x - radius > width - 1 or y - radius > height - 1:
            continue
        x0, x1 = int(np.ceil(max(0, x - radius))), int(np.floor(min(width - 1, x + radius))) + 1
        y0, y1 = int(np.ceil(max(0, y - radius))), int(np.floor(min(height - 1, y + radius))) + 1
        dx, dy = np.arange(x0, x1) - x, np.arange(y0, y1) - y
        disk = np.hypot(dy[:, None], dx[None, :]) <= radius
        view[y0:y1, x0:x1][disk] = label_id
    return result


def _fill(fill, dtype):
    fill = int(fill) if isinstance(fill, (bool, np.bool_)) else _number(fill, "fill")
    if dtype.kind in "bui":
        low, high = (0, 1) if dtype.kind == "b" else (int(np.iinfo(dtype).min), int(np.iinfo(dtype).max))
        if fill != int(fill) or not low <= fill <= high:
            raise ValueError("fill must be an in-range integer for this volume dtype")
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            cast = dtype.type(fill)
    except (OverflowError, ValueError) as exc:
        raise ValueError("fill does not fit the volume dtype") from exc
    if not np.isfinite(cast):
        raise ValueError("fill must remain finite in the volume dtype")
    return cast


def mask_volume(volume, labels, ids=None, inside=True, fill=0):
    """Keep pixels inside selected objects (outside when inside=False), else fill.

    None selects every nonzero label; [] selects none. Preserve source dtype and
    retained pixels, including NaN/Inf. Fill must be finite and fit the dtype;
    integer/bool fills cannot truncate. Float fills use ordinary dtype rounding.
    """
    volume, labels = _volume(volume), _labels(labels)
    if volume.shape != labels.shape:
        raise ValueError("volume and labels must have matching ZYX shapes")
    if not isinstance(inside, (bool, np.bool_)):
        raise ValueError("inside must be boolean")
    fill = _fill(fill, volume.dtype)
    if ids is None:
        selected = labels != 0
    else:
        keys = _typed_ids(_ids(ids), labels.dtype)
        selected = _lookup(labels, keys, np.ones(keys.size, dtype=bool))
    if inside:
        np.logical_not(selected, out=selected)
    result = volume.copy()
    result[selected] = fill
    return result


def _growth_eligibility(volume, labels, low, high, label_id, checkpoint):
    """Keep iteration/buffer references local, so the caller can release this array."""
    eligible = np.empty_like(volume, dtype=bool, order='K')
    operands = [volume, eligible] if labels is None else [volume, labels, eligible]
    flags = [['readonly']] * (len(operands) - 1) + [['writeonly']]
    # Each operand retains its own dtype: never mix uint64 IDs into a float buffer.
    with np.nditer(operands, flags=['external_loop', 'buffered'],
                   op_flags=flags, order='K', buffersize=_BLOCK) as blocks:
        for parts in blocks:
            checkpoint()
            part, keep = parts[0], parts[-1]
            np.isfinite(part, out=keep)
            np.logical_and(keep, part >= low, out=keep)
            np.logical_and(keep, part <= high, out=keep)
            if labels is not None:
                part_labels = parts[1]
                allowed = part_labels == 0
                if label_id is not None:
                    np.logical_or(allowed, part_labels == label_id, out=allowed)
                np.logical_and(keep, allowed, out=keep)
    checkpoint()
    return eligible


def _propagate_growth(working, seed, checkpoint):
    """Owned bool component of a canonical uint8 mask, with the same 26 graph."""
    checkpoint()
    eligible_count = int(np.count_nonzero(working))
    background = working.size - eligible_count
    checkpoint()
    if not background:
        checkpoint()
        return np.ones(working.shape, dtype=bool)
    # Removing k vertices from a 26-neighbor rectangle creates at most
    # 1 + 25*k components. Narrow scratch labels suffice for few-hole masks;
    # these are temporary component numbers, never the source instance IDs.
    component_bound = 1 + 25 * background
    label_dtype = (np.uint8 if component_bound <= np.iinfo(np.uint8).max else
                   np.uint16 if component_bound <= np.iinfo(np.uint16).max else None)
    if label_dtype is not None:
        from scipy.ndimage import label
        checkpoint()
        components, _ = label(working, structure=_CONNECTIVITY, output=label_dtype)
        checkpoint()
        return np.equal(components, components[seed])
    if working.size > _FLOOD_MAX_WORKING or eligible_count > _FLOOD_MAX_ELIGIBLE:
        # Flood's native history is not accounted for by tracemalloc. Retain
        # the previous propagation on larger graphs instead of growing it.
        from scipy.ndimage import binary_propagation
        checkpoint()
        grown = np.zeros(working.shape, dtype=bool)
        grown[seed] = True
        checkpoint()
        binary_propagation(grown, structure=_CONNECTIVITY, mask=working, output=grown)
        checkpoint()
        return grown
    # Existing dependency, imported only for nontrivial growth. Do not let a
    # cancellation during first-use imports start a subsequent native flood.
    from skimage.morphology import flood
    checkpoint()
    region = flood(working, seed, footprint=_CONNECTIVITY)
    checkpoint()
    # flood returns a view into its padded flags; detach the public result.
    return np.array(region, dtype=bool, order='C', copy=True)


def grow_region(volume, seed_zyx, low, high, labels=None, label_id=None, *, cancel=None):
    """Return the seed's 26-connected bool mask within finite low <= I <= high.

    With labels, grow through background only, or background plus label_id when
    explicitly supplied. Other IDs are barriers, never overwritten. An in-bounds
    but ineligible seed returns an empty mask. A label_id requires labels.
    Optional cancel() raises InterruptedError between bounded preparation blocks
    and before/after native propagation; no partial result is returned. Native
    work uses an owned contiguous mask bounded by all eligible voxels, then
    restores a full-shape output; omitted margins contain no eligible voxel.
    """
    def checkpoint():
        if cancel is not None and cancel():
            raise InterruptedError('region growth cancelled')

    checkpoint()
    volume = _volume(volume)
    low, high = _number(low, "low"), _number(high, "high")
    if low > high:
        raise ValueError("low must not exceed high")
    try:
        seed = tuple(seed_zyx)
    except TypeError as exc:
        raise ValueError("seed_zyx must contain three integer voxel coordinates") from exc
    if len(seed) != 3:
        raise ValueError("seed_zyx must contain three integer voxel coordinates")
    seed = tuple(_integer(v, "seed coordinate", 0, size - 1) for v, size in zip(seed, volume.shape))
    if labels is not None:
        labels = _labels(labels)
        if labels.shape != volume.shape:
            raise ValueError("labels must match the volume shape")
        if label_id is not None:
            label_id = _integer(label_id, "label_id", 1, np.iinfo(labels.dtype).max)
    elif label_id is not None:
        raise ValueError("label_id requires labels")
    checkpoint()
    # Keep a one-voxel *array*, so NumPy uses the same scalar-bound promotion
    # as the full input (not the stronger promotion of a NumPy scalar).
    seed_value = volume[tuple(slice(v, v + 1) for v in seed)]
    inside = bool((np.isfinite(seed_value) & (seed_value >= low) & (seed_value <= high)).item())
    if labels is not None:
        inside = inside and (labels[seed] == 0 or (label_id is not None and labels[seed] == label_id))
    checkpoint()
    if not inside:
        return np.zeros(volume.shape, dtype=bool)
    eligible = _growth_eligibility(volume, labels, low, high, label_id, checkpoint)
    bounds = []
    for axis, size in enumerate(volume.shape):
        checkpoint()
        if size == 1:
            bounds.append(slice(0, 1)); continue
        face = [slice(None)] * 3
        face[axis] = 0
        first_present = bool(np.any(eligible[tuple(face)]))
        checkpoint()
        face[axis] = size - 1
        last_present = bool(np.any(eligible[tuple(face)]))
        checkpoint()
        if first_present and last_present:
            bounds.append(slice(0, size)); continue
        # Axis vectors are small; never expand every foreground coordinate.
        present = np.any(eligible, axis=tuple(i for i in range(3) if i != axis))
        checkpoint()
        positions = np.flatnonzero(present)
        bounds.append(slice(int(positions[0]), int(positions[-1]) + 1))
    bounds = tuple(bounds)
    cropped = any(s.start != 0 or s.stop != n for s, n in zip(bounds, volume.shape))
    if cropped:
        # Force ownership even for a C-contiguous slab view: a view would keep
        # the complete eligibility array alive throughout native propagation.
        working = np.array(eligible[bounds], dtype=np.uint8, order='C', copy=True)
    else:
        working = np.ascontiguousarray(eligible, dtype=np.uint8)
    del eligible
    checkpoint()
    grown = _propagate_growth(working, tuple(v - s.start for v, s in zip(seed, bounds)), checkpoint)
    checkpoint()
    if not cropped:
        return grown
    del working
    mask = np.zeros(volume.shape, dtype=bool)
    mask[bounds] = grown
    checkpoint()
    return mask
