"""Qt-free, ROI-only raw signal detection and sparse reversible label patches."""

from collections.abc import Mapping
from math import ceil, floor
from numbers import Integral

import numpy as np
from scipy import ndimage as ndi

from weiview.scene.object_ops import _integer, _labels, _number, _volume

__all__ = ['detect_surface_box', 'prepare_surface_box_patch', 'apply_surface_box_patch']
_BLOCK = 262144


def _checkpoint(cancel, progress, done, total, message):
    if cancel is not None and cancel():
        raise InterruptedError('surface box cancelled')
    if progress is not None:
        progress(done, total, message)
    # A final progress callback may itself request cancellation.
    if cancel is not None and cancel():
        raise InterruptedError('surface box cancelled')


def _bounds(bounds, shape):
    try:
        bounds = tuple(bounds)
    except TypeError as exc:
        raise ValueError('bounds must contain six closed XYZ integer endpoints') from exc
    if len(bounds) != 6:
        raise ValueError('bounds must contain six closed XYZ integer endpoints')
    result = []
    for axis, size in enumerate(shape[::-1]):
        lo = _integer(bounds[axis * 2], 'lower bound', 0, size - 1)
        hi = _integer(bounds[axis * 2 + 1], 'upper bound', lo, size - 1)
        result.extend((lo, hi))
    return tuple(result)


def _slices(bounds):
    x0, x1, y0, y1, z0, z1 = bounds
    return (slice(z0, z1 + 1), slice(y0, y1 + 1), slice(x0, x1 + 1))


def _float_bound(value, dtype, lower):
    # Round inward to the first/last representable value satisfying the real
    # endpoint. In particular float64(2**53) must not pass low=2**53+1.
    try:
        with np.errstate(over='ignore'):
            rounded = dtype.type(value)
    except OverflowError:
        rounded = dtype.type(np.inf if value > 0 else -np.inf)
    if np.isfinite(rounded):
        scalar = rounded.item()
        if (lower and scalar < value) or (not lower and scalar > value):
            rounded = np.nextafter(rounded, dtype.type(np.inf if lower else -np.inf))
    return rounded


def _threshold(roi, low, high):
    if roi.dtype.kind in 'bui':
        minimum, maximum = ((0, 1) if roi.dtype.kind == 'b' else
                            (int(np.iinfo(roi.dtype).min), int(np.iinfo(roi.dtype).max)))
        lo, hi = max(minimum, ceil(low)), min(maximum, floor(high))
        if lo > hi:
            return np.zeros(roi.shape, bool)
        # Cast only after exact Python-integer range checks, never via float.
        return (roi >= roi.dtype.type(lo)) & (roi <= roi.dtype.type(hi))
    lo = _float_bound(low, roi.dtype, True)
    hi = _float_bound(high, roi.dtype, False)
    return np.isfinite(roi) & (roi >= lo) & (roi <= hi)


def _allowed(labels, mode, label_id):
    allowed = labels == 0
    if mode == 'current':
        allowed |= labels == labels.dtype.type(label_id)
    return allowed


def _groups(components):
    flat = np.flatnonzero(components)
    ids = components.flat[flat]
    order = np.argsort(ids, kind='stable')
    flat, ids = flat[order], ids[order]
    ends = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    return np.split(flat, ends) if flat.size else []


def _rows(components, raw, bounds, spacing, unit, cancel):
    rows = []
    origin = (bounds[4], bounds[2], bounds[0])
    voxel_volume = float(np.prod(spacing))
    for local_id, positions in enumerate(_groups(components), 1):
        _checkpoint(cancel, None, 0, 1, 'measure component')
        count = int(positions.size)
        minimum, maximum, total, mean = None, None, 0, 0.
        # Even a whole-image ROI never causes a whole-image floating copy.
        for start in range(0, count, _BLOCK):
            _checkpoint(cancel, None, 0, 1, 'measure samples')
            values = raw.flat[positions[start:start + _BLOCK]]
            lo, hi = values.min().item(), values.max().item()
            minimum = lo if minimum is None else min(minimum, lo)
            maximum = hi if maximum is None else max(maximum, hi)
            n = int(values.size)
            if raw.dtype.kind in 'bu' and int(hi) * n <= 2**64 - 1:
                total += int(values.sum(dtype=np.uint64))
            elif raw.dtype.kind == 'i' and min(0, int(lo)) * n >= -2**63 and max(0, int(hi)) * n < 2**63:
                total += int(values.sum(dtype=np.int64))
            elif raw.dtype.kind in 'bui':
                total += sum(map(int, values))
        if raw.dtype.kind in 'bui':
            mean = total / count
        else:
            # Sum in units of the component's largest magnitude. Finite input
            # then has a finite mean, including cancelling +/- float64 maxima.
            scale = max(abs(float(minimum)), abs(float(maximum)))
            normalized = 0.
            if scale:
                for start in range(0, count, _BLOCK):
                    _checkpoint(cancel, None, 0, 1, 'measure floating samples')
                    values = raw.flat[positions[start:start + _BLOCK]]
                    normalized += float(np.sum(values.astype(np.float64) / scale))
            mean = scale * min(1., max(-1., normalized / count))
            with np.errstate(over='ignore'):
                total = float(np.float64(scale) * normalized)
        coords = np.unravel_index(positions, components.shape)
        z, y, x = (float(c.mean()) + start for c, start in zip(coords, origin))
        rows.append(dict(id=local_id, voxel_count=count,
                         x=x * spacing[0], y=y * spacing[1], z=z * spacing[2],
                         volume=count * voxel_volume, min_intensity=minimum,
                         max_intensity=maximum, sum_intensity=total,
                         mean_intensity=mean, unit=unit))
    return rows


def detect_surface_box(volume, bounds, low, high, *, min_voxels=1,
                       connectivity=26, labels=None, mode='new', label_id=None,
                       protect=True, spacing=(1, 1, 1), unit='px',
                       cancel=None, progress=None):
    """Detect finite inclusive raw signal, with protection BEFORE connectivity.

    Bounds are closed XYZ endpoints, data/components are ZYX, spacing is XYZ.
    This function never copies the whole source or converts it to floating point.
    Cancellation is cooperative between operations, not within an ndi call.
    """
    _checkpoint(cancel, progress, 0, 4, 'validate ROI')
    volume = _volume(volume)
    bounds = _bounds(bounds, volume.shape)
    low, high = _number(low, 'low'), _number(high, 'high')
    if low > high:
        raise ValueError('low must not exceed high')
    min_voxels = _integer(min_voxels, 'min_voxels', 1)
    connectivity = _integer(connectivity, 'connectivity', 1)
    if connectivity not in (6, 18, 26):
        raise ValueError('connectivity must be 6, 18 or 26')
    if mode not in ('new', 'current', 'delete'):
        raise ValueError('mode must be new, current or delete')
    if not isinstance(protect, (bool, np.bool_)):
        raise ValueError('protect must be boolean')
    spacing = np.asarray(spacing, dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('spacing must contain three finite positive XYZ values')
    spacing = tuple(map(float, spacing))
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError('unit must be a nonempty string')
    if labels is not None:
        labels = _labels(labels)
        if labels.shape != volume.shape:
            raise ValueError('labels must match volume shape')
    if label_id is not None:
        label_id = _integer(label_id, 'label_id', 1,
                            int(np.iinfo(labels.dtype).max) if labels is not None else 2**64-1)
    if mode == 'current' and label_id is None:
        raise ValueError('current mode requires explicit label_id')
    raw = volume[_slices(bounds)]
    mask = _threshold(raw, low, high)
    if labels is not None and protect and mode != 'delete':
        mask &= _allowed(labels[_slices(bounds)], mode, label_id)
    _checkpoint(cancel, progress, 1, 4, 'threshold and protection')
    structure = ndi.generate_binary_structure(3, {6: 1, 18: 2, 26: 3}[connectivity])
    components, count = ndi.label(mask, structure=structure, output=np.uint32)
    _checkpoint(cancel, progress, 2, 4, 'connected components')
    counts = np.bincount(components.ravel(), minlength=count + 1)
    keep = np.flatnonzero(counts >= min_voxels)
    keep = keep[keep != 0]
    lookup = np.zeros(count + 1, np.uint32)
    lookup[keep] = np.arange(1, keep.size + 1, dtype=np.uint32)
    components = lookup[components]
    _checkpoint(cancel, progress, 3, 4, 'filter components')
    rows = _rows(components, raw, bounds, spacing, unit, cancel)
    components.flags.writeable = False
    parameters = dict(shape=tuple(volume.shape), spacing=spacing, unit=unit,
                      mode=mode, label_id=label_id, protect=bool(protect), low=low,
                      high=high, min_voxels=min_voxels, connectivity=connectivity)
    result = dict(bounds=bounds, components=components, rows=rows, parameters=parameters,
                  report=dict(mode=mode, component_count=len(rows),
                              detected_voxels=sum(r['voxel_count'] for r in rows)))
    _checkpoint(cancel, progress, 4, 4, 'preview ready')
    return result


def _preview(labels, preview):
    if not isinstance(preview, Mapping) or not isinstance(preview.get('parameters'), Mapping):
        raise ValueError('preview requires bound parameters')
    p = preview['parameters']
    required = {'shape', 'spacing', 'unit', 'mode', 'label_id', 'protect',
                'low', 'high', 'min_voxels', 'connectivity'}
    if not required <= p.keys() or tuple(p['shape']) != labels.shape:
        raise ValueError('preview parameters must bind the label shape and context')
    if p['mode'] not in ('new', 'current', 'delete'):
        raise ValueError('unknown preview mode')
    bounds = _bounds(preview.get('bounds'), labels.shape)
    components = np.asarray(preview.get('components'))
    roi_shape = labels[_slices(bounds)].shape
    if components.shape != roi_shape or components.dtype != np.dtype('uint32'):
        raise ValueError('preview components must be local uint32 ZYX')
    count = len(preview.get('rows', ()))
    present = np.unique(components)
    present = present[present != 0]
    if not np.array_equal(present, np.arange(1, count + 1)):
        raise ValueError('preview component IDs must be compact and row aligned')
    if [r['id'] for r in preview['rows']] != list(range(1, count + 1)):
        raise ValueError('preview rows must follow component IDs')
    return p, bounds, components, count


def _global_indices(local, roi_shape, bounds, shape):
    z, y, x = np.unravel_index(local, roi_shape)
    return ((z + bounds[4]) * shape[1] + y + bounds[2]) * shape[2] + x + bounds[0]


def _inside_count(indices, shape, bounds):
    z, rem = np.divmod(indices, shape[1] * shape[2])
    y, x = np.divmod(rem, shape[2])
    return int(np.count_nonzero((x >= bounds[0]) & (x <= bounds[1]) &
                               (y >= bounds[2]) & (y <= bounds[3]) &
                               (z >= bounds[4]) & (z <= bounds[5])))


def prepare_surface_box_patch(labels, preview, *, first_id=None, label_id=None,
                              cancel=None, progress=None):
    """Prepare exact C-order edits without a full-volume label copy.

    Caller owns draft-version/parameter binding. Protection is checked again;
    a changed barrier on a selected voxel rejects the preview, never splits it.
    Delete scans the complete label array in bounded blocks for whole instances.
    """
    _checkpoint(cancel, progress, 0, 3, 'validate draft and preview')
    labels = _labels(labels)
    p, bounds, components, count = _preview(labels, preview)
    mode = p['mode']
    capacity = int(np.iinfo(labels.dtype).max)
    if mode == 'current':
        target = _integer(p['label_id'], 'preview label_id', 1, capacity)
        if label_id is not None and _integer(label_id, 'label_id', 1, capacity) != target:
            raise ValueError('label_id differs from preview context')
    elif mode == 'new':
        if first_id is None:
            raise ValueError('new mode requires caller-supplied first_id')
        first_id = _integer(first_id, 'first_id', 1)
        if count and first_id + count - 1 > capacity:
            raise OverflowError('new IDs exceed label dtype capacity')
    roi = labels[_slices(bounds)]
    local = np.flatnonzero(components)
    if p['protect'] and mode != 'delete':
        selected = roi.flat[local]
        allowed = _allowed(selected, mode, target if mode == 'current' else None)
        if not allowed.all():
            raise ValueError('preview protection is stale; detect again')
    _checkpoint(cancel, progress, 1, 3, 'allocate target IDs')
    if mode == 'delete':
        mapping = {i: [int(v) for v in np.unique(roi.flat[positions]) if v != 0]
                   for i, positions in enumerate(_groups(components), 1)}
        targets = sorted({v for ids in mapping.values() for v in ids})
        keys = np.array(targets, dtype=labels.dtype)
        chunks, inside = [], 0
        if keys.size:
            for start in range(0, labels.size, _BLOCK):
                _checkpoint(cancel, None, 0, 1, 'scan whole instances')
                block = labels.flat[start:min(start + _BLOCK, labels.size)]
                hits = np.flatnonzero(np.isin(block, keys, kind='sort')) + start
                chunks.append(hits)
                inside += _inside_count(hits, labels.shape, bounds)
                _checkpoint(cancel, progress, 1 + min(start + _BLOCK, labels.size) / labels.size,
                            3, 'scan whole instances')
        indices = np.concatenate(chunks) if chunks else np.empty(0, np.intp)
        before = labels.flat[indices]
        after = np.zeros(indices.size, dtype=labels.dtype)
    else:
        mapping = {i: [first_id + i - 1 if mode == 'new' else target]
                   for i in range(1, count + 1)}
        assigned = np.array([0] + [mapping[i][0] for i in range(1, count + 1)], dtype=labels.dtype)
        indices = _global_indices(local, components.shape, bounds, labels.shape)
        before, after = labels.flat[indices], assigned[components.flat[local]]
        changed = before != after
        indices, before, after = indices[changed], before[changed], after[changed]
        targets = [int(v) for v in np.unique(after)]
        inside = int(indices.size)
    _checkpoint(cancel, progress, 2, 3, 'sparse patch ready')
    report = dict(mode=mode, target_ids=targets, changed_voxels=int(indices.size),
                  inside_box_voxels=inside, outside_box_voxels=int(indices.size) - inside,
                  max_assigned_id=max(targets) if targets and mode != 'delete' else None,
                  component_mapping=mapping)
    for array in (indices, before, after):
        array.flags.writeable = False
    patch = dict(shape=labels.shape, dtype=labels.dtype, indices=indices,
                 before=before, after=after, report=report)
    _checkpoint(cancel, progress, 3, 3, 'patch ready for caller commit')
    return patch


def apply_surface_box_patch(labels, patch, *, reverse=False, inplace=False):
    """Validate every expected value before copy/write; reverse swaps CAS sides.

    ``inplace=True`` is solely for an explicitly owned caller draft. Other edits
    outside the sparse positions survive both forward and reverse application.
    """
    labels = _labels(labels)
    if not isinstance(reverse, (bool, np.bool_)) or not isinstance(inplace, (bool, np.bool_)):
        raise ValueError('reverse and inplace must be boolean')
    if not isinstance(patch, Mapping) or patch.get('shape') != labels.shape or patch.get('dtype') != labels.dtype:
        raise ValueError('patch shape and dtype must match labels')
    indices, before, after = (np.asarray(patch.get(k)) for k in ('indices', 'before', 'after'))
    if (indices.ndim != 1 or indices.dtype != np.dtype(np.intp) or
            before.shape != indices.shape or after.shape != indices.shape or
            before.dtype != labels.dtype or after.dtype != labels.dtype):
        raise ValueError('patch arrays must be aligned intp indices and label dtype values')
    if indices.size and (indices[0] < 0 or indices[-1] >= labels.size or np.any(indices[1:] <= indices[:-1])):
        raise ValueError('patch indices must be unique increasing in-range C positions')
    if labels.dtype.kind == 'i' and (np.any(before < 0) or np.any(after < 0)):
        raise ValueError('patch label values must be nonnegative')
    expected, replacement = (after, before) if reverse else (before, after)
    if not np.array_equal(labels.flat[indices], expected):
        raise ValueError('patch expected values no longer match draft')
    result = labels if inplace else labels.copy()
    result.flat[indices] = replacement
    return result
