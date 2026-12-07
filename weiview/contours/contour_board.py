"""Editable contour metadata and sparse label preparation, without Qt or VTK."""

import json
import math
from collections.abc import Mapping

import numpy as np
from skimage.draw import polygon

from weiview.contours.contour_drawing import _number, _pair
from weiview.scene.object_ops import _integer, _labels


__all__ = ['normalize_record', 'transform_points', 'smooth_points',
           'resample_points', 'visible_indices', 'prepare_patch']

_PLANES = ('XY', 'XZ', 'YZ')


def _plane(plane):
    if not isinstance(plane, str) or plane not in _PLANES:
        raise ValueError('plane must be XY, XZ or YZ')
    return plane


def _shape(shape):
    try:
        shape = tuple(shape)
    except TypeError as exc:
        raise ValueError('shape must be positive integer ZYX') from exc
    if len(shape) != 3:
        raise ValueError('shape must be positive integer ZYX')
    return tuple(_integer(size, 'shape dimension', 1) for size in shape)


def _points(points):
    try:
        values = np.asarray(points)
        if values.dtype.kind not in 'uif':
            raise ValueError('points must contain finite real coordinates')
        values = np.array(values, dtype=float, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('points must contain finite real coordinates') from exc
    if (values.ndim != 2 or values.shape[1] != 2 or len(values) == 0
            or not np.isfinite(values).all()):
        raise ValueError('points must be a nonempty finite Nx2 array')
    return values


def normalize_record(record, shape):
    """Detach one implicitly closed, odd-even polygon group and its provenance.

    In-plane coordinates are (X,Y), (X,Z) or (Y,Z); shape is always ZYX.
    Coordinates may extend outside the image. Rasterization clips them later.
    """
    shape = _shape(shape)
    if not isinstance(record, Mapping):
        raise ValueError('record must be a mapping')
    try:
        plane = _plane(record['plane'])
        axis = _PLANES.index(plane)
        index = _integer(record['slice'], 'slice', 0, shape[axis] - 1)
        target = _integer(record['label_id'], 'label_id', 1, 2**64 - 1)
        loops = []
        for loop in record['loops']:
            vertices = _points(loop)
            if len(vertices) < 3:
                raise ValueError('each closed polygon requires at least three vertices')
            loops.append(vertices.tolist())
    except (KeyError, TypeError) as exc:
        raise ValueError('record requires plane, slice, label_id and polygon loops') from exc
    if not loops:
        raise ValueError('record requires at least one polygon loop')
    result = dict(plane=plane, slice=index, label_id=target, loops=loops)
    if 'source' in record:
        source = record['source']
        if not isinstance(source, Mapping):
            raise ValueError('source must be a finite JSON mapping')
        try:
            result['source'] = json.loads(json.dumps(dict(source), allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise ValueError('source must be a finite JSON mapping') from exc
    return result


def transform_points(points, *, spacing=(1., 1.), translation=(0., 0.),
                     degrees=0., scale=1., pivot=None):
    """Rotate/scale in physical space, then translate in physical units.

    A supplied pivot is in voxel-center coordinates; the default is the
    physical centroid. Positive angles use the ordinary XY rotation matrix.
    """
    values = _points(points)
    spacing = _pair(spacing, 'spacing', positive=True)
    translation = _pair(translation, 'translation')
    degrees = _number(degrees, 'degrees')
    scale = _number(scale, 'scale', positive=True)
    if pivot is not None:
        pivot = _pair(pivot, 'pivot')
    degrees %= 360.
    if degrees == 0 and scale == 1 and translation == (0., 0.):
        return values
    angle = math.radians(degrees)
    cosine, sine = math.cos(angle), math.sin(angle)
    rotation = np.array([[cosine, -sine], [sine, cosine]])
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        physical = values * spacing
        center = physical.mean(axis=0) if pivot is None else np.asarray(pivot) * spacing
        result = (((physical - center) @ rotation.T) * scale + center + translation) / spacing
    if not np.isfinite(result).all():
        raise ValueError('transformed coordinates exceed finite range')
    return result


def smooth_points(points, *, weight=.25, iterations=1):
    """Independent simultaneous cyclic neighbor Laplacian, not a vendor model."""
    values = _points(points)
    weight = _number(weight, 'weight')
    if not 0 <= weight <= .5:
        raise ValueError('weight must be between zero and one half')
    iterations = _integer(iterations, 'iterations', 0)
    if weight == 0 or iterations == 0:
        return values
    with np.errstate(over='ignore', invalid='ignore'):
        for _ in range(iterations):
            values = ((1 - 2 * weight) * values
                      + weight * (np.roll(values, 1, axis=0) + np.roll(values, -1, axis=0)))
    if not np.isfinite(values).all():
        raise ValueError('smoothed coordinates exceed finite range')
    return values


def resample_points(points, count, *, spacing=(1., 1.)):
    """Sample a closed polyline uniformly in physical arclength, starting at P0."""
    values = _points(points)
    count = _integer(count, 'count', 3)
    spacing = _pair(spacing, 'spacing', positive=True)
    if len(values) < 3:
        raise ValueError('a closed polygon requires at least three vertices')
    with np.errstate(over='ignore', invalid='ignore'):
        delta = (np.roll(values, -1, axis=0) - values) * spacing
        lengths = np.hypot(delta[:, 0], delta[:, 1])
        keep = lengths > 0
        lengths = lengths[keep]
        cumulative = np.concatenate(([0.], np.cumsum(lengths)))
    total = cumulative[-1]
    if not np.isfinite(total) or total <= 0 or not np.isfinite(delta).all():
        raise ValueError('closed polyline must have positive finite physical length')
    vertices = values[keep]
    closed = np.concatenate((vertices, vertices[:1]), axis=0)
    distances = np.linspace(0., total, count, endpoint=False)
    result = np.column_stack([np.interp(distances, cumulative, closed[:, axis])
                              for axis in range(2)])
    result[0] = values[0]
    if not np.isfinite(result).all():
        raise ValueError('resampled coordinates exceed finite range')
    return result


def visible_indices(records, plane, index, mode):
    """Return ordered indices without inspecting or copying polygon/source data."""
    plane = _plane(plane)
    index = _integer(index, 'index', 0)
    if mode not in ('none', 'next', 'all'):
        raise ValueError('visibility mode must be none, next or all')
    if mode == 'none':
        return []
    matching = [(i, record['slice']) for i, record in enumerate(records)
                if record['plane'] == plane]
    if mode == 'all':
        return [i for i, _ in matching]
    lower = max((s for _, s in matching if s < index), default=None)
    upper = min((s for _, s in matching if s > index), default=None)
    return [i for i, s in matching if s in (lower, index, upper)]


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise InterruptedError('Contour Board preparation cancelled')


def prepare_patch(labels, records, *, protect=True, cancel=None):
    """Prepare ordered sparse edits; the caller owns atomic application and undo.

    Only slice masks, their selected positions, and pending changed positions
    are materialized. Original labels remain read-only throughout preparation.
    """
    _check_cancel(cancel)
    labels = _labels(labels)
    shape = _shape(labels.shape)
    if not isinstance(protect, (bool, np.bool_)):
        raise ValueError('protect must be boolean')
    capacity = int(np.iinfo(labels.dtype).max)
    normalized = []
    for record in records:
        _check_cancel(cancel)
        item = normalize_record(record, shape)
        if item['label_id'] > capacity:
            raise OverflowError('target label_id exceeds label dtype capacity')
        normalized.append(item)

    indices = np.empty(0, dtype=np.intp)
    after = np.empty(0, dtype=labels.dtype)
    for item in normalized:
        _check_cancel(cancel)
        plane, index, target = item['plane'], item['slice'], item['label_id']
        slice_shape = {'XY': (shape[1], shape[2]), 'XZ': (shape[0], shape[2]),
                       'YZ': (shape[0], shape[1])}[plane]
        mask = np.zeros(slice_shape, dtype=bool)
        for loop in item['loops']:
            _check_cancel(cancel)
            vertices = np.asarray(loop, dtype=float)
            rows, columns = polygon(vertices[:, 1], vertices[:, 0], shape=slice_shape)
            mask[rows, columns] ^= True
        rows, columns = np.nonzero(mask)
        if plane == 'XY':
            positions = (index * shape[1] + rows) * shape[2] + columns
        elif plane == 'XZ':
            positions = (rows * shape[1] + index) * shape[2] + columns
        else:
            positions = (rows * shape[1] + columns) * shape[2] + index
        del rows, columns, mask
        _check_cancel(cancel)
        if not positions.size:
            continue

        # Each plane's row-major mask maps to increasing unique C positions.
        # Overlay pending values before deciding protection for this record.
        current = labels.flat[positions]
        if indices.size:
            slots = np.searchsorted(indices, positions)
            overlap = slots < indices.size
            overlap[overlap] = indices[slots[overlap]] == positions[overlap]
            current[overlap] = after[slots[overlap]]
            del slots, overlap
        target = labels.dtype.type(target)
        changed = current != target
        if protect:
            changed &= (current == 0) | (current == target)
        updates = positions[changed]
        del positions, current, changed
        _check_cancel(cancel)
        if not updates.size:
            continue

        # Later allowed updates win. Removing reversions keeps storage sparse
        # in actual pending changes, rather than all previously visited voxels.
        merged = np.union1d(indices, updates)
        values = np.empty(merged.size, dtype=labels.dtype)
        values[np.searchsorted(merged, indices)] = after
        values[np.searchsorted(merged, updates)] = target
        changed = values != labels.flat[merged]
        indices, after = merged[changed], values[changed]
        del merged, values, updates, changed
        _check_cancel(cancel)

    _check_cancel(cancel)
    before = labels.flat[indices]
    report = dict(record_count=len(normalized), changed_voxels=int(indices.size),
                  target_ids=sorted({item['label_id'] for item in normalized}))
    for array in (indices, before, after):
        array.flags.writeable = False
    patch = dict(shape=shape, dtype=labels.dtype, indices=indices, before=before,
                 after=after, report=report, records=normalized)
    _check_cancel(cancel)
    return patch
