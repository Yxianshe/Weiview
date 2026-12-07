"""Qt-free physical plane cuts producing surface_box-compatible sparse patches."""

import numpy as np
from scipy import ndimage as ndi

from weiview.scene.object_ops import _integer, _labels
from weiview.surfaces.surface_box import _global_indices, _groups

__all__ = ['prepare_surface_cut']
_BLOCK = 262144


def _checkpoint(cancel, progress, done, total, message):
    if cancel is not None and cancel():
        raise InterruptedError('surface cut cancelled')
    if progress is not None:
        progress(done, total, message)
    if cancel is not None and cancel():
        raise InterruptedError('surface cut cancelled')


def _triple(values, name, positive=False):
    try:
        array = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must contain three finite XYZ values') from exc
    if (array.shape != (3,) or not np.isfinite(array).all() or
            (positive and np.any(array <= 0))):
        raise ValueError(f'{name} must contain three finite {"positive " if positive else ""}XYZ values')
    return array


def _selection(ids, capacity):
    if isinstance(ids, (str, bytes)):
        raise ValueError('ids must be a nonempty unique sequence of positive integers')
    try:
        requested = [_integer(value, 'id', 1, capacity) for value in ids]
    except TypeError as exc:
        raise ValueError('ids must be a nonempty unique sequence of positive integers') from exc
    if not requested or len(set(requested)) != len(requested):
        raise ValueError('ids must be nonempty and unique')
    return requested


def _scan(labels, source_ids, cancel, progress, total):
    """Bounded C-order scan, including global maximum and foreground count."""
    keys = np.array(source_ids, dtype=labels.dtype)
    bounds = {value: None for value in source_ids}
    maximum, foreground = 0, 0
    for start in range(0, labels.size, _BLOCK):
        _checkpoint(cancel, None, 0, total, 'scan labels')
        stop = min(labels.size, start + _BLOCK)
        block = labels.flat[start:stop]
        maximum = max(maximum, int(block.max()))
        foreground += int(np.count_nonzero(block))
        hits = np.flatnonzero(np.isin(block, keys, kind='sort'))
        if hits.size:
            values = block[hits]
            for value in np.unique(values):
                positions = hits[values == value] + start
                z, y, x = np.unravel_index(positions, labels.shape)
                lower = np.array([x.min(), y.min(), z.min()], dtype=np.intp)
                upper = np.array([x.max(), y.max(), z.max()], dtype=np.intp)
                previous = bounds[int(value)]
                if previous is not None:
                    lower = np.minimum(previous[0], lower)
                    upper = np.maximum(previous[1], upper)
                bounds[int(value)] = lower, upper
        # The scan occupies [0,1]; object work starts at 1.
        _checkpoint(cancel, progress, stop / labels.size, total, 'scan labels')
    missing = [value for value in source_ids if bounds[value] is None]
    if missing:
        raise ValueError(f'selected IDs are missing: {missing}')
    return maximum, foreground, bounds


def _positive_positions(positions, shape, lower, origin, normal, spacing, cancel):
    positive = np.empty(positions.size, dtype=bool)
    for start in range(0, positions.size, _BLOCK):
        _checkpoint(cancel, None, 0, 1, 'classify physical plane')
        stop = min(start + _BLOCK, positions.size)
        z, y, x = np.unravel_index(positions[start:stop], shape)
        distance = ((x + lower[0]) * spacing[0] - origin[0]) * normal[0]
        distance += ((y + lower[1]) * spacing[1] - origin[1]) * normal[1]
        distance += ((z + lower[2]) * spacing[2] - origin[2]) * normal[2]
        positive[start:stop] = distance >= 0
    return positive


def _piece(positions, shape, lower, spacing, source_id, side, cancel):
    # Coordinate vectors and floating arithmetic are bounded even for dense IDs.
    sums = [0., 0., 0.]
    for start in range(0, positions.size, _BLOCK):
        _checkpoint(cancel, None, 0, 1, 'measure piece')
        z, y, x = np.unravel_index(positions[start:start + _BLOCK], shape)
        for axis, coordinate in enumerate((x, y, z)):
            sums[axis] += float(np.sum(coordinate, dtype=np.float64))
    count = int(positions.size)
    center = [(sums[i] / count + int(lower[i])) * spacing[i] for i in range(3)]
    row = dict(source_id=source_id, id=source_id, side=side, voxel_count=count,
               x=float(center[0]), y=float(center[1]), z=float(center[2]),
               physical_volume=float(count * np.prod(spacing)))
    return dict(positions=positions, first=int(positions[0]), row=row)


def _object_pieces(labels, source_id, bound, origin, normal, spacing, structure, cancel):
    lower, upper = bound
    slices = tuple(slice(int(lo), int(hi) + 1) for lo, hi in zip(lower[::-1], upper[::-1]))
    mask = labels[slices] == labels.dtype.type(source_id)
    positions = np.flatnonzero(mask)
    positive = _positive_positions(positions, mask.shape, lower, origin, normal, spacing, cancel)
    positive_count = int(np.count_nonzero(positive))
    if positive_count == 0 or positive_count == positions.size:
        # No halfspace split: even disconnected source voxels keep one identity.
        pieces = [_piece(positions, mask.shape, lower, spacing, source_id,
                         1 if positive_count else -1, cancel)]
        return pieces, mask.shape, False
    pieces = []
    half = np.zeros(mask.shape, dtype=bool)
    for side in (-1, 1):
        _checkpoint(cancel, None, 0, 1, 'connect halfspace')
        half.flat[positions] = positive if side == 1 else ~positive
        components, _ = ndi.label(half, structure=structure)
        _checkpoint(cancel, None, 0, 1, 'group halfspace')
        for group in _groups(components):
            pieces.append(_piece(group, mask.shape, lower, spacing, source_id, side, cancel))
    pieces.sort(key=lambda piece: piece['first'])
    return pieces, mask.shape, True


def prepare_surface_cut(labels, ids, origin, normal, *, spacing=(1, 1, 1),
                        first_id=None, connectivity=6, cancel=None, progress=None):
    """Split selected ZYX IDs at a physical XYZ plane, preserving occupancy.

    Voxel centers are index*spacing; signed dot>=0 is the positive half.
    Split components use 6/18/26 connectivity within each half. Largest keeps
    its source ID, with first full-volume C voxel breaking ties. Other IDs
    increase in source-ID/first-voxel order. Inputs are never modified.

    Apply or reverse using ``surface_box.apply_surface_box_patch``. Cancellation
    is cooperative between bounded scans and operations; individual NumPy/SciPy
    calls are not preemptible. A disconnected ID's entire bounds can be costly.
    """
    _checkpoint(cancel, None, 0, 1, 'validate surface cut')
    labels = _labels(labels)
    capacity = int(np.iinfo(labels.dtype).max)
    requested = _selection(ids, capacity)
    source_ids = sorted(requested)
    origin = _triple(origin, 'origin')
    normal = _triple(normal, 'normal')
    spacing = _triple(spacing, 'spacing', positive=True)
    scale = float(np.max(np.abs(normal)))
    if not scale:
        raise ValueError('normal must be nonzero')
    normal = normal / scale
    normal /= np.linalg.norm(normal)
    connectivity = _integer(connectivity, 'connectivity', 1)
    if connectivity not in (6, 18, 26):
        raise ValueError('connectivity must be 6, 18 or 26')
    if first_id is not None:
        first_id = _integer(first_id, 'first_id', 1)
    if not labels.size:
        raise ValueError('selected IDs are missing from empty labels')
    total = len(source_ids) + 2
    # The first callback must share the same total as all later callbacks.
    _checkpoint(cancel, progress, 0, total, 'validate surface cut')
    maximum, foreground, bounds = _scan(labels, source_ids, cancel, progress, total)
    if first_id is not None and first_id <= maximum:
        raise ValueError('first_id must exceed the current global maximum')
    next_id = maximum + 1 if first_id is None else first_id
    allocation_start = next_id
    structure = ndi.generate_binary_structure(3, {6: 1, 18: 2, 26: 3}[connectivity])
    rows, chunks, split_ids, unchanged_ids = [], [], [], []
    bounding_voxels, largest_bounds = 0, 0
    for done, source_id in enumerate(source_ids, 1):
        _checkpoint(cancel, progress, done, total, 'cut selected ID')
        pieces, shape, split = _object_pieces(
            labels, source_id, bounds[source_id], origin, normal, spacing, structure, cancel)
        cost = int(np.prod(shape))
        bounding_voxels += cost
        largest_bounds = max(largest_bounds, cost)
        (split_ids if split else unchanged_ids).append(source_id)
        retained = min(pieces, key=lambda piece: (-piece['row']['voxel_count'], piece['first']))
        lower, upper = bounds[source_id]
        box = tuple(int(value) for pair in zip(lower, upper) for value in pair)
        for piece in pieces:
            row = piece['row']
            if split and piece is not retained:
                row['id'] = next_id
                next_id += 1
                # Only reassigned positions survive this object's working set.
                indices = _global_indices(piece['positions'], shape, box, labels.shape)
                chunks.append((indices, source_id, row['id']))
            rows.append(row)
        _checkpoint(cancel, progress, done + 1, total, 'selected ID ready')
    # A no-op remains valid when maximum==capacity; allocation is checked only
    # when needed, in exact Python integers before casting any new ID.
    if next_id > allocation_start and next_id - 1 > capacity:
        raise OverflowError('new IDs exceed label dtype capacity')
    count = sum(indices.size for indices, _, _ in chunks)
    indices = np.empty(count, dtype=np.intp)
    before = np.empty(count, dtype=labels.dtype)
    after = np.empty(count, dtype=labels.dtype)
    offset = 0
    for positions, source_id, target_id in chunks:
        _checkpoint(cancel, None, 0, total, 'assemble sparse patch')
        stop = offset + positions.size
        indices[offset:stop] = positions
        before[offset:stop] = source_id
        after[offset:stop] = target_id
        offset = stop
    if indices.size:
        order = np.argsort(indices)
        indices, before, after = indices[order], before[order], after[order]
    for array in (indices, before, after):
        array.flags.writeable = False
    new_ids = list(range(allocation_start, next_id))
    parameters = dict(origin=origin.tolist(), normal=normal.tolist(), spacing=spacing.tolist(),
                      connectivity=connectivity, tie='dot >= 0 belongs to +1',
                      retention='largest piece; ties retain first full-volume C-order voxel')
    report = dict(mode='cut', requested_ids=requested, split_ids=split_ids,
                  unchanged_ids=unchanged_ids, new_ids=new_ids, changed_voxels=int(count),
                  max_assigned_id=next_id - 1 if new_ids else None,
                  voxel_count_before=foreground, voxel_count_after=foreground, pieces=rows,
                  bounding_box_voxels=bounding_voxels, largest_bounding_box_voxels=largest_bounds)
    patch = dict(shape=labels.shape, dtype=labels.dtype, indices=indices,
                 before=before, after=after, parameters=parameters, rows=rows, report=report)
    _checkpoint(cancel, progress, total, total, 'surface cut patch ready')
    return patch
