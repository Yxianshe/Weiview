"""CPU projection, gesture sampling and immutable depth-path graph operations.

Arrays are ZYX, coordinates and calibration are physical XYZ. No Qt/VTK imports.
The numerical objective lives exclusively in filament_depth.follow_depth.
"""

from operator import index

import numpy as np

from weiview.filaments.filament_depth import _AXES, _check_cancel, _quantize, _real_array, _scalar, follow_depth


def _volume(volume):
    raw = np.asarray(volume)
    if raw.ndim != 3 or not raw.size or raw.dtype.kind not in 'buif':
        raise ValueError('volume must be a nonempty real numeric ZYX array')
    return raw


def _geometry(shape, spacing, plane):
    if not isinstance(plane, str) or plane not in _AXES:
        raise ValueError('plane must be XY, XZ or YZ')
    dimensions = np.asarray(shape)
    if (dimensions.shape != (3,) or dimensions.dtype.kind not in 'iu'
            or np.any(dimensions <= 0)):
        raise ValueError('shape must contain three positive ZYX integers')
    calibration = _real_array(spacing, 'spacing')
    if (calibration.shape != (3,) or not np.isfinite(calibration).all()
            or np.any(calibration <= 0)):
        raise ValueError('spacing must contain three finite positive XYZ values')
    return tuple(map(int, dimensions)), calibration, _AXES[plane]


def _bounds(depth_bounds, size):
    if depth_bounds is None:
        return 0, size - 1
    bounds = _real_array(depth_bounds, 'depth_bounds')
    if (bounds.shape != (2,) or not np.isfinite(bounds).all()
            or np.any(bounds != np.floor(bounds)) or bounds[0] < 0
            or bounds[1] >= size or bounds[0] > bounds[1]):
        raise ValueError('depth_bounds must be inclusive in-volume integer indices')
    return tuple(map(int, bounds))


def _limit(value, name):
    try:
        result = index(value)
    except TypeError:
        raise ValueError(f'{name} must be a positive integer') from None
    if isinstance(value, (bool, np.bool_)) or result <= 0:
        raise ValueError(f'{name} must be a positive integer')
    return result


def _cancel_callback(cancel):
    if cancel is not None and not callable(cancel):
        raise ValueError('cancel must be callable or None')
    _check_cancel(cancel)


def project_volume(volume, *, plane='XY', depth_bounds=None, cancel=None):
    """Finite MIP in display row/column order (V,U), scanning <=65536 voxels.

    Integer and bool reductions retain dtype and exact raw values. Floating
    nonfinite values are omitted; columns without finite values become NaN.
    """
    raw = _volume(volume)
    _, _, (u, v, normal) = _geometry(raw.shape, (1, 1, 1), plane)
    low, high = _bounds(depth_bounds, raw.shape[2 - normal])
    _cancel_callback(cancel)
    view = raw.transpose((2 - v, 2 - u, 2 - normal))
    result = np.empty(view.shape[:2], dtype=raw.dtype)
    for row in range(0, view.shape[0], 32):
        for col in range(0, view.shape[1], 64):
            target = result[row:row + 32, col:col + 64]
            first = True
            for depth in range(low, high + 1, 32):
                _check_cancel(cancel)
                block = view[row:row + 32, col:col + 64, depth:min(depth + 32, high + 1)]
                if raw.dtype.kind in 'bui':
                    reduced = block.max(axis=2)
                else:
                    reduced = np.max(block, axis=2, where=np.isfinite(block), initial=-np.inf)
                if first:
                    target[:] = reduced
                    first = False
                else:
                    np.maximum(target, reduced, out=target)
            if raw.dtype.kind == 'f':
                target[np.isneginf(target)] = np.nan
    _check_cancel(cancel)
    return result


def _stroke_voxels(stroke, shape, spacing, axes):
    points = _real_array(stroke, 'stroke')
    if (points.ndim != 2 or points.shape[1] != 2 or not len(points)
            or not np.isfinite(points).all()):
        raise ValueError('stroke must be a nonempty Nx2 array of finite physical positions')
    projected_spacing = spacing[list(axes[:2])]
    with np.errstate(over='ignore'):
        extent = (np.asarray(shape[::-1])[list(axes[:2])] - 1) * projected_spacing
    if np.any(points < 0) or np.any(points > extent):
        raise ValueError("stroke is outside the volume's voxel-center extent")
    return points, _quantize(points, projected_spacing)


def resample_stroke(stroke, *, plane='XY', spacing=(1, 1, 1), shape,
                    max_samples=20000):
    """Digital linear interpolation between event voxels, retaining loops.

    The dominant axis advances exactly one voxel per step. The other coordinate
    is rounded half up using integer arithmetic. Check total count before any
    interpolated-sample allocation; never truncate or decimate a gesture.
    """
    shape, spacing, axes = _geometry(shape, spacing, plane)
    limit = _limit(max_samples, 'max_samples')
    _, voxels = _stroke_voxels(stroke, shape, spacing, axes)
    keep = np.r_[True, np.any(voxels[1:] != voxels[:-1], axis=1)]
    voxels = voxels[keep]
    steps = np.max(np.abs(np.diff(voxels, axis=0)), axis=1)
    count = 1 + sum(map(int, steps))
    if count > limit:
        raise ValueError(f'max_samples exceeded: {count} samples require a larger budget ({limit})')
    sampled = np.empty((count, 2), dtype=np.float64)
    sampled[0] = voxels[0]
    position = 1
    for first, last, length in zip(voxels[:-1], voxels[1:], steps):
        length = int(length)
        # Python ints avoid overflow in the rational DDA numerator.
        for step in range(1, length + 1):
            for axis in range(2):
                numerator = int(first[axis]) * length + step * (int(last[axis]) - int(first[axis]))
                sampled[position, axis] = (2 * numerator + length) // (2 * length)
            position += 1
    sampled *= spacing[list(axes[:2])]
    return sampled


def _json(value):
    """Owned JSON data, for bounded operation records rather than array caches."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {key: _json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(item) for item in value]
    return value


def _contexts(graph):
    meta = graph.get('filament_meta', {})
    yield meta
    if isinstance(meta.get('source'), dict):
        yield meta['source']
    last = meta.get('last_depth_path', {})
    yield last
    if isinstance(last.get('source'), dict):
        yield last['source']


def _calibration(graph, shape, spacing, source=None):
    contexts = list(_contexts(graph))
    if source is not None:
        if not isinstance(source, dict):
            raise ValueError('source must be a metadata dict')
        contexts.append(source)
    for context in contexts:
        if 'shape' in context and list(context['shape']) != list(shape):
            raise ValueError('graph/source shape conflicts with volume')
        if 'spacing' in context and not np.array_equal(context['spacing'], spacing):
            raise ValueError('graph/source spacing conflicts with calibration')
        if source is not None:
            for key in ('frame', 'channel', 'unit', 'source'):
                if key in source and key in context:
                    # filament_meta.source can itself be the provenance dict;
                    # the actual dataset identifier is inside that dict.
                    if key == 'source' and (context[key] is None or isinstance(context[key], dict)):
                        continue
                    if _json(context[key]) != _json(source[key]):
                        raise ValueError(f'graph source {key} conflicts with declared source')


def _binding(graph, node_id, endpoint, shape, spacing, axes, name):
    if node_id is None:
        return None
    node_id = _limit(node_id, name + '_id')
    found = np.flatnonzero(np.asarray(graph['node_ids']) == node_id)
    if len(found) != 1:
        raise ValueError(f'unknown node ID: {node_id}')
    position = int(found[0])
    point = _real_array(graph['points'][position], name + ' node')
    if (point.shape != (3,) or not np.isfinite(point).all() or np.any(point < 0)
            or np.any(point > (np.asarray(shape[::-1]) - 1) * spacing)):
        raise ValueError(f'{name} node is outside the volume voxel-center extent')
    if not np.array_equal(_quantize(point[list(axes[:2])], spacing[list(axes[:2])]),
                          _quantize(endpoint, spacing[list(axes[:2])])):
        raise ValueError(f'{name} node projection must match the stroke endpoint voxel')
    return dict(node_id=node_id, point=point.tolist(), radius=float(graph['radii'][position]))


def solve_stroke(graph, volume, stroke, *, plane='XY', spacing=(1, 1, 1),
                 start_id=None, end_id=None, start_depth=None, depth_bounds=None,
                 max_depth_step=2, intensity_weight=8, smoothness=1, threshold=None,
                 max_states=10000000, max_samples=20000, cancel=None):
    """Resample and solve, binding only explicitly named, matching endpoints."""
    raw = _volume(volume)
    shape, spacing, axes = _geometry(raw.shape, spacing, plane)
    _cancel_callback(cancel)
    states = _limit(max_states, 'max_states')
    samples = _limit(max_samples, 'max_samples')
    bounds = _bounds(depth_bounds, shape[2 - axes[2]])
    _calibration(graph, shape, spacing)
    sampled = resample_stroke(stroke, plane=plane, spacing=spacing, shape=shape,
                              max_samples=samples)
    if len(sampled) < 2:
        raise ValueError('stroke requires at least two resampled projected positions')
    required = len(sampled) * (bounds[1] - bounds[0] + 1)
    if required > states:
        raise ValueError(f'max_states exceeded: {required} states require a larger budget ({states})')
    bindings = dict(start=_binding(graph, start_id, sampled[0], shape, spacing, axes, 'start'),
                    end=_binding(graph, end_id, sampled[-1], shape, spacing, axes, 'end'))
    end_depth = None
    if bindings['start'] is not None:
        bound_depth = bindings['start']['point'][axes[2]]
        if start_depth is not None:
            supplied = _scalar(start_depth, 'start_depth')
            if supplied != bound_depth:
                raise ValueError('start_depth conflicts with explicitly bound start node')
        start_depth = bound_depth
    if bindings['end'] is not None:
        end_depth = bindings['end']['point'][axes[2]]
    result = follow_depth(raw, sampled, plane=plane, spacing=spacing,
                          start_depth=start_depth, end_depth=end_depth,
                          depth_bounds=bounds, max_depth_step=max_depth_step,
                          intensity_weight=intensity_weight, smoothness=smoothness,
                          threshold=threshold, cancel=cancel)
    for key, position in (('start', 0), ('end', -1)):
        if bindings[key] is not None:
            result['points'][position] = bindings[key]['point']
    parameters = _json(dict(plane=plane, spacing=spacing, start_id=start_id, end_id=end_id,
                           start_depth=start_depth, end_depth=end_depth, depth_bounds=bounds,
                           max_depth_step=max_depth_step, intensity_weight=intensity_weight,
                           smoothness=smoothness, threshold=threshold,
                           max_states=states, max_samples=samples))
    _check_cancel(cancel)
    return dict(points=result['points'], depths=result['depths'], plane=plane, cost=result['cost'],
                stroke=_real_array(stroke, 'stroke').copy(), sampled_stroke=sampled,
                parameters=parameters, bindings=bindings, shape=shape, spacing=tuple(spacing))


def append_depth_path(graph, bundle, *, radius=1, edge_type=0, spacing=(1, 1, 1),
                      volume=None, source=None, cancel=None):
    """Validate preview bindings, delegate graph append, record one operation.

    No graph or bundle object is mutated, even when canceled after graph rebuild.
    Existing append_path owns extension propagation and stable ID allocation.
    """
    from weiview.filaments.filament_graph import append_path

    shape, spacing, axes = _geometry(bundle['shape'], spacing, bundle['plane'])
    if not np.array_equal(bundle['spacing'], spacing):
        raise ValueError('bundle spacing conflicts with append calibration')
    if volume is not None and _volume(volume).shape != shape:
        raise ValueError('bundle shape conflicts with volume')
    if source is None:
        # An optional argument must not erase an already known source when the
        # bounded last-operation record replaces its predecessor.
        known = graph.get('filament_meta', {})
        source = known.get('last_depth_path', {}).get('source')
        if source is None and isinstance(known.get('source'), dict):
            source = known['source']
    _calibration(graph, shape, spacing, source)
    _cancel_callback(cancel)
    points = _real_array(bundle['points'], 'points')
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 2
            or not np.isfinite(points).all()):
        raise ValueError('bundle points must be finite Nx3 with at least two points')
    ids = {}
    for key, position in (('start', 0), ('end', -1)):
        expected = bundle['bindings'][key]
        ids[key] = None if expected is None else expected['node_id']
        if expected is not None:
            current = _binding(graph, expected['node_id'], points[position, list(axes[:2])],
                               shape, spacing, axes, key)
            if current != expected or not np.array_equal(points[position], expected['point']):
                raise ValueError(f'{key} node binding changed since solve')
    # Preserve revisits and loops, remove only consecutive zero-length segments.
    keep = np.r_[True, np.any(points[1:] != points[:-1], axis=1)]
    path = points[keep]
    if len(path) < 2:
        raise ValueError('depth path requires at least two distinct consecutive points')
    _check_cancel(cancel)
    result = append_path(graph, path, start_id=ids['start'], end_id=ids['end'],
                         radius=radius, edge_type=edge_type, spacing=spacing, volume=volume)
    _check_cancel(cancel)
    record = _json(bundle)
    record.update(source=_json(source), radius=float(radius), edge_type=int(edge_type),
                  node_ids=result['node_ids'][len(graph['node_ids']):].tolist(),
                  edge_ids=result['edge_ids'][len(graph['edge_ids']):].tolist())
    result['filament_meta']['last_depth_path'] = record
    _check_cancel(cancel)
    return result
