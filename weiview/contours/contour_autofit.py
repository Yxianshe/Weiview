"""Independent CPU greedy contour fit in physical coordinates (NumPy/SciPy).

See docs/CONTOUR_AUTOFIT_CORE.md for the energy definition and limitations.
This module does not import the editor, Qt, or VTK and never edits its inputs.
"""
from collections.abc import Mapping
import math
from numbers import Real

import numpy as np
from scipy.ndimage import gaussian_filter


_DEFAULTS = dict(continuity=.2, curvature=.2, image_energy=1.,
                 reach_distance=1., iterations=60, ssc_iterations=3, gauss=1.)
_WEIGHTS = ('continuity', 'curvature', 'image_energy')
_DIAGONAL = 1 / math.sqrt(2)
_DIRECTIONS = np.array([(1, 0), (_DIAGONAL, _DIAGONAL), (0, 1),
                        (-_DIAGONAL, _DIAGONAL), (-1, 0),
                        (-_DIAGONAL, -_DIAGONAL), (0, -1),
                        (_DIAGONAL, -_DIAGONAL)], dtype=float)
_ROUND_OFF = 64 * np.finfo(float).eps
_MAX_GAUSSIAN_RADIUS = 4096


def normalize_parameters(mapping):
    """Return the seven canonical values, rejecting invalid or unknown keys.

    Reach and Gaussian sigma use physical units. Iterations is a total budget;
    SSC is the number of scales sharing it. None means all defaults.
    """
    if mapping is None:
        mapping = {}
    if not isinstance(mapping, Mapping):
        raise ValueError('Contour parameters must be a mapping.')
    unknown = set(mapping) - set(_DEFAULTS)
    if unknown:
        raise ValueError('Unknown contour parameter: ' + ', '.join(map(str, unknown)))
    values = dict(_DEFAULTS)
    values.update(mapping)
    for name, value in values.items():
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError(f'{name} must be a finite real number, not a boolean.')
        try:
            value = float(value)
        except (ValueError, OverflowError):
            raise ValueError(f'{name} must be a finite real number.') from None
        if not math.isfinite(value) or value < 0:
            raise ValueError(f'{name} must be finite and nonnegative.')
        if name in ('iterations', 'ssc_iterations'):
            if value < 1 or not value.is_integer():
                raise ValueError(f'{name} must be a positive integer.')
            values[name] = int(value)
        else:
            values[name] = value
    if values['reach_distance'] <= 0:
        raise ValueError('reach_distance must be positive.')
    if not any(values[name] > 0 for name in _WEIGHTS):
        raise ValueError('At least one contour energy weight must be positive.')
    if values['ssc_iterations'] > values['iterations']:
        raise ValueError('ssc_iterations must not exceed the total iterations.')
    return values


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise InterruptedError('Contour autofit cancelled.')


def _spacing_xy(spacing):
    try:
        entries = tuple(spacing)
    except TypeError:
        raise ValueError('spacing must contain positive finite (sx, sy).') from None
    if len(entries) != 2:
        raise ValueError('spacing must contain positive finite (sx, sy).')
    if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
           for value in entries):
        raise ValueError('spacing must contain positive finite (sx, sy).')
    values = np.asarray(entries, dtype=float)
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError('spacing must contain positive finite (sx, sy).')
    return values


def _image_and_curve(image, points):
    image = np.asarray(image)
    if (image.ndim != 2 or min(image.shape) < 2 or image.dtype.kind not in 'buif'
            or not np.isfinite(image).all()):
        raise ValueError('image must be a finite real 2D array, at least 2 by 2.')
    points = np.asarray(points)
    if (points.ndim != 2 or points.shape[1] != 2 or points.dtype.kind not in 'uif'
            or not np.isfinite(points).all()):
        raise ValueError('points must be a finite real N by 2 array of XY pixels.')
    points = points.astype(float, copy=True)
    if len(points) > 1 and np.array_equal(points[0], points[-1]):
        points = points[:-1].copy()
    if len(points) < 3 or len(np.unique(points, axis=0)) != len(points):
        raise ValueError('A single closed curve needs at least three distinct vertices.')
    if np.any(points < 0) or np.any(points > [image.shape[1] - 1, image.shape[0] - 1]):
        raise ValueError('Contour vertices must lie inside the image bounds.')
    # Translate first: the area test should not subtract large global products.
    local = points - points[0]
    following = np.roll(local, -1, axis=0)
    twice_area = np.sum(local[:, 0] * following[:, 1] - local[:, 1] * following[:, 0])
    if twice_area == 0:
        raise ValueError('The closed contour must have nonzero area.')
    return image, points


def _normalize_image(image, low, high):
    """Normalize before gradients, preserving integer contrast and finite spans."""
    if image.dtype.kind in 'bui':
        # Subtract exactly before float conversion: a uint64 offset can otherwise
        # erase contrast. Unsigned modular subtraction also handles signed spans
        # crossing zero, including int64's full range, without signed overflow.
        offset = np.uint64(int(low) % (1 << 64))
        differences = image.astype(np.uint64) - offset
        return differences.astype(float) / float(int(high) - int(low))
    work = image.astype(float, copy=True)
    low, high = float(low), float(high)
    if low < 0 < high and high > np.finfo(float).max + low:
        # high-low would overflow even though every source pixel is finite.
        scale = max(-low, high)
        work /= scale
        low, high = low / scale, high / scale
    work -= low
    work /= high - low
    return work


def _resample(points, spacing, reach):
    edges = (np.roll(points, -1, axis=0) - points) * spacing
    lengths = np.hypot(edges[:, 0], edges[:, 1])
    perimeter = float(np.sum(lengths))
    if not math.isfinite(perimeter) or perimeter <= 0:
        raise ValueError('Contour physical perimeter must be positive and finite.')
    target = min(float(np.min(spacing)), reach / 2)
    requested = max(8, math.ceil(perimeter / target))
    count = min(2048, requested)
    arc = np.concatenate(([0.], np.cumsum(lengths)))
    closed = np.vstack((points, points[0]))
    samples = np.arange(count) * (perimeter / count)
    initial = np.column_stack((np.interp(samples, arc, closed[:, 0]),
                               np.interp(samples, arc, closed[:, 1])))
    metadata = dict(applied=True, capped=requested > count,
                    requested_points=requested, target_spacing=target,
                    actual_spacing=perimeter / count)
    return initial, metadata


def _bilinear(field, points):
    x, y = points[:, 0], points[:, 1]
    x0, y0 = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
    x1 = np.minimum(x0 + 1, field.shape[1] - 1)
    y1 = np.minimum(y0 + 1, field.shape[0] - 1)
    tx, ty = x - x0, y - y0
    return ((1 - tx) * (1 - ty) * field[y0, x0]
            + tx * (1 - ty) * field[y0, x1]
            + (1 - tx) * ty * field[y1, x0] + tx * ty * field[y1, x1])


def _add_energy(total, terms, weight):
    floor, ceiling = float(np.min(terms)), float(np.max(terms))
    spread = ceiling - floor
    # A constant gradient acquires roundoff during normalization/differencing.
    # Do not amplify that noise to unit energy and cause arbitrary movement.
    if weight and spread > _ROUND_OFF * max(abs(floor), abs(ceiling)):
        total += weight * ((terms - floor) / spread)


def refine_contour(image, points, *, spacing=(1., 1.), parameters=None, cancel=None):
    """Fit one closed curve; return copied XY points and physical diagnostics.

    cancel is an optional zero-argument predicate. Cancellation raises
    InterruptedError and never returns a partial contour. The initial_points
    field is the uniform physical arclength sampling used for displacement;
    constant images instead preserve the original unclosed controls unchanged.
    """
    _check_cancel(cancel)
    values = normalize_parameters(parameters)
    spacing = _spacing_xy(spacing)
    image, controls = _image_and_curve(image, points)
    _check_cancel(cancel)
    low, high = np.min(image), np.max(image)
    stages = values['ssc_iterations']
    stage_iterations = [0] * stages
    if low == high:
        _check_cancel(cancel)
        return dict(points=controls.copy(), initial_points=controls.copy(),
                    parameters=values, iterations_completed=0,
                    stage_iterations=stage_iterations, converged=True,
                    max_displacement=0., resampling=dict(
                        applied=False, capped=False, requested_points=len(controls),
                        target_spacing=min(float(np.min(spacing)), values['reach_distance'] / 2),
                        actual_spacing=None))

    _check_cancel(cancel)
    coarsest_sigma_pixels = values['gauss'] * stages / float(np.min(spacing))
    # SciPy's default truncate=4 gives radius int(4*sigma_pixels + .5).
    if coarsest_sigma_pixels >= (_MAX_GAUSSIAN_RADIUS + .5) / 4:
        raise ValueError(
            'Physical Gauss/SSC and spacing require a pixel-kernel radius above '
            '4096. Lower Gauss or SSC, or check the spacing units.')
    normalized = _normalize_image(image, low, high)
    initial, metadata = _resample(controls, spacing, values['reach_distance'])
    work = initial.copy()
    reach = values['reach_distance']
    offsets = np.vstack((np.zeros((1, 2)), _DIRECTIONS * reach,
                         _DIRECTIONS * (reach / 2))) / spacing
    bounds = np.array([image.shape[1] - 1, image.shape[0] - 1], dtype=float)
    weights = np.array([values[name] for name in _WEIGHTS])
    weights /= np.max(weights)  # Common scaling prevents finite-weight overflow.
    budget, remainder = divmod(values['iterations'], stages)
    threshold = 1e-3 * float(np.min(spacing))
    converged = False

    for stage in range(stages):
        _check_cancel(cancel)
        # Linear physical sigma schedule: stages*gauss, ..., gauss.
        sigma = values['gauss'] * (stages - stage)
        smooth = gaussian_filter(normalized, (sigma / spacing[1], sigma / spacing[0]),
                                 mode='nearest')
        _check_cancel(cancel)
        dy, dx = np.gradient(smooth, spacing[1], spacing[0])
        edge = np.hypot(dx, dy)
        converged = False
        for _ in range(budget + (stage < remainder)):
            _check_cancel(cancel)
            edges = (work - np.roll(work, 1, axis=0)) * spacing
            mean_length = float(np.mean(np.hypot(edges[:, 0], edges[:, 1])))
            max_motion = 0.
            for index in range(len(work)):
                _check_cancel(cancel)
                center = work[index].copy()
                candidates = np.clip(center + offsets, 0, bounds)
                previous, following = work[index - 1], work[(index + 1) % len(work)]
                physical_edges = (candidates - previous) * spacing
                continuity = np.abs(mean_length - np.hypot(physical_edges[:, 0],
                                                          physical_edges[:, 1]))
                second = (previous - 2 * candidates + following) * spacing
                curvature = np.sum(second * second, axis=1)
                image_energy = -_bilinear(edge, candidates)
                total = np.zeros(len(candidates))
                for terms, weight in zip((continuity, curvature, image_energy), weights):
                    _add_energy(total, terms, weight)
                # Center is first, so exact ties retain the current position.
                chosen = candidates[int(np.argmin(total))]
                motion = (chosen - center) * spacing
                max_motion = max(max_motion, math.hypot(motion[0], motion[1]))
                work[index] = chosen
            stage_iterations[stage] += 1
            if max_motion < threshold:
                converged = True
                break
        # Even if this scale stopped, the next (finer) scale must still be tried.

    _check_cancel(cancel)
    displacement = (work - initial) * spacing
    return dict(points=work, initial_points=initial, parameters=values,
                iterations_completed=sum(stage_iterations),
                stage_iterations=stage_iterations, converged=converged,
                max_displacement=float(np.max(np.hypot(displacement[:, 0], displacement[:, 1]))),
                resampling=metadata)
