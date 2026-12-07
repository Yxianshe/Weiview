"""Detached directional-light handle math, without Qt, VTK, data access or IO."""
from copy import deepcopy
from math import asin, atan2, degrees

import numpy as np
from scipy.spatial.transform import Rotation

from weiview.scene.external_transform import arcball, scale_factor
from weiview.rendering.orbit_core import _pose, _scalar, _unit, _vector
from weiview.scene.scene_lights import light_direction, normalize_lights


def _basis(value):
    value = np.asarray(value, dtype=float)
    if value.shape != (3, 3) or not np.isfinite(value).all():
        raise ValueError('camera basis must be a finite 3 by 3 matrix')
    return value


def _settings(spec):
    """Validate canonical fields while retaining detached caller metadata."""
    normalized = normalize_lights([spec])[0]
    result = deepcopy(dict(spec))
    result.update(normalized)
    return result


def camera_basis(pose):
    """Return orthonormal world right/up/back columns for an orbit camera pose."""
    position, focal, up, _ = _pose(pose)
    back = _unit(position - focal)
    right = _unit(np.cross(_unit(up), back))
    orthogonal_up = _unit(np.cross(back, right))
    return np.column_stack((right, orthogonal_up, back))


def world_direction(spec, basis):
    """Return a detached unit direction, transforming camera-space lights only."""
    basis = _basis(basis)
    direction = np.asarray(light_direction(spec))
    if spec.get('space', 'camera') == 'camera':
        direction = basis @ direction
    return _unit(direction)


def direction_settings(spec, world, basis):
    """Return normalized detached settings with only light-space angles edited."""
    result = _settings(spec)
    basis = _basis(basis)
    direction = _unit(_vector(world, 'world direction'))
    if result['space'] == 'camera':
        direction = _unit(basis.T @ direction)
    result['azimuth'] = degrees(atan2(direction[0], direction[2]))
    result['elevation'] = degrees(asin(float(np.clip(direction[1], -1., 1.))))
    return result


def handle_geometry(spec, center, radius, basis):
    """Return display-only center/cone/direction/intensity-base/step/cylinder XYZ."""
    value = normalize_lights([spec])[0]
    center = _vector(center, 'handle center')
    radius = _scalar(radius, 'handle radius')
    if radius <= 0:
        raise ValueError('handle radius must be positive')
    basis = _basis(basis)
    direction = world_direction(value, basis)
    axis = basis[:, 1] if abs(direction @ basis[:, 2]) > .97 else direction
    cone = center + direction * radius
    base = cone + axis * (.2 * radius)
    step = axis * (.08 * radius)
    cylinder = base + step * value['intensity']
    if not np.isfinite([cone, base, step, cylinder]).all():
        raise ValueError('handle geometry must remain finite')
    return dict(center=center, cone=cone, direction=direction,
                intensity_base=base, intensity_step=step, cylinder=cylinder)


def rotate_light(spec, start, end, screen_center, screen_radius, basis):
    """Rotate a press-snapshot light with shared Qt-logical-pixel arcball math.

    Validate even an identity gesture, then preserve the exact original metadata
    for zero rotation, including absent defaults and original value types.
    """
    result = _settings(spec)
    basis = _basis(basis)
    radius = _scalar(screen_radius, 'screen radius')
    if radius <= 0:
        raise ValueError('screen radius must be positive')
    axis, angle = arcball(start, end, screen_center, radius, basis)
    if angle == 0:
        return deepcopy(spec)
    direction = Rotation.from_rotvec(axis * angle).apply(world_direction(result, basis))
    return direction_settings(result, direction, basis)


def intensity_light(spec, target_xy, base_world, step_world, projection, size):
    """Solve and clamp intensity along base + intensity * step in projection.

    The adapter subtracts its captured cylinder press offset from target_xy.
    This shared world-parameter solve supports parallel and perspective views.
    """
    result = _settings(spec)
    base = _vector(base_world, 'intensity base')
    step = _vector(step_world, 'intensity step')
    factor = scale_factor(base + step, base, target_xy, projection, size)
    result['intensity'] = float(np.clip(factor, 0., 5.))
    return result
