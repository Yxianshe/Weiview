"""Rigid world-space camera orbit and Qt-coordinate trackball math, CPU only."""
from copy import deepcopy
import math
from numbers import Real

import numpy as np
from scipy.spatial.transform import Rotation


def _vector(value, name):
    try:
        values = np.asarray(value, dtype=object)
        if values.shape != (3,) or any(
            isinstance(v, (bool, np.bool_)) or not isinstance(v, Real) for v in values
        ):
            raise ValueError()
        result = np.asarray(values, dtype=float)
        if not np.isfinite(result).all():
            raise ValueError()
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f'{name} must contain three finite real values') from None
    return result


def _unit(vector):
    # Scaling first avoids overflow/underflow for finite nonzero vectors.
    scale = float(np.max(np.abs(vector)))
    if not math.isfinite(scale) or scale == 0:
        raise ValueError('camera direction and up must be finite and nonzero')
    scaled = vector / scale
    return scaled / np.linalg.norm(scaled)


def validate_center(value):
    """Return None (automatic focal pivot) or a finite world XYZ float tuple."""
    if value is None:
        return None
    return tuple(float(v) for v in _vector(value, 'rotation_center'))


def _pose(state):
    try:
        position, focal, up = (_vector(state[k], k) for k in ('position', 'focal', 'up'))
    except (KeyError, TypeError):
        raise ValueError('camera requires position, focal and up vectors') from None
    center = validate_center(state.get('rotation_center'))
    with np.errstate(over='ignore', invalid='ignore'):
        backward = _unit(position - focal)
    if np.linalg.norm(np.cross(_unit(up), backward)) <= 1e-12:
        raise ValueError('camera up must not be parallel to the viewing direction')
    return position, focal, up, focal if center is None else np.array(center)


def orbit_pose(state, rotvec):
    """Deep-copy state and rigidly rotate position/focal/up; rotvec is radians.

    Both points rotate about the explicit rotation_center, or about focal when
    absent/None. Original up length and its angle to the view are retained.
    Zero rotation returns an exact deepcopy after validating the input pose.
    """
    position, focal, up, center = _pose(state)
    vector = _vector(rotvec, 'rotvec')
    result = deepcopy(state)
    if not np.any(vector):
        return result
    rotation = Rotation.from_rotvec(vector)
    with np.errstate(over='ignore', invalid='ignore'):
        points = center + rotation.apply(np.array([position, focal]) - center)
        rotated_up = rotation.apply(up)
    if not np.isfinite(points).all() or not np.isfinite(rotated_up).all():
        raise ValueError('rotated camera must remain finite')
    result['position'], result['focal'] = points.tolist()
    result['up'] = rotated_up.tolist()
    return result


def _scalar(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f'{name} must be a finite real value')
    try:
        result = float(value)
    except (ValueError, OverflowError):
        raise ValueError(f'{name} must be a finite real value') from None
    if not math.isfinite(result):
        raise ValueError(f'{name} must be a finite real value')
    return result


def trackball_rotvec(state, dx, dy, width, height, motion_factor=10.):
    """Return world rotation-vector radians for Qt deltas (positive y down).

    Yaw about normalized up, then elevate about negative yaw-rotated right.
    Angles in degrees: yaw=-20*motion_factor*dx/width;
    elevation=+20*motion_factor*dy/height. Sizes use the same units as deltas.
    """
    position, focal, up, _ = _pose(state)
    dx, dy, width, height, motion_factor = (
        _scalar(value, name) for value, name in (
            (dx, 'dx'), (dy, 'dy'), (width, 'width'), (height, 'height'),
            (motion_factor, 'motion_factor'))
    )
    if width <= 0 or height <= 0 or motion_factor < 0:
        raise ValueError('viewport dimensions must be positive; motion_factor must be nonnegative')
    yaw = math.radians(-20.) * (dx / width) * motion_factor
    elevation = math.radians(20.) * (dy / height) * motion_factor
    if not math.isfinite(yaw) or not math.isfinite(elevation):
        raise ValueError('drag angles must remain finite')
    if yaw == 0 and elevation == 0:
        return np.zeros(3)
    normalized_up = _unit(up)
    right = _unit(np.cross(normalized_up, _unit(position - focal)))
    yaw_rotation = Rotation.from_rotvec(normalized_up * yaw)
    elevation_rotation = Rotation.from_rotvec(-yaw_rotation.apply(right) * elevation)
    vector = (elevation_rotation * yaw_rotation).as_rotvec()
    if not np.isfinite(vector).all():
        raise ValueError('trackball rotation must remain finite')
    return vector
