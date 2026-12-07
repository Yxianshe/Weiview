"""Orthogonal drawing-plane geometry using metadata and shared camera math only."""

import numpy as np

from weiview.scene.external_transform import project, unproject


_AXES = {"XY": (0, 1, 2), "XZ": (0, 2, 1), "YZ": (1, 2, 0)}
_ROUND_OFF = 32 * np.finfo(np.float64).eps


def _integer(value, name, minimum=0):
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer)) or value < minimum):
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def _finite_array(value, name):
    try:
        raw = np.asarray(value, dtype=object)
        if any(isinstance(v, (bool, np.bool_, str, bytes, complex, np.complexfloating))
               for v in raw.flat):
            raise ValueError()
        result = np.asarray(raw, dtype=np.float64)
        if not np.isfinite(result).all():
            raise ValueError()
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must contain finite real numbers.") from None
    return result


def _vector(value, length, name, positive=False):
    result = _finite_array(value, name)
    if result.shape != (length,) or (positive and np.any(result <= 0)):
        raise ValueError(f"{name} must have {length} {'positive ' if positive else ''}values.")
    return result


def _metadata(spacing_xyz, plane, index):
    spacing = _vector(spacing_xyz, 3, "spacing_xyz", positive=True)
    if not isinstance(plane, str) or plane not in _AXES:
        raise ValueError("plane must be XY, XZ, or YZ.")
    return spacing, _AXES[plane], _integer(index, "index")


def plane_frame(shape_zyx, spacing_xyz, plane, index):
    """Return physical outer-edge quad, winding normal, center, and axis metadata.

    Quad order is origin / +U / opposite / +V. Thus XY, XZ, YZ normals
    are +Z, -Y, +X respectively; normal_axis is the unsigned XYZ axis index.
    """
    spacing, (u_axis, v_axis, normal_axis), index = _metadata(spacing_xyz, plane, index)
    try:
        shape = tuple(shape_zyx)
    except TypeError:
        raise ValueError("shape_zyx must contain three positive integers.") from None
    if len(shape) != 3:
        raise ValueError("shape_zyx must contain three positive integers.")
    shape_xyz = tuple(_integer(value, "shape_zyx", minimum=1) for value in shape[::-1])
    if index >= shape_xyz[normal_axis]:
        raise ValueError("index is outside the selected slice axis.")
    width, height = shape_xyz[u_axis], shape_xyz[v_axis]
    corners = world_points([[-.5, -.5], [width - .5, -.5],
                            [width - .5, height - .5], [-.5, height - .5]],
                           spacing, plane, index)
    basis = np.eye(3, dtype=np.float64)
    return dict(corners=corners, normal=np.cross(basis[u_axis], basis[v_axis]),
                center=corners[0] / 2 + corners[2] / 2,
                axes=(u_axis, v_axis), normal_axis=normal_axis, shape=(height, width))


def world_points(points_uv, spacing_xyz, plane, index):
    """Map floating pixel-center UV coordinates to physical XYZ, without clipping.

    Points outside the image and empty (0, 2) arrays are valid. No shape,
    source image, labels, or IDs are read or modified.
    """
    spacing, (u_axis, v_axis, normal_axis), index = _metadata(spacing_xyz, plane, index)
    points = _finite_array(points_uv, "points_uv")
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("points_uv must be an N x 2 array.")
    result = np.empty((len(points), 3), dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        result[:, u_axis] = points[:, 0] * spacing[u_axis]
        result[:, v_axis] = points[:, 1] * spacing[v_axis]
        result[:, normal_axis] = index * spacing[normal_axis]
    if not np.isfinite(result).all():
        raise ValueError("Physical coordinates must be finite.")
    return result


def hit_plane(position_xy, matrix4x4, size_wh, shape_zyx, spacing_xyz, plane, index):
    """Return floating (u, v) at a visible quad hit, otherwise None.

    Camera coordinates are QtDIP, Y down, and NDC depth -1..1, exactly as
    external_transform.project/unproject. Invalid metadata/cameras raise ValueError.
    """
    frame = plane_frame(shape_zyx, spacing_xyz, plane, index)
    spacing = _vector(spacing_xyz, 3, "spacing_xyz", positive=True)
    position = _vector(position_xy, 2, "position_xy")
    size = _vector(size_wh, 2, "size_wh", positive=True)
    matrix = _finite_array(matrix4x4, "matrix4x4")
    if matrix.shape != (4, 4):
        raise ValueError("matrix4x4 must have shape (4, 4).")
    try:
        near, far = unproject(np.array([position, position]), np.array([-1., 1.]), matrix, size)
    except np.linalg.LinAlgError:
        raise ValueError("matrix4x4 must be invertible.") from None
    direction = far - near
    normal_axis = frame["normal_axis"]
    denominator = direction[normal_axis]
    if abs(denominator) <= 1e-12 * np.hypot.reduce(direction):
        return None
    fraction = (frame["center"][normal_axis] - near[normal_axis]) / denominator
    if not np.isfinite(fraction) or fraction < -_ROUND_OFF or fraction > 1 + _ROUND_OFF:
        return None
    point = near + np.clip(fraction, 0., 1.) * direction
    point[normal_axis] = frame["center"][normal_axis]
    _, depth, visible = project(point[None, :], matrix, size)
    # Shared project uses nonfinite depth for points whose clip_w is not positive.
    # Admit roundoff at the inclusive near/far endpoints only.
    if not visible[0] and (not np.isfinite(depth[0]) or abs(depth[0]) > 1 + _ROUND_OFF):
        return None
    axes = list(frame["axes"])
    uv = point[axes] / spacing[axes]
    upper = np.array(frame["shape"][::-1], dtype=np.float64) - .5
    tolerance = _ROUND_OFF * np.maximum(1., upper)
    if np.any(uv < -.5 - tolerance) or np.any(uv > upper + tolerance):
        return None
    return tuple(float(value) for value in np.clip(uv, -.5, upper))


def drag_index(start_index, delta_xy, projected_axis_xy, count, height):
    """Clamp floor(start + steps + .5); face-on upward drags advance slices.

    projected_axis_xy is the QtDIP displacement for one positive index step,
    not the possibly negative quad-winding normal.
    """
    count = _integer(count, "count", minimum=1)
    start = _integer(start_index, "start_index")
    if start >= count:
        raise ValueError("start_index is outside count.")
    delta = _vector(delta_xy, 2, "delta_xy")
    axis = _vector(projected_axis_xy, 2, "projected_axis_xy")
    viewport_height = _finite_array(height, "height")
    if viewport_height.shape != () or viewport_height <= 0:
        raise ValueError("height must be a positive finite scalar.")
    square = float(axis @ axis)
    if square <= 1e-12:
        steps = -float(delta[1]) * count / float(viewport_height)
    else:
        steps = float(delta @ axis) / square
    return int(np.floor(np.clip(start + steps, 0, count - 1) + .5))
