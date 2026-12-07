"""Qt-free spot membership in unions of closed label voxel boxes.

Points and spacing are XYZ; labels are ZYX. Radius plays no part. See
docs/SPOT_LABEL_MEMBERSHIP.md for boundary and resource guarantees.
"""

from itertools import product
from math import frexp, isfinite, ldexp, prod
from numbers import Integral, Real

import numpy as np

__all__ = ["split_spots_by_labels"]

_LABEL_BLOCK = 65536
_POINT_BLOCK = 4096
_U64_MAX = (1 << 64) - 1
_GEOMETRY = (
    "Physical XYZ spot centers in unions of CLOSED label voxel boxes; "
    "ZYX voxel (z,y,x) has XYZ bounds (index - 0.5)*spacing to "
    "(index + 0.5)*spacing, inclusive. Shared faces, edges and corners "
    "allow multiple label memberships. Spot radius is ignored. "
    "Assigned zero-length witnesses denote containment, not nearest distance."
)


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("Spot label membership cancelled")


def _positive_product(values):
    """Avoid intermediate overflow for anisotropic but valid voxel volumes."""
    parts = [frexp(value) for value in values]
    try:
        value = ldexp(prod(part[0] for part in parts), sum(part[1] for part in parts))
    except OverflowError as exc:
        raise ValueError("physical voxel volume must be finite and positive") from exc
    if not isfinite(value) or value <= 0:
        raise ValueError("physical voxel volume must be finite and positive")
    return value


def _geometry(spacing, shape):
    try:
        values = tuple(spacing)
    except TypeError as exc:
        raise ValueError("spacing must contain three finite positive XYZ numbers") from exc
    if len(values) != 3 or any(isinstance(v, (bool, np.bool_)) or
                               not isinstance(v, Real) for v in values):
        raise ValueError("spacing must contain three finite positive XYZ numbers")
    try:
        values = tuple(float(v) for v in values)
    except (OverflowError, ValueError) as exc:
        raise ValueError("spacing must be representable finite positive XYZ numbers") from exc
    if any(not isfinite(v) or v <= 0 or v * 0.5 <= 0 for v in values):
        raise ValueError("spacing and physical half extents must be finite and positive")
    voxel_volume = _positive_product(values)
    for length, step in zip(shape[::-1], values):
        if length and (not isfinite(length * step) or length * step <= 0):
            raise ValueError("physical label array extents must be finite and positive")
    return np.asarray(values), voxel_volume


def _spot_ids(spot_ids, count, cancel):
    if isinstance(spot_ids, (str, bytes)):
        raise ValueError("spot_ids must be positive unique integers <= uint64max")
    try:
        iterator = iter(spot_ids)
    except TypeError as exc:
        raise ValueError("spot_ids must be positive unique integers <= uint64max") from exc
    result, seen = [], set()
    for index, value in enumerate(iterator):
        if index and index % _POINT_BLOCK == 0:
            _check_cancel(cancel)
        if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
                or not 0 < int(value) <= _U64_MAX or int(value) in seen):
            raise ValueError("spot_ids must be positive unique integers <= uint64max")
        result.append(int(value))
        seen.add(int(value))
        if len(result) > count:
            raise ValueError("spot_ids must align with points")
    if len(result) != count:
        raise ValueError("spot_ids must align with points")
    return result


def _label_counts(labels, voxel_volume, cancel):
    counts = {}
    for start in range(0, labels.size, _LABEL_BLOCK):
        _check_cancel(cancel)
        # flat slicing copies at most one block even for reversed memmaps.
        block = labels.flat[start:start + _LABEL_BLOCK]
        if labels.dtype.kind == "i" and np.any(block < 0):
            raise ValueError("labels must be nonnegative")
        values, amounts = np.unique(block, return_counts=True)
        for value, amount in zip(values, amounts):
            key = int(value)
            if key:
                counts[key] = counts.get(key, 0) + int(amount)
    for amount in counts.values():
        volume = amount * voxel_volume
        if not isfinite(volume) or volume <= 0:
            raise ValueError("physical label volumes must be finite and positive")
    return counts


def _memberships(points, labels, spacing):
    memberships = [set() for _ in range(len(points))]
    if not labels.size:
        return memberships
    dimensions = np.asarray(labels.shape[::-1], dtype=np.intp)
    lower = -0.5 * spacing
    upper = (dimensions - 0.5) * spacing
    # Reject far-away finite points before division, avoiding quotient overflow.
    selected = np.flatnonzero(np.all((points >= lower) & (points <= upper), axis=1))
    if not selected.size:
        return memberships
    physical = points[selected]
    base = np.floor(physical / spacing).astype(np.intp)
    for offset in product((0, 1), repeat=3):
        candidates = base + offset
        valid = np.all((candidates >= 0) & (candidates < dimensions), axis=1)
        indices = np.flatnonzero(valid)
        xyz = candidates[indices]
        physical_match = np.all((physical[indices] >= (xyz - 0.5) * spacing) &
                                (physical[indices] <= (xyz + 0.5) * spacing), axis=1)
        indices, xyz = indices[physical_match], xyz[physical_match]
        values = labels[xyz[:, 2], xyz[:, 1], xyz[:, 0]]
        for point_index, value in zip(selected[indices], values):
            if value:
                memberships[int(point_index)].add(int(value))
    return memberships


def split_spots_by_labels(points, spot_ids, labels, spacing=(1, 1, 1), *, cancel=None):
    """Return rows, groups and summary under the fixed closed-box contract.

    Invalid inputs or nonfinite derived statistics raise ValueError.
    A true cancel callback raises InterruptedError at block boundaries.
    Inputs are never changed.
    """
    if cancel is not None and not callable(cancel):
        raise ValueError("cancel must be callable or None")
    _check_cancel(cancel)
    try:
        points = np.asarray(points)
        labels = np.asarray(labels)
    except (TypeError, ValueError) as exc:
        raise ValueError("points and labels must be numeric arrays") from exc
    if points.ndim != 2 or points.shape[1] != 3 or points.dtype.kind not in "uif":
        raise ValueError("points must be finite real Nx3 XYZ coordinates")
    if labels.ndim != 3 or labels.dtype.kind not in "ui":
        raise ValueError("labels must be a nonnegative integer 3D ZYX array (not bool)")
    spacing, voxel_volume = _geometry(spacing, labels.shape)
    ids = _spot_ids(spot_ids, len(points), cancel)
    counts = _label_counts(labels, voxel_volume, cancel)
    spot_counts = dict.fromkeys(counts, 0)
    rows = []
    assignments = assigned = multiple = 0
    for start in range(0, len(points), _POINT_BLOCK):
        _check_cancel(cancel)
        block = points[start:start + _POINT_BLOCK]
        if not np.all(np.isfinite(block)):
            raise ValueError("points must be finite real Nx3 XYZ coordinates")
        found = _memberships(block, labels, spacing)
        for offset, targets in enumerate(found):
            point_index = start + offset
            size = len(targets)
            assignments += size
            assigned += bool(size)
            multiple += size > 1
            coordinates = block[offset].tolist() if size else [None, None, None]
            for target in sorted(targets) if size else [None]:
                rows.append(dict(id=ids[point_index], point_index=point_index,
                    target_id=target, membership_count=size, within_distance=bool(size),
                    distance=0 if size else None,
                    a_x=coordinates[0], a_y=coordinates[1], a_z=coordinates[2],
                    b_x=coordinates[0], b_y=coordinates[1], b_z=coordinates[2]))
                if target is not None:
                    spot_counts[target] += 1
    groups = []
    for index, key in enumerate(sorted(counts)):
        if index % _POINT_BLOCK == 0:
            _check_cancel(cancel)
        volume = counts[key] * voxel_volume
        density = spot_counts[key] / volume
        if not isfinite(density):
            raise ValueError("derived label density must be finite")
        groups.append(dict(id_b=key, spot_count=spot_counts[key], voxel_count=counts[key],
                           volume=volume, density=density))
    _check_cancel(cancel)
    return dict(rows=rows, groups=groups, summary=dict(source_count=len(points),
        target_count=len(counts), assignment_count=assignments, assigned_count=assigned,
        unassigned_count=len(points) - assigned, multiple_assignment_count=multiple,
        geometry_definition=_GEOMETRY))
