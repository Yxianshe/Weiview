"""Qt-free label contact adapter; solid distances belong to object_relations.

Statistics use bounded voxel blocks. Distance preparation/search retain the
existing owner's boundary-voxel, plane and KDTree memory costs; see
docs/SURFACE_CONTACTS_CORE.md.
"""

from collections.abc import Mapping
from math import isfinite
from numbers import Integral, Real

import numpy as np

from weiview.colocalization import object_relations

__all__ = ["measure_surface_contacts"]

_CHUNK = 65536
_MAX_ID = 2**64 - 1
_WITNESSES = tuple(f"{side}_{axis}" for side in "ab" for axis in "xyz")
_DEFINITIONS = {
    "distance": "Minimum distance between unions of closed voxel boxes; "
                "overlap and face/edge/corner touching have distance zero; "
                "contact requires distance <= max_distance.",
    "overlap": "Intersection of source-label voxels with the union of all positive "
               "target labels; contact requires at least one shared voxel and "
               "overlap_voxels / source_voxel_count >= min_overlap_fraction; "
               "distance is not computed.",
}


def _check(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("Surface contacts cancelled")


def _real(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    try:
        value = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return value


def _validate_source(result, cancel):
    if not isinstance(result, Mapping):
        raise ValueError("source and target must be label-result mappings")
    if "labels" not in result or any(k in result for k in ("points", "radii", "edges")):
        raise ValueError("sources require labels without points, radii or edges")
    labels = np.asarray(result["labels"])
    if labels.ndim != 3 or not labels.size or labels.dtype.kind not in "ui":
        raise ValueError("labels must be a nonempty nonnegative integer ZYX array, not bool")
    rows = result.get("rows")
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows must be a list or tuple of id/x/y/z mappings")
    ids = set()
    for index, row in enumerate(rows):
        if index % _CHUNK == 0:
            _check(cancel)
        if not isinstance(row, Mapping):
            raise ValueError("rows must contain id/x/y/z mappings")
        ident = row.get("id")
        if (isinstance(ident, (bool, np.bool_)) or not isinstance(ident, Integral)
                or not 1 <= int(ident) <= _MAX_ID):
            raise ValueError("row IDs must be positive uint64 integers")
        ident = int(ident)
        if ident in ids:
            raise ValueError("row IDs must be unique")
        ids.add(ident)
        for axis in "xyz":
            _real(row.get(axis), f"row {axis}")
    return labels, ids


def _accumulate(values, counts):
    ids, sizes = np.unique(values, return_counts=True)
    for ident, size in zip(ids, sizes):
        if ident:
            # Convert each integer independently; mixed signed/unsigned inputs
            # must never pass through a common NumPy dtype (possibly float64).
            ident = int(ident)
            counts[ident] = counts.get(ident, 0) + int(size)


def _statistics(a, b, cancel):
    counts_a, counts_b, overlaps = {}, {}, {}
    # buffered external_loop bounds even contiguous and negative-stride input;
    # no common_dtype flag: each operand retains its exact integer dtype.
    with np.nditer([a, b], flags=["external_loop", "buffered"],
                   op_flags=[["readonly"], ["readonly"]], order="C",
                   buffersize=_CHUNK) as blocks:
        for aa, bb in blocks:
            _check(cancel)
            if ((aa.dtype.kind == "i" and np.any(aa < 0))
                    or (bb.dtype.kind == "i" and np.any(bb < 0))):
                raise ValueError("labels must be nonnegative")
            _accumulate(aa, counts_a)
            _accumulate(bb, counts_b)
            _accumulate(aa[bb != 0], overlaps)
    return counts_a, counts_b, overlaps


def measure_surface_contacts(source, target, spacing=(1, 1, 1), *,
                             method="distance", max_distance=1.,
                             min_overlap_fraction=0., cancel=None):
    """Return fixed-schema rows sorted by exact A ID, plus a summary.

    Labels are same-shape, nonempty 3D nonnegative integer arrays; each actual
    positive ID needs exactly one finite id/XYZ row. Empty foreground is valid.
    Spacing is physical XYZ. All inputs may be shared/strided/read-only.

    distance calls nearest_relations(mode='boundary', same=False), preserving
    its actual nearest B ID and witnesses. overlap counts all positive B labels
    together, and leaves distance/target/witnesses None. Empty B is never contact.
    A true cancel predicate raises InterruptedError without a partial result,
    including cancellation forwarded into the existing solid-distance owner.
    """
    if not isinstance(method, str) or method not in _DEFINITIONS:
        raise ValueError("method must be distance or overlap")
    if cancel is not None and not callable(cancel):
        raise ValueError("cancel must be callable or None")
    _check(cancel)
    try:
        spacing_values = tuple(spacing)
    except TypeError as exc:
        raise ValueError("spacing must contain three positive finite XYZ values") from exc
    if len(spacing_values) != 3:
        raise ValueError("spacing must contain three positive finite XYZ values")
    spacing_values = tuple(_real(v, "spacing") for v in spacing_values)
    if any(v <= 0 for v in spacing_values):
        raise ValueError("spacing must contain three positive finite XYZ values")
    max_distance = _real(max_distance, "max_distance")
    min_overlap_fraction = _real(min_overlap_fraction, "min_overlap_fraction")
    if max_distance < 0 or not 0 <= min_overlap_fraction <= 1:
        raise ValueError("max_distance must be >= 0 and min_overlap_fraction in [0, 1]")
    a, ids_a = _validate_source(source, cancel)
    b, ids_b = _validate_source(target, cancel)
    if a.shape != b.shape:
        raise ValueError("source and target must have the same ZYX grid shape")
    counts_a, counts_b, overlaps = _statistics(a, b, cancel)
    if counts_a.keys() != ids_a or counts_b.keys() != ids_b:
        raise ValueError("actual positive label IDs must exactly match row IDs")
    _check(cancel)
    nearest = {}
    if method == "distance":
        try:
            relations = object_relations.nearest_relations(
                source, target, spacing_values, mode="boundary", same=False,
                max_distance=max_distance, cancel=cancel)
        except object_relations.ObjectRelationsCancelled as exc:
            raise InterruptedError("Surface contacts cancelled") from exc
        nearest = {row["id"]: row for row in relations["rows"]}
    rows = []
    for index, ident in enumerate(sorted(ids_a)):
        if index % _CHUNK == 0:
            _check(cancel)
        count = counts_a[ident]
        overlap = overlaps.get(ident, 0)
        fraction = overlap / count
        row = dict(id=ident, voxel_count=count, overlap_voxels=overlap,
                   overlap_fraction=fraction, distance=None, target_id=None,
                   within_contact=False, **dict.fromkeys(_WITNESSES))
        if method == "distance" and nearest[ident]["target_id"] is not None:
            relation = nearest[ident]
            row.update(distance=relation["distance"], target_id=relation["target_id"],
                       within_contact=bool(relation["distance"] <= max_distance))
            row.update((key, relation[key]) for key in _WITNESSES)
        elif method == "overlap":
            row["within_contact"] = bool(overlap >= 1 and fraction >= min_overlap_fraction)
        rows.append(row)
    _check(cancel)
    return dict(rows=rows, summary=dict(
        method=method, geometry_definition=_DEFINITIONS[method],
        source_count=len(ids_a), target_count=len(ids_b),
        source_voxel_count=sum(counts_a.values()), target_voxel_count=sum(counts_b.values()),
        contact_count=sum(row["within_contact"] for row in rows)))
