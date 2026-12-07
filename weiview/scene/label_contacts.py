"""Pure NumPy overlap and shared voxel-face measurements on ZYX labels.

Spacing follows the application's XYZ convention. See docs/LABEL_CONTACTS.md.
"""
import math

import numpy as np


__all__ = ["label_contacts", "LabelContactsCancelled"]
_CHUNK_VOXELS = 65536
_PAIR_DTYPE = np.dtype([("a", np.uint64), ("b", np.uint64)])


class LabelContactsCancelled(RuntimeError):
    """Cooperative cancellation; no partial result or source mutation."""


def _check(cancel):
    if cancel is not None and cancel():
        raise LabelContactsCancelled("Label contacts cancelled")


def _chunks(*arrays):
    """Bounded C-order buffers, including transposes and negative strides."""
    with np.nditer(arrays, flags=["external_loop", "buffered", "zerosize_ok"],
                   op_flags=[["readonly"] for _ in arrays], order="C",
                   buffersize=_CHUNK_VOXELS) as iterator:
        yield from iterator


def _physical_scales(spacing):
    try:
        values = np.asarray(spacing)
        if values.shape != (3,) or values.dtype.kind not in "iuf":
            raise ValueError
        sx, sy, sz = (float(value) for value in values)
        volume = sx * sy * sz
        areas = (sx * sy, sx * sz, sy * sz)  # normals: Z, Y, X
        if not all(math.isfinite(v) and v > 0
                   for v in (sx, sy, sz, volume, *areas)):
            raise ValueError
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("spacing must contain three finite positive XYZ values "
                         "with representable volume and face areas") from exc
    return volume, areas


def _add_pairs(totals, a, b, valid, slot, same, cancel):
    """Aggregate only observed pairs; never encode IDs by multiplication."""
    size = int(np.count_nonzero(valid))
    if not size:
        return
    pairs = np.empty(size, dtype=_PAIR_DTYPE)
    # Assign separately: stacking int64/uint64 could silently promote to float64.
    pairs["a"], pairs["b"] = a[valid], b[valid]
    if same:
        low = np.minimum(pairs["a"], pairs["b"])
        pairs["b"] = np.maximum(pairs["a"], pairs["b"])
        pairs["a"] = low
    unique, counts = np.unique(pairs, return_counts=True)
    for index, (pair, count) in enumerate(zip(unique, counts)):
        if index % 4096 == 0:
            _check(cancel)
        key = (int(pair["a"]), int(pair["b"]))
        if key not in totals:
            totals[key] = [0, 0, 0, 0]  # overlap, Z faces, Y faces, X faces
        totals[key][slot] += int(count)


def label_contacts(labels_a, labels_b, spacing=(1, 1, 1), *, same=False, cancel=None):
    """Return sorted overlap/contact rows for nonnegative integer ZYX arrays.

    ``spacing`` is (x, y, z). ``same=True`` requires voxelwise equal labels,
    skips equal IDs, and counts an unordered pair's faces once. Otherwise
    IDs remain directed from A to B, even when numerically equal.

    Invalid inputs raise ValueError. A true ``cancel()`` raises
    LabelContactsCancelled; exceptions from the callback propagate unchanged.
    Neither source is written. Working arrays are bounded chunks; the pair
    dictionary and returned rows grow with the number of observed pairs.
    """
    _check(cancel)
    a, b = np.asarray(labels_a), np.asarray(labels_b)
    if a.ndim != 3 or b.ndim != 3:
        raise ValueError("labels must be three-dimensional ZYX arrays")
    if a.shape != b.shape:
        raise ValueError("labels must have the same shape")
    if a.dtype.kind not in "iu" or b.dtype.kind not in "iu":
        raise ValueError("labels must have nonnegative integer dtypes")
    volume, areas = _physical_scales(spacing)
    totals = {}

    # Validate all voxels even when background-only or same=True. Doing this
    # in the overlap pass avoids an additional full-volume allocation/scan.
    for av, bv in _chunks(a, b):
        _check(cancel)
        if ((av.dtype.kind == "i" and np.any(av < 0))
                or (bv.dtype.kind == "i" and np.any(bv < 0))):
            raise ValueError("labels must be nonnegative")
        if same:
            # NumPy's mixed signed/unsigned comparison can round via float64.
            if not np.array_equal(av.astype(np.uint64, copy=False),
                                  bv.astype(np.uint64, copy=False)):
                raise ValueError("same=True requires voxelwise equal label volumes")
        else:
            _add_pairs(totals, av, bv, (av != 0) & (bv != 0), 0, False, cancel)

    for axis in range(3):
        _check(cancel)
        low, high = [slice(None)] * 3, [slice(None)] * 3
        low[axis], high[axis] = slice(None, -1), slice(1, None)
        # Each geometric grid face is visited once. Cross-source measurements
        # test both A-low/B-high and A-high/B-low across that face.
        for av, aw, bv, bw in _chunks(a[tuple(low)], a[tuple(high)],
                                      b[tuple(low)], b[tuple(high)]):
            _check(cancel)
            boundary = (av != aw) & (bv != bw)
            _add_pairs(totals, av, bw, boundary & (av != 0) & (bw != 0),
                       axis + 1, same, cancel)
            if not same:
                _add_pairs(totals, aw, bv, boundary & (aw != 0) & (bv != 0),
                           axis + 1, False, cancel)

    _check(cancel)
    rows = []
    for index, ((id_a, id_b), counts) in enumerate(sorted(totals.items())):
        if index % 4096 == 0:
            _check(cancel)
        overlap, z_faces, y_faces, x_faces = counts
        rows.append(dict(id_a=id_a, id_b=id_b, overlap_voxels=overlap,
                         overlap_volume=float(overlap * volume),
                         shared_face_area=float(z_faces * areas[0]
                                                + y_faces * areas[1]
                                                + x_faces * areas[2])))
    _check(cancel)
    return rows
