"""GUI-independent soma segmentation and immutable graph association.

Volumes are ZYX, spacing and physical points XYZ. See FILAMENT_SOMA_CORE.md
for threshold, voxel membership, peak separation and association conventions.
"""

from copy import deepcopy
from numbers import Integral

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.segmentation import watershed

__all__ = ["detect_somas", "attach_somas", "clear_somas", "delete_somas"]

_CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)
_SOMA_KEYS = ("soma_labels", "soma_points", "soma_radii", "soma_ids", "somas")
_QUERY_CHUNK = 16384


def _spacing(spacing):
    value = np.asarray(spacing, dtype=np.float64)
    if value.shape != (3,) or not np.isfinite(value).all() or np.any(value <= 0):
        raise ValueError("spacing must contain three finite positive XYZ values")
    return value


def _number(value, name, minimum=0, positive=False):
    value = float(value)
    if not np.isfinite(value) or (minimum is not None and value < minimum) or (positive and value <= 0):
        raise ValueError(f"invalid {name}")
    return value


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("soma detection canceled")


def _readonly(result):
    for value in result.values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    return result


def _snapshot(mapping):
    """Share immutable arrays, own writable external arrays and containers."""
    return {key: (value if not value.flags.writeable else value.copy())
            if isinstance(value, np.ndarray) else deepcopy(value)
            for key, value in mapping.items()}


def _split(mask, spacing, separation, cancel):
    components, _ = ndi.label(mask, structure=_CONNECTIVITY)
    _check_cancel(cancel)
    if not mask.any():
        return components
    distance = ndi.distance_transform_edt(np.pad(mask, 1), sampling=spacing[::-1])[1:-1, 1:-1, 1:-1]
    maxima = mask & (distance == ndi.maximum_filter(distance, size=3))
    plateaus, count = ndi.label(maxima, structure=_CONNECTIVITY)
    # First voxel in C/ZYX order represents each connected maximum plateau.
    flat = np.flatnonzero(maxima)
    first = np.full(count + 1, mask.size, dtype=np.intp)
    np.minimum.at(first, plateaus.ravel()[flat], flat)
    coords = np.column_stack(np.unravel_index(first[1:], mask.shape))
    points = coords[:, ::-1] * spacing
    tree = cKDTree(points)
    groups = components[tuple(coords.T)]
    order = np.argsort(-distance[tuple(coords.T)], kind="stable")
    suppressed = np.zeros(len(coords), dtype=bool)
    selected = []
    for step, i in enumerate(order):
        if step % 1024 == 0:
            _check_cancel(cancel)
        if suppressed[i]:
            continue
        selected.append(i)
        neighbors = np.asarray(tree.query_ball_point(points[i], separation), dtype=np.intp)
        close = np.linalg.norm(points[neighbors] - points[i], axis=1) < separation
        suppressed[neighbors[close & (groups[neighbors] == groups[i])]] = True
    markers = np.zeros(mask.shape, dtype=np.int32)
    markers[tuple(coords[selected].T)] = np.arange(1, len(selected) + 1)
    _check_cancel(cancel)
    return watershed(-distance, markers, mask=mask, connectivity=_CONNECTIVITY)


def _measure(labels, raw, spacing, min_voxels, min_diameter):
    counts = np.bincount(labels.ravel())
    volumes = counts * float(np.prod(spacing))
    radii = np.cbrt(volumes * (3 / (4 * np.pi)))
    keep = np.flatnonzero((counts >= min_voxels) & (2 * radii >= min_diameter))
    keep = keep[keep != 0]
    lookup = np.zeros(len(counts), dtype=np.uint32)
    lookup[keep] = np.arange(1, len(keep) + 1, dtype=np.uint32)
    labels = lookup[labels]
    ids = np.arange(1, len(keep) + 1, dtype=np.int64)
    if not len(keep):
        return dict(soma_labels=labels, soma_points=np.empty((0, 3), dtype=np.float64),
                    soma_radii=np.empty(0, dtype=np.float64), soma_ids=ids, somas=[])
    # Foreground reductions, never a separate full-volume scan for each soma.
    flat = np.flatnonzero(labels)
    members = labels.ravel()[flat]
    samples = raw.ravel()[flat].astype(np.float64, copy=False)
    sums = np.bincount(members, weights=samples, minlength=len(keep) + 1)[1:]
    minima = np.full(len(keep) + 1, np.inf)
    maxima = np.full(len(keep) + 1, -np.inf)
    np.minimum.at(minima, members, samples)
    np.maximum.at(maxima, members, samples)
    coordinates = np.unravel_index(flat, labels.shape)
    points = np.column_stack([
        np.bincount(members, weights=axis, minlength=len(keep) + 1)[1:] / counts[keep]
        for axis in coordinates[::-1]]) * spacing
    rows = [dict(id=int(i), x=float(p[0]), y=float(p[1]), z=float(p[2]),
                 radius=float(r), equivalent_diameter=float(2 * r),
                 voxel_count=int(n), volume=float(v), mean_intensity=float(total / n),
                 min_intensity=float(lo), max_intensity=float(hi), sum_intensity=float(total))
            for i, p, r, n, v, total, lo, hi in
            zip(ids, points, radii[keep], counts[keep], volumes[keep], sums, minima[1:], maxima[1:])]
    return dict(soma_labels=labels, soma_points=points, soma_radii=radii[keep],
                soma_ids=ids, somas=rows)


def detect_somas(volume, threshold, *, spacing=(1, 1, 1), expected_diameter=10,
                 min_diameter=0, min_voxels=1, smoothing=0, split=True, cancel=None):
    """Detect bodies; return read-only arrays, raw statistics and ``soma_meta``.

    Smoothing is a physical Gaussian sigma; zero disables it. Expected diameter
    controls only watershed peak separation (diameter/2), never measured size.
    Cancellation is a callable checked between numerical stages.
    """
    raw = np.asarray(volume)
    if raw.ndim != 3 or raw.dtype.kind not in "buif" or any(n == 0 for n in raw.shape):
        raise ValueError("volume must be a nonempty real numeric ZYX array")
    spacing = _spacing(spacing)
    threshold = _number(threshold, "threshold", minimum=None)
    expected_diameter = _number(expected_diameter, "expected_diameter", positive=True)
    min_diameter = _number(min_diameter, "min_diameter")
    smoothing = _number(smoothing, "smoothing")
    if isinstance(min_voxels, (bool, np.bool_)) or not isinstance(min_voxels, Integral) or min_voxels < 1:
        raise ValueError("min_voxels must be an integer >= 1")
    if cancel is not None and not callable(cancel):
        raise ValueError("cancel must be callable or None")
    _check_cancel(cancel)
    valid = np.isfinite(raw)
    if smoothing:
        response = np.array(raw, dtype=np.float64, copy=True)
        response[~valid] = 0
        ndi.gaussian_filter(response, smoothing / spacing[::-1], output=response)
    else:
        response = raw
    mask = valid & (response > threshold)
    _check_cancel(cancel)
    labels = (_split(mask, spacing, expected_diameter / 2, cancel) if split else
              ndi.label(mask, structure=_CONNECTIVITY)[0])
    _check_cancel(cancel)
    result = _measure(labels, raw, spacing, int(min_voxels), min_diameter)
    result["soma_meta"] = dict(
        method="physical_edt_watershed" if split else "connected_components",
        threshold=threshold, spacing=spacing.tolist(), expected_diameter=expected_diameter,
        min_diameter=min_diameter, min_voxels=int(min_voxels), smoothing=smoothing,
        split=bool(split), connectivity=26, peak_separation=expected_diameter / 2 if split else 0,
        smoothing_boundary="reflect", nonfinite="excluded_zero_before_smoothing",
        radius_method="equivalent_volume", intensity_source="raw")
    _check_cancel(cancel)
    return _readonly(result)


def _extension(somas):
    """Own the optional extension and check the geometry needed for association."""
    extension = _snapshot({key: somas[key] for key in _SOMA_KEYS})
    labels = np.asarray(extension["soma_labels"])
    ids = np.asarray(extension["soma_ids"])
    if labels.ndim != 3 or any(n == 0 for n in labels.shape) or labels.dtype.kind not in "iu":
        raise ValueError("soma_labels must be a nonempty integer ZYX array")
    if labels.min() < 0 or int(labels.max()) > np.iinfo(np.uint32).max:
        raise ValueError("soma_labels must fit uint32")
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or (ids.size and
            (np.any(ids <= 0) or int(ids.max()) > np.iinfo(np.int64).max)) or len(np.unique(ids)) != len(ids):
        raise ValueError("soma_ids must be unique positive int64 IDs")
    present = np.unique(labels)
    if not np.array_equal(np.sort(ids), present[present != 0]):
        raise ValueError("soma_ids must match positive soma_labels")
    points = np.asarray(extension["soma_points"], dtype=np.float64)
    radii = np.asarray(extension["soma_radii"], dtype=np.float64)
    if points.shape != (len(ids), 3) or not np.isfinite(points).all():
        raise ValueError("soma_points must be finite Sx3 physical XYZ")
    if radii.shape != (len(ids),) or not np.isfinite(radii).all() or np.any(radii < 0):
        raise ValueError("soma_radii must be finite nonnegative S values")
    rows=extension['somas']
    if len(rows)!=len(ids) or sorted(row['id'] for row in rows)!=sorted(ids.tolist()):
        raise ValueError("somas rows must have unique matching soma IDs")
    by_id={row['id']:row for row in rows}
    extension['somas']=[by_id[int(identity)] for identity in ids]
    extension.update(soma_labels=labels.astype(np.uint32, copy=False), soma_points=points,
                     soma_radii=radii, soma_ids=ids.astype(np.int64, copy=False))
    return extension


def _associate(points, labels, spacing, max_distance):
    assigned = np.zeros(len(points), dtype=np.int64)
    if not len(points):
        return assigned
    upper = np.asarray(labels.shape[::-1]) - 1
    coordinates = points / spacing
    tolerance = 8 * np.finfo(float).eps * np.maximum(1, np.maximum(np.abs(coordinates), upper))
    inside = ((coordinates >= -tolerance) & (coordinates <= upper + tolerance)).all(axis=1)
    indices = np.flatnonzero(inside)
    voxels = np.floor(np.clip(coordinates[inside], 0, upper) + 0.5).astype(np.intp)
    assigned[indices] = labels[tuple(voxels[:, ::-1].T)]
    pending = indices[assigned[indices] == 0]
    if not max_distance or not len(pending):
        return assigned
    flat = np.flatnonzero(labels)
    if not len(flat):
        return assigned
    foreground = np.column_stack(np.unravel_index(flat, labels.shape))[:, ::-1] * spacing
    foreground_ids = labels.ravel()[flat]
    tree = cKDTree(foreground)
    for start in range(0, len(pending), _QUERY_CHUNK):
        nodes = pending[start:start + _QUERY_CHUNK]
        queries = points[nodes]
        distance, nearest = tree.query(queries, k=2)
        allowed = distance[:, 0] <= max_distance
        chosen = foreground_ids[nearest[:, 0]].astype(np.int64)
        # A k=2 query detects multi-label ties without querying a ball for every
        # node. Resolve all equal-distance centers, including >2-way ties.
        tied = np.flatnonzero(allowed & (distance[:, 0] == distance[:, 1]))
        for i in tied:
            candidates = np.asarray(tree.query_ball_point(
                queries[i], np.nextafter(distance[i, 0], np.inf)), dtype=np.intp)
            exact = np.linalg.norm(foreground[candidates] - queries[i], axis=1)
            chosen[i] = foreground_ids[candidates[exact == exact.min()]].min()
        assigned[nodes[allowed]] = chosen[allowed]
    return assigned


def attach_somas(graph, somas, *, spacing=(1, 1, 1), max_distance=0, source=None):
    """Return a new graph with cached geometry and freshly associated nodes.

    ``somas`` accepts detection output or a whole graph. Existing soma metadata,
    including editor cache parameters, survives reassociation. No edges change.
    """
    spacing = _spacing(spacing)
    max_distance = _number(max_distance, "max_distance")
    extension = _extension(somas)
    result = _snapshot({key: value for key, value in graph.items()
                        if key not in (*_SOMA_KEYS, "node_soma_ids", "soma_meta")})
    result.update(extension)
    meta = deepcopy(graph.get("filament_meta", {}).get("soma", {}))
    meta.pop('custom_labels',None)  # New detections must not inherit old equal-numbered IDs.
    meta.update(deepcopy(somas.get("soma_meta", {})))
    meta.update(deepcopy(somas.get("filament_meta", {}).get("soma", {})))
    meta.update(spacing=spacing.tolist(), max_distance=max_distance,
                association="nearest_foreground_voxel_center", inside_distance=0,
                tie_break="smallest_soma_id", outside_volume="unassigned")
    if source is not None:
        meta["source"] = deepcopy(source)
    from weiview.filaments.filament_annotations import prune_custom_labels
    result.setdefault("filament_meta", {})["soma"] = prune_custom_labels(meta,extension['soma_ids'])
    assigned = _associate(np.asarray(result["points"]), extension["soma_labels"], spacing, max_distance)
    result["node_soma_ids"] = assigned
    ids, counts = np.unique(assigned[assigned > 0], return_counts=True)
    count_by_id = dict(zip(ids.tolist(), counts.tolist()))
    for row in result["somas"]:
        row["associated_node_count"] = count_by_id.get(row["id"], 0)
    return _readonly(result)


def delete_somas(graph, ids):
    """Remove selected bodies and ownership without reassociation or graph edits.

    Survivors keep their stable IDs, statistics, metadata and node assignments.
    Validate the whole selection before creating a new immutable snapshot.
    """
    selected = set()
    for value in ids:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
            raise ValueError("soma selection IDs must be exact integers")
        selected.add(int(value))
    existing = {int(value) for value in graph.get("soma_ids", ())}
    if not selected <= existing:
        raise ValueError("unknown soma selection IDs")
    if not selected:
        return graph
    if selected == existing:
        return clear_somas(graph)
    extension = _extension(graph)
    selected_ids = np.array(sorted(selected), dtype=np.int64)
    keep = ~np.isin(extension["soma_ids"], selected_ids)
    result = _snapshot({key: value for key, value in graph.items()
                        if key not in (*_SOMA_KEYS, "node_soma_ids")})
    labels = extension["soma_labels"].copy()
    labels[np.isin(labels, selected_ids)] = 0
    result["soma_labels"] = labels
    for key in ("soma_ids", "soma_points", "soma_radii"):
        result[key] = extension[key][keep]
    result["somas"] = [row for row in extension["somas"] if int(row["id"]) not in selected]
    if "node_soma_ids" in graph:
        assigned = graph["node_soma_ids"].copy()
        assigned[np.isin(assigned, selected_ids)] = 0
        result["node_soma_ids"] = assigned
    from weiview.filaments.filament_annotations import prune_custom_labels
    if 'soma' in result.get('filament_meta',{}):result['filament_meta']['soma']=prune_custom_labels(result['filament_meta']['soma'],result['soma_ids'])
    return _readonly(result)


def clear_somas(graph):
    """Return a new graph without soma geometry or metadata (undo uses graph)."""
    result = _snapshot({key: value for key, value in graph.items()
                        if key not in (*_SOMA_KEYS, "node_soma_ids", "soma_meta")})
    result.get("filament_meta", {}).pop("soma", None)
    return _readonly(result)
