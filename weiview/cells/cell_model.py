"""Pure multicomponent cell segmentation on ZYX arrays with XYZ calibration.

See docs/CELL_MODEL_CORE.md for row fields, boundary rules and limitations.
All returned arrays and records are owned; input intensities/instances are never
modified. Imported nucleus IDs are compacted only for working reductions.
"""

from collections.abc import Mapping
from copy import deepcopy

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed

from weiview.analysis.analysis import _CONNECTIVITY, _integer, _number, _spacing, _split_mask, detect_spots, segment_surface, surface_response

__all__ = ["segment_cell_model"]


def _matching_volume(volume, shape, name):
    array = np.asarray(volume)
    if array.ndim != 3 or array.dtype.kind not in "buif" or array.shape != shape:
        raise ValueError(f"{name} must be a real numeric ZYX array matching body")
    return array


def _compact(labels):
    """Return dense working indices and sorted original IDs, including no LUT gaps."""
    ids, inverse = np.unique(labels, return_inverse=True)
    if ids.size and ids[0] == 0:
        return inverse.reshape(labels.shape).astype(np.uint32), ids[1:]
    return (inverse.reshape(labels.shape) + 1).astype(np.uint32), ids


def _filter_cells(labels, minimum):
    counts = np.bincount(labels.ravel())
    keep = np.flatnonzero(counts >= max(1, minimum))
    keep = keep[keep > 0]
    lookup = np.zeros(len(counts), dtype=np.uint32)
    lookup[keep] = np.arange(1, len(keep) + 1, dtype=np.uint32)
    return lookup[labels]


def _measure(labels, raw, spacing, ids=None):
    """Batched geometry and finite-only raw statistics on compact working labels."""
    counts = np.bincount(labels.ravel())
    indices = np.arange(1, len(counts))
    if not len(indices):
        return []
    centers = np.asarray(ndi.center_of_mass(labels > 0, labels, indices))[:, ::-1] * spacing
    voxel_volume = float(np.prod(spacing))
    if raw is not None:
        valid = np.isfinite(raw)
        finite_counts = np.bincount(labels[valid], minlength=len(counts))
        sums = np.bincount(labels.ravel(), weights=np.where(valid, raw, 0).ravel(),
                           minlength=len(counts))
        maxima = ndi.maximum(np.where(valid, raw, -np.inf), labels, np.arange(len(counts)))
    rows = []
    for i, point in zip(indices, centers):
        measured = raw is not None and finite_counts[i] > 0
        rows.append(dict(
            id=int(i if ids is None else ids[i-1]),
            x=float(point[0]), y=float(point[1]), z=float(point[2]),
            voxel_count=int(counts[i]), volume=float(counts[i] * voxel_volume),
            intensity_voxel_count=int(finite_counts[i]) if raw is not None else 0,
            mean_intensity=float(sums[i] / finite_counts[i]) if measured else None,
            max_intensity=float(maxima[i]) if measured else None,
            sum_intensity=float(sums[i]) if measured else None,
        ))
    return rows


def _cytoplasm(mask, nuclear, spacing, separation):
    if not mask.any():
        return np.zeros(mask.shape, dtype=np.uint32)
    if not nuclear.any():
        return _split_mask(mask, spacing, separation)
    components, count = ndi.label(mask, structure=_CONNECTIVITY)
    overlap = mask & (nuclear > 0)
    pairs, inverse = np.unique(np.column_stack((components[overlap], nuclear[overlap])),
                               axis=0, return_inverse=True)
    markers = np.zeros(mask.shape, dtype=np.int32)
    markers[overlap] = inverse + 1
    seeded = np.zeros(count + 1, dtype=bool)
    if len(pairs):
        seeded[pairs[:, 0]] = True
    unseeded = mask & ~seeded[components]
    extra = _split_mask(unseeded, spacing, separation)
    present = extra > 0
    markers[present] = extra[present] + len(pairs)
    distance = ndi.distance_transform_edt(np.pad(mask, 1), sampling=spacing[::-1])[1:-1, 1:-1, 1:-1]
    return watershed(-distance, markers, mask=mask, connectivity=_CONNECTIVITY)


def _membrane(response, valid, evidence, nuclear):
    empty = np.zeros(response.shape, dtype=np.uint32)
    if not evidence.any():
        return empty
    if nuclear is None or not nuclear.any():
        cavities = ndi.binary_fill_holes(evidence) & ~evidence & valid
        seeds, _ = ndi.label(cavities, structure=_CONNECTIVITY)
    else:
        seeds = nuclear
    if not seeds.any():
        return empty
    # 1 is border background. Nuclear/cavity markers win where they meet it.
    markers = np.zeros(response.shape, dtype=np.int32)
    for axis in range(3):
        for side in (0, -1):
            face = [slice(None)] * 3
            face[axis] = side
            markers[tuple(face)] = 1
    selected = (seeds > 0) & valid
    markers[selected] = seeds[selected].astype(np.int32) + 1
    labels = watershed(response, markers, mask=valid, connectivity=_CONNECTIVITY)
    return np.where(labels > 1, labels - 1, 0).astype(np.uint32)


def _associate_nuclei(nuclear, cells, rows, cell_count, voxel_volume, cell_ids):
    parents = np.zeros(len(rows) + 1, dtype=np.uint32)
    sizes = np.zeros(len(rows) + 1, dtype=np.intp)
    overlap = (nuclear > 0) & (cells > 0)
    if overlap.any():
        pairs, counts = np.unique(np.column_stack((nuclear[overlap], cells[overlap])),
                                  axis=0, return_counts=True)
        order = np.lexsort((pairs[:, 1], -counts, pairs[:, 0]))
        ranked = pairs[order]
        first = np.r_[True, ranked[1:, 0] != ranked[:-1, 0]]
        winners = ranked[first]
        parents[winners[:, 0]] = winners[:, 1]
        sizes[winners[:, 0]] = counts[order[first]]
    for i, row in enumerate(rows, 1):
        parent=int(parents[i])
        row.update(cell_id=int(cell_ids[parent-1]) if parent else 0, cell_overlap_volume=float(sizes[i] * voxel_volume))
    counts = np.bincount(parents[1:], minlength=cell_count + 1)
    overlap_counts = np.bincount(cells[nuclear > 0], minlength=cell_count + 1)
    return counts, overlap_counts


def _channel_means(raw, labels, count, eligible=None):
    if raw is None:
        return [None] * (count + 1)
    valid = np.isfinite(raw)
    if eligible is not None:
        valid &= eligible
    counts = np.bincount(labels[valid], minlength=count + 1)
    sums = np.bincount(labels[valid], weights=raw[valid], minlength=count + 1)
    return [float(total / n) if n else None for total, n in zip(sums, counts)]


def _existing_spots(result):
    if not isinstance(result, Mapping):
        raise ValueError("vesicle result must be a Spots mapping")
    points = np.asarray(result.get("points"))
    radii = np.asarray(result.get("radii"))
    rows = result.get("rows")
    if (not isinstance(rows, (list, tuple)) or points.shape != (len(rows), 3)
            or radii.shape != (len(rows),) or points.dtype.kind not in "uif"
            or radii.dtype.kind not in "uif" or not np.isfinite(points).all()
            or not np.isfinite(radii).all() or np.any(radii < 0)):
        raise ValueError("Spots require finite row-aligned Nx3 points and nonnegative N radii")
    for row, point, radius in zip(rows, points, radii):
        if not isinstance(row, Mapping):
            raise ValueError("each spot row must be a mapping")
        if any(key in row for key in ("x", "y", "z")):
            xyz = np.asarray([row.get(key, np.nan) for key in ("x", "y", "z")], dtype=float)
            if not np.allclose(xyz, point, rtol=1e-7, atol=1e-9):
                raise ValueError("spot row coordinates must match their aligned points")
        if "radius" in row and not np.isclose(row["radius"], radius, rtol=1e-7, atol=1e-9):
            raise ValueError("spot row radius must match its aligned radius")
    if 'radii_xyz' in result:
        from weiview.spots.spot_geometry import axes_for_spots
        axes_for_spots(result)
    output = deepcopy(dict(result))
    output["points"], output["radii"] = points.copy(), radii.copy()
    output["rows"] = [dict(row) for row in output["rows"]]
    return output


def _associate_spots(result, cells, nuclear, nucleus_ids, spacing, cell_count, cell_ids):
    points = np.asarray(result["points"])
    # Check floating bounds before conversion, so even huge finite points remain orphans.
    with np.errstate(over="ignore", invalid="ignore"):
        coords = np.floor(points[:, ::-1] / spacing[::-1] + .5)
    inside = np.isfinite(coords).all(axis=1) & np.all((coords >= 0) & (coords < cells.shape), axis=1)
    parents = np.zeros(len(points), dtype=np.uint32)
    nuclei = np.zeros(len(points), dtype=np.uint32)
    index = tuple(coords[inside].astype(np.intp).T)
    parents[inside] = cells[index]
    if len(nucleus_ids):
        lookup = np.r_[np.uint32(0), nucleus_ids.astype(np.uint32)]
        nuclei[inside] = lookup[nuclear[index]]
    for row, point, cell_id, nucleus_id in zip(result["rows"], points, parents, nuclei):
        row.update(x=float(point[0]), y=float(point[1]), z=float(point[2]),
                   cell_id=int(cell_ids[int(cell_id)-1]) if cell_id else 0, nucleus_id=int(nucleus_id),
                   location="nucleus" if nucleus_id else "cytoplasm" if cell_id else "outside")
    return np.bincount(parents, minlength=cell_count + 1)


def segment_cell_model(body, *, spacing=(1, 1, 1), body_mode="cytoplasm", body_labels=None,
                       body_threshold=0, body_sigma=0, body_background_sigma=0,
                       body_seed_distance=5, min_cell_voxels=20,
                       nucleus=None, nucleus_labels=None, nucleus_threshold=0,
                       nucleus_sigma=0, nucleus_background_sigma=0,
                       nucleus_split_distance=0, min_nucleus_voxels=20,
                       vesicles=()) -> dict:
    """Segment cells, optionally detect/import nuclei and multiple vesicle types.

    Thresholds are strict; lengths/XYZ coordinates are physical, volumes cubic.
    Imported body labels preserve geometry and integer IDs; only working
    reductions use compact indices. Imported nuclei replace nuclear detection;
    an optional nucleus volume still provides raw statistics. See the
    core contract document for exact fields, associations and border semantics.
    """
    spacing = _spacing(spacing)
    if body_mode not in ("cytoplasm", "membrane"):
        raise ValueError("body_mode must be cytoplasm or membrane")
    body_threshold = _number(body_threshold, "body_threshold")
    separation = _number(body_seed_distance, "body_seed_distance", positive=True)
    minimum = _integer(min_cell_voxels, "min_cell_voxels")
    nucleus_threshold = _number(nucleus_threshold, "nucleus_threshold")
    nucleus_sigma = _number(nucleus_sigma, "nucleus_sigma", 0)
    nucleus_background_sigma = _number(nucleus_background_sigma, "nucleus_background_sigma", 0)
    nucleus_split_distance = _number(nucleus_split_distance, "nucleus_split_distance", 0)
    min_nucleus_voxels = _integer(min_nucleus_voxels, "min_nucleus_voxels")
    body = np.asarray(body)
    if body_labels is None:
        response, valid = surface_response(body, body_sigma, spacing,
                                           background_sigma=body_background_sigma)
    else:
        if body.ndim!=3 or body.dtype.kind not in 'buif':raise ValueError('body must be a real numeric ZYX array')
        _number(body_sigma,'body_sigma',0);_number(body_background_sigma,'body_background_sigma',0)
        supplied_body=np.asarray(body_labels)
        if supplied_body.shape!=body.shape or supplied_body.dtype.kind not in 'ui' or (supplied_body.size and supplied_body.min()<0):
            raise ValueError('body_labels must match body and contain nonnegative integer IDs')
    raw_nucleus = None if nucleus is None else _matching_volume(nucleus, body.shape, "nucleus")
    nuclei = None
    nuclear = np.zeros(body.shape, dtype=np.uint32)
    nucleus_ids = np.empty(0, dtype=np.uint32)
    if nucleus_labels is not None:
        supplied = np.asarray(nucleus_labels)
        if (supplied.shape != body.shape or supplied.dtype.kind not in "bui"
                or (supplied.size and (supplied.min() < 0 or supplied.max() > np.iinfo(np.uint32).max))):
            raise ValueError("nucleus_labels must match body and contain nonnegative uint32 IDs")
        nuclear, nucleus_ids = _compact(supplied)
        nuclei = dict(labels=supplied.astype(np.uint32, copy=True),
                      rows=_measure(nuclear, raw_nucleus, spacing, nucleus_ids))
    elif raw_nucleus is not None:
        detected = segment_surface(raw_nucleus, nucleus_threshold, nucleus_sigma,
                                   min_nucleus_voxels, spacing,
                                   background_sigma=nucleus_background_sigma,
                                   split_distance=nucleus_split_distance)
        nuclear = detected["labels"]
        nucleus_ids = np.arange(1, len(detected["rows"]) + 1, dtype=np.uint32)
        # Surface detection already excludes nonfinite voxels and measures raw
        # values. Keep its public fields rather than repeating the reductions.
        nuclei = detected
        for row in nuclei["rows"]:
            row["intensity_voxel_count"] = row["voxel_count"]
    if body_labels is not None:
        labels,cell_ids=_compact(supplied_body)
        rows=_measure(labels,body,spacing,cell_ids)
        output_labels=supplied_body.copy()
    else:
        evidence = valid & (response > body_threshold)
        if body_mode == "cytoplasm":
            mask = ndi.binary_fill_holes(evidence) & valid if evidence.any() else evidence
            labels = _cytoplasm(mask, nuclear, spacing, separation)
        else:
            elevation = np.where(evidence, response - body_threshold, 0)
            labels = _membrane(elevation, valid, evidence, nuclear)
        labels = _filter_cells(labels, minimum)
        rows = _measure(labels, body, spacing)
        cell_ids=np.arange(1,len(rows)+1,dtype=np.uint32)
        output_labels=labels
    count = len(rows)
    voxel_volume = float(np.prod(spacing))
    nucleus_rows = [] if nuclei is None else nuclei["rows"]
    nucleus_counts, overlap_counts = _associate_nuclei(nuclear, labels, nucleus_rows, count, voxel_volume,cell_ids)
    cyto_means = (_channel_means(body, labels, count, nuclear == 0) if nucleus_rows
                  else [None,*[row['mean_intensity'] for row in rows]])
    nuclear_means = _channel_means(raw_nucleus, labels, count)
    for i,row in enumerate(rows,1):
        row.update(nuclei_count=int(nucleus_counts[i]),
                   nucleus_overlap_volume=float(overlap_counts[i] * voxel_volume),
                   cytoplasm_volume=float((row["voxel_count"] - overlap_counts[i]) * voxel_volume),
                   cytoplasm_mean_intensity=cyto_means[i], nucleus_mean_intensity=nuclear_means[i],
                   vesicle_counts={}, vesicle_count=0)
    vesicle_results = []
    names = set()
    type_counts = {}
    total_counts = np.zeros(count + 1, dtype=np.intp)
    for entry in vesicles:
        if not isinstance(entry, Mapping) or not isinstance(entry.get("name"), str) or not entry["name"].strip():
            raise ValueError("each vesicle entry requires a nonempty name")
        name = entry["name"].strip()
        if name in names:
            raise ValueError("vesicle type names must be distinct")
        names.add(name)
        if not all(key in entry for key in ("volume", "diameter", "threshold")):
            raise ValueError("vesicle entry requires volume, diameter and threshold")
        volume = _matching_volume(entry["volume"], body.shape, "vesicle volume")
        diameter = _number(entry["diameter"], "vesicle diameter", positive=True)
        threshold = None if entry["threshold"] is None else _number(entry["threshold"], "vesicle threshold")
        background_sigma = _number(entry.get("background_sigma", 0), "vesicle background_sigma", 0)
        result = (_existing_spots(entry["result"]) if entry.get("result") is not None else
                  detect_spots(volume, diameter, threshold, spacing, background_sigma=background_sigma))
        counts = _associate_spots(result, labels, nuclear, nucleus_ids, spacing, count,cell_ids)
        total_counts += counts
        type_counts[name] = len(result["rows"])
        for i,row in enumerate(rows,1):
            n = int(counts[i])
            row["vesicle_counts"][name] = n
            row["vesicle_count"] += n
        vesicle_results.append(dict(name=name, result=result))
    orphan_nuclei = int(nucleus_counts[0])
    summary = dict(body_mode=body_mode, spacing=tuple(float(v) for v in spacing),
                   cell_count=count, nucleus_count=len(nucleus_rows),
                   assigned_nucleus_count=len(nucleus_rows) - orphan_nuclei,
                   orphan_nucleus_count=orphan_nuclei,
                   vesicle_counts=type_counts, vesicle_count=int(total_counts.sum()),
                   assigned_vesicle_count=int(total_counts[1:].sum()),
                   orphan_vesicle_count=int(total_counts[0]))
    if body_labels is not None:summary['body_source']='imported_labels'
    return dict(cells=dict(labels=output_labels, rows=rows), nuclei=nuclei,
                vesicles=vesicle_results, summary=summary)
