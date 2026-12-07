"""CPU-only physical multiscale seeds and immutable graph cloud editing.

Volume axes are ZYX; spacing, points and radii are physical XYZ quantities.
See docs/FILAMENT_SEEDS_CORE.md for numerical and snapshot conventions.
"""
from copy import deepcopy
from numbers import Integral

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

__all__ = ["detect_seeds", "attach_seeds", "add_seed", "remove_seeds",
           "label_seeds", "clear_seeds", "seed_rows"]

FEATURE_NAMES = ("raw_intensity", "response", "diameter", "local_mean",
                 "local_std", "gradient_magnitude")
SEED_KEYS = ("seed_points", "seed_radii", "seed_ids", "seed_scores", "seed_manual",
             "seed_labels", "seed_predictions", "seed_features")
_DTYPES = (np.float64, np.float64, np.int64, np.float64, np.bool_, np.uint8,
           np.float64, np.float64)
_ID_MAX = np.iinfo(np.int64).max


def _number(value, name, *, minimum=None, positive=False):
    value = float(value)
    if (not np.isfinite(value) or (minimum is not None and value < minimum)
            or (positive and value <= 0)):
        raise ValueError(f"{name} must be finite and in its valid range")
    return value


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _spacing(value):
    value = np.asarray(value, dtype=np.float64)
    if value.shape != (3,) or not np.isfinite(value).all() or np.any(value <= 0):
        raise ValueError("spacing must contain three finite positive XYZ values")
    return value


def _volume(value):
    value = np.asarray(value)
    if value.ndim != 3 or value.dtype.kind not in "buif" or any(n == 0 for n in value.shape):
        raise ValueError("volume must be a nonempty real numeric ZYX array")
    return value


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("seed detection canceled")


def _stable(value):
    """Read-only views on writable owners still need an owned snapshot."""
    base = value
    while isinstance(base, np.ndarray):
        if base.flags.writeable:
            return False
        base = base.base
    return not isinstance(base, (bytearray, memoryview))


def _freeze(value):
    # Byte-backed arrays cannot be made writable again with setflags.
    value = np.ascontiguousarray(value)
    return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)


def _snapshot(mapping):
    return {key: (value if _stable(value) else _freeze(value))
            if isinstance(value, np.ndarray) else deepcopy(value)
            for key, value in mapping.items()}


def _empty(meta=None):
    shapes = ((0, 3), (0,), (0,), (0,), (0,), (0,), (0,), (0, 6))
    result = {key: _freeze(np.empty(shape, dtype=dtype))
              for key, shape, dtype in zip(SEED_KEYS, shapes, _DTYPES)}
    result["seed_meta"] = dict(feature_names=list(FEATURE_NAMES), next_seed_id=1)
    if meta is not None:
        result["seed_meta"].update(deepcopy(meta))
    return result


def _local_features(raw, index, spacing, radius, response):
    """Sample finite Gaussian moments/derivatives on one bounded support only."""
    kernels, derivatives, indices = [], [], []
    for center, size, step in zip(index, raw.shape, spacing[::-1]):
        sigma = radius / step
        if not np.isfinite(sigma) or sigma <= 0:
            raise ValueError("local physical sigma must remain finite and positive")
        half = int(4*sigma + .5)
        offset = np.arange(-half, half + 1, dtype=np.float64)
        weight = np.exp(-.5*(offset/sigma)**2)
        weight /= weight.sum()
        kernels.append(weight)
        derivatives.append(weight*(offset/sigma)/radius)
        # Half-sample symmetric (scipy 'reflect') boundary, including singleton axes.
        reflected = (int(center) + offset.astype(np.intp)) % (2*size)
        indices.append(np.where(reflected < size, reflected, 2*size-1-reflected))
    patch = np.asarray(raw[np.ix_(*indices)], dtype=np.float64)
    patch = np.where(np.isfinite(patch), patch, 0.)

    def weighted(values, weights):
        return float(np.einsum("i,j,k,ijk->", *weights, values, optimize=True))

    with np.errstate(over="ignore", invalid="ignore"):
        mean = weighted(patch, kernels)
        std = np.sqrt(max(0., weighted((patch-mean)**2, kernels)))
        gradient = []
        for axis in range(3):
            weights = kernels.copy()
            weights[axis] = derivatives[axis]
            gradient.append(weighted(patch, weights))
        features = np.array([float(raw[tuple(index)]), response, 2*radius,
                             mean, std, np.linalg.norm(gradient)], dtype=np.float64)
    if not np.isfinite(features).all():
        raise ValueError("seed features must be finite; input magnitude or scale overflow")
    return features


def _negative_log(data, sigma, spacing, cancel):
    voxel_sigma = sigma / spacing[::-1]
    if not np.isfinite(voxel_sigma).all() or np.any(voxel_sigma <= 0):
        raise ValueError("detection sigma must remain finite and positive")
    response = np.zeros(data.shape, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        kernels=[];derivatives=[]
        for scale in voxel_sigma:
            radius=int(4*scale+.5);offset=np.arange(-radius,radius+1,dtype=np.float64)
            squared=(offset/scale)**2;gaussian=np.exp(-.5*squared);gaussian/=gaussian.sum()
            # The truncated analytic second derivative has nonzero sum,
            # especially below one voxel. Remove its Gaussian DC component.
            second=(squared-1)*gaussian;second-=second.sum()*gaussian
            second[radius]-=second.sum()
            kernels.append(gaussian);derivatives.append(second)
        for axis in range(3):
            _check_cancel(cancel)
            derivative=data
            for dimension in range(3):
                derivative=ndi.correlate1d(derivative,derivatives[dimension] if dimension==axis else kernels[dimension],axis=dimension,mode='reflect')
            response-=derivative
    if not np.isfinite(response).all():
        raise ValueError("LoG response must be finite; input magnitude or scale overflow")
    floor=8*np.finfo(np.float64).eps*max(abs(float(data.min())),abs(float(data.max())))
    response[(response>=-floor)&(response<=floor)]=0
    return response


def detect_seeds(volume, *, spacing=(1, 1, 1), diameters=(1,), threshold=0,
                 response_threshold=0, min_distance=None, max_candidates=100000,
                 first_id=1, cancel=None):
    """Return eight read-only extension arrays plus ``seed_meta`` in one dict.

    Stream physical scale-normalized negative LoG; cancel raises InterruptedError.
    Thresholds use raw input units, strict >. Nonfinite input is zero-filled for
    filtering and excluded from candidate centers. No input array is modified.
    """
    raw, spacing = _volume(volume), _spacing(spacing)
    diameters = np.asarray(diameters, dtype=np.float64)
    if (diameters.ndim != 1 or not diameters.size or not np.isfinite(diameters).all()
            or np.any(diameters <= 0)):
        raise ValueError("diameters must be a nonempty sequence of finite positive values")
    diameters = np.unique(diameters)  # Ascending; smaller diameter wins exact scale ties.
    threshold = _number(threshold, "threshold")
    response_threshold = _number(response_threshold, "response_threshold")
    min_distance = (_number(min_distance, "min_distance", minimum=0)
                    if min_distance is not None else float(diameters[0]/2))
    max_candidates = _integer(max_candidates, "max_candidates")
    first_id = _integer(first_id, "first_id")
    if cancel is not None and not callable(cancel):
        raise ValueError("cancel must be callable or None")
    _check_cancel(cancel)
    valid = np.isfinite(raw)
    data = np.array(raw, dtype=np.float64, copy=True)
    data[~valid] = 0
    best = np.full(raw.shape, -np.inf, dtype=np.float64)
    best_diameter = np.zeros(raw.shape, dtype=np.float64)
    sigmas = diameters/(2*np.sqrt(3))
    for diameter, sigma in zip(diameters, sigmas):
        response = _negative_log(data, sigma, spacing, cancel)
        better = response > best
        best[better] = response[better]
        best_diameter[better] = diameter
        del response, better
        _check_cancel(cancel)
    # Spatial maxima of the scale envelope. No scale stack is retained.
    maxima = (valid & (raw > threshold) & (best > response_threshold)
              & (best == ndi.maximum_filter(best, size=3, mode="reflect")))
    _check_cancel(cancel)
    plateaus, count = ndi.label(maxima, structure=np.ones((3, 3, 3), dtype=bool))
    if count > max_candidates:
        raise ValueError(f"seed candidate cap exceeded: {count} > {max_candidates}")
    first = np.full(count+1, raw.size, dtype=np.intp)
    flat = np.flatnonzero(maxima)
    np.minimum.at(first, plateaus.ravel()[flat], flat)
    flat = first[1:]
    indices = np.column_stack(np.unravel_index(flat, raw.shape))
    points = indices[:, ::-1] * spacing
    if not np.isfinite(points).all():
        raise ValueError("physical seed points must be finite")
    scores = best.ravel()[flat]
    radii = best_diameter.ravel()[flat]/2
    order = np.argsort(-scores, kind="stable")  # C-order breaks response ties.
    suppressed = np.zeros(count, dtype=bool)
    selected = []
    tree = cKDTree(points) if count and min_distance else None
    for step, i in enumerate(order):
        if step % 256 == 0:
            _check_cancel(cancel)
        if suppressed[i]:
            continue
        selected.append(i)
        if tree is not None:
            neighbors = np.asarray(tree.query_ball_point(points[i], min_distance), dtype=np.intp)
            close = np.linalg.norm(points[neighbors]-points[i], axis=1) < min_distance
            suppressed[neighbors[close]] = True
    selected = np.asarray(selected, dtype=np.intp)
    count = len(selected)
    if count and first_id + count - 1 > _ID_MAX:
        raise ValueError("stable seed ID capacity exhausted")
    features = np.empty((count, 6), dtype=np.float64)
    for row, i in enumerate(selected):
        if row % 64 == 0:
            _check_cancel(cancel)
        features[row] = _local_features(raw, indices[i], spacing, radii[i], scores[i])
    meta = dict(feature_names=list(FEATURE_NAMES), next_seed_id=first_id+count,
                spacing=spacing.tolist(), shape=list(raw.shape),
                method="physical_scale_normalized_negative_log",
                diameters=diameters.tolist(), sigmas=sigmas.tolist(),
                threshold=threshold, response_threshold=response_threshold,
                min_distance=min_distance, max_candidates=max_candidates,
                border="reflect", truncate=4., nonfinite="zero_filter_excluded_center",
                derivative_dc="zero_sum_gaussian_corrected",response_roundoff_floor="8_float64_eps_times_max_abs_input",
                feature_sigma="candidate_radius",
                stages=["negative_log_per_scale", "best_response_and_diameter",
                        "strict_raw_and_response_gate", "26_neighbor_maxima",
                        "c_order_plateaus", "physical_euclidean_nms", "local_features"])
    result = dict(zip(SEED_KEYS, (points[selected], radii[selected],
                  np.arange(count, dtype=np.int64)+first_id if count else np.empty(0, np.int64),
                  scores[selected], np.zeros(count, bool), np.zeros(count, np.uint8),
                  np.full(count, -1.), features)))
    _check_cancel(cancel)
    result = {key: _freeze(value) for key, value in result.items()}
    result["seed_meta"] = meta
    return result


def _extension(seeds):
    if any(key not in seeds for key in SEED_KEYS):
        raise ValueError("seed cloud must contain all eight extension arrays")
    points = np.asarray(seeds["seed_points"])
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("seed_points must be a finite Kx3 physical XYZ array")
    count = len(points)
    shapes = ((count, 3), (count,), (count,), (count,), (count,), (count,),
              (count,), (count, 6))
    result = {}
    for key, shape, dtype in zip(SEED_KEYS, shapes, _DTYPES):
        value = np.asarray(seeds[key])
        if value.shape != shape or value.dtype.kind not in "buif" or not np.isfinite(value).all():
            raise ValueError(f"{key} must be finite and have shape {shape}")
        if key == "seed_ids":
            if (value.dtype.kind not in "iu" or np.any(value <= 0)
                    or (count and int(value.max()) > _ID_MAX) or len(np.unique(value)) != count):
                raise ValueError("seed_ids must be unique positive int64 IDs")
        if key == "seed_radii" and np.any(value <= 0):
            raise ValueError("seed_radii must be positive")
        if key == "seed_labels" and not np.isin(value, [0, 1, 2]).all():
            raise ValueError("seed_labels must be 0, 1 or 2")
        if key == "seed_manual" and not np.isin(value, [0, 1]).all():
            raise ValueError("seed_manual must be boolean")
        if key == "seed_predictions" and np.any((value != -1) & ((value < 0) | (value > 1))):
            raise ValueError("seed_predictions must be -1 or a Keep score in [0, 1]")
        if value.dtype != np.dtype(dtype):
            value = value.astype(dtype)
        result[key] = value if _stable(value) else _freeze(value)
    return result


def attach_seeds(graph, seeds, *, source=None):
    """Attach detection output or graph cloud; preserve IDs, labels and predictions.

    Source is an explicit dict stored at filament_meta.seeds.source. Cloud
    replacement callers supply detect_seeds(first_id=prior next_seed_id).
    """
    if graph is None:
        from weiview.filaments.filament_graph import build_graph
        graph = build_graph([], [])
    extension = _extension(seeds)
    result = _snapshot({key: value for key, value in graph.items()
                        if key not in (*SEED_KEYS, "seed_meta")})
    meta = deepcopy(seeds.get("filament_meta", {}).get("seeds", {}))
    meta.update(deepcopy(seeds.get("seed_meta", {})))
    if source is not None:
        if not isinstance(source, dict):
            raise ValueError("source must be a metadata dict or None")
        meta["source"] = deepcopy(source)
    if tuple(meta.get("feature_names", FEATURE_NAMES)) != FEATURE_NAMES:
        raise ValueError("seed feature_names must match the fixed six-feature schema")
    meta["feature_names"] = list(FEATURE_NAMES)
    minimum = int(extension["seed_ids"].max())+1 if len(extension["seed_ids"]) else 1
    next_id = _integer(meta.get("next_seed_id", minimum), "next_seed_id")
    if next_id < minimum:
        raise ValueError("next_seed_id would reuse an existing ID")
    meta["next_seed_id"] = next_id
    result.update(extension)
    from weiview.filaments.filament_annotations import prune_custom_labels
    result.setdefault("filament_meta", {})["seeds"] = prune_custom_labels(meta,extension['seed_ids'])
    return result


def _cloud(graph):
    if graph is not None and "seed_points" in graph:
        return graph
    prior = {} if graph is None else graph.get("filament_meta", {}).get("seeds", {})
    return _empty(prior)


def _invalidate(meta):
    meta.pop("model", None)
    meta.pop("classifier", None)


def _edit(graph, arrays, meta):
    _invalidate(meta)
    arrays["seed_predictions"] = np.full(len(arrays["seed_ids"]), -1.)
    arrays["seed_meta"] = meta
    return attach_seeds(graph, arrays)


def add_seed(graph, point, volume, *, spacing=(1, 1, 1), radius=1):
    """Add a snapped nearest voxel center; ties round toward the larger index."""
    raw, spacing = _volume(volume), _spacing(spacing)
    radius = _number(radius, "radius", positive=True)
    point = np.asarray(point, dtype=np.float64)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("point must contain three finite physical XYZ values")
    upper = (np.array(raw.shape[::-1])-1)*spacing
    if not np.isfinite(upper).all() or np.any(point < 0) or np.any(point > upper):
        raise ValueError("point outside volume voxel-center bounds")
    coordinate = point/spacing
    index = np.floor(np.nextafter(coordinate+.5,np.inf)).astype(np.intp)[::-1]
    snapped = index[::-1]*spacing
    if not np.isfinite(raw[tuple(index)]):
        raise ValueError("manual seed raw intensity must be finite")
    seeds = _cloud(graph)
    arrays = _extension(seeds)
    if np.any(np.all(arrays["seed_points"] == snapped, axis=1)):
        raise ValueError("duplicate seed voxel center")
    meta = deepcopy(seeds.get("seed_meta", seeds.get("filament_meta", {}).get("seeds", {})))
    # Existing source calibration is authoritative; never silently mix volumes.
    if "spacing" in meta and not np.array_equal(_spacing(meta["spacing"]), spacing):
        raise ValueError("manual seed spacing differs from the cloud source")
    if "shape" in meta and list(meta["shape"]) != list(raw.shape):
        raise ValueError("manual seed shape differs from the cloud source")
    meta.setdefault("spacing", spacing.tolist())
    meta.setdefault("shape", list(raw.shape))
    minimum = int(arrays["seed_ids"].max())+1 if len(arrays["seed_ids"]) else 1
    next_id = _integer(meta.get("next_seed_id", minimum), "next_seed_id")
    if next_id < minimum or next_id > _ID_MAX:
        raise ValueError("stable seed ID capacity exhausted or counter would reuse IDs")
    feature = _local_features(raw, index, spacing, radius, 0.)
    additions = (snapped[None, :], [radius], [next_id], [0.], [True], [0], [-1.], feature[None, :])
    arrays = {key: np.concatenate((arrays[key], np.asarray(value, dtype=dtype)), axis=0)
              for key, value, dtype in zip(SEED_KEYS, additions, _DTYPES)}
    meta["next_seed_id"] = next_id+1
    meta.setdefault("feature_sigma", "candidate_radius")
    meta.setdefault("border", "reflect")
    meta.setdefault("truncate", 4.)
    return _edit(graph, arrays, meta)


def _selection(existing, ids):
    ids = np.asarray(list(ids))
    if ids.size == 0:
        return np.zeros(len(existing), dtype=bool)
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any(ids <= 0)
            or any(int(i) > _ID_MAX for i in ids)
            or not np.isin(ids, existing).all()):
        raise ValueError("unknown or invalid seed IDs")
    return np.isin(existing, ids)


def remove_seeds(graph, ids):
    """Remove named stable IDs without recycling their counter."""
    seeds = _cloud(graph)
    arrays = _extension(seeds)
    keep = ~_selection(arrays["seed_ids"], ids)
    meta = deepcopy(seeds.get("seed_meta", seeds.get("filament_meta", {}).get("seeds", {})))
    return _edit(graph, {key: value[keep] for key, value in arrays.items()}, meta)


def label_seeds(graph, ids, label):
    """Label named seeds 0=unlabeled, 1=Keep, 2=Discard; invalidate predictions."""
    label = _integer(label, "label", 0)
    if label not in (0, 1, 2):
        raise ValueError("label must be 0 (unlabeled), 1 (Keep) or 2 (Discard)")
    seeds = _cloud(graph)
    arrays = _extension(seeds)
    selected = _selection(arrays["seed_ids"], ids)
    labels = arrays["seed_labels"].copy()
    labels[selected] = label
    arrays["seed_labels"] = labels
    meta = deepcopy(seeds.get("seed_meta", seeds.get("filament_meta", {}).get("seeds", {})))
    return _edit(graph, arrays, meta)


def clear_seeds(graph):
    """Empty the cloud, preserving source/detection provenance and next ID."""
    seeds = _cloud(graph)
    return remove_seeds(graph, seeds["seed_ids"])


def seed_rows(graph):
    """Return detached numeric table rows including all six named features."""
    if graph is None or "seed_points" not in graph:
        return []
    arrays = _extension(graph)
    rows = [dict(id=int(i), x=float(p[0]), y=float(p[1]), z=float(p[2]),
                 radius=float(r), score=float(s), manual=bool(m), label=int(label),
                 prediction=float(prediction),
                 **dict(zip(FEATURE_NAMES, map(float, features))))
            for i, p, r, s, m, label, prediction, features in zip(
                arrays["seed_ids"], arrays["seed_points"], arrays["seed_radii"],
                arrays["seed_scores"], arrays["seed_manual"], arrays["seed_labels"],
                arrays["seed_predictions"], arrays["seed_features"])]
    from weiview.filaments.filament_annotations import custom_rows
    return custom_rows(rows,graph,'seed')
