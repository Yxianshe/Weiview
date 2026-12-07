"""Bounded, Qt-free translation registration; arrays TCZYX, geometry XYZ.

An edge correction is added to the initial displacement p[j]-p[i].
See docs/STITCH_REGISTRATION.md for sampling, rejection and graph semantics.
"""
from itertools import combinations, product
import operator

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import lsq_linear, minimize
from scipy.signal import correlate
from scipy.sparse import coo_matrix


__all__ = ["register_tiles"]


_WINDOW_ZYX = np.array((16, 192, 192))  # Native voxels, before downsampling.
_MIN_SAMPLES = 64
_MIN_OVERLAP_FRACTION = 0.30
_PEAK_MARGIN = 0.015
_METHOD = "bounded-linear-ncc/subpixel/weighted-position-graph-v1"


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("stitch registration cancelled")


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    try:
        value = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}") from exc
    if value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _validate(datasets, positions, channel, frame):
    from weiview.preprocessing.stitch_layout import validate_datasets
    metadata = validate_datasets(datasets)
    try:
        positions = np.asarray(positions)
    except (TypeError, ValueError) as exc:
        raise ValueError("positions_xyz must contain finite real numbers") from exc
    if positions.dtype.kind not in "iuf" or not np.isfinite(positions).all():
        raise ValueError("positions_xyz must contain finite real numbers")
    positions = np.array(positions, dtype=np.float64, copy=True)
    if positions.shape != (len(datasets), 3) or not np.isfinite(positions).all():
        raise ValueError("positions_xyz must be finite Nx3 first-voxel centers")
    for dataset in datasets:
        if dataset.data.dtype.kind not in "buif":
            raise ValueError("datasets must have real numeric data")
    if channel >= metadata["n_channels"] or frame >= metadata["n_frames"]:
        raise ValueError("reference channel/frame is outside the datasets")
    return positions, np.asarray(metadata["spacing"], dtype=float)


def _pearson(a, b):
    """Pearson NCC on actual samples, with stable centering and scale checks."""
    a = np.asarray(a, dtype=float).ravel()
    b = np.asarray(b, dtype=float).ravel()
    if len(a) < _MIN_SAMPLES or not np.isfinite(a).all() or not np.isfinite(b).all():
        return None
    # Scale first: squaring a large finite value must not overflow.
    scale_a, scale_b = max(float(np.max(np.abs(a))), 1e-300), max(float(np.max(np.abs(b))), 1e-300)
    a = a/scale_a
    b = b/scale_b
    a -= a.mean()
    b -= b.mean()
    aa, bb = float(np.dot(a, a)), float(np.dot(b, b))
    if min(aa, bb) <= len(a)*1e-16:
        return None
    return float(np.clip(np.dot(a, b)/np.sqrt(aa*bb), -1, 1))


def _has_texture(image, active):
    scale = float(np.max(np.abs(image)))
    if not scale:
        return False
    image = image/scale
    if np.std(image) <= 1e-8:
        return False
    gradients = []
    for axis in active:
        if image.shape[axis] < 3:
            return False
        gradient = np.gradient(image, axis=axis).ravel()
        gradients.append(gradient-gradient.mean())
    gradients = np.asarray(gradients)
    eigenvalues = np.linalg.eigvalsh(gradients @ gradients.T / image.size)
    return bool(eigenvalues[-1] > 1e-14 and eigenvalues[0] > eigenvalues[-1]*1e-4)


def _read_patch(volume, axes, sigma):
    """Only convert a bounded native crop; never convert a complete mmap tile."""
    halo = int(np.ceil(3*sigma))+1
    lower = np.maximum(np.floor([a[0] for a in axes]).astype(int)-halo, 0)
    upper = np.minimum(np.ceil([a[-1] for a in axes]).astype(int)+halo+1, volume.shape)
    patch = np.asarray(volume[tuple(slice(a, b) for a, b in zip(lower, upper))], dtype=np.float64)
    return patch, lower


def _grid(axes):
    return np.asarray(np.meshgrid(*axes, indexing="ij"))


def _sample_pair(a, b, delta, downsample):
    lo = np.ceil(np.maximum(0, delta)-1e-8).astype(int)
    hi = np.floor(np.minimum(np.asarray(a.shape)-1, delta+np.asarray(b.shape)-1)+1e-8).astype(int)
    available = hi-lo+1
    lengths = np.minimum(available, _WINDOW_ZYX)
    if np.any(lengths <= 0):
        return None
    lo += (available-lengths)//2
    axes = [np.arange(start, start+length, downsample, dtype=float) for start, length in zip(lo, lengths)]
    b_axes = [axis-offset for axis, offset in zip(axes, delta)]
    sigma = 0.5*downsample if downsample > 1 else 0
    sampling = dict(downsample=downsample, native_window_cap_zyx=_WINDOW_ZYX.tolist(),
                    native_window_shape_zyx=lengths.tolist(), sample_shape_zyx=[len(a) for a in axes],
                    window_limited=bool(np.any(available > lengths)),
                    reference_window_start_zyx=lo.tolist(),
                    read_shape_i_zyx=None, read_shape_j_zyx=None,
                    antialias_sigma_voxels=sigma, scoring="raw linear-interpolated finite overlap",
                    minimum_samples=_MIN_SAMPLES, minimum_overlap_fraction=_MIN_OVERLAP_FRACTION)
    if np.prod([len(axis) for axis in axes]) < _MIN_SAMPLES or any(len(axis) < 4 for axis in axes[1:]):
        return dict(sampling=sampling, reason="insufficient_overlap")
    patch_a, origin_a = _read_patch(a, axes, sigma)
    patch_b, origin_b = _read_patch(b, b_axes, sigma)
    sampling.update(read_shape_i_zyx=list(patch_a.shape), read_shape_j_zyx=list(patch_b.shape))
    if not np.isfinite(patch_a).all() or not np.isfinite(patch_b).all():
        return dict(sampling=sampling, reason="nonfinite")
    coordinates = _grid(axes)
    a_raw = map_coordinates(patch_a, coordinates-origin_a[:, None, None, None],
                            order=1, mode="constant", cval=np.nan, prefilter=False)
    if sigma:
        filtered_a = gaussian_filter(patch_a, sigma, mode="nearest", truncate=3)
        filtered_b = gaussian_filter(patch_b, sigma, mode="nearest", truncate=3)
    else:
        filtered_a, filtered_b = patch_a, patch_b
    sampled_a = map_coordinates(filtered_a, coordinates-origin_a[:, None, None, None],
                                order=1, mode="constant", cval=np.nan, prefilter=False)
    sampled_b = map_coordinates(filtered_b, coordinates-(delta+origin_b)[:, None, None, None],
                                order=1, mode="constant", cval=np.nan, prefilter=False)
    if not np.isfinite(sampled_a).all() or not np.isfinite(sampled_b).all():
        return dict(sampling=sampling, reason="nonfinite")
    return dict(a=sampled_a, b=sampled_b, raw_a=a_raw, patch_b=patch_b, origin_b=origin_b,
                axes=axes, delta=delta, sampling=sampling)


def _box_sums(image, lower, upper):
    prefix = np.pad(image, ((1, 0),)*3).cumsum(0).cumsum(1).cumsum(2)
    result = np.zeros(lower.shape[1])
    for bits in product((0, 1), repeat=3):
        indices = tuple(upper[d] if bit else lower[d] for d, bit in enumerate(bits))
        result += (-1)**(3-sum(bits))*prefix[indices]
    return result


def _coarse_peak(a, b, max_shift, downsample, active, cancel):
    """Linear (zero-padded) correlation, normalized for each real overlap."""
    shape = np.asarray(a.shape)
    limit = int(np.ceil(max_shift/downsample))+2  # Two-step diagnostic guard.
    axes = [np.arange(-min(limit, int(n)-2), min(limit, int(n)-2)+1)
            if axis in active else np.array([0]) for axis, n in enumerate(shape)]
    lags = _grid(axes).reshape(3, -1).astype(int)
    lower_a, upper_a = np.maximum(lags, 0), np.minimum(shape[:, None], shape[:, None]+lags)
    lower_b, upper_b = lower_a-lags, upper_a-lags
    counts = np.prod(upper_a-lower_a, axis=0)
    a = (a/np.max(np.abs(a)))
    b = (b/np.max(np.abs(b)))
    a, b = a-a.mean(), b-b.mean()
    _check_cancel(cancel)
    cross = correlate(a, b, mode="full", method="fft")
    xy = cross[tuple(lags+shape[:, None]-1)]
    del cross
    sa, sb = _box_sums(a, lower_a, upper_a), _box_sums(b, lower_b, upper_b)
    va = np.maximum(_box_sums(a*a, lower_a, upper_a)-sa*sa/counts, 0)
    vb = np.maximum(_box_sums(b*b, lower_b, upper_b)-sb*sb/counts, 0)
    denominator = np.sqrt(va*vb)
    valid = ((counts >= max(_MIN_SAMPLES, int(np.ceil(a.size*_MIN_OVERLAP_FRACTION))))
             & (denominator > 1e-12))
    scores = np.full(counts.shape, -np.inf)
    scores[valid] = np.clip((xy[valid]-sa[valid]*sb[valid]/counts[valid])/denominator[valid], -1, 1)
    if not valid.any():
        return None
    best = int(np.argmax(scores))
    outside = np.max(np.abs(lags-lags[:, best, None]), axis=0) > 1
    second = float(np.max(scores[outside])) if outside.any() else -np.inf
    return lags[:, best]*downsample, float(scores[best]), second


def _ncc_at(sample, correction, fixed=None):
    axes = sample["axes"]
    if fixed is None:
        slices = []
        for axis, shift in zip(axes, correction):
            lower, upper = max(axis[0], axis[0]+shift), min(axis[-1], axis[-1]+shift)
            slices.append(slice(int(np.searchsorted(axis, lower-1e-8)),
                                int(np.searchsorted(axis, upper+1e-8, side="right"))))
        fixed = tuple(slices)
    coords = _grid([axis[s] for axis, s in zip(axes, fixed)])
    a = sample["raw_a"][fixed]
    if a.size < _MIN_SAMPLES:
        return None, int(a.size)
    coords -= (sample["delta"]+correction+sample["origin_b"])[:, None, None, None]
    b = map_coordinates(sample["patch_b"], coords, order=1, mode="constant", cval=np.nan, prefilter=False)
    return _pearson(a, b), int(a.size)


def _refine(sample, correction, downsample, active, cancel):
    lower, upper = correction.copy().astype(float), correction.copy().astype(float)
    lower[list(active)] -= downsample
    upper[list(active)] += downsample
    fixed = []
    for axis, low, high in zip(sample["axes"], lower, upper):
        start = max(axis[0], axis[0]+high)
        end = min(axis[-1], axis[-1]+low)
        fixed.append(slice(int(np.searchsorted(axis, start-1e-8)),
                           int(np.searchsorted(axis, end+1e-8, side="right"))))
    fixed = tuple(fixed)
    baseline, _ = _ncc_at(sample, correction, fixed)
    if baseline is None:
        return correction.astype(float)
    def objective(values):
        _check_cancel(cancel)
        candidate = correction.astype(float).copy()
        candidate[list(active)] = values
        score, _ = _ncc_at(sample, candidate, fixed)
        return 2. if score is None else 1-score
    result = minimize(objective, correction[list(active)].astype(float), method="Powell",
                      bounds=list(zip(lower[list(active)], upper[list(active)])),
                      options=dict(xtol=1e-4, ftol=1e-9, maxiter=25))
    if result.success and np.isfinite(result.fun) and 1-result.fun > baseline+1e-8:
        correction = correction.astype(float).copy()
        correction[list(active)] = result.x
    return correction.astype(float)


def _register_pair(a, b, delta, max_shift, downsample, min_score, allow_z, cancel):
    edge = dict(accepted=False, score=None, n_samples=0, correction_xyz=[0., 0., 0.],
                residual_xyz=None, reason="insufficient_overlap", sampling={})
    sample = _sample_pair(a, b, delta, downsample)
    if sample is None:
        return edge, None
    edge["sampling"] = sample["sampling"]
    if "reason" in sample:
        edge["reason"] = sample["reason"]
        return edge, None
    active = (0, 1, 2) if allow_z else (1, 2)
    if (sample["a"].size < _MIN_SAMPLES or any(sample["a"].shape[d] < 4 for d in active)):
        return edge, None
    if not all(_has_texture(sample[key], active) for key in ("a", "b")):
        edge["reason"] = "low_texture"
        return edge, None
    if max_shift == 0:
        correction = np.zeros(3)
        second, peak = -np.inf, 1.
    else:
        found = _coarse_peak(sample["a"], sample["b"], max_shift, downsample, active, cancel)
        if found is None:
            return edge, None
        correction, peak, second = found
        correction = _refine(sample, correction, downsample, active, cancel)
    over_limit = np.max(np.abs(correction)) > max_shift+1e-3
    if not over_limit:
        # Score exactly the geometry we will report, including any numerical
        # boundary snap; a tiny shift can add a full row of valid samples.
        correction = np.clip(correction, -max_shift, max_shift)
    score, n_samples = _ncc_at(sample, correction)
    edge.update(score=score, n_samples=n_samples)
    if score is None or n_samples < max(_MIN_SAMPLES, sample["a"].size*_MIN_OVERLAP_FRACTION):
        edge["reason"] = "insufficient_overlap"
    elif score <= 0 or score < min_score:
        edge["reason"] = "low_score"
    elif over_limit:
        edge["reason"] = "shift_limit"
    elif peak-second < _PEAK_MARGIN:
        edge["reason"] = "ambiguous_peak"
    else:
        edge.update(accepted=True, reason="accepted")
    return edge, correction


def _solve_graph(initial, edges, spacing, max_shift, allow_z, cancel):
    """Weighted least squares of node corrections, component anchors and bounds."""
    neighbors = [set() for _ in initial]
    accepted = [e for e in edges if e["accepted"]]
    for edge in accepted:
        neighbors[edge["i"]].add(edge["j"])
        neighbors[edge["j"]].add(edge["i"])
    components, seen = [], set()
    for root in range(len(initial)):
        if root in seen:
            continue
        group, pending = [], [root]
        seen.add(root)
        while pending:
            node = pending.pop()
            group.append(node)
            for other in sorted(neighbors[node]):
                if other not in seen:
                    pending.append(other)
                    seen.add(other)
        components.append(sorted(group))
    offsets = np.zeros_like(initial, dtype=float)
    for group in components:
        _check_cancel(cancel)
        if len(group) == 1 or max_shift == 0:
            continue
        columns = {node: index for index, node in enumerate(group[1:])}
        rows, cols, values, targets = [], [], [], []
        for edge in accepted:
            if edge["i"] not in group:
                continue
            weight = np.sqrt(edge["n_samples"]*edge["score"]**2)
            row = len(targets)
            for node, sign in ((edge["i"], -1), (edge["j"], 1)):
                if node in columns:
                    rows.append(row)
                    cols.append(columns[node])
                    values.append(sign*weight)
            targets.append(np.asarray(edge["correction_xyz"])/spacing*weight)
        design = coo_matrix((values, (rows, cols)), shape=(len(targets), len(columns))).tocsr()
        targets = np.asarray(targets)
        for axis in ((0, 1, 2) if allow_z else (0, 1)):
            _check_cancel(cancel)
            solved = lsq_linear(design, targets[:, axis], bounds=(-max_shift, max_shift),
                                tol=1e-11, lsmr_tol=1e-12, max_iter=200)
            if not solved.success or not np.isfinite(solved.x).all():
                raise RuntimeError("stitch registration position graph did not converge")
            offsets[group[1:], axis] = solved.x
    positions = initial+offsets*spacing
    residuals = []
    for edge in accepted:
        residual = ((offsets[edge["j"]]-offsets[edge["i"]])*spacing
                    - np.asarray(edge["correction_xyz"]))
        edge["residual_xyz"] = residual.tolist()
        residuals.append(float(np.dot(residual, residual)))
    return positions, components, float(np.sqrt(np.mean(residuals))) if residuals else 0.


def register_tiles(datasets, positions_xyz, *, channel=0, frame=0, max_shift=8.,
                   downsample=1, min_score=.3, allow_z=False, cancel=None, progress=None):
    """Register only initially overlapping tiles, returning geometry and evidence.

    ``max_shift`` bounds each correction axis in native voxels, both per edge
    and per node relative to its initial position. ``score`` is Pearson NCC,
    not an accuracy or a probability. No pixels or input positions are changed.
    """
    _check_cancel(cancel)
    datasets = list(datasets)
    channel, frame = _integer(channel, "channel"), _integer(frame, "frame")
    downsample = _integer(downsample, "downsample", 1)
    max_shift, min_score = float(max_shift), float(min_score)
    if not np.isfinite(max_shift) or max_shift < 0:
        raise ValueError("max_shift must be finite and nonnegative (native voxels)")
    if not np.isfinite(min_score) or not 0 <= min_score <= 1:
        raise ValueError("min_score must be finite in [0, 1]")
    if not isinstance(allow_z, (bool, np.bool_)):
        raise ValueError("allow_z must be boolean")
    initial, spacing = _validate(datasets, positions_xyz, channel, frame)
    shapes = [np.asarray(d.data.shape[2:]) for d in datasets]
    candidates = []
    for i, j in combinations(range(len(datasets)), 2):
        _check_cancel(cancel)
        delta = ((initial[j]-initial[i])/spacing)[::-1]
        # Physical-coordinate subtraction at a translated origin can leave
        # e.g. 7 + 1e-14. Do not turn an exact boundary sample into NaN.
        nearest = np.rint(delta)
        delta = np.where(np.abs(delta-nearest) <= 1e-8, nearest, delta)
        lower = np.maximum(0, delta)
        upper = np.minimum(shapes[i]-1, delta+shapes[j]-1)
        if np.all(upper >= lower-1e-8):
            candidates.append((i, j, delta))
    edges = []
    def report(completed):
        if progress is not None:
            progress(dict(stage="registration", completed=completed, total=len(candidates)))
    report(0)
    for i, j, delta in candidates:
        _check_cancel(cancel)
        edge, correction = _register_pair(datasets[i].data[frame, channel],
                                           datasets[j].data[frame, channel], delta,
                                           max_shift, downsample, min_score, allow_z, cancel)
        edge.update(i=i, j=j)
        if correction is not None:
            edge["correction_xyz"] = (correction[::-1]*spacing).tolist()
        edges.append(edge)
        report(len(edges))
    _check_cancel(cancel)
    positions, components, rms = _solve_graph(initial, edges, spacing, max_shift, allow_z, cancel)
    _check_cancel(cancel)
    return dict(positions_xyz=positions, edges=edges, components=components, rms_residual=rms,
                method=_METHOD, reference_channel=channel, reference_frame=frame,
                channel=channel, frame=frame,
                parameters=dict(max_shift=max_shift, downsample=downsample, min_score=min_score,
                                allow_z=bool(allow_z), native_window_cap_zyx=_WINDOW_ZYX.tolist(),
                                peak_margin=_PEAK_MARGIN, graph_weight="n_samples * score**2",
                                rms_residual_unit=str(datasets[0].unit)),
                graph_bound_active=np.any(np.abs((positions-initial)/spacing) >= max_shift-1e-7,
                                          axis=1).tolist() if max_shift else [False]*len(datasets))
