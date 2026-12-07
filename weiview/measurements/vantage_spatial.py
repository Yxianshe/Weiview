"""Qt-free fixed-N conditional CSR against a fixed exact geometric target."""

from numbers import Integral

import numpy as np

from weiview.colocalization.object_relations import PointTargetIndex, _check, _norm, _point_array

__all__ = ["csr_analysis"]


def _cdf(distances, radii):
    return np.searchsorted(np.sort(distances), radii, side="right") / len(distances)


def csr_analysis(points, target, spacing, bounds, *, simulations=1000, seed=0,
                 mode="boundary", radii=None, cancel=None):
    """Simulate continuous uniform XYZ locations, preserving in-window N.

    ``bounds`` contains three physical XYZ [lo, hi] pairs. Observations on
    either window face are included; outside observations are counted and
    excluded. All points must be finite. Target geometry stays fixed, even
    outside the window. No source sampling or R-by-N distance storage occurs.

    CDF bands are linear 2.5/97.5 percentiles at each radius, not a global band.
    Mean-distance Monte Carlo p values include equality and the +1 correction:
    close uses <=, far uses >=, two-sided is min(1, 2*min(close, far)).
    Invalid/empty data raise ValueError; cancellation raises
    ObjectRelationsCancelled without returning a partial result.
    """
    if cancel is not None and not callable(cancel):
        raise ValueError("cancel must be callable or None")
    _check(cancel)
    for value, name, minimum in ((simulations, "simulations", 1), (seed, "seed", 0)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    simulations, seed = int(simulations), int(seed)
    points = _point_array(points)
    bounds = np.asarray(bounds)
    if (bounds.shape != (3, 2) or bounds.dtype.kind not in "uif"
            or not np.isfinite(bounds).all()):
        raise ValueError("bounds must contain three finite real XYZ [lo, hi] pairs")
    bounds = bounds.astype(float, copy=True)
    with np.errstate(over="ignore"):
        spans = bounds[:, 1] - bounds[:, 0]
    if np.any(spans <= 0) or not np.isfinite(spans).all():
        raise ValueError("bounds must have finite strictly positive spans")
    inside = np.all((points >= bounds[:, 0]) & (points <= bounds[:, 1]), axis=1)
    outside_count = int(len(points) - np.count_nonzero(inside))
    points = points[inside]
    n_points = len(points)
    if not n_points:
        raise ValueError("source requires at least one point inside the window")
    if radii is not None:
        radii = np.asarray(radii)
        if (radii.ndim != 1 or not len(radii) or radii.dtype.kind not in "uif"
                or not np.isfinite(radii).all() or np.any(radii < 0)
                or np.any(radii[1:] <= radii[:-1])):
            raise ValueError("radii must be finite nonnegative strictly increasing values")
        radii = radii.astype(float, copy=True)
    index = PointTargetIndex(target, spacing, mode=mode, cancel=cancel)
    if radii is None:
        # One true target point supplies an upper bound for distance to the
        # entire union. The farthest rectangular-window corner bounds every
        # observed and simulated location; a centroid in a label gap cannot.
        anchor = index._reference_point
        corner_delta = np.maximum(np.abs(bounds[:, 0] - anchor), np.abs(bounds[:, 1] - anchor))
        upper = np.nextafter(float(_norm(corner_delta)), np.inf)
        if not np.isfinite(upper):
            raise ValueError("window/target distances exceed finite float64 range")
        radii = np.linspace(0., upper, 128)
    distances = index.query(points, cancel=cancel)
    observed_mean = float(np.mean(distances))
    observed_cdf = _cdf(distances, radii)
    random_means = np.empty(simulations, dtype=float)
    cdfs = np.empty((simulations, len(radii)), dtype=float)
    rng = np.random.default_rng(seed)
    for iteration in range(simulations):
        _check(cancel)
        sample = bounds[:, 0] + spans * rng.random((n_points, 3))
        random_distances = index.query(sample, cancel=cancel)
        random_means[iteration] = np.mean(random_distances)
        cdfs[iteration] = _cdf(random_distances, radii)
    _check(cancel)
    lower, upper = np.quantile(cdfs, [.025, .975], axis=0, method="linear")
    p_close = float((1 + np.count_nonzero(random_means <= observed_mean)) / (simulations + 1))
    p_far = float((1 + np.count_nonzero(random_means >= observed_mean)) / (simulations + 1))
    result = dict(distances=distances, observed_mean=observed_mean, random_means=random_means,
                  radii=radii, observed_cdf=observed_cdf, mean_cdf=cdfs.mean(axis=0),
                  lower_cdf=lower, upper_cdf=upper, p_close=p_close, p_far=p_far,
                  p_two_sided=min(1., 2 * min(p_close, p_far)), n_points=n_points,
                  simulations=simulations, seed=seed, mode=mode, bounds=bounds,
                  model="fixed_n_uniform_rectangular_window_fixed_target",
                  envelope_kind="pointwise_95_percentile", outside_count=outside_count)
    _check(cancel)
    return result
