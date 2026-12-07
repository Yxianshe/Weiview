"""Pure CPU pair colocalization on ZYX arrays. See docs/COLOC_CORE.md.

Inputs are read-only, thresholds are strict >, Pearson uses the joint finite
ROI, and intensity weights are clipped at zero. No GUI or legacy analysis
imports. Manual scans use bounded float64 buffers even for strided arrays.
"""
import math
import operator
from itertools import product

import numpy as np

__all__ = ["analyze_pair", "ColocCancelled"]
_CHUNK_VOXELS = 65536
_CORRELATION_TOLERANCE = 64*np.finfo(np.float64).eps


class ColocCancelled(RuntimeError):
    """Cooperative cancellation; no partial result or input mutation."""


def _check(cancel):
    if cancel is not None and cancel():
        raise ColocCancelled("Colocalization cancelled")


def _integer(value, name, minimum):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer >= {minimum}")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer >= {minimum}") from exc
    if result < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return result


def _chunks(a, b, roi=None, out=None, source_b=None):
    """C-order buffered iterator; never ravel/reshape the whole input."""
    arrays, dtypes = [a, b], [np.float64, np.float64]
    flags = [["readonly"], ["readonly"]]
    if roi is not None:
        arrays.append(roi)
        dtypes.append(np.bool_)
        flags.append(["readonly"])
    if source_b is not None:
        arrays.append(source_b)
        dtypes.append(np.float64)
        flags.append(["readonly"])
    if out is not None:
        arrays.append(out)
        dtypes.append(np.uint8)
        flags.append(["writeonly"])
    with np.nditer(arrays, flags=["external_loop", "buffered", "zerosize_ok"],
                   op_flags=flags, op_dtypes=dtypes, casting="unsafe", order="C",
                   buffersize=_CHUNK_VOXELS) as iterator:
        for items in iterator:
            x, y = items[:2]
            valid = np.isfinite(x) & np.isfinite(y)
            if roi is not None:
                valid &= items[2]
            yield x, y, valid, items


class _Moments:
    """Centered two-variable moments merged in bounded batches (Chan)."""
    def __init__(self):
        self.n = 0
        self.mx = self.my = self.xx = self.yy = self.xy = 0.0

    def add(self, x, y):
        n = len(x)
        if not n:
            return
        mx, my = float(x.mean()), float(y.mean())
        dx, dy = x-mx, y-my
        xx, yy, xy = float(np.sum(dx*dx)), float(np.sum(dy*dy)), float(np.sum(dx*dy))
        total = self.n+n
        delta_x, delta_y = mx-self.mx, my-self.my
        weight = self.n*(n/total)
        self.xx += xx+delta_x*delta_x*weight
        self.yy += yy+delta_y*delta_y*weight
        self.xy += xy+delta_x*delta_y*weight
        self.mx += delta_x*(n/total)
        self.my += delta_y*(n/total)
        self.n = total

    def pearson(self):
        if self.n < 2 or self.xx <= 0 or self.yy <= 0:
            return None
        return float(np.clip((self.xy/math.sqrt(self.xx))/math.sqrt(self.yy), -1, 1))


def _domain(a, b, roi, cancel):
    n = nr = 0
    amin = bmin = math.inf
    amax = bmax = -math.inf
    for x, y, valid, items in _chunks(a, b, roi):
        _check(cancel)
        nr += int(np.count_nonzero(items[2])) if roi is not None else x.size
        x, y = x[valid], y[valid]
        n += x.size
        if x.size:
            amin, amax = min(amin, float(x.min())), max(amax, float(x.max()))
            bmin, bmax = min(bmin, float(y.min())), max(bmax, float(y.max()))
    return dict(n=n, roi=nr, amin=amin, amax=amax, bmin=bmin, bmax=bmax,
                sa=max(abs(amin), abs(amax)) if n else 1.0,
                sb=max(abs(bmin), abs(bmax)) if n else 1.0)


def _edges(lo, hi, n, bins):
    if not n:
        return np.linspace(0, 1, bins+1)
    scale = max(abs(lo), abs(hi), 1.0)
    low, high = lo/scale, hi/scale
    if lo == hi:
        half = max(.5/scale, abs(low)*1e-6)
        limit = np.finfo(float).max/scale
        low, high = max(-limit, low-half), min(limit, high+half)
    result = np.linspace(low, high, bins+1)*scale
    if lo != hi:
        result[0], result[-1] = lo, hi
    return result


def _samples(a, b, roi, n, maximum, cancel):
    k = n if maximum is None else min(n, maximum)
    x, y = np.empty(k), np.empty(k)
    positions = None if k == n else np.linspace(0, n-1, k, dtype=np.int64)
    offset = used = 0
    for ca, cb, valid, _ in _chunks(a, b, roi):
        _check(cancel)
        ca, cb = ca[valid], cb[valid]
        if positions is None:
            end = used+ca.size
            x[used:end], y[used:end] = ca, cb
        else:
            end = int(np.searchsorted(positions, offset+ca.size))
            local = positions[used:end]-offset
            x[used:end], y[used:end] = ca[local], cb[local]
        used = end
        offset += ca.size
    return x, y


def _automatic(a, b, roi, domain, maximum, cancel):
    n = domain["n"]
    raw_x, raw_y = _samples(a, b, roi, n, maximum, cancel)
    info = dict(status="not_applicable", reason=None,
                method="costes_tls_event_boundary_v1", low_region="A<=tA OR B<=tB",
                full_voxels=n, sample_voxels=len(raw_x),
                sampling="full" if len(raw_x) == n else "evenly_spaced_finite_roi_c_order",
                correlation_tolerance=float(_CORRELATION_TOLERANCE),
                slope=None, intercept=None, threshold_a=None, threshold_b=None,
                low_voxels=None, low_pearson=None)

    def fail(reason):
        info["reason"] = reason
        return info

    if len(raw_x) < 3:
        return fail("insufficient_pairs")
    if raw_x.min() == raw_x.max() or raw_y.min() == raw_y.max():
        return fail("constant_channel")
    _check(cancel)
    # ONE common scaling preserves TLS in original intensity units.
    scale = max(float(np.max(np.abs(raw_x))), float(np.max(np.abs(raw_y))))
    x, y = raw_x/scale, raw_y/scale
    m = _Moments()
    for start in range(0, len(x), _CHUNK_VOXELS):
        _check(cancel)
        m.add(x[start:start+_CHUNK_VOXELS], y[start:start+_CHUNK_VOXELS])
    if m.xy <= 0:
        return fail("nonpositive_relationship")
    _, vectors = np.linalg.eigh([[m.xx, m.xy], [m.xy, m.yy]])
    vx, vy = vectors[:, -1]
    if vx == 0:
        return fail("unrepresentable_regression")
    slope = float(vy/vx)
    intercept = m.my-slope*m.mx
    raw_intercept = intercept*scale
    if slope <= 0 or not math.isfinite(slope) or not math.isfinite(raw_intercept):
        return fail("unrepresentable_regression")
    info.update(slope=slope, intercept=raw_intercept)
    low = max(float(x.min()), (float(y.min())-intercept)/slope)
    high = min(float(x.max()), (float(y.max())-intercept)/slope)
    if not math.isfinite(low) or not math.isfinite(high) or low > high:
        return fail("no_in_range_threshold_path")
    # Low union is q <= t, q=min(A,(B-c)/m). Only event-group endpoints
    # change membership. Sorting is intentionally full-sample extra memory.
    events = np.minimum(x, (y-intercept)/slope)
    _check(cancel)
    order = np.argsort(events, kind="stable")
    events, x, y = events[order], x[order], y[order]
    raw_x, raw_y = raw_x[order], raw_y[order]
    _check(cancel)
    end = int(np.searchsorted(events, high, side="right"))
    moments = _Moments()
    candidates = []
    # Prefix moments about the preceding batch mean avoid subtracting the
    # full image's large high-signal covariance from a tiny background.
    for start in range(0, end, _CHUNK_VOXELS):
        _check(cancel)
        stop = min(end, start+_CHUNK_VOXELS)
        ca, cb = x[start:stop], y[start:stop]
        cx = moments.mx if moments.n else float(ca[0])
        cy = moments.my if moments.n else float(cb[0])
        dx, dy = ca-cx, cb-cy
        sx, sy = np.cumsum(dx), np.cumsum(dy)
        ns = np.arange(start+1, stop+1, dtype=float)
        xx = moments.xx+np.cumsum(dx*dx)-sx*sx/ns
        yy = moments.yy+np.cumsum(dy*dy)-sy*sy/ns
        xy = moments.xy+np.cumsum(dx*dy)-sx*sy/ns
        indices = np.arange(start, stop)
        group_end = np.ones(stop-start, bool)
        group_end[:-1] = events[start:stop-1] != events[start+1:stop]
        if stop < end:
            group_end[-1] = events[stop-1] != events[stop]
        thresholds = events[start:stop].copy()
        if stop == end:
            thresholds[-1] = high
        # Correlations within 64 float64 eps of zero are numerically tied
        # with zero. This never changes the strict intensity comparisons.
        tolerance = _CORRELATION_TOLERANCE*np.sqrt(np.maximum(xx,0))*np.sqrt(np.maximum(yy,0))
        eligible = group_end & (thresholds >= low) & (xx > 0) & (yy > 0) & (ns >= 2) & (xy <= tolerance)
        hits = np.flatnonzero(eligible)
        if hits.size:
            candidates.append((thresholds[hits], indices[hits]+1))
        moments.add(ca, cb)
    if not candidates:
        return fail("no_nonpositive_boundary")
    # Revalidate from highest to lowest. Realize equality using original
    # intensity endpoints: scaling back a B event can land one ULP below B.
    for thresholds, counts in reversed(candidates):
        for ta, count in zip(thresholds[::-1], counts[::-1]):
            _check(cancel)
            count = int(count)
            ta_raw, tb_raw = float(ta*scale), float((slope*ta+intercept)*scale)
            missing = ~((raw_x[:count]<=ta_raw)|(raw_y[:count]<=tb_raw))
            if missing.any():
                via_a = missing & (x[:count]<=ta)
                via_b = missing & ~via_a
                if via_a.any():
                    ta_raw = max(ta_raw, float(raw_x[:count][via_a].max()))
                if via_b.any():
                    tb_raw = max(tb_raw, float(raw_y[:count][via_b].max()))
            actual_low = (raw_x<=ta_raw)|(raw_y<=tb_raw)
            if not actual_low[:count].all() or actual_low[count:].any():
                continue
            checked = _Moments()
            for start in range(0, count, _CHUNK_VOXELS):
                _check(cancel)
                checked.add(x[start:min(count,start+_CHUNK_VOXELS)], y[start:min(count,start+_CHUNK_VOXELS)])
            rr = checked.pearson()
            if rr is None or rr > _CORRELATION_TOLERANCE:
                continue
            if abs(rr) <= _CORRELATION_TOLERANCE:
                rr = 0.0
            info.update(status="ok", threshold_a=ta_raw, threshold_b=tb_raw,
                        low_voxels=count, low_pearson=rr)
            return info
    return fail("unstable_boundary")


def _statistics(a, b, roi, out, d, ta, tb, bins, cancel):
    ea = _edges(d["amin"], d["amax"], d["n"], bins)
    eb = _edges(d["bmin"], d["bmax"], d["n"], bins)
    histogram = np.zeros((bins, bins), np.uint64)
    moments = _Moments()
    sa, sb = max(d["sa"], np.finfo(float).tiny), max(d["sb"], np.finfo(float).tiny)
    na = nb = nab = 0
    wa = wb = wab_a = wab_b = 0.0
    applicable = ta is not None
    for x, y, valid, items in _chunks(a, b, roi, out):
        _check(cancel)
        dest = items[-1]
        dest[...] = 0
        if applicable:
            dest[...] = valid & (x > ta) & (y > tb)
        x, y = x[valid], y[valid]
        moments.add(x/sa, y/sb)
        ia = np.minimum(np.searchsorted(ea, x, side="right")-1, bins-1)
        ib = np.minimum(np.searchsorted(eb, y, side="right")-1, bins-1)
        histogram += np.bincount(ia*bins+ib, minlength=bins*bins).reshape(bins,bins).astype(np.uint64)
        if applicable:
            above_a, above_b = x > ta, y > tb
            both = above_a & above_b
            na += int(above_a.sum())
            nb += int(above_b.sum())
            nab += int(both.sum())
            x, y = np.maximum(x,0)/sa, np.maximum(y,0)/sb
            wa += float(x[above_a].sum())
            wb += float(y[above_b].sum())
            wab_a += float(x[both].sum())
            wab_b += float(y[both].sum())
    metrics = dict(pearson=moments.pearson(),
                   manders_m1=wab_a/wa if wa else None, manders_m2=wab_b/wb if wb else None,
                   total_voxels=a.size, roi_voxels=d["roi"], valid_voxels=d["n"],
                   threshold_a=ta, threshold_b=tb,
                   selected_a=na if applicable else None, selected_b=nb if applicable else None,
                   selected_both=nab if applicable else None)
    return metrics, histogram, ea, eb, moments


def _block_groups(a, b, roi, shape, cancel):
    groups = {}
    for origin in product(*(range(0, size, step) for size, step in zip(a.shape,shape))):
        _check(cancel)
        sl = tuple(slice(p, min(p+s, n)) for p,s,n in zip(origin,shape,a.shape))
        pieces = []
        has_valid = False
        for _, _, valid, _ in _chunks(a[sl], b[sl], None if roi is None else roi[sl]):
            _check(cancel)
            has_valid |= bool(valid.any())
            pieces.append(np.packbits(valid, bitorder="little").tobytes())
        if has_valid:
            key = (tuple(s.stop-s.start for s in sl), b"".join(pieces))
            groups.setdefault(key, []).append(sl)
    return list(groups.values())


def _different_b(b, a, roi, group, cancel):
    """Check there is at least one effective exchange, ignoring invalid sites."""
    first = group[0]
    for other in group[1:]:
        for _, y, valid, items in _chunks(a[first], b[first], None if roi is None else roi[first], source_b=b[other]):
            _check(cancel)
            source = items[-1]
            if np.any(y[valid] != source[valid]):
                return True
    return False


def _permuted_r(a, b, roi, groups, permutations, d, moments, cancel):
    sa, sb = max(d["sa"],np.finfo(float).tiny), max(d["sb"],np.finfo(float).tiny)
    def terms():
        for group, permutation in zip(groups, permutations):
            for dest, index in zip(group, permutation):
                src = group[index]
                for x, _, valid, items in _chunks(a[dest], b[dest], None if roi is None else roi[dest], source_b=b[src]):
                    _check(cancel)
                    # valid is the ORIGINAL destination finite ROI. The source
                    # has exactly this pattern; it must not create a new domain.
                    y = items[-1]
                    yield float(np.sum((x[valid]/sa-moments.mx)*(y[valid]/sb-moments.my)))
    cov = math.fsum(terms())
    return float(np.clip((cov/math.sqrt(moments.xx))/math.sqrt(moments.yy), -1, 1))


def _randomize(a, b, roi, d, moments, n, shape, seed, cancel):
    info = dict(status="undefined", reason=None, requested=n, completed=0,
                method="B_shape_valid_roi_pattern_block_permutation_v1",
                block_shape=list(shape), seed=seed, observed_pearson=moments.pearson(),
                exchangeable_blocks=0, exchangeable_groups=0,
                correlation_tolerance=float(_CORRELATION_TOLERANCE),
                random_pearsons=[], greater_equal_count=None,
                p_upper=None, random_less_fraction=None)
    if info["observed_pearson"] is None:
        info["reason"] = "observed_pearson_undefined"
        return info
    groups = _block_groups(a, b, roi, shape, cancel)
    exchange = [g for g in groups if len(g) > 1]
    info.update(exchangeable_blocks=sum(map(len, exchange)), exchangeable_groups=len(exchange))
    if not exchange or not any(_different_b(b, a, roi, g, cancel) for g in exchange):
        info.update(status="not_possible", reason="no_effective_exchangeable_blocks")
        return info
    identity = [np.arange(len(g)) for g in groups]
    observed = _permuted_r(a,b,roi,groups,identity,d,moments,cancel)
    info["observed_pearson"] = observed
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        _check(cancel)
        permutations = [rng.permutation(len(g)) if len(g)>1 else np.arange(1) for g in groups]
        r = _permuted_r(a,b,roi,groups,permutations,d,moments,cancel)
        # Canonicalize numerically equal correlations before both tail
        # comparisons; returned values and >= counts remain consistent.
        values.append(observed if abs(r-observed)<=_CORRELATION_TOLERANCE else r)
    greater = sum(r >= observed for r in values)
    info.update(status="ok", completed=n, random_pearsons=values,
                greater_equal_count=greater, p_upper=(1+greater)/(n+1),
                random_less_fraction=sum(r < observed for r in values)/n)
    return info


def analyze_pair(a, b, threshold_a, threshold_b, *, mask=None, auto=False, bins=128,
                 randomizations=0, block_shape=(3, 3, 3), seed=0, max_samples=None, cancel=None):
    """Analyze one equal-shape pair of real ZYX volumes without changing inputs.

    Returns metrics, uint8 mask, uint64 histogram[A,B], edges_a/edges_b,
    automatic and randomization. Undefined scalars are None. An inapplicable
    auto estimate leaves thresholds/selected counts undefined and mask zero;
    histogram/Pearson still describe the full finite ROI. Cancellation raises
    ColocCancelled. See COLOC_CORE.md for event boundaries and null model.
    """
    _check(cancel)
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 3 or b.shape != a.shape or a.dtype.kind not in "buif" or b.dtype.kind not in "buif":
        raise ValueError("a and b must be equal-shape real numeric ZYX arrays")
    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape != a.shape or mask.dtype != np.bool_:
            raise ValueError("mask must be a same-shape bool ZYX array")
    ta, tb = float(threshold_a), float(threshold_b)
    if not math.isfinite(ta) or not math.isfinite(tb):
        raise ValueError("thresholds must be finite real numbers")
    bins = _integer(bins, "bins", 1)
    randomizations = _integer(randomizations, "randomizations", 0)
    seed = _integer(seed, "seed", 0)
    if len(block_shape) != 3:
        raise ValueError("block_shape must contain three ZYX voxel widths")
    block_shape = tuple(_integer(s,"block_shape",1) for s in block_shape)
    if max_samples is not None:
        max_samples = _integer(max_samples,"max_samples",2)
    domain = _domain(a, b, mask, cancel)
    automatic = None
    if auto:
        automatic = _automatic(a,b,mask,domain,max_samples,cancel)
        ta, tb = automatic["threshold_a"], automatic["threshold_b"]
    _check(cancel)
    output = np.zeros(a.shape, np.uint8)
    metrics, histogram, ea, eb, moments = _statistics(a,b,mask,output,domain,ta,tb,bins,cancel)
    randomization = _randomize(a,b,mask,domain,moments,randomizations,block_shape,seed,cancel) if randomizations else None
    if randomization is not None and randomization["status"] == "ok":
        metrics["pearson"] = randomization["observed_pearson"]
    _check(cancel)
    return dict(metrics=metrics, mask=output, histogram=histogram, edges_a=ea, edges_b=eb,
                automatic=automatic, randomization=randomization)
