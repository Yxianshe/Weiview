"""Exact continuous main-graph proximity in physical XYZ (no Qt or volumes).

The boundary model is a union of linearly tapered swept balls. An AABB
hierarchy only bounds candidates. Legacy sphere minima are analytic; explicit
Z-spheroids use continuous scalar projection and bracketed minimization.
See docs/FILAMENT_PROXIMITY_CORE.md for geometry and limits.
"""

from collections.abc import Mapping
from heapq import heappop, heappush
from math import hypot
from numbers import Integral, Real

import numpy as np

__all__ = ["filament_proximity"]

_CHUNK = 4096
_LEAF = 16
_UINT64_MAX = (1 << 64) - 1
_EPS = np.finfo(float).eps


def _check(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("filament proximity cancelled")


def _array(mapping, key, shape, *, integer=False, positive=False, unique=False, cancel=None):
    try:
        array = np.asarray(mapping[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be an array of shape {shape}") from exc
    if array.shape != shape or array.dtype.kind not in ("iu" if integer else "uif"):
        raise ValueError(f"{key} must be a {'real integer' if integer else 'real numeric'} array of shape {shape}")
    for start in range(0, len(array), _CHUNK):
        _check(cancel)
        part = array[start:start + _CHUNK]
        if not np.isfinite(part).all():
            raise ValueError(f"{key} must be finite")
        if positive and np.any(part <= 0):
            raise ValueError(f"{key} must contain positive uint64 IDs")
    if unique and len(np.unique(array)) != len(array):
        raise ValueError(f"{key} must contain unique positive IDs")
    _check(cancel)
    return array if integer else np.asarray(array, dtype=float)


def _points(mapping, name, cancel):
    if not isinstance(mapping, Mapping):
        raise ValueError(f"{name} must be a mapping")
    try:
        p = np.asarray(mapping["points"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{name} points must be a finite (N, 3) physical XYZ array") from exc
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError(f"{name} points must have shape (N, 3)")
    p = _array(mapping, "points", (len(p), 3), cancel=cancel)
    r = _array(mapping, "radii", (len(p),), cancel=cancel)
    for start in range(0, len(r), _CHUNK):
        _check(cancel)
        if np.any(r[start:start + _CHUNK] < 0):
            raise ValueError(f"{name} radii must be nonnegative")
    return p, r


def _spots(source, cancel):
    p, r = _points(source, "spots", cancel)
    rows = source.get("rows")
    if not isinstance(rows, (list, tuple)) or len(rows) != len(p):
        raise ValueError("spots rows must be row-aligned id/x/y/z mappings")
    ids, seen = [], set()
    for i, row in enumerate(rows):
        if i % _CHUNK == 0:
            _check(cancel)
        if not isinstance(row, Mapping):
            raise ValueError("spots rows must contain id/x/y/z mappings")
        ident = row.get("id")
        if (isinstance(ident, (bool, np.bool_)) or not isinstance(ident, Integral)
                or not 1 <= int(ident) <= _UINT64_MAX):
            raise ValueError("spot row ID must be a positive uint64 integer")
        ident = int(ident)
        if ident in seen:
            raise ValueError("spot row IDs must be unique")
        ids.append(ident)
        seen.add(ident)
        for axis, key in enumerate("xyz"):
            value = row.get(key)
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                    or not np.isfinite(value)):
                raise ValueError(f"spot row {key} must be a finite real coordinate")
            if value != p[i, axis]:
                raise ValueError("spot row XYZ must agree exactly with points")
    return p, r, ids


def _norms(vectors, cancel=None):
    # Three-argument hypot avoids squared overflow and coordinate-order rounding.
    result = np.empty(len(vectors))
    for start in range(0, len(vectors), _CHUNK):
        _check(cancel)
        part = vectors[start:start + _CHUNK]
        result[start:start + len(part)] = np.fromiter((hypot(*v) for v in part), dtype=float, count=len(part))
    return result


def _ellipsoid_primitive(s, axes, p0, p1, r0, r1, cancel, *, first_contact=False):
    """Convex distance-to-ellipsoid minus affine radius; first closed contact."""
    if not first_contact and (*p1,float(r1))<(*p0,float(r0)):
        # Identical reversed primitives must calculate the same float gap so
        # exact component/primitive ID ties remain independent of direction.
        t,q,radius,axis,distance=_ellipsoid_primitive(s,axes,p1,p0,r1,r0,cancel)
        return 1-t,q,radius,axis,distance
    from scipy.optimize import brentq
    from weiview.spots.spot_geometry import _project_spheroid
    delta=p1-p0;dr=float(r1-r0);cache={}
    feature=float(np.min(axes))
    direction_scale=max(hypot(*delta),abs(dr))
    def evaluate(t):
        _check(cancel)
        if t not in cache:
            q=p0+t*delta;radius=(1-t)*r0+t*r1
            projection,distance=_project_spheroid(q-s,axes)
            # D*g' is continuous even where distance acquires an interior
            # zero plateau and the ordinary derivative jumps.
            point_scale=max(feature,float(distance))
            derivative=(float(np.dot((q-s-projection)/point_scale,delta/direction_scale)
                              -(distance/point_scale)*(dr/direction_scale)) if direction_scale else 0.)
            gap=float(distance-radius)
            cache[t]=(q,float(radius),gap,derivative)
        return cache[t]
    first=evaluate(0.)
    if first[2]<=0:t=0.
    else:
        last=evaluate(1.)
        if first[3]>=0:t=0.
        elif last[3]<=0:t=1.
        else:t=float(brentq(lambda value:evaluate(value)[3],0.,1.,xtol=4*_EPS,rtol=4*_EPS,maxiter=128))
        minimum=evaluate(t)
        if first_contact and r0==r1==0 and minimum[2]<=0:
            u=(p0-s)/axes;v=delta/axes
            scale=max(1.,float(np.max(np.abs(u))),float(np.max(np.abs(v))))
            us,vs=u/scale,v/scale;aa=float(vs@vs)
            if aa>0:
                center=-float(us@vs)/aa
                miss=hypot(*(u+center*v))
                if miss<=1:
                    half=np.sqrt(max(0.,(1-miss)*(1+miss)))/hypot(*v)
                    roots=[value for value in (center-half,center+half) if 0<=value<=1]
                    if roots:t=float(min(roots))
        elif first_contact and (minimum[2]<0 or minimum[1]==minimum[2]==0):
            low,high=0.,t
            for _ in range(64):
                middle=(low+high)*.5;value=evaluate(middle)
                if value[2]<=0:high=middle
                else:low=middle
            t=high
    q,radius,gap,_=evaluate(t)
    return t,q,radius,hypot(*(q-s)),max(0.,gap)


class _Index:
    def __init__(self, graph, boundary, cancel):
        points, radii = _points(graph, "graph", cancel)
        n = len(points)
        try:
            edges = np.asarray(graph["edges"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("edges must be an integer array of shape (E, 2)") from exc
        if edges.ndim != 2 or edges.shape[1] != 2:
            raise ValueError("edges must have shape (E, 2)")
        m = len(edges)
        edges = _array(graph, "edges", (m, 2), integer=True, cancel=cancel)
        for start in range(0, m, _CHUNK):
            _check(cancel)
            part = edges[start:start + _CHUNK]
            if np.any(part < 0) or np.any(part >= n):
                raise ValueError("edges must reference existing point indices")
        node_ids = _array(graph, "node_ids", (n,), integer=True, positive=True, unique=True, cancel=cancel)
        edge_ids = _array(graph, "edge_ids", (m,), integer=True, positive=True, unique=True, cancel=cancel)
        segment_ids = _array(graph, "segment_ids", (m,), integer=True, positive=True, cancel=cancel)
        components = _array(graph, "node_component_ids", (n,), integer=True, positive=True, cancel=cancel)
        edges = edges.astype(np.intp, copy=False)
        used = np.zeros(n, dtype=bool)
        for start in range(0, m, _CHUNK):
            _check(cancel)
            part = edges[start:start + _CHUNK]
            if np.any(components[part[:, 0]] != components[part[:, 1]]):
                raise ValueError("edge endpoints must share a node_component_ids value")
            used[part.ravel()] = True
        isolated = np.flatnonzero(~used)
        first = np.r_[edges[:, 0], isolated]
        last = np.r_[edges[:, 1], isolated]
        self.p0, self.p1 = points[first], points[last]
        self.r0, self.r1 = radii[first], radii[last]
        self.components = components[first]
        # Keep signed/unsigned ID arrays separate; concatenating can coerce
        # mixed int64/uint64 to float64 and lose scientifically meaningful IDs.
        self.edge_ids, self.segment_ids = edge_ids, segment_ids
        self.isolated_ids = node_ids[isolated]
        self.edge_count = m
        self.target_count = len(np.unique(components))
        self.boundary = boundary
        self.count = len(first)
        self.order = np.arange(self.count)
        self.nodes = []
        _check(cancel)
        self.delta = self.p1 - self.p0
        self.length = _norms(self.delta, cancel)
        if boundary:
            lo = np.minimum(self.p0 - self.r0[:, None], self.p1 - self.r1[:, None])
            hi = np.maximum(self.p0 + self.r0[:, None], self.p1 + self.r1[:, None])
        else:
            lo, hi = np.minimum(self.p0, self.p1), np.maximum(self.p0, self.p1)
        if not (np.isfinite(lo).all() and np.isfinite(hi).all() and np.isfinite(self.length).all()):
            raise ValueError("points/radii produce geometry outside finite float64 range")
        self.lo = np.nextafter(lo, -np.inf)
        self.hi = np.nextafter(hi, np.inf)
        centers = self.p0 * .5 + self.p1 * .5

        def build(start, stop):
            _check(cancel)
            indices = self.order[start:stop]
            low, high = self.lo[indices].min(axis=0), self.hi[indices].max(axis=0)
            node = len(self.nodes)
            self.nodes.append(None)
            left = right = -1
            if stop - start > _LEAF:
                axis = int(np.argmax(high - low))
                middle = (stop - start) // 2
                partition = np.argpartition(centers[indices, axis], middle)
                self.order[start:stop] = indices[partition]
                left = build(start, start + middle)
                right = build(start + middle, stop)
            scale = max(float(np.max(np.abs(low))), float(np.max(np.abs(high))))
            self.nodes[node] = (low, high, scale, start, stop, left, right)
            return node

        if self.count:
            build(0, self.count)
        _check(cancel)

    def _key(self, i):
        edge = i < self.edge_count
        ident = self.edge_ids[i] if edge else self.isolated_ids[i - self.edge_count]
        return int(self.components[i]), 0 if edge else 1, int(ident)

    def _evaluate(self, s, sr, indices):
        """Analytic minimizers of norm(s-p(t))-r(t)-sr, smallest t on flats."""
        p0 = self.p0[indices]
        length = self.length[indices]
        offset = s - p0
        delta = self.delta[indices]
        scale = np.max(np.abs(delta), axis=1)
        scaled = np.divide(delta, scale[:, None], out=np.zeros_like(delta), where=scale[:, None] != 0)
        scaled_offset = np.divide(offset, scale[:, None], out=np.zeros_like(offset), where=scale[:, None] != 0)
        dot = np.einsum("ij,ij->i", scaled_offset, scaled)
        squared = np.einsum("ij,ij->i", scaled, scaled)
        t = np.divide(dot, squared, out=np.zeros_like(dot), where=squared != 0)
        x = t * length
        if self.boundary:
            dr = self.r1[indices] - self.r0[indices]
            h = _norms(offset - t[:, None] * delta)
            regular = (length > 0) & (np.abs(dr) < length)
            # Factoring 1-k*k is stable near |dr|=L, with no L*L overflow.
            k = np.divide(dr[regular], length[regular])
            denominator = np.sqrt((length[regular] - np.abs(dr[regular])) / length[regular]) * np.sqrt(1 + np.abs(k))
            shift = k * h[regular] / denominator
            t[regular] = (x[regular] + shift) / length[regular]
            increasing = ~regular & (dr > 0)
            decreasing = ~regular & (dr <= 0)
            t[increasing] = 1.
            t[decreasing] = 0.
            # At dr=L and h=0 the minimum is flat from the axial projection
            # to endpoint 1. Retain the smallest minimizing parameter.
            flat = (length > 0) & (dr == length) & (h == 0)
            t[flat] = x[flat] / length[flat]
        t = np.clip(t, 0., 1.)
        q = self.p0[indices] + t[:, None] * self.delta[indices]
        radius = (1 - t) * self.r0[indices] + t * self.r1[indices]
        axis = _norms(s - q)
        distance = np.maximum(axis - radius - sr, 0.) if self.boundary else axis
        return t, q, radius, axis, distance

    def query(self, s, sr, cancel, axes=None):
        if not self.count:
            return None
        query_scale = float(np.max(np.abs(s)))

        def bound(node):
            low, high, scale = self.nodes[node][:3]
            delta = np.maximum(np.maximum(low - s, s - high), 0.)
            if axes is not None:
                delta=np.maximum(np.maximum(low-s-axes,s-high-axes),0.)
            distance = hypot(*delta)
            if self.boundary and axes is None:
                distance = max(0., distance - sr)
            # Conservative traversal slack ONLY. Candidate comparisons below
            # use exact final float values with no distance tie tolerance.
            return max(0., distance - 32 * _EPS * max(scale, query_scale, distance))

        heap = [(bound(0), 0)]
        best_key, best = None, None
        visits = 0
        while heap:
            if visits % 32 == 0:
                _check(cancel)
            visits += 1
            lower, node = heappop(heap)
            if best_key is not None and lower > best_key[0]:
                break
            _, _, _, start, stop, left, right = self.nodes[node]
            if left >= 0:
                for child in (left, right):
                    lower = bound(child)
                    if best_key is None or lower <= best_key[0]:
                        heappush(heap, (lower, child))
                continue
            indices = self.order[start:stop]
            if axes is None:
                t, q, radius, axis, distances = self._evaluate(s, sr, indices)
            else:
                values=[_ellipsoid_primitive(s,axes,self.p0[i],self.p1[i],self.r0[i],self.r1[i],cancel) for i in indices]
                t,q,radius,axis,distances=map(np.asarray,zip(*values))
            for j, i in enumerate(indices):
                key = (float(distances[j]), *self._key(int(i)))
                if best_key is None or key < best_key:
                    best_key = key
                    best = (int(i), float(t[j]), q[j], float(radius[j]), float(axis[j]), float(distances[j]))
        _check(cancel)
        return best


def filament_proximity(spots, graph, *, mode="centerline", max_distance=0., cancel=None):
    """Return one nearest main-graph primitive per Spot, in original Spot order.

    ``centerline`` ignores radii in its metric; ``boundary`` minimizes the
    linearly tapered swept-ball gap then clamps it to zero. Equal final
    distances use (component ID, edge-before-isolate, stable primitive ID).
    Thresholds annotate the global nearest match and never restrict search.
    Inputs are read-only; cancellation raises InterruptedError, no partials.
    Explicit XYZ Spot axes use their actual closed ellipsoid; a zero gap uses
    the earliest contact in the original edge orientation. Legacy spheres keep
    their original analytic minimizing parameter.
    """
    if mode not in ("centerline", "boundary"):
        raise ValueError("mode must be centerline or boundary")
    if (isinstance(max_distance, (bool, np.bool_)) or not isinstance(max_distance, Real)
            or not np.isfinite(max_distance) or max_distance < 0):
        raise ValueError("max_distance must be finite and nonnegative")
    if cancel is not None and not callable(cancel):
        raise ValueError("cancel must be callable or None")
    _check(cancel)
    p, radii, ids = _spots(spots, cancel)
    axes=None
    if 'radii_xyz' in spots:
        from weiview.spots.spot_geometry import axes_for_spots
        axes=np.asarray(axes_for_spots(spots),dtype=float)
    index = _Index(graph, mode == "boundary", cancel)
    rows = []
    matched_count = within_count = 0
    max_distance = float(max_distance)
    for number, (s, sr, ident) in enumerate(zip(p, radii, ids)):
        if number % 32 == 0:
            _check(cancel)
        row = dict(id=ident, target_id=None, distance=None, axis_distance=None,
                   within_distance=False, target_edge_id=None, target_segment_id=None,
                   target_node_id=None, edge_t=None, filament_radius=None, spot_radius=float(sr),
                   a_x=float(s[0]), a_y=float(s[1]), a_z=float(s[2]), b_x=None, b_y=None, b_z=None)
        if axes is not None:row['spot_radius_z']=float(axes[number,2])
        ellipsoid_axes=axes[number] if axes is not None and mode=='boundary' and axes[number,0]!=axes[number,2] else None
        best = index.query(s, float(sr), cancel,axes=ellipsoid_axes)
        if best is not None:
            matched_count += 1
            i, t, q, radius, axis, distance = best
            if ellipsoid_axes is not None and distance==0:
                t,q,radius,axis,_=_ellipsoid_primitive(s,ellipsoid_axes,index.p0[i],index.p1[i],index.r0[i],index.r1[i],cancel,first_contact=True)
            row.update(target_id=int(index.components[i]), distance=distance, axis_distance=axis,
                       within_distance=bool(distance <= max_distance), filament_radius=radius)
            within_count += int(row["within_distance"])
            if i < index.edge_count:
                row.update(target_edge_id=int(index.edge_ids[i]), target_segment_id=int(index.segment_ids[i]), edge_t=t)
            else:
                row["target_node_id"] = int(index.isolated_ids[i - index.edge_count])
            a, b = s, q
            if ellipsoid_axes is not None:
                from weiview.spots.spot_geometry import _project_spheroid
                projection,point_distance=_project_spheroid(q-s,ellipsoid_axes)
                a=s+projection
                b=a.copy() if point_distance<=radius else q+(a-q)*(radius/point_distance)
            elif mode == "boundary":
                direction = (q - s) / axis if axis else np.zeros(3)
                if distance == 0:
                    a = b = s + min(float(sr), axis) * direction
                else:
                    a, b = s + sr * direction, q - radius * direction
            for point, side in ((a, "a"), (b, "b")):
                row.update({f"{side}_{key}": float(value) for key, value in zip("xyz", point)})
        rows.append(row)
    _check(cancel)
    return dict(rows=rows, summary=dict(mode=mode, max_distance=max_distance,
        source_count=len(p), target_count=index.target_count, primitive_count=index.count,
        matched_count=matched_count, within_count=within_count, geometry="filament-swept-balls-v1"))
