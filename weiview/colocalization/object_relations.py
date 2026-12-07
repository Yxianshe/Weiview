"""Qt-free exact nearest relations for physical centers and closed solids.

Labels are unions of closed voxel boxes, not smoothed surfaces. Spatial bounds
only prune candidates; max_distance only annotates the final nearest pairing.
See docs/OBJECT_RELATIONS_CORE.md for geometry, costs and cancellation.
"""

from collections.abc import Mapping
from math import hypot
from numbers import Integral, Real

import numpy as np
from scipy.spatial import cKDTree

__all__ = ["nearest_relations", "PointTargetIndex", "ObjectRelationsCancelled"]

_CHUNK = 4096


class ObjectRelationsCancelled(RuntimeError):
    """The caller cancelled a calculation; no partial answer is returned."""


def _check(cancel):
    if cancel is not None and cancel():
        raise ObjectRelationsCancelled("Object relations cancelled")


def _norm(delta):
    # One 3-coordinate hypot avoids order-dependent rounding from sequential
    # binary hypot reductions, which can break exact axis-permutation ties.
    delta = np.asarray(delta)
    if delta.ndim == 1:
        return hypot(*delta)
    return np.fromiter((hypot(*row) for row in delta.reshape(-1, 3)), dtype=float,
                       count=delta.size // 3).reshape(delta.shape[:-1])


def _radius(distance, point):
    # Include the bound itself despite floating-point KDTree/norm rounding.
    scale = max(1., float(distance), float(np.max(np.abs(point))))
    return float(distance) + 16 * np.finfo(float).eps * scale


def _real(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


def _prepare(result, spacing, boundary, cancel):
    if not isinstance(result, Mapping):
        raise ValueError("result must be a mapping")
    if "edges" in result:
        raise ValueError("Filament relations are unsupported")
    rows = result.get("rows")
    if not isinstance(rows, (list, tuple)):
        raise ValueError("result rows must be a list of object mappings")
    ids, centers = [], []
    for start in range(0, len(rows), _CHUNK):
        _check(cancel)
        for row in rows[start:start + _CHUNK]:
            if not isinstance(row, Mapping):
                raise ValueError("rows must contain id/x/y/z mappings")
            ident = row.get("id")
            if (isinstance(ident, (bool, np.bool_)) or not isinstance(ident, Integral)
                    or not 1 <= int(ident) <= np.iinfo(np.uint64).max):
                raise ValueError("row IDs must be positive uint64 integers")
            ids.append(int(ident))
            centers.append([_real(row.get(k), f"row {k}") for k in "xyz"])
    if len(set(ids)) != len(ids):
        raise ValueError("row IDs must be unique")
    obj = dict(ids=np.array(ids, dtype=np.uint64),
               centers=np.asarray(centers, dtype=float).reshape(-1, 3))
    if "labels" not in result:
        if "points" not in result or "radii" not in result:
            raise ValueError("result requires labels or row-aligned points and radii")
        points, radii = np.asarray(result["points"]), np.asarray(result["radii"])
        if (points.shape != (len(ids), 3) or radii.shape != (len(ids),)
                or points.dtype.kind not in "uif" or radii.dtype.kind not in "uif"
                or not np.isfinite(points).all() or not np.isfinite(radii).all()
                or np.any(radii < 0)):
            raise ValueError("spot points/radii must be finite, nonnegative and row-aligned")
        if not np.array_equal(points, obj["centers"]):
            raise ValueError("spot points must agree with row XYZ coordinates")
        obj.update(kind="sphere", p=np.asarray(points, dtype=float), r=np.asarray(radii, dtype=float),
                   owners=np.arange(len(ids)), starts=np.arange(len(ids) + 1))
        if 'radii_xyz' in result:
            from weiview.spots.spot_geometry import axes_for_spots
            axes=np.asarray(axes_for_spots(result),dtype=float)
            obj.update(kind='ellipsoid',axes=axes,r=axes.max(axis=1))
        return obj
    if "points" in result or "radii" in result or 'radii_xyz' in result:
        raise ValueError("result must contain either labels or spots")
    labels = np.asarray(result["labels"])
    if labels.ndim != 3 or labels.dtype.kind not in "ui":
        raise ValueError("labels must be a nonnegative integer ZYX array")
    present, coordinates, values = set(), [], []
    for z in range(labels.shape[0]):
        _check(cancel)
        plane = labels[z]
        unique = np.unique(plane)
        if unique.size and unique[0] < 0:
            raise ValueError("labels must be nonnegative")
        present.update(int(i) for i in unique if i)
        if not boundary or not plane.size:
            continue
        # Six-neighbor interior removal retains every exposed closed box.
        interior = plane != 0
        interior[0, :] = interior[-1, :] = False
        interior[:, 0] = interior[:, -1] = False
        interior[1:, :] &= plane[1:, :] == plane[:-1, :]
        interior[:-1, :] &= plane[:-1, :] == plane[1:, :]
        interior[:, 1:] &= plane[:, 1:] == plane[:, :-1]
        interior[:, :-1] &= plane[:, :-1] == plane[:, 1:]
        if z == 0 or z == labels.shape[0] - 1:
            interior.fill(False)
        else:
            interior &= (plane == labels[z - 1]) & (plane == labels[z + 1])
        y, x = np.nonzero((plane != 0) & ~interior)
        coordinates.append(np.column_stack((x, y, np.full(x.size, z))))
        values.append(plane[y, x].astype(np.uint64, copy=False))
    if present != set(ids):
        raise ValueError("nonzero label IDs must exactly match row IDs")
    obj.update(kind="box", labels=labels)
    if boundary:
        ijk = np.concatenate(coordinates) if coordinates else np.empty((0, 3), dtype=int)
        voxel_ids = np.concatenate(values) if values else np.empty(0, dtype=np.uint64)
        order_ids = np.argsort(obj["ids"])
        owners = order_ids[np.searchsorted(obj["ids"][order_ids], voxel_ids)]
        order = np.argsort(owners, kind="stable")
        owners, ijk = owners[order], ijk[order]
        obj.update(p=ijk * spacing, lo=(ijk - .5) * spacing, hi=(ijk + .5) * spacing,
                   owners=owners, starts=np.searchsorted(owners, np.arange(len(ids) + 1)),
                   r=float(_norm(spacing / 2)))
    return obj


def _point_array(points):
    """Validate physical XYZ query coordinates without changing caller data."""
    points = np.asarray(points)
    if (points.ndim != 2 or points.shape[1] != 3 or points.dtype.kind not in "uif"
            or not np.isfinite(points).all()):
        raise ValueError("points must be a finite real N-by-3 XYZ array")
    return np.asarray(points, dtype=float)


class PointTargetIndex:
    """Reusable snapshot of row centers or a union of closed target solids.

    Geometry preparation, boundary extraction and the KDTree happen once.
    ``query`` returns one unsigned distance per physical XYZ input point;
    points inside a solid have distance zero. Empty targets are rejected.
    Cancellation uses ObjectRelationsCancelled and never returns partial data.
    """

    def __init__(self, target, spacing=(1, 1, 1), *, mode="boundary", cancel=None):
        if mode not in ("center", "boundary"):
            raise ValueError("mode must be center or boundary")
        spacing = np.asarray(spacing)
        if (spacing.shape != (3,) or spacing.dtype.kind not in "uif"
                or not np.isfinite(spacing).all() or np.any(spacing <= 0)):
            raise ValueError("spacing must contain three finite positive XYZ values")
        if cancel is not None and not callable(cancel):
            raise ValueError("cancel must be callable or None")
        _check(cancel)
        self._spacing = spacing.astype(float, copy=True)
        self._mode = mode
        geometry = _prepare(target, self._spacing, mode == "boundary", cancel)
        if not len(geometry["ids"]):
            raise ValueError("target must not be empty")
        # Own the arrays: subsequent edits of the caller's target cannot make
        # the cached tree disagree with the geometry used for exact distances.
        self._geometry = {key: value.copy() if isinstance(value, np.ndarray) else value
                          for key, value in geometry.items()
                          if key in ("kind", "centers", "p", "r", "axes", "lo", "hi", "labels")}
        self._coordinates = self._geometry["centers" if mode == "center" else "p"]
        self._reference_point = self._coordinates[0].copy()
        _check(cancel)
        self._tree = cKDTree(self._coordinates)
        _check(cancel)
        if mode == "boundary":
            self._max_radius = float(np.max(self._geometry["r"]))
            self._equal_radii = (geometry["kind"] == "sphere"
                                 and np.all(self._geometry["r"] == self._max_radius))

    def _solid_distances(self, points, indices):
        geometry = self._geometry
        if geometry["kind"] == "sphere":
            return np.maximum(_norm(points - geometry["p"][indices]) - geometry["r"][indices], 0.)
        if geometry['kind']=='ellipsoid':
            from weiview.spots.spot_geometry import distance_to_ellipsoid
            return distance_to_ellipsoid(points,geometry['p'][indices],geometry['axes'][indices])
        closest = np.maximum(geometry["lo"][indices], np.minimum(points, geometry["hi"][indices]))
        return _norm(points - closest)

    def _inside_labels(self, points):
        # Interior voxels were removed from the surface index. Membership in
        # the full cached label volume recovers all buried zero distances.
        labels = self._geometry["labels"]
        size = np.asarray(labels.shape[::-1])
        grid = points / self._spacing
        valid = np.all((grid >= -.5) & (grid <= size - .5), axis=1)
        inside = np.zeros(len(points), dtype=bool)
        xyz = np.clip(np.floor(grid[valid] + .5), 0, size - 1).astype(np.intp)
        inside[valid] = labels[tuple(xyz[:, ::-1].T)] != 0
        return inside

    def query(self, points, *, cancel=None):
        """Return a new float64 N-vector; no target rebuild or query history."""
        if cancel is not None and not callable(cancel):
            raise ValueError("cancel must be callable or None")
        _check(cancel)
        points = _point_array(points)
        answer = np.empty(len(points), dtype=float)
        for start in range(0, len(points), _CHUNK):
            _check(cancel)
            batch = points[start:start + _CHUNK]
            seeds = self._tree.query(batch)[1]
            if self._mode == "center":
                answer[start:start + len(batch)] = _norm(batch - self._coordinates[seeds])
                continue
            best = self._solid_distances(batch, seeds)
            if self._geometry["kind"] == "box":
                best[self._inside_labels(batch)] = 0.
            # Equal-radius spheres preserve the center-distance ordering.
            # Otherwise a farther center can still give a closer solid.
            if not self._equal_radii and len(self._coordinates)>1:
                for i in np.flatnonzero(best > 0):
                    _check(cancel)
                    point = batch[i]
                    radius = _radius(best[i] + self._max_radius, point)
                    candidates = np.asarray(self._tree.query_ball_point(point, radius), dtype=np.intp)
                    # The exact seed was evaluated in the vector batch above.
                    candidates=candidates[candidates!=seeds[i]]
                    for offset in range(0, len(candidates), _CHUNK):
                        _check(cancel)
                        subset = candidates[offset:offset + _CHUNK]
                        best[i] = min(best[i], float(self._solid_distances(point, subset).min()))
                        if best[i] == 0:
                            break
            answer[start:start + len(batch)] = best
        _check(cancel)
        return answer


def _nearest_centers(a, b, same, cancel):
    """Nearest row index or -1, resolving exact distance ties by full integer ID."""
    answer = np.full(len(a["ids"]), -1, dtype=np.intp)
    if not len(b["ids"]):
        return answer
    tree = cKDTree(b["centers"])
    k = min(2 if same else 1, len(b["ids"]))
    for start in range(0, len(answer), _CHUNK):
        _check(cancel)
        centers = a["centers"][start:start + _CHUNK]
        _, seeds = tree.query(centers, k=k)
        seeds = np.asarray(seeds).reshape(len(centers), k)
        for offset, (point, seed) in enumerate(zip(centers, seeds)):
            i = start + offset
            if same:
                seed = seed[b["ids"][seed] != a["ids"][i]]
            if not seed.size:
                continue
            upper = float(_norm(point - b["centers"][seed[0]]))
            candidates = np.asarray(tree.query_ball_point(point, _radius(upper, point)), dtype=np.intp)
            if same:
                candidates = candidates[b["ids"][candidates] != a["ids"][i]]
            distances = _norm(b["centers"][candidates] - point)
            tied = candidates[distances == distances.min()]
            answer[i] = tied[np.argmin(b["ids"][tied])]
    return answer


def _spot_axes(geometry, indices):
    if geometry['kind']=='ellipsoid':return geometry['axes'][indices]
    radii=np.asarray(geometry['r'][indices])
    return np.broadcast_to(radii[...,None],radii.shape+(3,))


def _distances(a, ai, b, bi):
    if 'ellipsoid' in (a['kind'],b['kind']):
        from weiview.spots.spot_geometry import spheroid_distance, spheroid_box_distance
        if a['kind']!='box' and b['kind']!='box':
            return np.asarray(spheroid_distance(a['p'][ai],_spot_axes(a,ai),b['p'][bi],_spot_axes(b,bi)))
        if a['kind']=='ellipsoid':
            return np.asarray(spheroid_box_distance(a['p'][ai],a['axes'][ai],b['lo'][bi],b['hi'][bi]))
        return _distances(b,bi,a,ai)
    if a["kind"] == b["kind"] == "sphere":
        return np.maximum(_norm(a["p"][ai] - b["p"][bi]) - a["r"][ai] - b["r"][bi], 0.)
    if a["kind"] == "sphere":
        closest = np.maximum(b["lo"][bi], np.minimum(a["p"][ai], b["hi"][bi]))
        return np.maximum(_norm(a["p"][ai] - closest) - a["r"][ai], 0.)
    if b["kind"] == "sphere":
        return _distances(b, bi, a, ai)
    gaps = np.maximum(np.maximum(a["lo"][ai] - b["hi"][bi], b["lo"][bi] - a["hi"][ai]), 0.)
    return _norm(gaps)


def _witness(a, ai, b, bi):
    if 'ellipsoid' in (a['kind'],b['kind']):
        from weiview.spots.spot_geometry import spheroid_closest_points
        if a['kind']!='box' and b['kind']!='box':
            return spheroid_closest_points(a['p'][ai],_spot_axes(a,ai),b['p'][bi],_spot_axes(b,bi))
        if a['kind']=='ellipsoid':
            point=np.clip(a['p'][ai],b['lo'][bi],b['hi'][bi])
            return spheroid_closest_points(a['p'][ai],a['axes'][ai],point,np.zeros(3))
        pb,pa=_witness(b,bi,a,ai)
        return pa,pb
    if a["kind"] == b["kind"] == "sphere":
        ac, bc = a["p"][ai], b["p"][bi]
        ar, br = a["r"][ai], b["r"][bi]
        distance = float(_norm(bc - ac))
        if distance == 0:
            return ac.copy(), ac.copy()
        direction = (bc - ac) / distance
        if distance <= ar + br:
            common = ac + direction * max(0., distance - br)
            return common, common.copy()
        return ac + direction * ar, bc - direction * br
    if a["kind"] == "sphere":
        center, radius = a["p"][ai], a["r"][ai]
        box = np.clip(center, b["lo"][bi], b["hi"][bi])
        distance = float(_norm(box - center))
        sphere = box.copy() if distance <= radius else center + (box - center) * (radius / distance)
        return sphere, box
    if b["kind"] == "sphere":
        pb, pa = _witness(b, bi, a, ai)
        return pa, pb
    alo, ahi, blo, bhi = a["lo"][ai], a["hi"][ai], b["lo"][bi], b["hi"][bi]
    common = np.maximum(alo, blo)
    pa = np.where(ahi < blo, ahi, np.where(bhi < alo, alo, common))
    pb = np.where(ahi < blo, blo, np.where(bhi < alo, bhi, common))
    return pa, pb


def _overlaps(a, b, spacing, same, cancel):
    """Zero-distance witnesses missed by surface boxes (buried solids)."""
    answer = {}
    row_a = {int(ident): i for i, ident in enumerate(a["ids"])}
    row_b = {int(ident): i for i, ident in enumerate(b["ids"])}

    def remember(i, j, point):
        if same and a["ids"][i] == b["ids"][j]:
            return
        if i not in answer or b["ids"][j] < b["ids"][answer[i][0]]:
            answer[i] = (j, point)

    if a["kind"] == b["kind"] == "box":
        for z in range(a["labels"].shape[0]):
            _check(cancel)
            ap, bp = a["labels"][z], b["labels"][z]
            y, x = np.nonzero((ap != 0) & (bp != 0))
            pairs = np.column_stack((ap[y, x].astype(np.uint64), bp[y, x].astype(np.uint64)))
            unique, first = np.unique(pairs, axis=0, return_index=True)
            for (ident_a, ident_b), sample in zip(unique, first):
                remember(row_a[int(ident_a)], row_b[int(ident_b)],
                         np.array([x[sample], y[sample], z]) * spacing)
    elif (a['kind']=='box') != (b['kind']=='box'):
        spheres, boxes = (a, b) if a["kind"] != "box" else (b, a)
        box_rows = row_b if a["kind"] != "box" else row_a
        size = np.array(boxes["labels"].shape[::-1])
        for start in range(0, len(spheres["ids"]), _CHUNK):
            _check(cancel)
            for si in range(start, min(start + _CHUNK, len(spheres["ids"]))):
                point = spheres["p"][si]
                grid = point / spacing
                if np.any(grid < -.5) or np.any(grid > size - .5) or np.any(size == 0):
                    continue
                xyz = np.minimum(np.maximum(np.floor(grid + .5), 0), size - 1).astype(np.intp)
                ident = int(boxes["labels"][tuple(xyz[::-1])])
                if ident:
                    bi = box_rows[ident]
                    i, j = (si, bi) if a["kind"] != "box" else (bi, si)
                    remember(i, j, point.copy())
    return answer


def _boundary_nearest(a, b, spacing, same, cancel):
    count = len(a["ids"])
    answer = [None] * count
    if not count or not len(b["ids"]):
        return answer
    _check(cancel)
    tree = cKDTree(b["p"])
    _check(cancel)
    overlaps = _overlaps(a, b, spacing, same, cancel)
    # Euclidean nearest primitive supplies an initial *upper* bound. It need
    # not be the nearest solid, especially for widely varying sphere sizes.
    seeds = np.empty(len(a["p"]), dtype=np.intp)
    for start in range(0, len(seeds), _CHUNK):
        _check(cancel)
        seeds[start:start + _CHUNK] = tree.query(a["p"][start:start + _CHUNK])[1]
    max_b_radius = float(np.max(b["r"])) if b["kind"] != "box" else b["r"]
    center_tree = None
    for i, ident in enumerate(a["ids"]):
        _check(cancel)
        if same and len(b["ids"]) == 1 and ident == b["ids"][0]:
            continue
        start, stop = a["starts"][i:i + 2]
        best, target_id, best_ai, best_bi, common = np.inf, None, None, None, None
        if i in overlaps:
            j, common = overlaps[i]
            best, target_id = 0., b["ids"][j]
            best_bi = int(b["starts"][j])

        def consider(ai, bi):
            nonlocal best, target_id, best_ai, best_bi, common
            bi = np.asarray(bi, dtype=np.intp)
            ai = np.broadcast_to(ai, bi.shape)
            valid = np.ones(bi.size, dtype=bool)
            candidate_ids = b["ids"][b["owners"][bi]]
            if same:
                valid &= candidate_ids != ident
            if best == 0.:
                valid &= candidate_ids < target_id
            ai, bi, candidate_ids = ai[valid], bi[valid], candidate_ids[valid]
            if not bi.size:
                return
            distances = _distances(a, ai, b, bi)
            distance = float(distances.min())
            tied = np.flatnonzero(distances == distance)
            pick = tied[np.argmin(candidate_ids[tied])]
            bid = candidate_ids[pick]
            if distance < best or (distance == best and (target_id is None or bid < target_id)):
                best, target_id = distance, bid
                best_ai, best_bi, common = int(ai[pick]), int(bi[pick]), None

        for offset in range(start, stop, _CHUNK):
            _check(cancel)
            end = min(stop, offset + _CHUNK)
            consider(np.arange(offset, end), seeds[offset:end])
        if target_id is None:
            # All Euclidean seeds can belong to the excluded self label.
            if center_tree is None:
                center_tree = cKDTree(b["centers"])
            _, js = center_tree.query(a["centers"][i], k=min(2, len(b["ids"])))
            js = np.atleast_1d(js)
            js = js[b["ids"][js] != ident] if same else js
            consider(start, [b["starts"][js[0]]])
        for ai in range(start, stop):
            _check(cancel)
            ar = a["r"][ai] if a["kind"] != "box" else a["r"]
            # For bounding radii ra/rb, solid distance >= |ca-cb|-ra-rb.
            radius = _radius(best + ar + max_b_radius, a["p"][ai])
            candidates = np.asarray(tree.query_ball_point(a["p"][ai], radius), dtype=np.intp)
            for offset in range(0, candidates.size, _CHUNK):
                _check(cancel)
                consider(ai, candidates[offset:offset + _CHUNK])
        j = int(b["owners"][best_bi])
        pa, pb = (common, common.copy()) if common is not None else _witness(a, best_ai, b, best_bi)
        # Rounded spherical endpoint coordinates can remeasure one ULP above
        # the analytic gap. Keep the solid distance for inclusive thresholds;
        # the witness segment agrees to floating-point precision.
        answer[i] = (j, best, pa, pb)
    return answer


def nearest_relations(source, target, spacing=(1, 1, 1), *, mode="center",
                      max_distance=0., same=False, cancel=None):
    """Return ``rows, summary`` with one nearest admissible B for each A.

    mode='center' uses stored physical XYZ row centers. mode='boundary' uses
    spheres / explicit Z-spheroids / closed voxel-box unions; overlaps give zero.
    same=True excludes equal IDs. Exact distance ties choose the smallest B ID.
    max_distance is an inclusive annotation, never a search radius. Undefined
    pair fields are None. Source arrays and rows are never written.

    cancel is an optional zero-argument predicate. A true return raises
    ObjectRelationsCancelled, a RuntimeError, without a partial result.
    """
    if mode not in ("center", "boundary"):
        raise ValueError("mode must be center or boundary")
    spacing = np.asarray(spacing)
    if (spacing.shape != (3,) or spacing.dtype.kind not in "uif"
            or not np.isfinite(spacing).all() or np.any(spacing <= 0)):
        raise ValueError("spacing must contain three finite positive XYZ values")
    spacing = spacing.astype(float)
    max_distance = _real(max_distance, "max_distance")
    if max_distance < 0:
        raise ValueError("max_distance must be nonnegative")
    if not isinstance(same, (bool, np.bool_)):
        raise ValueError("same must be boolean")
    if cancel is not None and not callable(cancel):
        raise ValueError("cancel must be callable or None")
    _check(cancel)
    boundary = mode == "boundary"
    a = _prepare(source, spacing, boundary, cancel)
    b = _prepare(target, spacing, boundary, cancel)
    if a["kind"] == b["kind"] == "box" and a["labels"].shape != b["labels"].shape:
        raise ValueError("label sources must have the same ZYX grid shape")
    _check(cancel)
    if boundary:
        matches = _boundary_nearest(a, b, spacing, same, cancel)
    else:
        indices = _nearest_centers(a, b, same, cancel)
        matches = [None if j < 0 else (j, float(_norm(b["centers"][j] - a["centers"][i])),
                                       a["centers"][i], b["centers"][j])
                   for i, j in enumerate(indices)]
    rows = []
    for i, match in enumerate(matches):
        if i % _CHUNK == 0:
            _check(cancel)
        row = dict(id=int(a["ids"][i]), target_id=None, distance=None,
                   center_distance=None, within_distance=False)
        pa, pb = a["centers"][i], (None, None, None)
        if match is not None:
            j, distance, pa, pb = match
            row.update(target_id=int(b["ids"][j]), distance=distance,
                       center_distance=float(_norm(b["centers"][j] - a["centers"][i])),
                       within_distance=bool(distance <= max_distance))
        row.update({f"a_{axis}": float(value) for axis, value in zip("xyz", pa)})
        row.update({f"b_{axis}": None if value is None else float(value) for axis, value in zip("xyz", pb)})
        rows.append(row)
    _check(cancel)
    return dict(rows=rows, summary=dict(mode=mode, max_distance=max_distance,
                                       source_count=len(a["ids"]), target_count=len(b["ids"]),
                                       matched_count=sum(r["target_id"] is not None for r in rows),
                                       within_count=sum(r["within_distance"] for r in rows)))
