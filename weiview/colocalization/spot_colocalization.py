"""Qt-free complete colocalization of two or three physical XYZ spot sources.

Spatial bounds only select candidates. The final closed-threshold predicate is
one scalar math.hypot(dx, dy, dz). See docs/SPOT_COLOCALIZATION_CORE.md for
schemas, float64 coordinates, cancellation and output-sensitive memory costs.
"""

from itertools import combinations
from math import hypot, inf, isfinite, nextafter
from numbers import Integral, Real

import numpy as np
from scipy.spatial import cKDTree

__all__ = ["colocalize_spots"]

_CHUNK = 256
_UINT64_MAX = 2**64 - 1
_GEOMETRY = (
    "Physical XYZ centers in float64; math.hypot(dx, dy, dz) <= max_distance "
    "(inclusive). Two sources: all qualifying pairs. Three sources: all complete "
    "AB/AC/BC three-edge triangles. Clusters are connected components of accepted "
    "edges; no radius or voxel-spacing adjustment."
)


def _check(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("Spot colocalization cancelled")


def _coordinates(source, cancel):
    # Preserve integers in mixed Python rows before NumPy could coerce them to
    # float. Already-float arrays have already chosen their physical precision.
    try:
        raw = np.asarray(source) if isinstance(source, np.ndarray) else np.asarray(source, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError("points must be a finite real N-by-3 XYZ array") from exc
    if raw.ndim != 2 or raw.shape[1] != 3 or raw.dtype.kind not in "uifO":
        raise ValueError("points must be a finite real N-by-3 XYZ array")
    coordinates = np.empty(raw.shape, dtype=np.float64)
    for start in range(0, len(raw), _CHUNK):
        _check(cancel)
        block = raw[start:start + _CHUNK]
        if raw.dtype.kind == "f":
            # Wider floats are interpreted at the specified float64 precision;
            # their conversion must still produce finite physical coordinates.
            with np.errstate(over="ignore", invalid="ignore"):
                coordinates[start:start + len(block)] = block
            if not np.isfinite(coordinates[start:start + len(block)]).all():
                raise ValueError("points must be finite in float64")
            continue
        for offset, row in enumerate(block):
            for axis, value in enumerate(row):
                if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                    raise ValueError("points must contain finite real coordinates")
                try:
                    converted = float(value)
                except (ValueError, OverflowError) as exc:
                    raise ValueError("coordinate is not finite in float64") from exc
                if not isfinite(converted):
                    raise ValueError("points must be finite in float64")
                if isinstance(value, Integral) and int(converted) != int(value):
                    raise ValueError("integer coordinate cannot be represented exactly as float64")
                coordinates[start + offset, axis] = converted
    return coordinates


def _identifiers(source, count, cancel):
    try:
        raw = np.asarray(source, dtype=object)
    except (TypeError, ValueError) as exc:
        raise ValueError("IDs must be row-aligned positive uint64 integers") from exc
    if raw.ndim != 1 or len(raw) != count:
        raise ValueError("IDs must be row-aligned positive uint64 integers")
    result, seen = [], set()
    for start in range(0, count, _CHUNK):
        _check(cancel)
        for value in raw[start:start + _CHUNK]:
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
                    or not 1 <= int(value) <= _UINT64_MAX):
                raise ValueError("IDs must be positive uint64 integers")
            value = int(value)
            if value in seen:
                raise ValueError("IDs must be unique within each source")
            seen.add(value)
            result.append(value)
    return result


def _tree(points, cancel):
    _check(cancel)
    try:
        tree = cKDTree(points)
    except (ValueError, OverflowError, FloatingPointError):
        # Finite float64 coordinates can exceed the tree's internal arithmetic.
        # Do not catch MemoryError or cancellation and return a partial result.
        tree = None
    _check(cancel)
    return tree


def _edges(a, b, tree, radius, threshold, cancel):
    # A Chebyshev box is a conservative superset of the Euclidean sphere and
    # avoids powers/squared-distance overflow in spatial candidate generation.
    # One outward ULP changes candidates only, never the acceptance threshold.
    bound = nextafter(radius, inf)
    for ia, point in enumerate(a):
        _check(cancel)
        if tree is None:
            candidates = range(len(b))
        else:
            try:
                candidates = tree.query_ball_point(point, bound, p=inf, eps=0., return_sorted=True)
            except (ValueError, OverflowError, FloatingPointError):
                candidates = range(len(b))
        _check(cancel)
        ax, ay, az = map(float, point)
        for offset, ib in enumerate(candidates):
            if offset % _CHUNK == 0:
                _check(cancel)
            target = b[ib]
            # Python float subtraction may become inf for opposite extremes;
            # hypot then excludes the pair under any finite threshold, without
            # NumPy overflow warnings or an overflowing squared distance.
            distance = hypot(ax - float(target[0]), ay - float(target[1]), az - float(target[2]))
            if distance <= threshold:
                yield ia, int(ib), distance


def _triangles(tables, identifiers, cancel):
    ac, bc = {}, {}
    for table, adjacency in ((tables[0, 2], ac), (tables[1, 2], bc)):
        for index, ((i, j), row) in enumerate(table.items()):
            if index % _CHUNK == 0:
                _check(cancel)
            adjacency.setdefault(i, {})[j] = row
    triples = []
    for (ia, ib), ab in tables[0, 1].items():
        _check(cancel)
        ca, cb = ac.get(ia, {}), bc.get(ib, {})
        for offset, ic in enumerate(sorted(ca.keys() & cb.keys())):
            if offset % _CHUNK == 0:
                _check(cancel)
            ar, br = ca[ic], cb[ic]
            ab["in_colocalization"] = ar["in_colocalization"] = br["in_colocalization"] = True
            triples.append(dict(id_a=identifiers[0][ia], id_b=identifiers[1][ib],
                                id_c=identifiers[2][ic], index_a=ia, index_b=ib, index_c=ic,
                                distance_ab=ab["distance"], distance_ac=ar["distance"],
                                distance_bc=br["distance"], cluster_id=None))
    return triples


def _components(pairs, triples, identifiers, cancel):
    parent, size = {}, {}

    def find(node):
        root = node
        while parent[root] != root:
            root = parent[root]
        while node != root:
            previous = parent[node]
            parent[node] = root
            node = previous
        return root

    for index, row in enumerate(pairs):
        if index % _CHUNK == 0:
            _check(cancel)
        if not row["in_colocalization"]:
            continue
        a, b = (row["source_a"], row["index_a"]), (row["source_b"], row["index_b"])
        for node in (a, b):
            if node not in parent:
                parent[node], size[node] = node, 1
        ra, rb = find(a), find(b)
        if ra != rb:
            if size[ra] < size[rb]:
                ra, rb = rb, ra
            parent[rb] = ra
            size[ra] += size[rb]
    groups = {}
    for index, node in enumerate(parent):
        if index % _CHUNK == 0:
            _check(cancel)
        root = find(node)
        source, position = node
        identity = (source, identifiers[source][position])
        if root not in groups:
            groups[root] = dict(minimum=identity, counts=[0] * len(identifiers))
        group = groups[root]
        group["minimum"] = min(group["minimum"], identity)
        group["counts"][source] += 1
    clusters, root_ids = [], {}
    for cid, (root, group) in enumerate(sorted(groups.items(), key=lambda item: item[1]["minimum"]), 1):
        if cid % _CHUNK == 1:
            _check(cancel)
        root_ids[root] = cid
        counts = group["counts"]
        clusters.append(dict(cluster_id=cid, source_counts=counts, member_count=sum(counts)))
    for index, row in enumerate(pairs):
        if index % _CHUNK == 0:
            _check(cancel)
        if row["in_colocalization"]:
            row["cluster_id"] = root_ids[find((row["source_a"], row["index_a"]))]
    for index, row in enumerate(triples):
        if index % _CHUNK == 0:
            _check(cancel)
        row["cluster_id"] = root_ids[find((0, row["index_a"]))]
    members = []
    for source, values in enumerate(identifiers):
        matched, unmatched, matched_ids, unmatched_ids = [], [], [], []
        for index, value in enumerate(values):
            if index % _CHUNK == 0:
                _check(cancel)
            if (source, index) in parent:
                matched.append(index)
                matched_ids.append(value)
            else:
                unmatched.append(index)
                unmatched_ids.append(value)
        members.append(dict(source_index=source, matched_ids=matched_ids, unmatched_ids=unmatched_ids,
                            matched_indices=matched, unmatched_indices=unmatched))
    return members, clusters


def colocalize_spots(points, ids, max_distance, *, cancel=None):
    """Return complete pairs, triples, source members, clusters and summary.

    ``points``/``ids`` contain two or three aligned sources. Coordinates are
    finite physical XYZ and interpreted as float64; integer coordinates must
    convert exactly. IDs remain exact Python integers (1..2**64-1), unique only
    within their source. Inputs are never modified. A true zero-argument cancel
    predicate raises InterruptedError; no partial result is returned.
    """
    if cancel is not None and not callable(cancel):
        raise ValueError("cancel must be callable or None")
    _check(cancel)
    try:
        count = len(points)
        if count not in (2, 3) or len(ids) != count:
            raise ValueError("points and ids must contain two or three aligned sources")
    except TypeError as exc:
        raise ValueError("points and ids must be sequences of two or three sources") from exc
    if isinstance(max_distance, (bool, np.bool_)) or not isinstance(max_distance, Real):
        raise ValueError("max_distance must be a finite nonnegative real number")
    try:
        radius = float(max_distance)
    except (ValueError, OverflowError) as exc:
        raise ValueError("max_distance must be finite in float64") from exc
    if not isfinite(radius) or max_distance < 0:
        raise ValueError("max_distance must be a finite nonnegative real number")
    # Preserve the closed predicate for integers between adjacent float64
    # values; NumPy integer comparisons would otherwise coerce back to float.
    threshold = int(max_distance) if isinstance(max_distance, Integral) else max_distance
    coordinates, identifiers = [], []
    for source, values in zip(points, ids):
        array = _coordinates(source, cancel)
        coordinates.append(array)
        identifiers.append(_identifiers(values, len(array), cancel))
    pairs, tables, trees = [], {}, {}
    for sa, sb in combinations(range(count), 2):
        _check(cancel)
        a, b = coordinates[sa], coordinates[sb]
        table = tables[sa, sb] = {}
        if not len(a) or not len(b):
            continue
        if sb not in trees:
            trees[sb] = _tree(b, cancel)
        for ia, ib, distance in _edges(a, b, trees[sb], radius, threshold, cancel):
            row = dict(source_a=sa, source_b=sb, id_a=identifiers[sa][ia], id_b=identifiers[sb][ib],
                       index_a=ia, index_b=ib, distance=distance,
                       a_x=float(a[ia, 0]), a_y=float(a[ia, 1]), a_z=float(a[ia, 2]),
                       b_x=float(b[ib, 0]), b_y=float(b[ib, 1]), b_z=float(b[ib, 2]),
                       in_colocalization=count == 2, cluster_id=None)
            pairs.append(row)
            table[ia, ib] = row
    triples = _triangles(tables, identifiers, cancel) if count == 3 else []
    members, clusters = _components(pairs, triples, identifiers, cancel)
    accepted_count = 0
    for index, row in enumerate(pairs):
        if index % _CHUNK == 0:
            _check(cancel)
        accepted_count += row["in_colocalization"]
    summary = dict(source_counts=[len(a) for a in coordinates],
                   matched_counts=[len(m["matched_ids"]) for m in members],
                   unmatched_counts=[len(m["unmatched_ids"]) for m in members],
                   pair_count=len(pairs), accepted_pair_count=accepted_count,
                   triple_count=len(triples), cluster_count=len(clusters), geometry_definition=_GEOMETRY)
    _check(cancel)
    return dict(pairs=pairs, triples=triples, members=members, clusters=clusters, summary=summary)
