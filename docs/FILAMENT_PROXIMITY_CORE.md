# Filament proximity core

2026-11-01: [Ellipsoid Spots integration](ELLIPSOID_FILAMENT.md) adds actual XYZ geometry, scalar projection, earliest feasible overlap contact and native/IO evidence. Legacy spheres and centerline arithmetic remain unchanged; the sections describing analytic sphere minima below apply to that legacy path.

Task1 of `docs/superpowers/plans/2026-10-29-filament-proximity.md`.
Contract: `docs/superpowers/specs/2026-10-29-filament-proximity.md`.
This module implements physical continuous main-graph geometry. It makes no
claim about vendor numerical equivalence, biological accuracy, or the surface
of the triangulated filament renderer. Host/UI/preview acceptance belongs to
the other owners.

```python
from weiview.filament_proximity import filament_proximity

result = filament_proximity(spots, graph, mode="boundary", max_distance=0.75,
                            cancel=cancel_predicate)
rows, summary = result["rows"], result["summary"]
```

## Input and output contract

No Qt, VTK, image volume, labels, or voxel-spacing argument is used. The only
legacy runtime import outside the standard library is NumPy. The new ellipsoid
path also uses the project's existing SciPy scalar root solver on demand.
Points and radii are already physical XYZ; metadata spacing is never reapplied.

Spots contain `points(N,3)`, `radii(N)`, and row-aligned `rows` with `id,x,y,z`.
IDs are unique positive integers through `2**64-1`, never floats or booleans.
Row coordinates must equal their corresponding points. Graph contains
`points(V,3)`, `radii(V)`, integer index `edges(E,2)`, unique positive
`node_ids(V)` and `edge_ids(E)`, positive `segment_ids(E)`, and positive
`node_component_ids(V)`. An edge's endpoint components must agree. Signed and
unsigned integer ID arrays are supported without conversion through float64
or signed int64; returned IDs are exact Python `int` values. ID arrays need not
be sorted. Segment/component IDs may repeat. Geometry must be finite and radii
nonnegative. Empty arrays retain these shapes, including `(0,3)` and `(0,2)`.
Malformed arrays, options, rows, or indices raise field-specific `ValueError`.

Only main `points/edges/radii` define geometry. All edge annotations remain
edges. Soma, seed, spine, head, path, labels, rows, and scientific metadata
attached separately are not inferred as additional geometry. Graph rows are
borrowed metadata and are neither required for this computation nor rewritten.
Each main edge is one primitive; each node not referenced by an edge is one
isolated-node primitive. Coincident edges/nodes and zero-length edges remain
real primitives. Component IDs are taken from the graph, never reassigned by
row order or recalculated from connectivity.

There is one output row per Spot, in input order:

| Fields | Meaning |
| --- | --- |
| `id`, `target_id` | Spot ID and selected graph component ID |
| `distance`, `within_distance` | Global nearest metric and inclusive `distance <= max_distance` |
| `axis_distance` | Center-to-axis distance at the selected primitive and minimizing parameter |
| `target_edge_id`, `target_segment_id` | Original stable edge and segment IDs, or `None` for an isolated node |
| `target_node_id` | Original node ID for an isolated node only; `None` for edges, including endpoint hits |
| `edge_t` | Original oriented-edge parameter in `[0,1]`; `None` for isolated nodes |
| `filament_radius`, `spot_radius` | Interpolated node radius and input Spot radius |
| `a_x,a_y,a_z`, `b_x,b_y,b_z` | Physical finite witness endpoints; length equals distance to floating-point precision |

An empty graph produces `None` for target/distance/axis/target-ID/parameter/
filament-radius/B-witness fields, `within_distance=False`, and retains the Spot
ID, center in A, and radius. Empty Spots produce no rows while still validating
the graph and counting its components/primitives.

Summary keys are exactly `mode,max_distance,source_count,target_count,
primitive_count,matched_count,within_count,geometry`, with
`geometry="filament-swept-balls-v1"`. `target_count` counts unique component IDs
among main nodes, not metadata rows. Matched means a nearest primitive exists;
within means its final distance meets the threshold. `max_distance` is a finite
nonnegative annotation threshold and never restricts the nearest search.

## Analytic geometry and tie semantics

For each edge, set `d=p1-p0`, `L=|d|`, `dr=r1-r0`, `q(t)=p0+t*d`, and
`r(t)=(1-t)*r0+t*r1`, for `0 <= t <= 1`.

Centerline minimizes `|s-q(t)|` by finite-segment projection; zero-length edges
choose `t=0`. Spot/filament radii do not affect this metric. A witness is the
Spot center and its selected axis point. The returned filament radius still
interpolates at the selected parameter.

Boundary minimizes the convex function `f(t)=|s-q(t)|-r(t)-spot_radius` and then
returns `max(f(t),0)`. This is exactly the separation from the union of closed
balls with linearly interpolated radii, with isolated-node balls included.
For `L>0`, write `x` for the axial projection and `h` for perpendicular distance.
If `|dr|<L`, stationarity gives

```text
k = dr / L
t = clamp((x + k*h/sqrt(1-k*k)) / L, 0, 1)
```

The code factors the denominator near `|k|=1` and uses scaled segment dot
products and three-argument `hypot`, avoiding squared-length overflow. If
`dr>=L`, endpoint 1's ball contains all other balls; if `dr<=-L`, endpoint 0's
ball contains them. When `dr=L` and `h=0`, the minimum is flat and the smallest
minimizing `t=clamp(x/L,0,1)` is used. The decreasing flat case chooses `t=0`.
A zero-length edge chooses its larger-radius endpoint, choosing `t=0` if equal.
An on-axis interior minimum is the axial projection. No sampling is used.

Equal **final** floating-point distances use the tuple `(component ID,
edge-before-isolated-node, stable primitive ID)`. In particular, overlapping
primitives all have zero gap: deeper penetration and smaller axis distance
provide no preference. There is no absolute distance tie tolerance. Endpoints
retain the input edge orientation; a unique separated minimizer maps to `1-t`
when its edge is reversed. Nonunique analytic flats keep the legacy rule below;
new nonspherical overlap chooses the earliest contact in each stored direction,
which need not map to the same physical point or to `1-t`.
Within one primitive, flat analytic minima use the smallest parameter.

For positive boundary gaps, witnesses lie on the facing Spot and selected
filament-ball surfaces. At overlap, both witnesses use one point in the
intersection: from Spot center toward the selected ball center by
`min(spot_radius,axis_distance)`; coincident centers use that center. Boundary
`axis_distance` is not a second global centerline query.

## Exact candidate index, cost, and cancellation

A balanced AABB hierarchy contains all edge or isolated-node primitives. An
edge's swept-ball bounds are the componentwise min/max of `p0 +/- r0` and
`p1 +/- r1`: these endpoint extrema enclose every interpolated ball because
each coordinate bound is affine in `t`. Centerline bounds use endpoints alone.
Ancestor bounds enclose their children. Distance to a box is a lower bound;
boundary mode subtracts the Spot radius and clamps that bound at zero.

Traversal uses a priority queue and evaluates leaves of at most 16 primitives
analytically. A branch can be discarded only when its conservative lower bound
strictly exceeds the best final distance. Equality remains admissible for
stable-ID and zero-gap ties. Outward-rounded boxes plus scale-relative traversal
slack preserve candidates near floating-point boundaries; that slack never
enters candidate distance comparisons or tie decisions. There is no nearest-k,
nearest-node, midpoint-only, threshold-limited, or dense `N*E` computation.

Auxiliary storage is `O(V+P+N)` including returned rows, where
`P=E+isolated_nodes`; per-leaf analytic scratch is bounded. Median hierarchy
construction costs `O(P log P)`. Well-separated queries prune most primitives;
the worst case remains `O(N*P)` when many boxes overlap, including extensive
zero-gap ties. This is an exact bound/index, not a guarantee of sublinear time
on every graph. A new index is constructed on each public call; no input cache
or stale-source binding is owned here.

Inputs, array writeability flags, rows, and metadata are never modified.
Concurrent caller mutation during a call is not synchronized; the workflow
owner is responsible for source adoption and cached-result guards.
`cancel` must be callable or `None`; a true return raises `InterruptedError`
without a partial result. Checks occur on entry/finalization, at most every
4096 validation/norm/Spot-row items, every hierarchy node build, every 32
visited query nodes (at most 512 leaf primitives), and between queries. Native
NumPy allocation/reduction/partition/unique calls complete before the next
check; this is bounded Python work, not a wall-clock interruption guarantee.

Float64 arithmetic is used for geometry, with exact integer IDs. Analytic
exactness describes the continuous model, not arbitrary-precision arithmetic.
Normal floating-point conditioning and witness cancellation at very large
absolute coordinates still apply. Derived extents/edge lengths that exceed
finite float64 range are rejected. Tests cover rescaling a tapered literal
case by `1e-120` and `1e120`; these are numerical checks, not a universal
precision guarantee.

## Verification and evidence

Formal evidence is under `results/filament-proximity-20261029`, all with prefix
`proximity-core-`. Scratch is exclusively
`temp/filament-proximity-20261029/core`. PowerShell runners set process
`TMP/TEMP/TMPDIR` to that scratch path and `PYTHONIOENCODING=utf8`, use the
project `.venv/Scripts/python.exe -B`, disable pytest cache, and assign unique
basetemp names. Raw stdout/stderr, commands, and numeric exits are retained.

Initial RED: 79 failing tests due to the absent core, exit 1; the exact initial
test source is `proximity-core-red-tests.py`. First implementation run retained
one failure: unit-vector projection rounded an oblique half parameter below
`0.5`. Scaled dot-product projection fixed that case, without loosening the
literal assertion. The first green run passed 113 narrow checks. Expanded
coverage adds cross-leaf zero/equal-distance ties, adjacent large uint64 IDs
mixed with signed IDs, coordinate scaling, and an evaluation spy proving
cancellation interrupts candidate traversal after at most 512 primitives.

The maintained tests include literal tapered, oblique, isolated, nested-ball,
coincident/zero-length, on-axis, tangent, endpoint, empty, inclusive-threshold,
no-tolerance tie, permutation/orientation, readonly-input, validation, and
cancellation cases. Random small graphs compare every primitive against an
independent SciPy convex scalar minimizer plus endpoints, including isolated
nodes. Stable-ID ties/kinks have literal oracles rather than relying on the
numerical minimizer. Old narrow checks are `tests/test_filament_graph.py` and
`tests/test_filament_io.py`; these are run without modification. No full suite,
GUI, dependency installation, resource edit, or filesystem cleanup is performed
by this owner.

Reproduce narrow checks with a fresh run name:

```powershell
& results/filament-proximity-20261029/proximity-core-run-checks.ps1 -Run 'handoff-verify-01'
& results/filament-proximity-20261029/proximity-core-run-benchmark.ps1 -Run 'benchmark-repro-01'
```

The benchmark's formal Python source is `proximity-core-benchmark.py`. It
constructs deterministic physical sinusoidal/oblique polylines, varying radii,
and isolated nodes, and compares every query against separately implemented
exhaustive analytic minimization of every primitive. It never calls private
core helpers. Seed is 193225; both modes are measured at 256/1024 Spots and
5096/20336 primitives. Indexed and exhaustive timing each include their own
preparation. Allocation uses a separate indexed rerun under `tracemalloc`,
excluding existing input arrays and including the index and returned rows.
It measures tracked allocations, not whole-process peak RSS. Timing uses one
observation per case, with no speed pass/fail gate. JSON retains actual counts,
times, errors, and byte peaks. The smaller centerline case can favor exhaustive
vectorization because index overhead is real.

The initial larger comparison had zero primitive-ID mismatches, maximum
distance discrepancy `2.23e-14`, and maximum witness-length discrepancy
`9.23e-14`. One hypothetical float64 `1024*20336` distance matrix alone would
require 166592512 bytes; no such matrix is allocated. Final measurements and
direct byte counts/source copies are retained in the final evidence, which
supersedes earlier timing observations after the last source edit.

Execution ruling: this is the explicitly assigned non-Git shared checkout.
Only Task1's three new maintained files and its prefixed evidence are owned
here. Git/worktree scripts, additional task execution, full-suite runs, and
cleanup from generic skills are superseded by the user's explicit scope.
