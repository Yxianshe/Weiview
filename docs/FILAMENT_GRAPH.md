# Filament graph core

`weiview.filament_graph` is a CPU-only NumPy/SciPy module. It has no Qt, VTK,
window, renderer, path-search or file-IO dependency. This is an independently
defined graph editor and radius model. Reference software supplies observable
behaviour only; no proprietary algorithm equivalence or biological accuracy is
claimed. `edge_type=1` means a manually assigned spine annotation.

## API

```python
build_graph(points, edges, *, spacing=(1,1,1), volume=None, radii=None,
            node_ids=None, edge_ids=None, edge_types=None, meta=None)
delete_edges(graph, edge_ids, *, spacing=(1,1,1), volume=None)
cut_edge_at(graph, edge_id, fraction, *, spacing=(1,1,1), volume=None)
connect_nodes(graph, start_id, end_id, *, radius=None, edge_type=0,
              spacing=(1,1,1), volume=None)
append_path(graph, path, *, start_id=None, end_id=None, radius=1,
            edge_type=0, spacing=(1,1,1), volume=None)
set_edge_type(graph, edge_ids, edge_type, *, spacing=(1,1,1), volume=None)
prune_terminal_branches(graph, min_length, *, spacing=(1,1,1), volume=None)
refit_radii(graph, volume, threshold, spacing=(1,1,1))
```

Every call returns a new dictionary with owned, read-only arrays and new
statistics. Input arrays, raw volume and the previous graph are never modified.
Containers and row dictionaries remain ordinary Python objects for UI and bundle
serialization; callers must treat them as snapshot data. Read-only array flags
prevent accidental writes, not deliberate circumvention. The core retains no
reference to the raw volume. Pass the source volume and its XYZ spacing to each
edit when fresh intensity statistics are wanted; omitting the volume gives
unavailable intensity statistics, never stale legacy measurements.

## Exact data contract

| Key | Shape / type | Meaning |
| --- | --- | --- |
| `points` | float64 N×3 | Physical XYZ coordinates, index zero at the volume origin |
| `edges` | int64 M×2 | Zero-based point indices; unique undirected edges, no self edges |
| `radii` | float64 N | Finite, nonnegative physical **node** radii; default 1 |
| `node_ids` | int64 N | Unique positive stable IDs; default 1…N |
| `edge_ids` | int64 M | Unique positive stable IDs; default 1…M |
| `edge_types` | uint8 M | 0=segment, 1=spine annotation; default 0 |
| `segment_ids` | int64 M | Branch ID for each edge, minimum stable edge ID of that branch |
| `node_degrees` | int64 N | Degree in the complete undirected graph, regardless of type |
| `node_component_ids` | int64 N | Component ID for each node, minimum stable node ID in that component |
| `rows` | list of dict | Component statistics sorted by `id` |
| `branches` | list of dict | Homogeneous maximal paths sorted by `id` |
| `filament_meta` | dict | Deep copy of input `meta`, including all unknown JSON metadata |

`filament_meta` always includes integer `version=1`, `next_node_id` and
`next_edge_id`. Missing counters default to current maximum ID + 1, or 1 for an
empty array. Supplied counters must be positive and strictly above every current
corresponding ID; unsupported versions and invalid counters raise `ValueError`.
Edits preserve counters after deletion, including deletion of all edges, and
allocate monotonically from them. Live IDs must fit signed int64; exhausted
allocation raises `ValueError`. Persist the arrays **and counters** together:
discarding metadata cannot preserve the history of removed IDs. Initial
`build_graph` assigns default IDs only if none were supplied; rebuilding an
existing graph must supply its stable IDs and metadata.

Nested metadata such as `display={tubes, show_segments, show_spines, color_by}`,
`threshold`, and `source` provenance is deep-copied by build and every edit.
Core operations do not interpret display metadata. `refit_radii` additionally
sets `radius_refit={method:'padded_physical_edt', threshold:float,
spacing:[sx,sy,sz], boundary:'background_voxel_centers'}`; all other metadata is
preserved.

## Components, branches, terminal definitions and cycles

0.87 point cutting preserves both sides of the centerline and linear radii by introducing coincident, disconnected endpoints; shared endpoints detach just the hit edge. Original IDs remain and new IDs use persistent counters. Length/frustum volume are conserved, node-sampling statistics recompute, changed branch labels and all predictions are invalidated. [Full cut contract](FILAMENT_POINT_CUT.md) / [evidence](UPDATE_0_87.md).

Components use the full graph, including isolated nodes. A branch continues
through a node only when its **full graph degree is exactly two** and its two
incident edge types match. It ends at every other node. Thus annotation changes
split branches without creating physical graph endpoints. Every edge belongs
to exactly one branch. Branch and component IDs can change after a split/merge,
as they are minima of the current members; node and edge IDs stay stable.

An open branch is oriented from the smaller stable endpoint node ID. A pure
homogeneous degree-two ring starts at its minimum stable node ID, choosing the
direction with the smaller first incident stable edge ID. A closed branch
attached to a junction starts at that junction, again choosing the smaller first
edge ID. These choices do not depend on input edge order or edge orientation.

`is_cycle` means that this branch's ordered walk returns to its starting node.
It includes a loop attached to a junction. A mixed-type graph cycle may comprise
several open branches; its component still has positive `cycle_rank`. A branch
is terminal only if it is open and at least one endpoint has **full graph degree
one**. A standalone open line is terminal at both ends; junction-to-junction
branches, type boundaries, isolated nodes and closed walks are not terminals.
`terminal_node_ids` contains the sorted stable IDs of such degree-one endpoints.

`prune_terminal_branches` selects branches from the original snapshot with
`is_terminal` and `length < min_length`, then cuts all selected edges at once.
Equality is retained. Newly terminal branches are not pruned in that call.
Closed branches and every edge on a graph cycle are preserved. This is not
recursive morphology pruning.

## Exact row fields and measurement semantics

Both component and branch rows contain:

`node_count`, `edge_count`, `x`, `y`, `z`, `length`, `tube_volume`,
`mean_radius`, `min_radius`, `max_radius`, `centerline_sample_count`,
`centerline_mean_intensity`, `centerline_min_intensity`,
`centerline_max_intensity`, `centerline_sum_intensity`.

Component rows additionally contain:

`id`, `branch_count`, `endpoint_count`, `junction_count`, `cycle_rank`.

Branch rows additionally contain:

`id`, `component_id`, `edge_type`, `node_ids`, `edge_ids`, `start_node_id`,
`end_node_id`, `is_cycle`, `is_terminal`, `terminal_node_ids`.

Branch `node_ids`/`edge_ids` are stable IDs in walk order. A closed walk repeats
the start node at the end; `node_count`, radius summaries, centroid and samples
count that node only once. Shared junction nodes count once within each incident
branch but only once in their component; branch sample counts therefore need
not sum to component sample counts. `cycle_rank = edge_count - node_count + 1`
for each connected component. An isolated node has degree zero, no branch, zero
length/tube estimate and cycle rank zero.

Coordinates are already physical: spacing **does not multiply points or edge
lengths again**. `length` is the sum of Euclidean edge lengths, each counted
once. `x,y,z` are the unweighted mean of member node positions. Radius summaries
are likewise unweighted node summaries. The tube estimate sums the conical
frustum model `π L (r0² + r0 r1 + r1²) / 3` per edge, without end caps or junction
overlap correction. It is not segmented volume or a union of swept tubes.

Raw intensity statistics sample the supplied ZYX volume only at member nodes:
divide physical XYZ by XYZ spacing, round to the nearest voxel centre with half
ties toward the positive direction, and look up the original sample. Points
outside the voxel-centre extent `[0, shapeXYZ-1]` are excluded. Only machine-precision boundary roundoff (eight scaled float64 epsilons) is clamped back to a legal boundary centre; a genuine exterior point remains excluded.
NaN/Inf samples are excluded. Distinct nodes count independently even when they
round to the same voxel. No along-edge resampling, tube-region integration,
background correction or length weighting occurs. If no finite sample exists,
the count is zero and all four intensity summaries are `None`. These are **raw
sampled centerline statistics**, never whole-segmentation measurements. In
particular there is no ambiguous `volume`, `voxel_count` or `mean_intensity`
field copied from legacy segmentation rows.

## Edit and radius conventions

Deletes remove nodes made unused by the cut, compact point indices and preserve
surviving IDs. Nodes already isolated before the edit remain valid. Unknown
requested IDs raise `ValueError`; an empty edge selection is a fresh snapshot.
Connect rejects self/duplicate edges. `radius=None` preserves both endpoint
radii; an explicit radius changes both shared endpoint node radii, consequently
affecting every incident tube estimate. Connect does not insert intermediate
nodes. `append_path` requires at least two physical points. Explicit `start_id`
and `end_id` pin the first/last path sample to those existing nodes, preserving
their positions and radii; new samples receive `radius`. There is no nearest-node
merge. Equal coordinates alone do not merge nodes. Named equal start/end IDs
can close a path when its intervening edges remain valid and unique. Retyping
changes annotations and branch decomposition while preserving geometry and IDs.

Refit thresholds the raw volume with `isfinite(volume) & (volume > threshold)`,
pads one layer of background voxels on every face, then computes SciPy EDT with
physical ZYX sampling. Node radii sample that distance map with the same nearest
centre rule; outside nodes and background nodes get radius zero. EDT measures
distance to **background voxel centres**, including the padded centres. It does
not subtract a half voxel, fit a subvoxel surface or estimate a biological
diameter independently of the supplied threshold. A boundary foreground voxel
can therefore have nonzero radius. Crowding, off-centre paths and threshold
choice can bias this approximation. Geometry is not moved by refit.

## Cost and verification

Graph traversal and member reductions use compact point/edge indices and
iterative adjacency walks: O(N+M) traversal/storage, without recursion or lookup
arrays sized by the largest stable ID. Validation uses sorting/unique operations
and output rows are sorted by stable ID. Total per-branch node/edge reductions
are O(N+M); there is no per-branch scan/copy of the volume. Intensity lookup
touches only node samples. Radius refit alone uses O(V) volume work/storage for
its mask and padded physical EDT. Complete graph snapshots rebuild after edits;
they are not incremental updates.

Focused CPU tests cover hand-calculated lines/Y/loops, type boundaries,
single-pass pruning, ID history, raw sampling, immutable arrays, metadata and
anisotropic padded EDT. A 20,001-node path with IDs around 10¹²/10¹³ checks that
long sparse-ID graphs do not recurse or allocate by maximum ID. Runtime logs
and measurements belong only in `temp/filaments-20261028/graph`; UI, IO, GPU and
the full project suite are outside this core verification scope.

Observed on 2026-10-28 in the project Windows `.venv` (NumPy 2.4.6, SciPy
1.17.1): 29 focused cases RED → GREEN, final test run 0.38 s. Synthetic CPU
measurements with a raw 64³ volume and sparse stable IDs:

| Graph | Build time | Traced peak allocation |
| --- | --- | --- |
| 30,001-node / 30,000-edge path | 0.1092 s | 13.513 MiB |
| 60,001-node / 60,000-edge path | 0.2156 s | 27.079 MiB |
| 20,000 nodes / 10,000 disconnected one-edge branches | 0.5355 s | Not measured |

Timing runs are uninstrumented; peak allocation is measured in separate builds
with Python `tracemalloc`, excluding pre-existing input buffers and without
claiming total process resident memory. Raw arrays remained unchanged and no
Qt/VTK/window modules were loaded. These synthetic timings are observations on
this machine, not biological validation or guarantees for other graph shapes.
