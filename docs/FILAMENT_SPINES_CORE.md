# Spine CPU contract

Implemented in `weiview.filament_spines`; authoritative workflow:
`docs/superpowers/plans/2026-10-28-filament-spines.md`.
Volumes are ZYX; spacing, points, radius, diameter and length are physical XYZ.
This module imports NumPy/SciPy and the existing CPU seed/path/graph modules.
The caller owns GUI, classifier, source selection, IO, rendering and persistence.

## Public API

```python
detect_spines(graph, volume, *, spacing=(1, 1, 1), diameter=1,
    threshold=0, response_threshold=0, min_distance=None, max_length=5,
    max_candidates=1000, source=None, bounds=None, cancel=None,
    intensity_weight=8, path_threshold=None, max_expansions=200000)
prepare_spines(graph, volume, *, spacing, max_length, intensity_weight=8,
    threshold=None, max_expansions=200000, bounds=None, cancel=None)
append_spines(graph, seed_ids, *, allow_branched=False, radius=1,
    spacing=(1, 1, 1), volume=None, cancel=None)
attach_spines(graph, extension)
invalidate_spines(graph)
spine_rows(graph)
add_spine_head(graph, point, volume, *, spacing=(1, 1, 1), radius=1, source=None)
remove_spine_heads(graph, ids)
label_spine_heads(graph, ids, label)
```

All graph-returning operations return new snapshots. Arrays are immutable owned
byte-backed snapshots, or shared when already safely immutable. Metadata and rows
are detached copies. No input volume, graph arrays or source metadata is changed.
No classifier imports or automatic head classification occur here.

`HEAD_KEYS` contains the eight names below. `SPINE_ARRAY_KEYS` contains those eight
plus all six prepared arrays, in the listed order. Use the constants for IO.
An extension passed to `attach_spines` may be another graph or contain these keys
and optional `spine_meta`. The latter is moved into `filament_meta.spines`.
Head-only attachment initializes empty unprepared paths; partial prepared arrays
are rejected. Missing metadata does not imply current prepared bindings.

## Arrays

| Name | dtype | shape |
| --- | --- | --- |
| spine_seed_points | float64 | K x 3 |
| spine_seed_radii | float64 | K |
| spine_seed_ids | int64 | K |
| spine_seed_scores | float64 | K |
| spine_seed_manual | bool | K |
| spine_seed_labels | uint8 | K |
| spine_seed_predictions | float64 | K |
| spine_seed_features | float64 | K x 6 |
| spine_path_points | float64 | P x 3 |
| spine_path_offsets | int64 | K+1 |
| spine_root_edge_ids | int64 | K |
| spine_root_parameters | float64 | K |
| spine_lengths | float64 | K |
| spine_status | uint8 | K |

Feature order is exactly `filament_seeds.FEATURE_NAMES`: `raw_intensity`,
`response`, `diameter`, `local_mean`, `local_std`, `gradient_magnitude`.
Labels: 0 unlabelled, 1 Keep, 2 Discard. Predictions: -1 unknown, otherwise a
Keep score in [0, 1]. These are independent of ordinary segment seed arrays.
IDs remain int64 throughout; allocation counters are Python integers, including
max-int64+1 to represent exhaustion without wrapping or recycling IDs.

The path for head i is `points[offsets[i]:offsets[i+1]]`, oriented shaft root to
head. Root parameter t uses the original stored edge orientation, from its first
to second node. Root ID 0 / parameter -1 mean no binding. Length -1 means no
prepared successful path. Failures and unprepared heads have empty paths.

| Status | Meaning |
| --- | --- |
| 0 | unprepared; update connections |
| 1 | ready with nonzero path |
| 2 | no_root: there are no type-0 shaft edges |
| 3 | too_long: no shaft within maximum length, or actual traced length exceeds it |
| 4 | no_path: blocked/outside-ROI endpoint, unreachable, zero-length or search budget |
| 5 | already_applied; never append again |

Applied heads can retain historical paths. After a cloud edit empties connections,
applied heads may have empty paths; `applied_seed_ids` and history remain the
source of truth. Historical root edge IDs are not current bindings.

## Source, detection and edits

`filament_meta.spines` owns `feature_names`, `source`, `spacing`, full ZYX `shape`,
`next_seed_id`, actual detection settings, optional caller-owned `model`,
`prepared`, `stale`, `preparation`, `root_bindings`, `failures`,
`applied_seed_ids` and `history`.

Pass an exact detached source dict including available source identity, frame,
channel and physical unit. Core preserves it verbatim. Shape and spacing are
also stored explicitly at namespace level. Preparation cannot infer identity or
channel from a bare ndarray: caller adapters must check source/frame/channel
identity before passing the volume. Core rejects shape/spacing conflicts,
including explicit source declarations. Manual addition rejects a supplied
source dict that differs from the cloud's source. Omitted source on manual add
means use the existing cloud source, not rename it.

Detection reuses corrected physical negative LoG `detect_seeds` at one diameter.
Both head raw and response gates are strict `>`. Candidate cap errors propagate;
there is no hidden truncation. Detection replaces all current heads with fresh
IDs starting at the previous counter; applied history is retained. Head labels,
predictions and models reset. Detection leaves graph geometry unchanged.

Bounds are inclusive in-volume integer XYZ voxel pairs. They explicitly crop
detection and constrain subsequent paths. Cropped seed coordinates are translated
back to full physical coordinates; six-feature sampling uses the full source.
Response scores retain the explicit detection crop's reflected filter boundary.
`threshold` in detection is only the raw head gate. `path_threshold` is the
independent optional strict path gate. The three path kwargs are forwarded to
one preparation; customizing them does not trigger a second computation.

Manual edits reuse seed add/remove/label algorithms through an internal CPU
alias cloud. Add snaps to a calibrated voxel and computes the same six features.
Add/remove clear all connections and set `prepared=False, stale=True`; they also
invalidate head model/predictions. Label changes preserve paths/bindings and
invalidate only head model/predictions. Preparation preserves head labels,
predictions, model, source and features.

## Preparation and stale state

Only edges with `edge_types == 0` can supply roots. A cKDTree of segment centers
queries one head at a time within `max_length + maximum_segment_half_length`.
If any shaft point is within the length bound, its center must lie in that ball
by the triangle inequality. Candidates undergo exact clamped continuous segment
projection. Smallest stable edge ID wins exact distance ties. No nearest-node
approximation or dense heads-by-edges matrix is used.

Preparation reuses the existing exact calibrated 26-neighbor `trace_path` A*.
The selected root is the path's exact first point, replacing its rounded start
voxel. The head is its exact last point. Consecutive duplicates are removed.
A* optimality refers to the existing voxel intensity-cost objective, not a
continuous or length-constrained optimum. Actual final polyline geometry,
including the fractional root connection, is compared to `max_length`.
A high intensity weight can select a longer path that is then rejected.

Search is cropped to root +/- max_length in each physical axis, rounded outward
and expanded by one voxel, then intersected with the explicit ROI and volume.
Every point on a curve of length <= L is at most L away from its root in each
axis; rounding margin retains neighboring grid vertices. There is no arbitrary
small endpoint bounding box. Intensity normalization follows existing A* on this
actual crop.

Failures are per-head: status 2/3/4 and an empty path. `failures` maps stringified
head ID to `no_root`, `too_long`, `no_path` or `budget`; budget shares status 4.
A supplied cancellation callback raises `InterruptedError` for the whole detect,
prepare or append call. No partially prepared/appended graph is returned.

`root_bindings` maps stringified ready head ID to exact original shaft edge ID,
endpoint node IDs and physical endpoint coordinates. Append checks these plus
path root/head/length before changing anything. `filament_graph._rebuild`
reattaches and invalidates the spine snapshot on graph edits: labels/model remain
valid, unapplied paths are discarded. Reprepare before append. Direct attachment
of an old cloud cannot make changed root endpoints current. Persist this binding
metadata together with the arrays if prepared paths are to survive loading.

## Append and history

Append accepts only named ready/current heads. It rejects unknown, duplicate,
already-applied IDs, stale snapshots and inconsistent binding/path data. Empty
selection returns a detached snapshot. The caller decides which Keep heads to
select; core does not silently filter explicit selection by label.

Heads are processed in stable head-ID order. All selected interior shaft roots
are split together in stable edge-ID / ascending parameter order. Identical
roots share one inserted shaft node; t=0/1 reuses existing endpoints. The original
edge ID stays on the first oriented piece. Other pieces receive new monotonic
edge IDs. Inserted shaft node radius interpolates the original endpoints. New
spine nodes receive the explicit radius estimate; all new spine edges are type 1.

With `allow_branched=False`, paths share only their explicit shaft root nodes.
With it true, a rooted trie shares exact coordinate prefixes from the same root
node. Distinct roots remain separate, and diverged paths cannot rejoin at a later
coordinate. Crossing existing shafts or spine edges does not merge graph nodes.
This prevents accidental cycles and shaft merges without reimplementing graph
statistics. Existing graph cycles, if present, remain existing cycles.

Core invokes `build_graph` exactly once per nonempty successful append and uses
its established geometry/topology/statistics. Soma geometry is retained and new
nodes reassociated; ordinary seed and spine head clouds are preserved. Branch
classification is invalidated. The graph `volume` argument is the graph's source
intensity volume, separate from the independent spine volume used for features.
If it is omitted, existing graph behavior gives unsampled intensity statistics;
core never substitutes the spine source for graph statistics.

Selected heads become status 5 and enter `applied_seed_ids`. All remaining
bindings become stale after topology changes. Each `history` item records:

- `seed_ids`, exact detached `source`, `allow_branched`, `radius`;
- `generated_edge_ids`: every newly allocated shaft-piece or spine edge ID;
- `spine_edge_ids`: newly allocated type-1 edge IDs;
- `head_edge_ids`: stringified head ID to actual ordered route edge IDs,
  including reused shared prefix edges;
- `split_roots`: original `edge_id`, `parameter`, actual resulting `node_id`.

History records actual allocated IDs, never guessed contiguous route IDs. A
shared prefix appears once in generated IDs and in each relevant head route.
`spine_rows` returns detached six-feature rows plus numeric `root_edge_id`,
`root_parameter`, `length`, `status`, and namespace `stale` for export.

## Focused verification

Run with `python -B`, `-p no:cacheprovider` and task-local pytest basetemp:
`tests/test_filament_spines.py`, `tests/test_filament_graph.py`,
`tests/test_filament_path.py`, `tests/test_filament_seeds.py`,
`tests/test_filament_soma.py`. Scratch belongs only in
`temp/spines-20261028/core`. No GUI/native render or root-wide collection is
required for this CPU deliverable.
