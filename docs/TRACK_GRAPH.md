# CPU tracking graph and interchange

## Explicit overlap networks (0.73)

`track_meta.topology='overlap_network'` opts into arbitrary finite incoming and
outgoing degree. Unknown explicit values reject; absent topology retains all
old tree rules/output fields. Directed links still strictly increase frame,
and duplicate links reject. Maximal segments stop at forks and before merges;
track_id remains a segment identity. Network rows and summaries additionally
contain sorted `parent_track_ids`; singular `parent_track_id` is None for zero
or multiple parents. Every intersegment edge appears in lineage. A common
lineage_id groups a whole weak component, chosen as the segment containing its
earliest (frame, observation ID). No branch is duplicated to fake a tree.

`link_observations(..., merge=True)` explicitly enables a merge and the network
marker on a detached graph. A simultaneous branch needs `division=True` too;
ordinary calls never steal a target's predecessor. Old tree operations remain
strict. Independent segment filters retain their original meaning. Automatic
connected-sphere tracking has a separate whole-component filter. The0.73 main
workflow, native2themes/2scales and maintained tests acceptance are recorded in
[the release evidence](UPDATE_0_73.md); no proprietary numerical equivalence is asserted.

Actual initial network RED:14failed/7passed0.39s; graph+old graph/IO GREEN:
65passed0.86s, results/connected-tracking-20261031/network-green.log/XML. These
are the initial core-stage counts, not the final0.73 complete regression totals.

`weiview.tracking_graph` owns the canonical graph and explicit edits;
`weiview.tracking_io` owns its portable archive. Both are CPU-only, with no Qt,
VTK or GPU imports. `weiview.tracking.track_points` and its existing API are
unchanged. These graph operations represent proposed associations and manual
corrections; they do not establish biological lineage or reproduce a proprietary
tracking algorithm.

## Canonical snapshot

`normalize_tracks(result, *, source=None)` returns a detached dictionary with:

| Key | Contract |
| --- | --- |
| `rows` | Observation dictionaries, aligned with points and retaining input row order. |
| `points` | Owned, read-only float64 `(N, 3)` physical XYZ coordinates. |
| `edges` | Owned, read-only integer `(M, 2)` directed row-index pairs. |
| `summary` | Recomputed segment records, sorted by `track_id`. |
| `lineage` | Recomputed JSON parent-child records, ordered by daughter segment start frame and observation ID. |
| `track_meta` | JSON-compatible version, allocation counters, source, display, and any additional metadata. |

Input requires `rows`, `points` and `edges`; old tracker output is accepted.
Empty lists normalize to `(0, 3)` points and `(0, 2)` edges. Each row must have a
unique positive integer `id` and a nonnegative zero-based integer `frame`.
Optional positive integer `track_id` values are ID preferences; absent values
receive fresh IDs. `point_index` defaults to `-1` for manual observations.
All positions must be finite. Links must increase time strictly, without
duplicates, with at most one incoming and two outgoing links per observation.
There is no merger model. Invalid inputs raise `ValueError`.

Points, row frames and edges are authoritative: normalization replaces stale row
XYZ values, movement metrics, summaries and lineage. External row fields such as
channel, unit, label ID, voxel count and nested raw measurements are retained.
Records and metadata are detached JSON-compatible lists/dictionaries; NumPy
scalars and arrays and tuples are converted to JSON values. Nonfinite metadata
and unsupported objects are rejected. The arrays are read-only; the JSON records
remain ordinary owned Python dictionaries/lists.

`track_meta` has `version=1`, `next_observation_id`, `next_track_id`, `source`
(default `None`) and `display` (default `{}`). Passing a non-`None` `source`
replaces source metadata with a detached copy; otherwise existing provenance is
preserved. Calibration is provenance: coordinates are already physical XYZ and
are never multiplied by spacing again. ID counters must exceed all currently
present IDs and survive subsequent deletion and filtering, including an empty
graph. Observation IDs and external label IDs are Python/JSON integers, not
render indices or fixed-width label arrays.

## Segments, stable IDs and metrics

A segment follows consecutive graph links until a leaf or a division. A parent
with two outgoing links ends its segment; **both** daughters begin separate
segments. Gap links are allowed and do not create interpolated observations.

Normalization reserves IDs of exactly unchanged segments first. It then visits
segment starts by `(frame, observation ID)` and uses an unused old preferred ID
encountered along that segment, or allocates monotonically from `next_track_id`.
An old ID cannot belong to two segments. Repeated normalization is idempotent.
Affected segments can change ID when split or joined; unrelated segments retain
their IDs. Deleted observation IDs are never reused. Row order can differ from
temporal order, so callers must not infer topology or identity from row indices.

Rows have `length`, `duration`, `distance`, `displacement`, `step_distance`,
`speed`, `frame_interval`, `gap`, `missing`, `parent_track_id`, `lineage_id` and
`daughter_count`, as well as `id`, `track_id`, `frame`, `point_index`, `x`, `y`, `z`.

- `length` counts observations in the segment; `duration = end_frame - start_frame`
  counts elapsed frame intervals, not observations.
- Row `distance` is cumulative path distance inside its segment; `displacement`
  is distance from that segment's first observation. `step_distance` is the
  distance from the preceding observation in the same segment.
- Row `speed = step_distance / frame_interval`, in physical units per frame.
  `gap = frame_interval - 1` for a continuation and `missing` accumulates gaps.
- Every segment birth has zero step distance, distance, displacement, speed,
  interval, gap and missing. In particular, parent-to-daughter separation does
  **not** count as observed movement of the daughter's segment.
- `parent_track_id` is `None` for a root. `lineage_id` is the root segment's ID.
  `daughter_count` is the segment's number of daughter segments (zero or two).

Summary records contain `track_id`, `length`, `duration`, `start_frame`,
`end_frame`, final `distance`, final `displacement`, total `missing`,
`speed = distance / duration` (zero for zero duration), `parent_track_id`,
`lineage_id` and `daughter_count`. Frame-based speed does not assume a physical
time calibration.

Every division link produces one lineage record with `parent_track_id`,
`child_track_id`, `parent_observation_id`, `child_observation_id`, and `frame`
(the daughter's first frame). Thus a division produces two records.

The implementation uses sparse incoming/outgoing adjacency and iterative
segment walks, with O(N+M) storage and traversal work, plus sorting for deterministic
start and summary order. It allocates no pairwise observation matrix and uses
no recursive lineage traversal.

## Explicit edit API

```python
from weiview.tracking_graph import (
    normalize_tracks, link_observations, unlink_observations,
    add_observation, move_observation, delete_observations,
    filter_track_segments,
)

graph = normalize_tracks(old_result, source=source_context)
graph = link_observations(graph, source_id, target_id, division=False)
graph = unlink_observations(graph, source_id, target_id)
graph = add_observation(graph, frame, (x, y, z), point_index=-1)
graph = move_observation(graph, observation_id, (x, y, z), frame=None)
graph = delete_observations(graph, ids)
graph = filter_track_segments(graph, min_observations=1, min_duration=0)
```

Every operation returns a detached canonical graph and leaves its input
unchanged, including when validation fails. IDs in the edit API are stable
observation IDs. Unknown IDs and nonexistent unlink requests raise `ValueError`.

Ordinary linking requires a source with no outgoing link and a target with no
incoming link. `division=True` also permits a source with one outgoing link,
giving two daughters; a source with two outgoing links is full. No link is
automatically cut or replaced. A division flag on a first link does not create
a branch until a second link exists. Moving a frame must preserve strict time
increase on every incident link. Adding creates an isolate with a fresh ID;
there is no nearest-neighbor merge. Deleting removes only selected observations
and incident links, without bridging their neighbors.

Filtering applies inclusive minimum observation count (positive integer) and
elapsed duration (nonnegative integer) to whole segments of the input snapshot.
It keeps only edges whose endpoints survive, remaps array indices, and rebuilds
the remaining topology. If one daughter is removed, a retained parent and its
remaining daughter form one nonbranching segment; if a parent is removed, a
retained daughter becomes a root. This follows the remaining graph facts.

## NPZ, CSV and source context

```python
from weiview.tracking_io import save_tracks, load_tracks

files = save_tracks(path, graph, context=None)
loaded = load_tracks(path)
graph, context = loaded["result"], loaded["context"]
```

`save_tracks` normalizes and validates before writing. It appends `.npz` if
needed and returns six `pathlib.Path` objects, in this order:

1. `<stem>.npz`: float64 `points`, integer `edges`, Unicode JSON scalar `metadata`.
2. `<stem>.json`: the same metadata for inspection.
3. `<stem>.points.csv`: observation rows, including external row fields.
4. `<stem>.edges.csv`: `source_observation_id`, `target_observation_id`,
   `source_track_id`, `target_track_id`, source/target frames, frame interval,
   physical link distance and a division flag.
5. `<stem>.segments.csv`: summary rows.
6. `<stem>.lineage.csv`: lineage rows.

CSV edge endpoints are stable observation IDs, **never** row slots. A division
edge's CSV distance describes geometric separation; daughter movement metrics
still start at zero. CSV files use UTF-8 with BOM and retain headers even when
empty. Nested lists/dictionaries in cells use JSON; other scalars are written
directly. CSV is an export view; loading uses the NPZ archive.

Metadata has `format="weiview.tracks"`, `version=1`, `context`, and `records`
containing `rows`, `summary`, `lineage`, `track_meta`. Context is an optional
JSON dictionary (default `{}`); source, spacing, unit, shape, channel and custom
fields round-trip. Context and `track_meta.source` are preserved independently;
the host must check their identity/calibration against the active dataset before
accepting imported results. IO does not guess a dataset binding.

`load_tracks` uses `allow_pickle=False`, requires the version-1 archive records,
validates graph facts, and recomputes derived rows/summaries/lineage. It returns
read-only owned arrays and detached JSON records. No object arrays or pickle
payloads are written or accepted. Old project and UI integration belong to the
host and are not modified by these modules.

## Focused verification

The maintained CPU tests are `tests/test_tracking_graph.py` and
`tests/test_tracking_io.py`. Run only these files for this owner, using a fresh
task-specific basetemp:

```text
python -B -m pytest tests/test_tracking_graph.py tests/test_tracking_io.py --basetemp=temp/track-lineage-20261028/graph/<unique> -p no:cacheprovider
```

They cover crossing/gap compatibility with the existing tracker, division
segments, stable allocation/deletion, explicit edits, calibration/source,
read-only snapshots, sparse-chain traversal, no-pickle NPZ, CSV stable IDs and
round-trips with arbitrary uint64 external label IDs. They make no biological
accuracy or proprietary-equivalence claim.
