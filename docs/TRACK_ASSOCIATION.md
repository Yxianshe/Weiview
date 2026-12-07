# Independent automatic track association

For the independent constant-velocity/source-intensity expert API added in
0.30, see [TRACKING_EXPERT_CORE.md](TRACKING_EXPERT_CORE.md). It shares the
existing private sparse assignment solver while the weight-zero path keeps
legacy CV behavior; it does not infer divisions.

These CPU APIs return the canonical graph from `tracking_graph.normalize_tracks`:
owned read-only physical XYZ points and row-index edges, stable observation IDs,
nonbranching segment IDs, summaries, lineage records and JSON-compatible
`track_meta`. Existing `tracking.track_points` and its four-key result are unchanged.

```python
from weiview.tracking_lineage import track_points_lineage, track_label_frames

point_graph = track_points_lineage(
    point_frames, max_distance=2., max_gap=1, min_length=1,
    min_duration=0, motion="constant_velocity", cancel=None,
)
label_graph = track_label_frames(
    label_frames, spacing=(1., 1., 2.), min_overlap=.5,
    allow_divisions=True, min_length=1, min_duration=0, cancel=None,
)
```

## Points and additional daughter candidates

`track_points_lineage(frames, max_distance, *, max_gap=0, min_length=1,
min_duration=0, motion='constant_velocity', cancel=None)` first runs the unchanged
point tracker with no length filtering. Frames are a single-pass iterable of
`(N,3)` physical XYZ arrays. Its validation, omitted nonfinite rows, retained
original `point_index`, gap rules, Brownian/constant-velocity prediction and
maximum-cardinality/minimum-Euclidean-distance base assignment still apply.

The independent lineage heuristic then adds at most one extra link per parent:

- The parent must already have a base outgoing link to exactly `parent.frame+1`.
- The extra daughter must be a base new birth in that same incoming frame.
- Its distance from the parent's base prediction must be `<= max_distance`.
- Eligible parents compete globally for those births within each frame, maximizing
  added link count before minimizing summed Euclidean prediction error.

The prediction uses the parent's last two base observations and their actual
frame interval in constant-velocity mode, or its last position in Brownian mode.
A single observation uses its last position. The gate does not expand with time.
No existing link is stolen, and no extra division link spans a gap. There is no
merge inference or offline revision. Sparse KD-tree candidates and the existing
sparse matching implementation avoid a dense all-observation distance matrix.

This heuristic has no shape, appearance or biological ground truth. It can mark
an unrelated nearby birth as a daughter or miss a genuine division. It is an
independent algorithm, with no claimed equivalence to proprietary software and
no asserted biological accuracy. `track_meta.source` records the rule and options.

## Label overlap and capacity assignment

`track_label_frames(frames, *, spacing=(1,1,1), min_overlap=.5,
allow_divisions=True, min_length=1, min_duration=0, cancel=None)` accepts a
single-pass iterable of same-shape **ZYX** 3D nonnegative integer arrays. Label
zero is background. Label values need not be contiguous or consistent between
frames; arbitrary `uint64` IDs, including values above signed 64-bit range, are
preserved as Python integer `label_id` row fields. `voxel_count` is also retained.
One observation represents each nonzero label, even if its voxels are disconnected.
Rows are ordered by frame then ascending label ID; `point_index` is that frame's
zero-based index in the sorted nonzero IDs.

Centroids average voxel index coordinates with no half-voxel offset, then apply
finite positive **XYZ** spacing. Thus ZYX index `(z,y,x)` maps to physical
`(x*sx,y*sy,z*sz)`. Counts are voxel counts, not physical volumes.

Only nonzero intersections in consecutive frames are candidates. The independent
**containment overlap** convention is

```text
score = intersecting_voxel_count / min(parent_voxel_count, child_voxel_count)
eligible when score >= min_overlap
```

This is not IoU. A one-voxel child inside a four-voxel parent scores 1, while its
IoU is .25. The default threshold is **.5**, inclusive. The threshold must be a
finite real value in `[0,1]`; zero still requires a nonzero intersection.

Sparse assignment first maximizes link count, then maximizes the sum of scores.
Each parent has two slots when `allow_divisions=True`, otherwise one; every child
has exactly one available incoming slot. Competing parents never create a merger.
Candidate edges are replicated over parent slots in a CSR graph with private
unmatched dummy columns. Real costs `2-score` are in `[1,2]`; dummy cost `s+2`,
where `s` is the smaller bipartite dimension, prioritizes cardinality over all
possible score gains. Sorted candidates make ties deterministic within a fixed
NumPy/SciPy runtime; cross-version tie identity is not guaranteed.

Only previous/current label arrays are retained. Counts, coordinate sums and
intersections use bounded blocks of at most 262,144 voxels, including strided
inputs. Raw IDs never enter packed multiplication keys or `max(label)` tables,
and mixed signed/unsigned label frames do not coerce IDs to floating point.
Memory beyond those two frames consists of bounded voxel scratch, observed-label
and sparse intersection statistics, and the graph output. A frame pair with many
distinct intersections still needs memory proportional to that candidate set.
No full-sequence float label copies are made. Producers must keep each yielded
frame valid until the following frame has been processed; do not overwrite and
reuse the same array buffer between yields.

There is no gap bridging, motion extrapolation, registration or merge model in
label mode. Empty/background-only frames break continuity. At most two accepted
children define a candidate split, never a biologically verified division.

## Canonicalization, filtering and cancellation

Both methods construct all links before normalization and filtering. A division
ends its parent segment; both daughters begin new segments with zero birth
movement. Division links do not contribute to daughter movement metrics.
`min_length` is a positive integer observation count; `min_duration` is a
nonnegative integer frame duration (`end_frame-start_frame`). Both inclusive
filters apply to whole segments through `filter_track_segments`; they do not
reassociate observations, interpolate or bridge deleted points. Observation IDs
and next-ID counters survive filtering. As specified by the graph API, removing
a parent makes retained daughters new roots; removing one daughter can make the
remaining parent/daughter link an ordinary nonbranching segment.

Inputs are never modified. Invalid options/frames raise `ValueError`.
`cancel` must be `None` or a callable returning a truth value. A true value raises
`InterruptedError`, and no partial graph is returned. Checks occur before reading
input, at frame boundaries, within label blocks, around additional association,
and around normalization/filtering. A single SciPy solve, old point-tracker frame
step, or graph normalization is not interrupted internally; cancellation is
observed at the next check.

This module does not attach source dataset identity or units it cannot know.
`track_meta.source` records method provenance and label XYZ spacing. The host must
bind dataset/channel/units and check them before applying results. Tracking
creation UI, editing, rendering and the 荧析 themes are separate integration work.

## Focused verification

```powershell
python -B -m pytest tests/test_tracking_lineage.py tests/test_tracking_overlap.py --basetemp=temp/track-lineage-20261028/association/<unique> -p no:cacheprovider
```

Tests cover known crossing and gaps, division metrics and filters, global sparse
assignment objectives, containment boundaries, capacity/merger conflicts, sparse
and mixed `uint64` IDs, anisotropic centroids, strided block boundaries, streaming
lifetime, read-only outputs, immutable inputs, cancellation, empty data and invalid
options. Synthetic graph tests establish computational behavior; they do not
measure biological tracking accuracy or verify UI integration.
