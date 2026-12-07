# Tracking Expert core contract

Owner: `core`. Fixed API for the workflow adapter:

```python
from weiview.tracking_expert import track_points_expert

def track_points_expert(
    frames, max_distance, *, intensity_weight=.5, max_gap=0,
    min_length=1, min_duration=0, cancel=None,
): ...
```

Example call: `track_points_expert(frames, 2.0, intensity_weight=.5, max_gap=1)`.

`frames` is a single-pass iterable of `(points, intensities)` pairs, one per
frame including empty frames. `points` is a real numeric `(N, 3)` physical XYZ
array. `intensities` is a row-aligned real numeric `(N,)` vector. Empty frames
use `(np.empty((0, 3)), np.empty(0))`. Boolean, complex, object/string, and
misaligned arrays are rejected with `ValueError`. Nonfinite XYZ rows are
omitted, retaining original zero-based `point_index`; intensities on omitted
rows may be nonfinite. Intensities on retained rows must be finite. Calculations
and output coordinates/intensities use float64. Inputs are never mutated.
The core does not preserve a second original scalar: for example, an integer
intensity `2**53 + 1` becomes `float(2**53)` in both costs and row provenance;
`uint64(2**64 - 1)` rounds to `float(2**64)`. Distinct source integers may
therefore become equal costs. The workflow's ROI means already use float64.

The adapter supplies raw-image ROI `mean_intensity` from its existing nominal
spot detection; the core receives neither images nor detection objects. The
core copies the relevant coordinates and scalar intensities and releases input
views before requesting the next frame. It does not measure images, apply LUTs,
or infer intensities from fitted peaks.

## Association

The last two observations define velocity using their actual frame interval.
A single observation predicts its last position. Predictions extrapolate to
the current frame, including gaps. A track remains eligible for at most
`max_gap` missing frames. All eligible recent and gapped tracks compete in one
assignment.

Candidate links satisfy `Euclidean(prediction - target) <= max_distance`.
This inclusive physical gate is independent of intensity weight and does not
expand with a gap. The zero gate accepts identical predictions only. An
enclosing-cube cKDTree query precedes an explicit Euclidean boundary check.

For each candidate, with `a` the **last observed source** intensity and `b` the
incoming target intensity:

```text
dm = prediction_error / max_distance     (0 for a zero gate)
di = abs(a - b) / (abs(a) + abs(b))       (0 for two zeros)
cost = (1 - intensity_weight) * dm + intensity_weight * di
```

For `di`, both operands are divided by `max(abs(a), abs(b))` before subtraction
or addition. This avoids overflow for finite float64 extremes and handles
negative, zero and subnormal intensities. Opposite signs have distance one;
equal nonzero intensities have distance zero. Each candidate cost is in `[0,1]`.

Assignment maximizes cardinality before minimizing summed candidate cost. The
expert path subtracts each cost component's common minimum before summing,
then divides residual costs by their maximum before the solver's nonzero
offset. These common affine transforms preserve the objective among maximum
cardinality matchings and retain small contrasts beside a constant penalty.
Weight zero bypasses this transform and keeps the legacy path exactly.

The shared private sparse solver uses the smaller bipartite side as rows, sorted
CSR edges of cost `1 + cost`, and one private dummy per row of cost `small + 2`.
Losing a real match costs more than all real-cost savings combined. Candidate
storage is `O(P + D + E)`; there is no dense P-by-D cost matrix. An intrinsically
dense gated neighborhood can still have `E = P*D` candidate links.

Weight zero calls the original constant-velocity match path, retaining its
distance rescaling and exact ties in a fixed SciPy runtime. Weights `.5` and
`1` mean equal motion/intensity contribution and intensity-only ranking,
respectively; the physical gate applies to both. Floating-point ties follow
the sorted sparse solver, without a secondary biological priority.

This independent heuristic performs one global assignment per incoming frame.
It does not divide tracks, optimize future frames, or claim numerical
equivalence to Imaris or TrackMate.

## Output and provenance

The result is the existing canonical six-key graph:
`rows`, `points`, `edges`, `summary`, `lineage`, `track_meta`.
`normalize_tracks` derives metrics; arrays are detached and read-only. There
are no interpolated observations or inferred lineage edges (`lineage=[]`).

Rows remain in input frame/point order and carry permanent one-based `id` and
`track_id`, frame, original `point_index`, and the supplied source
`mean_intensity` after the documented float64 conversion. Position, distance,
displacement, step distance, frame
interval, speed, gaps, duration and segment fields use the existing canonical
graph semantics. Apart from that numeric conversion, intensity is not smoothed,
fitted or recomputed from a track.

`track_meta.source` records `method="point_expert"`,
`motion="constant_velocity"`, `max_distance`, `max_gap`, `intensity_weight`,
`min_length`, `min_duration`, `intensity_field="mean_intensity"`,
`intensity_reference="last_observed_source_intensity"`, the explicit cost
formula/gate, and
`objective="maximum_cardinality_then_minimum_total_cost"`. The existing graph
metadata also provides version, display, and monotonic next-ID counters.
Filtering retains original IDs/counters and remaps edge row indices.

`min_length` is a positive observation count; `min_duration` is a nonnegative
integer number of elapsed frames (`end_frame - start_frame`, including gaps).
Both filters are inclusive and applied to whole tracks after association.

`max_distance` is a finite nonnegative real scalar; `intensity_weight` is a
finite real scalar in `[0,1]`. `max_gap` and `min_duration` are nonnegative
integers. Boolean options are rejected. Invalid inputs raise `ValueError`.
An optional no-argument `cancel` callable is checked before source consumption,
after source reads, around association, and around normalization/filtering.
A truthy result raises `InterruptedError` without returning a partial graph.
Source iterator and callback errors propagate unchanged. A running SciPy solve
cannot be interrupted internally; cancellation is observed immediately after it.

## Legacy compatibility and validation

`track_points` keeps its original signature, four-key output, candidate order,
cost arithmetic, tie policy and numeric behavior. Only its private sparse
assignment tail is extracted as `_assign_sparse` for reuse. No tracker
framework, dependency, Qt import, workflow change or UI change is introduced.

The focused tests live in `tests/test_tracking_expert.py`; command arguments,
environment, exit codes and unmodified stdout/stderr are recorded as
`results/tracking-expert-20261029/core-*`. All scratch stays under
`temp/tracking-expert-20261029/core`. The final owner evidence lists exact
commands and validation results.

Remaining limits: candidate count follows the physical gate's neighborhood
density; float64 arithmetic has finite precision; native solver cancellation
is cooperative at call boundaries. Workflow measurement and UI/persistence
integration belong to their assigned owners and are not verified by core-only
tests.
