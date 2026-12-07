# Point tracking backend

Import directly from the new module; no existing analysis or window integration is changed.

~~~python
from weiview.tracking import track_points

result = track_points(
    frames, max_distance=2.0, max_gap=1, min_length=3,
    motion="constant_velocity",
)
rows, points, edges, summary = (result[k] for k in ("rows", "points", "edges", "summary"))
~~~

## Inputs

~~~python
track_points(frames, max_distance, max_gap=0, min_length=1, motion="brownian") -> dict
~~~

- **frames**: list (or iterable) of real numeric arrays shaped `(N, 3)`, containing
  physical **X, Y, Z** coordinates. Position in the iterable is the zero-based
  frame index. Empty frames must have shape `(0, 3)`; they still advance time.
  Integer and floating arrays are converted to float64; string, object, boolean,
  and complex arrays and invalid shapes raise `ValueError`.
  NaN/Inf point rows are omitted, following `analysis.link_tracks`; remaining
  points keep their original `point_index`. An all-nonfinite frame is empty.
- **max_distance**: finite nonnegative real scalar in the same units as XYZ.
  Booleans and strings are invalid. The Euclidean gate is inclusive (`<=`);
  zero allows only a point identical to its prediction.
- **max_gap**: integer >= 0, the maximum missing frames **between observations**.
  Observations at frames 1 and 4 require `max_gap >= 2`. This applies independently
  to each track, even when other objects are observed in intervening frames.
- **min_length**: integer >= 1, minimum observation count for a completed track.
  Filtering occurs after all assignment, with no relinking.
  NumPy integer scalars are accepted; floats and booleans are rejected for
  `max_gap` and `min_length`.
- **motion**: exactly `"brownian"` or `"constant_velocity"`.

Invalid parameters raise `ValueError` even when `frames` is empty. Inputs are
never mutated; read-only arrays are supported. Outputs do not alias input arrays.

## Motion, gaps, and assignment

Brownian prediction is the last observed position. Constant velocity uses the
last two observations at frames `a < b`:

~~~text
velocity   = (position[b] - position[a]) / (b - a)
prediction = position[b] + velocity * (current_frame - b)
~~~

With only one observation, constant velocity falls back to the last position.
There is no velocity fitting, acceleration model, or smoothing.

A track can compete in frame `t` if `t - last_observed_frame - 1 <= max_gap`.
Every eligible track competes simultaneously with every current detection having
a valid candidate edge. Recent tracks have no automatic preference over gapped
tracks. Each track and each detection is used at most once in an assignment.
Unmatched detections start new tracks; unmatched tracks remain eligible only
until their gap limit expires.

`max_distance` bounds **Euclidean prediction error**, not speed, elapsed-time
scaled distance, or cumulative path length. The gate does not grow with a gap.
For constant velocity, an observed step can exceed the gate while its prediction
error remains inside it. Brownian mode gates distance from the last observation.

Assignment maximizes the number of valid links, then minimizes the sum of
Euclidean prediction errors (not squared errors). This is global for each
incoming frame. Future frames do not revise earlier assignments.

## Exact output contract

The return dictionary has exactly four keys: `rows`, `points`, `edges`, `summary`.

### rows: list of observation dictionaries

Rows are ordered by original frame, then original point index. Each retained
observation appears once. Each dictionary has these fields:

| Field | Type | Meaning |
| --- | --- | --- |
| `id` | int | Unique observation ID, from 1 in finite observation frame/input order **before** length filtering. |
| `track_id` | int | Track ID, from 1 in birth frame/input order. |
| `frame` | int | Original zero-based frame index. |
| `point_index` | int | Original zero-based row within the input frame. |
| `x`, `y`, `z` | float | Physical XYZ position. |
| `length` | int | Final number of observations in this track, repeated on every track row. |
| `distance` | float | Cumulative sum of observed Euclidean step lengths from birth through this row. |
| `displacement` | float | Euclidean distance from the first observation to this row. |
| `step_distance` | float | Euclidean distance from the previous observation; 0 at birth. |
| `speed` | float | `step_distance / frame_interval`, physical units per frame; 0 at birth. |
| `frame_interval` | int | Current frame minus previous observed frame; 0 at birth. |
| `gap` | int | Missing frames on this link, `max(0, frame_interval - 1)`; 0 at birth. |

IDs survive short-track filtering, so returned IDs can have gaps and the smallest
returned track ID can exceed 1. IDs are **not** render indices. Distance and speed
measure observed paths, not predicted motion. First-row distance, displacement,
step distance, speed, interval, and gap are all zero. No timestamps are accepted;
conversion to physical units per second requires a known acquisition interval.

### points: NumPy float64 array, shape (N, 3)

`points[i] == [rows[i]["x"], rows[i]["y"], rows[i]["z"]]`. Contains only retained
observations, without interpolation. Empty shape is `(0, 3)`.

### edges: NumPy integer array (np.intp), shape (M, 2)

Pairs contain **zero-based indices into points and rows**, linking successive
observations of the same retained track. Source index is less than target index.
Edges are ordered by target row index and can span gaps; they do not imply
observations existed inside a gap. Empty shape is `(0, 2)`.
`M = N - len(summary)`.

### summary: list of per-track dictionaries, ordered by track_id

Only retained tracks appear; empty output is `[]`.

| Field | Type | Meaning |
| --- | --- | --- |
| `track_id` | int | Preserved track ID. |
| `length` | int | Number of observations, not elapsed frames. |
| `distance` | float | Total observed path length; last row's cumulative distance. |
| `displacement` | float | Euclidean distance from first to last observation. |
| `start_frame` | int | First observed frame, zero-based. |
| `end_frame` | int | Last observed frame, zero-based. |
| `missing` | int | Total internal missing frames: `end_frame - start_frame + 1 - length`, also the sum of row `gap`. |

Leading/trailing empty frames do not contribute to missing counts.
The backend does not infer divisions, merges, biological identity, or lineage.

## Selected sparse solver and determinism

SciPy `cKDTree` finds neighbors in an enclosing Chebyshev cube; Euclidean distances
are recomputed with `numpy.hypot.reduce` and subjected to the exact inclusive
spherical gate. The enclosing cube prevents points on the spherical boundary
being lost because the tree and final norm round differently. The final gate
is not relaxed.

Only valid candidate edges enter a CSR graph. The smaller of the active-track
and detection sets is the row axis. If that size is `s`, each row has one private
dummy column for remaining unmatched. There is **no dense all-points distance or
assignment matrix**, even for a connected candidate graph.

Let `D` be the largest candidate distance (or 1 if all are zero). Real edges cost
`1 + d/D`; dummy edges cost `s + 2`. The solver makes `s` assignments.
For `m` real links, total cost is

~~~text
s + (s - m) * (s + 1) + sum(d/D over real links).
~~~

The distance sum lies between 0 and `s`, so removing a real link costs more than
all possible distance savings. This enforces maximum cardinality before minimum
distance. The constant offset of 1 prevents zero-distance edges being treated as
absent by the sparse solver. Scaling by candidate distances instead of the search
gate preserves small cost differences when the gate is very wide.

Assignment uses SciPy's sparse Jonker-Volgenant implementation, LAPJVsp,
[min_weight_full_bipartite_matching](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csgraph.min_weight_full_bipartite_matching.html).
This is the sparse-matching alternative to connected-component dense Hungarian
assignment; no component-level dense fallback is used.

Stable track order, sorted KD-tree neighbors, and sorted CSR indices make repeated
calls deterministic for the same ordered input and runtime. Exact ties may choose
another equally optimal matching across SciPy/Python versions; a cross-version
lexicographic tie contract is not provided. No tie-breaking epsilon is added.
Calculations and optimality comparisons use float64, with its usual rounding
limits for nearly equal costs and extreme numeric ranges.

For `A` active tracks, `B` detections, `C` cube candidates, and `E <= C` valid
edges, candidate/graph storage is `O(A + B + C)`, plus stored observations and
output. Sparse scenes avoid `A*B` storage. Crowded scenes or large gates can have
`C = A*B`; neither subquadratic worst-case storage nor a runtime bound is claimed.
Dependencies are only NumPy, SciPy, and Python's standard library.

## Verification and benchmark

CPU-only regression command from the project root:

~~~powershell
$env:TEMP = "$PWD\temp\feature-tracking"
$env:TMP = $env:TEMP
$env:TMPDIR = $env:TEMP
New-Item -ItemType Directory -Force $env:TEMP | Out-Null
.\.venv\Scripts\python.exe -B -m pytest tests/test_tracking.py tests/test_analysis.py -q -p no:cacheprovider --basetemp=temp/feature-tracking/pytest
~~~

The tracking tests cover velocity crossings and changing velocities, actual
frame intervals, gap expiry and object-specific dropouts, recent/gapped track
competition, zero and exact gate boundaries, nonfinite rows, duplicate
observations, maximum-cardinality conflicts, Euclidean versus squared costs,
dense fixed-seed assignment equivalence, filtering with preserved IDs and
remapped edges, empty results, input validation, and nonmutation.

The standalone benchmark checks exact observation-to-track identities against
an independent dense temporal reference in 180 fixed-seed cases: both motion
models, gaps 0/1/2, births, dropouts, empty frames, and zero gates. It also checks
one-to-one assignments, gate adherence, and rendering indices.

~~~powershell
.\.venv\Scripts\python.exe -B tools/benchmark_tracking.py --repeats 5
~~~

The benchmark writes `results/tracking_benchmark.json`. It uses reproducible
synthetic microscopy-like scenes in a 100 x 100 x 100 physical-unit domain:
1,000 detections per frame for five frames, plus a case with 8% random dropouts.
Input generation, validation, and candidate counting are untimed.
Each case has one warmup followed by five full-API timings.

Measured on 2026-10-28 with Python 3.13.13, NumPy 2.4.6, and SciPy 1.17.1:

| Scenario | Observations | Median full-call time |
| --- | ---: | ---: |
| Brownian, gap 0 | 5,000 | 0.036034 s |
| Constant velocity, gap 0 | 5,000 | 0.042463 s |
| Constant velocity, gap 1, 8% dropouts | 4,704 | 0.039237 s |

These are measured timings for this machine and synthetic workload, not guarantees
or accuracy claims on experimental data. JSON records individual timings,
environment details, and sparse candidate counts. No Qt or GPU is used.

