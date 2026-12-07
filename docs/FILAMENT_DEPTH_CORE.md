# Filament depth CORE

`weiview.filament_depth.follow_depth` is an independently specified CPU method
for following intensity in depth along an ordered projected gesture. It is not
an implementation, reproduction, or equivalence claim for proprietary AutoDepth.
It imports only NumPy and Python's standard library. No UI, Qt, VTK, graph, or
application dependency is part of this numerical module. The companion CPU
workflow is documented in `FILAMENT_DEPTH_WORKFLOW_CORE.md`.

## Public contract

```python
follow_depth(volume, stroke, *, plane='XY', spacing=(1, 1, 1),
             start_depth=None, end_depth=None, depth_bounds=None, max_depth_step=2,
             intensity_weight=8, smoothness=1, threshold=None, cancel=None) -> dict
```

- `volume`: nonempty real numeric NumPy-compatible 3-D array, stored ZYX. Source
  data is never modified; strided and read-only arrays work without a volume copy.
- `spacing`: three finite positive physical spacings, in XYZ order. Origin is
  `(0,0,0)`. Units are caller-defined but must be consistent.
- `stroke`: nonempty `N x 2` finite physical coordinates, ordered along the
  gesture. They are **not pixels**. Each coordinate must lie inside the inclusive
  voxel-center extent `[0, (axis_size-1)*axis_spacing]`, checked before rounding.
  Nearest center uses decimal half-up rounding. Binary values near half a voxel
  are resolved using the shortest decimal representations of coordinate and
  spacing: `.15/.1` selects index 2; the representable value immediately below
  `.15` selects index 1. Other positions use the ordinary vectorized nearest
  center calculation.
- `plane`: exactly `XY`, `XZ`, or `YZ`. The ordered coordinate axes / normal are
  respectively `(X,Y)/Z`, `(X,Z)/Y`, and `(Y,Z)/X`.
- `start_depth`: optional finite physical coordinate on the normal axis. It is
  extent-checked and half-up quantized just like stroke coordinates. Its voxel
  is forced at the **first sample only**; it is never relocated or flattened
  across the rest of the stroke.
- `end_depth`: optional physical normal coordinate, checked/quantized identically
  and forced at the **last sample only**. Both anchors apply to a single-sample
  gesture; conflicting anchor voxels are infeasible. A blocked, unreachable, or
  out-of-window terminal anchor raises RuntimeError with no fallback.
- `depth_bounds`: optional inclusive `(low, high)` normal **voxel indices**;
  defaults to the full normal axis. Integral finite numeric values are accepted;
  values outside the volume or reversed pairs are rejected, not clipped.
- `max_depth_step`: nonnegative integer (not bool), maximum normal voxel jump
  between adjacent gesture samples. Zero permits only constant-depth paths.
- `intensity_weight`, `smoothness`: finite nonnegative scalars.
- `threshold`: optional finite **raw intensity** threshold. A candidate is
  allowed only if its raw value is finite and strictly `> threshold`. Integer
  cutoffs retain their exact value. Comparisons avoid float32 scalar narrowing
  and rounding large raw integers to float64 before applying the threshold.
- `cancel`: optional zero-argument callable; truthy return raises
  `InterruptedError`. Exceptions from the callback propagate.

The returned dictionary contains `points` (`float64`, `N x 3` physical XYZ voxel
centers), `depths` (signed integer, `N` normal voxel indices), `cost` (finite
Python float), `plane`, `depth_bounds` (inclusive integer pair), and
`intensity_window` (finite raw minimum/maximum pair). Every gesture sample is
retained, including repeated samples. No interpolated/densified points are added.

Invalid input raises `ValueError`. An anchor voxel outside valid depth bounds,
an anchor blocked by threshold/nonfinite data, an all-blocked sample, or a
disconnected sequence under the jump bound raises
`RuntimeError('no feasible depth path ...')`. There is no partial path, seed
relocation, fabricated intensity, direct-line return, or silent fallback.
Nonfinite path arithmetic raises `ValueError`, distinct from infeasibility.

## Candidate and intensity window

For each quantized projected sample, candidates are all normal voxels in
`depth_bounds`. This union of sampled columns is the candidate ROI; a bounding
box between distant columns is **not** scanned. Duplicate columns contribute
the same values again, without changing extrema.

The window `[a,b]` is the minimum and maximum of **finite raw values in these
candidate columns**, before thresholding, anchor restriction, or reachability
pruning. Unsampled columns and out-of-bounds normal depths cannot change it.
Normalization is `r=(raw-a)/(b-a)` in `[0,1]`, with scale-first arithmetic for
extreme finite ranges. Constant finite windows use `r=1` (no contrast penalty).
Nonfinite values are blocked, never substituted for measured data. All-nonfinite
windows are infeasible. The penalty is `P=1+intensity_weight*(1-r)`.
Normalization and cost arithmetic use float64; extremely close large integer
intensities can have indistinguishable normalized contrast. Raw threshold
comparisons still preserve their integer distinctions.

## Global objective and tie convention

Let `p_i(d)` be the quantized physical XYZ position at sample `i`, normal index
`d`, and `s_n` the normal spacing. The first-sample cost is

```text
C_0(d) = s_n * P_0(d)
E_i(c,d) = ||p_i(d)-p_(i-1)(c)||_2 * (P_(i-1)(c)+P_i(d))/2
           + smoothness * ((d-c)*s_n)^2
C_i(d) = min over allowed c, |d-c| <= max_depth_step:
             C_(i-1)(c) + E_i(c,d)
```

Only allowed candidates are considered; the optional start anchor limits `C_0`.
The end anchor restricts terminal selection after the same global recurrence;
it does not change candidate extrema, normalization, edge costs, or tie rules.
The initial one-normal-voxel cost gives a single-point gesture an intensity
preference. Its length is a convention, not an extra returned path segment.
All edge costs are nonnegative. A zero-length edge at the same voxel costs zero;
repeated projected coordinates may change depth at positive physical cost if
this improves the complete path or is necessary for feasibility. No resampling
or per-sample independent maximum selection occurs. Smoothness has units of
inverse physical length relative to the length term; changing units requires
scaling smoothness accordingly if equivalent behavior is desired.

Exact floating-point cost ties choose the lower predecessor depth; the last
sample chooses the lower terminal depth. Equivalently, compare tied paths by
their reversed depth tuples. No epsilon perturbation or approximate tie rule is
used. This is not forward lexicographic ordering.

## Implementation and verification plan

1. Establish synthetic curved-tube truth, anisotropic plane mappings, failures,
   repeated samples, cancellation, and independent scalar optimality tests.
2. Implement a two-pass candidate-only scan, rolling dynamic-programming costs,
   bounded predecessor bands, and backtracking in the standalone module.
3. Run only `tests/test_filament_depth.py` with Python `-B`, pytest cache disabled,
   and temporary output inside `temp/depth-20261028/core`.

The reference checks enumerate complete paths and also solve a deliberately
dense small graph with full path tuples. They share no production helpers or
predecessor storage. Additional checks cover physical position error against
known truth, raw thresholds, ties, input immutability, and candidate-only memory.

## Candidate memory, running time, and cancellation

For `N` samples, `D=high-low+1` candidate depths, and
`K=min(max_depth_step,D-1)`, the finite-range scan and penalty conversion take
`O(ND)` time. Dynamic programming takes `O(ND * min(D,2K+1))` time. It never
constructs a `D x D` transition matrix; with the default fixed `K=2`, work is
linear in candidate count. Requesting an effectively unbounded jump makes the
time quadratic in depth. Backtracking/output take `O(N)` time.

Persistent working storage is one `N x D` signed `intp` predecessor table,
four rolling float64 rows (previous/current costs and penalties), projected
indices and returned points/depths. Chunk scratch is `O(C)`, `C=4096`; total
space is `O(ND + D + N + C)`, with no full-volume masks, density copies, or
unsampled bounding-box arrays. On 64-bit Python the predecessor table is
`8*N*D` bytes (about 1.95 MiB for `N=1000,D=256`), and the four rows are `32*D`
bytes. Unreachable predecessor slots and row zero are unused/uninitialized;
only reachable chosen states are followed during backtracking. NumPy-compatible
non-array inputs can require materializing the input itself; use an existing
NumPy array/memmap to avoid that caller-input conversion.

Cancellation is polled before scanning/allocation, at each chunk of at most
4096 candidate values in both passes, at each band/chunk of transitions, every
4096 backtracking steps, during output chunks, and before return. It does not
interrupt an individual NumPy allocation or primitive. The callback must not
modify the volume during this two-pass read. The API neither caches results nor
starts threads, writes files, or acquires locks.

This discrete model follows only the sampled columns. It does not validate
voxels along the straight segments between sparse gesture samples; resample a
gesture explicitly upstream if denser spatial evidence is needed. Threshold
and continuity constrain candidates and adjacent sample jumps, respectively.

## Focused verification (2026-10-28)

Verified with the project's existing virtual environment, Python `-B`,
`PYTHONDONTWRITEBYTECODE=1`, `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`, and
`TEMP`/`TMP`/`TMPDIR` set to the absolute project
`temp/depth-20261028/core` directory:

```powershell
.venv/Scripts/python.exe -B -m pytest tests/test_filament_depth.py -q -p no:cacheprovider --basetemp temp/depth-20261028/core/pytest -W error --tb=short
```

Result: **104 passed**, with warnings treated as errors. The known curved tube
has zero returned physical-position error and exact voxel-depth recovery, both
with and without a raw threshold. All three anisotropic plane fixtures recover
their expected physical XYZ points. Twenty-four seeded reference cases check
path and cost against exhaustive enumeration or a dense small-state solver.
Additional tests cover strict numeric raw comparisons, cancellation inside
candidate and DP chunks, no full-volume or dense-transition allocations, and
execution with graphical/graph imports blocked. No full-root test collection or
GUI test was run. This verifies the discrete synthetic contract; it is not a
claim of accuracy on unprovided real microscopy data.
