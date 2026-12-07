# CPU contour autofit core

`weiview.contour_autofit` defines an independent deterministic greedy active
contour for one closed curve on one real, finite 2D image. It depends only on
NumPy, SciPy, and the Python standard library. It contains no GUI, rendering,
label editing, object creation, or network operations. Source pixels and caller
control points are never modified; read-only and strided arrays are supported.

This is a locally defined method informed by the manual's workflow goals. It is
not a verified reproduction of the Williams–Shah equations or Imaris presets.
The parent source review recorded the official [UCF bibliographic entry](https://stars.library.ucf.edu/scopus1990/1146/)
for the 1992 paper, DOI `10.1016/1049-9660(92)90003-L`; that verifies the citation
only. The Princeton PDF returned HTTP 403. Its content was not retrieved through
another route, and no equivalence to that unavailable text is asserted here.

## API and units

```python
normalize_parameters(mapping) -> dict
refine_contour(image, points, *, spacing=(1., 1.), parameters=None, cancel=None) -> dict
```

`normalize_parameters(None)` or an empty mapping gives exactly these seven keys:

| Key | Default | Meaning |
| --- | ---: | --- |
| `continuity` | 0.2 | Relative continuity energy weight |
| `curvature` | 0.2 | Relative curvature energy weight |
| `image_energy` | 1.0 | Relative negative gradient magnitude weight |
| `reach_distance` | 1.0 | Maximum vertex movement per sweep, physical units |
| `iterations` | 60 | Total maximum sweeps over all scales |
| `ssc_iterations` | 3 | Gaussian scales sharing that total budget |
| `gauss` | 1.0 | Finest Gaussian sigma, physical units |

Partial mappings use the remaining defaults and are copied. Unknown keys,
booleans, nonnumeric or nonfinite values, and negative values raise `ValueError`.
Reach must be positive; iteration counts must be positive integers, with
`ssc_iterations <= iterations`. The three weights cannot all be zero. Zero
Gaussian sigma and individual zero weights are valid. Common scaling of all
weights leaves the choice unchanged.

`image[row, column]` has at least two rows and columns. Points are an `N x 2`
array of continuous `(x, y)` pixel coordinates, where X is column and Y is row.
Spacing is `(sx, sy)`, both positive finite real values, in the same physical
unit as Reach and sigma. Points must lie in `[0, width-1] x [0, height-1]`.
The last-to-first segment closes the curve implicitly. One optional repeated
closing point is removed. At least three distinct vertices and nonzero signed
area are required. Other duplicate vertices are rejected. There is no general
segment-intersection validator or topology preservation guarantee; callers
should supply a simple closed curve and inspect the fitted result. Multiple
curves, holes, and open curves are outside this API.

## Sampling and image preparation

For a nonconstant image, controls are uniformly resampled along the original
closed polyline's physical arclength, starting at its first vertex. With physical
perimeter `L`, target spacing `h = min(sx, sy, Reach/2)`, the requested count is
`max(8, ceil(L/h))`, capped at 2048. Actual arclength spacing is `L/count` along
the original polyline; the distance across a sampled corner can be shorter.
No extra resampling occurs during fitting, so point identities remain stable.

The returned `resampling` mapping records `applied`, `capped`, `requested_points`,
`target_spacing`, and `actual_spacing`. A capped result is explicitly an
approximation: its spacing can exceed both the requested Reach sampling and
pixel spacing. It must not be described as full pixel resolution.

A constant image returns independent copies of the original controls, with the
optional closing duplicate removed, zero completed iterations, zero displacement,
and `converged=True`. It does not resample or shrink the shape. Its resampling
metadata has `applied=False`, `capped=False`, `requested_points=N`, and
`actual_spacing=None`.

Nonconstant intensities are normalized to `[0, 1]` before Gaussian filtering or
gradient evaluation. Integer offsets are subtracted before conversion to float,
preserving representable low-bit contrast in `uint64` and signed integer data.
Floating spans that would overflow `high-low` are scaled first. This avoids
overflow from opposite-sign extreme finite pixels and gradient underflow from
tiny source intensity ranges. Contrast already lost in the caller's floating
representation cannot be recovered.

## One sweep

At each scale, the Gaussian has physical sigma `gauss * (S-stage)` for zero-based
stage and `S=ssc_iterations`, thus decreasing from `S*gauss` to `gauss`.
SciPy receives row/column sigma `(sigma/sy, sigma/sx)`, with nearest boundary
extension. Central finite differences in the interior and one-sided differences
at image borders estimate physical derivatives. Edge energy is the negative
gradient magnitude, evaluated at candidates by bilinear interpolation.

For a nonconstant image, the coarsest scale is checked before normalization,
resampling, or filtering. Each axis's Gaussian support radius, using SciPy's
default `truncate=4` and `radius=int(4*sigma_pixels+0.5)`, must be at most 4096
pixels (8193 kernel coefficients per axis). The smaller of `sx,sy` gives the
largest pixel sigma and therefore bounds both axes and every later scale.
Exceeding this explicit budget raises `ValueError`, advising the caller to
lower physical Gauss or SSC or check spacing units. No sigma is clamped and
no approximate filter is substituted. A constant image still takes its
unfiltered zero-iteration path.

At the start of each sweep, compute the mean physical edge length `dbar` once.
Update vertices in their input order, immediately publishing each new position
to its adjacent vertices within the same sweep. The previous neighbor may
therefore already have moved; at the last vertex the next neighbor has moved.

For candidate physical position `v`, previous `p`, and next `q`, the terms are:

```text
continuity = abs(dbar - norm(v - p))
curvature  = norm(p - 2*v + q)^2
image      = -gradient_magnitude(v)
```

Each vertex has 17 candidates: center, then E, SE, S, SW, W, NW, N, NE at Reach,
then the same directions at Reach/2. Here east increases X and south increases
image Y. Diagonal physical offsets have components `radius/sqrt(2)` so their
length is radius. Convert offsets to pixels with `(sx, sy)` and clamp each
candidate to the image bounds. Duplicates created by clamping are harmless.
Every vertex's movement in one sweep is at most Reach in physical units.

Each energy term is normalized independently across this vertex's candidates
as `(term-min)/(max-min)`, then multiplied by its weight and summed. A range
no larger than `64*float64_epsilon*max(abs(min), abs(max))` contributes zero;
this avoids amplifying floating roundoff on a spatially constant gradient.
The minimum weighted energy wins. Candidate center is first, so exact ties
cause no motion. This finite local search offers no global optimality guarantee.

The total iterations are divided by `S`; the first `iterations % S` scales
receive one extra sweep. Early stopping occurs at a scale if its largest
physical vertex movement is less than `1e-3*min(sx,sy)`. Later, finer scales
still run within their own allocations. Skipped iterations are not reassigned.

## Results and cancellation

| Result key | Meaning |
| --- | --- |
| `points` | Fitted, implicitly closed XY pixel coordinates |
| `initial_points` | Independent uniform samples of the input polyline; original controls for a constant image |
| `parameters` | Fresh canonical seven-key mapping |
| `iterations_completed` | Total sweeps actually performed |
| `stage_iterations` | Actual sweep count per scale, summing to the total |
| `converged` | Final scale met the movement threshold, or image was constant |
| `max_displacement` | Maximum physical distance between corresponding final and initial samples |
| `resampling` | Sampling and explicit cap approximation metadata |

`max_displacement` is neither a boundary accuracy measure nor a Hausdorff
distance. It can exceed Reach after multiple sweeps. `converged` describes
movement only, not correctness of the segmentation.

Cancellation uses an optional zero-argument predicate. It is checked before
image access, before preparation and each scale, after Gaussian filtering,
before each sweep, at every vertex, and before returning. A true value raises
`InterruptedError`; no partial result is returned and no source is mutated.
A NumPy/SciPy image operation already in progress cannot be interrupted; vertex
work between checks is bounded by 17 candidates. Per-sweep cost is linear in
the sampled contour length; each scale additionally filters and differentiates
the 2D image. The explicit Gaussian support budget prevents arbitrarily large
kernel support; it does not bound wall-clock cancellation latency independently
of image dimensions or establish a performance guarantee.

Repeated fits should receive the same original control points and source image,
rather than a prior fitted result. The core keeps no session state. The host
owns preview invalidation, background job lifetime, acceptance, undo, labels,
and raw-control overlays; none of those are implied by calling this function.

## Verification ownership

The parent's final serial verification on 2026-11-02 covered 15 selected test
files: **376 passed, zero failures, errors, or skips**, with every process exiting
0. Recorded suite durations sum to **42.329 seconds**; this is not a wall-clock
or application performance measurement. The selected runs include **96 core
cases, 14 Autofit UI cases, and one real MainWindow CPU/Qt workflow case**.
Preferences were isolated before collection. Recorded source sizes and
modification times remained stable across the runs. These results cover the
selected files, not the entire repository.

The durable records are [verification.json](../results/contour-autofit-20261102/verification.json)
for counts, per-process status, source stability, controls checks, and limits;
[regression.xml](../results/contour-autofit-20261102/regression.xml) for individual
final test results; and [diagnostics.txt](../results/contour-autofit-20261102/diagnostics.txt)
for the retained initial failures and recovered Windows diagnostic. These
references do not depend on temporary logs or screenshots.

The core tests were written before production. The recorded `core-red` phase
has the actual missing-module collection error, followed by explicit parent
release. Read-only review subsequently identified excessive Gaussian kernel
support as a P2 issue. The added support-budget test produced the actual
`kernel-red` result of one failure and 95 passes: the excessive-support case
reached the forbidden filter before validation. After explicit release, the
narrow guard was added without changing the energies or oracle. Its test passes
in the final 96-case core run. The earlier UI failures were also resolved
before the final 14-case UI run.

Core coverage includes analytic disk and ellipse boundaries, anisotropic
physical sampling, an independent scalar one-sweep energy oracle and literal
coordinates, per-sweep Reach, shared stage budget, early stopping, cancellation,
constant images, input immutability, repeatability, extreme finite intensities,
integer precision, invalid arguments, cap metadata, and Gaussian support limits.

The MainWindow workflow exercised Autofit on two raw slices, use, interpolation,
apply, save, and reopen, checking the saved pixels, UID, and labels. Separate
controls checks used `samples/cells3d_quick.npy` in `fluent-light` and
`mocha-dark` at scale ratios 1.0 and 1.5; both scale records have `errors=[]`.
Source pixels remained unchanged throughout. Preview left labels unchanged;
Use added one draft step, and Undo restored labels. Controls had reachable
footers. The
parent visually reviewed its own Qt captures in the light theme at both scales
for readable controls and visible preview lines.

The initial host run recovered from Windows first-chance `0x8001010d` during
`processEvents`, without assertion failure; the diagnostic remains in the
formal archive and did not recur in the final serial run. No native OpenGL
validation was performed. The real-image checks establish workflow and pixel
preservation, not biological segmentation accuracy. GPU behavior, rendering
quality, whole-PC responsiveness, and exact Williams–Shah/Imaris equivalence
are not established.

All runtime verification was performed by the parent. The core author read the
formal records and edited source/documentation only, without executing Python,
imports, tests, Qt, VTK, or scratch scripts. Core source and tests remain frozen.
