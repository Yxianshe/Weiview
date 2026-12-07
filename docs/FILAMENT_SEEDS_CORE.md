# Multiscale seed core

`weiview.filament_seeds` depends only on NumPy/SciPy and the CPU graph builder
when creating an empty graph. It does not import Qt, VTK, host adapters or a
classifier. Seeds are candidate centers of bright objects, not verified neuronal
endpoints, segments or spine identifications.

## API and coordinate contract

```python
detect_seeds(volume, *, spacing=(1, 1, 1), diameters=(1,), threshold=0,
             response_threshold=0, min_distance=None, max_candidates=100000,
             first_id=1, cancel=None) -> dict
attach_seeds(graph, seeds, *, source=None) -> new_graph
add_seed(graph, point, volume, *, spacing=(1, 1, 1), radius=1) -> new_graph
remove_seeds(graph, ids) -> new_graph
label_seeds(graph, ids, label) -> new_graph
clear_seeds(graph) -> new_graph
seed_rows(graph) -> list[dict]
```

Volumes are nonempty real numeric **ZYX** arrays. Spacing and points are **XYZ**;
spacing is finite and strictly positive. Physical origin is the voxel at index
zero. Radii, diameters and minimum distances use the same physical unit as
spacing. The core does not infer units, channels, frames, offsets or transforms.

Detection returns one dictionary: the eight arrays below plus `seed_meta`.
Attachment accepts either that dictionary or a graph containing the cloud and
`filament_meta.seeds`. A `None` graph creates a valid empty filament graph, with
no fabricated soma or filament geometry. All edit operations return new snapshots.

| Array | dtype | shape | meaning |
| --- | --- | --- | --- |
| seed_points | float64 | K × 3 | physical voxel-center XYZ |
| seed_radii | float64 | K | selected diameter / 2 |
| seed_ids | int64 | K | unique positive stable ID |
| seed_scores | float64 | K | selected normalized negative-LoG response |
| seed_manual | bool | K | manually placed point |
| seed_labels | uint8 | K | 0 unlabeled, 1 Keep, 2 Discard |
| seed_predictions | float64 | K | -1 unavailable; otherwise Keep score [0, 1] |
| seed_features | float64 | K × 6 | ordered features below |

Empty clouds retain these shapes and dtypes. Extension inputs are validated for
shape, finite values, labels, ID uniqueness/capacity, predictions and feature schema.
Scores/features are finite; radii are strictly positive. Prediction scores have
no accuracy or calibration interpretation supplied by this module.

## Detection numerics

Diameters are sorted and deduplicated. A caller can pass any positive finite
sequence, including a logarithmically spaced sequence; the core does not invent
intermediate scales. Each diameter `d` defines physical isotropic
`sigma = d / (2*sqrt(3))`. In voxel coordinates the Gaussian sigma is
`sigma / spacing[::-1]`. The response is

```text
R = -sigma² * sum_axis[(d²/d(voxel_axis)² G_sigma * I) / spacing_axis²]
```

Each second derivative uses a separable discrete Gaussian kernel in float64,
`mode="reflect"`, `truncate=4`, applied with SciPy `ndimage.correlate1d`.
Its Gaussian-weighted DC component is removed and the residual kernel sum
corrected at the center. Responses within `8*float64_eps*max_abs_input` of zero
are set to zero. This numerical floor scales with input intensity and is not a
percentile threshold. Filtering streams one scale at a time, keeping
only the best response and corresponding diameter volumes, plus temporary work
buffers. There is no scale stack. Exact response ties prefer the smaller diameter.
An uncorrected truncated analytic derivative previously produced false seeds on
constant data, especially below one voxel sigma. Regression tests now require
constant images to yield no candidates and constant offsets to preserve LoG
responses; the analytic anisotropic Gaussian check is also retained. Spatial
plateau tie handling is tested separately with a known positive response field.

Candidate centers must have finite raw intensity **strictly greater** than
`threshold`, and finite response **strictly greater** than `response_threshold`.
NaN and infinities are replaced by zero only in filter/feature work buffers, and
can never be candidate centers. This can influence nearby response/local moments;
there is no missing-data interpolation or finite-neighbor renormalization.

Find 26-neighbor spatial maxima of the best-response envelope. A connected maximum
plateau yields its first voxel in C/ZYX order. This is spatial maxima after scale
selection, not an independent 4-D space/scale extrema algorithm. Check
`max_candidates` against the plateau count **before** NMS. Exceeding the positive
integer cap raises `ValueError`; no strongest-N truncation occurs.

NMS visits descending response, then ascending C-order. It uses calibrated
Euclidean distance, suppressing distances **strictly less** than `min_distance`;
points exactly at the separation remain eligible. The default is the smallest
requested diameter / 2; zero disables distance suppression. Output rows follow
this selection order. Assign IDs consecutively starting at `first_id`; int64
capacity exhaustion raises `ValueError`. `next_seed_id` is a Python integer and
may be int64 maximum + 1 as an exhausted sentinel.

Cancellation accepts a callable returning truthy to stop. It is checked before
work, between derivative/scale stages, around peak extraction, during NMS and
feature loops, and before return. It raises `InterruptedError`; the caller must
discard the whole operation. Native SciPy filter calls themselves are not
interruptible. Derived nonfinite response, coordinates or features raise errors.

## Raw intensity scale and local features

The fixed feature order is:

```text
raw_intensity, response, diameter, local_mean, local_std, gradient_magnitude
```

Raw intensity is the original selected voxel value converted to float64, in the
original input scale. Automatic response uses that same intensity scale. Positive
intensity multiplication multiplies response, mean, standard deviation and
gradient magnitude; it does not change physical diameter. Thresholds and learned
models should therefore be used with compatible source intensity scales.

For **both automatic and manual** seeds, local Gaussian sigma is the candidate
physical **radius** (`diameter/2`), distinct from the detection sigma. Mean and
population standard deviation are Gaussian-weighted raw local moments. Standard
deviation is evaluated using deviations from the local mean. Gradient magnitude
is the Euclidean norm of the Gaussian first derivatives in physical coordinates
(intensity per physical unit), using derivative weights `offset_physical/sigma²`.
Discrete Gaussian weights are normalized; truncation is four sigmas and borders
reflect with half-sample symmetry. The support can contain repeated reflected
voxels at borders or on singleton axes. Border centers are allowed.

Features are sampled on bounded local patches with separable weights; adding a
point never filters or copies the whole volume. Detection also samples features
only for retained candidates. Very large physical radius relative to voxel
spacing still entails a large local support; there is no silent radius clipping.

## Editing, IDs and snapshot ownership

Manual input must be a finite physical XYZ point within inclusive voxel-center
bounds `0 .. (shape_xyz-1)*spacing`. Snap independently on each calibrated axis
to the exact nearest voxel center; half-index ties round toward the larger index.
No bound tolerance, clipping or source-geometry inference is applied. Reject
nonfinite sampled intensity and duplicate snapped centers. Manual response/score
is zero, diameter is twice the requested positive finite radius, and the other
features use the same raw local sampler. Existing cloud spacing/shape must match
the explicitly supplied volume calibration.

Adding allocates `next_seed_id`; deleting never recycles IDs. Clear retains an
empty extension **and its metadata/counter**, including source and detection
provenance. Add/remove/label/clear remove `model` and `classifier` from seed
metadata and reset **every** prediction to -1. Labels on surviving points remain
unchanged except for explicitly labeled IDs. Unknown IDs and labels outside
0/1/2 raise `ValueError`. No seed edit changes branch topology or branch metadata.

`attach_seeds` preserves supplied IDs, labels, predictions and seed model, which
is required for graph rebuilds and reload. It does not allocate replacement IDs.
For a fresh detection replacing a cloud, the caller must pass the old
`filament_meta.seeds.next_seed_id` as `detect_seeds(first_id=...)`; detection
already returns clear labels, unavailable predictions and no model. Source is
carried explicitly when replacing a cloud.

All returned arrays are read-only. Core-created seed arrays have immutable bytes
backing. Attachment shares stable read-only arrays, copies writable external
arrays, and also copies read-only views with writable underlying NumPy owners.
Nested metadata/row containers are deep-copied. Metadata dictionaries remain
editable for the owner (for example, to install a portable model), so edits must
be applied to the intended new snapshot. The source volume and its writable flag
are never modified.

## Metadata and graph integration

Attachment stores seed metadata at `graph["filament_meta"]["seeds"]`. The source
owner supplies a dict such as

```python
source = dict(channel=dict(index=0, name="signal"), frame=0, unit="um",
              source="input.tif", spacing=[.2, .2, 1.], shape=[20, 100, 100])
graph = attach_seeds(graph, detection, source=source)
```

The complete dict is deep-copied to `filament_meta.seeds.source` (so the input
path is `filament_meta.seeds.source.source`). The core itself records top-level
spacing/shape from the actual detection or first manual volume. It does not
manufacture channel, frame, unit or path. Detection records diameters, physical
sigmas, thresholds, distance, cap, border/nonfinite conventions, feature sigma
and ordered processing stages. Source owners must supply matching spacing/shape
and preserve the provenance associated with the actual detection input.

Every `filament_graph._rebuild` attaches the prior cloud via `attach_seeds`,
preserving its arrays, IDs, labels/model/predictions and independent source
provenance. Existing soma handling is unchanged. Every rebuild removes
`filament_meta.branch_classification`, even in graphs without a seed cloud;
branch geometry features must be recomputed after a graph edit.

`seed_rows` returns detached dictionaries containing `id`, `x/y/z`, `radius`,
`score`, `manual`, numeric `label`, `prediction` and each named feature. Missing
clouds return an empty list. The helper does not train or import a classifier.
