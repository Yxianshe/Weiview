# Mask channel numerical core

`weiview.mask_channel_core` is independent of Qt, datasets, files and host caches.
It reads source arrays and returns owned arrays. Public functions:

```python
normalize_parameters(parameters) -> dict
compute_channel(volume, labels, spacing, parameters, *, ids=None, cancel=None)
# {'data': owned ZYX ndarray, 'parameters': canonical dict, 'summary': JSON dict}
lossless_cast(values, dtype, *, cancel=None) -> owned ndarray
```

## Parameters and inputs

The canonical mapping has **eight** exact keys. Unknown keys and unsupported
values raise `ValueError`; booleans are not accepted as numeric constants or
channel indices. NumPy integer and floating scalars normalize without changing
their values. Integer constants stay Python integers, including uint64 maxima.

| Key | Default | Accepted values |
| --- | --- | --- |
| mode | intensity | intensity, outside_distance, inside_distance, signed_distance |
| inside_mode | keep | keep, constant |
| outside_mode | constant | keep, constant |
| inside_value | 0 | finite int/float |
| outside_value | 0 | finite int/float |
| distance_dtype | float32 | float32, float64 |
| source_channel | 0 | nonnegative integer |
| frames | object | object, all |

Both policy constants remain canonical even when their modes use `keep`.
Intensity ignores distance precision numerically; distance ignores intensity
policies numerically. `source_channel` and `frames` are retained for the workflow
owner: the core receives one already-selected ZYX source volume.

`volume` is nonempty, three dimensional, with real integer or floating dtype.
Kept NaN and signed infinities are permitted. Labels have matching shape and
nonnegative integer or bool dtype. Floating label arrays are rejected, even if
their entries happen to be integral. Spacing is three positive finite numbers
in **XYZ** order; EDT sampling is **ZYX** `(sz, sy, sx)`.

`ids=None` selects all nonzero labels. Explicit `[]` selects none. Requested IDs
must be positive Python/NumPy integers no greater than `2**64-1`; float, string,
boolean and negative IDs are rejected. Duplicates are collapsed and summaries
sort IDs. Unknown IDs are reported, not silently replaced with other labels.
Nonnegative signed labels are converted to uint64 only within bounded lookup
blocks, preventing NumPy mixed int64/uint64 sorting from promoting exact IDs to
float64.

## Intensity and exact conversions

Each side independently retains source values or uses its finite constant.
The output first tries the source dtype, then supported integer and floating
dtypes, accepting only a dtype that exactly represents all retained values and
the constants actually used on nonempty regions. Inactive constants do not
affect dtype selection. A float32 source plus Python `0.1` fill therefore may
need float64; integral sources with a fractional fill never truncate the fill.
Raw source values that are entirely replaced do not constrain the output dtype.

`lossless_cast` preserves mathematical values, including exact high powers of
two converted to floating point. It is not a blanket refusal to convert uint64
to float64: `2**63` and `2**64-2048` are representable, while `2**64-1` is not.
Integer ranges are checked as exact integers. Floating-to-integer checks use
inclusive lower and exclusive power-of-two upper bounds, finite checks and
integrality before casting. Integer-to-floating checks verify those bounds
before any cast-back, so rounded `2**64` never undergoes a uint64 cast-back.
Float narrowing requires exact equality, with NaNs considered equal and
infinity sign preserved. There is no NaN payload-bit guarantee across promotion.
Even a same-dtype conversion returns an owned copy. Strided, scalar and empty
arrays are supported by this helper.

If no supported homogeneous real dtype can preserve the required values, the
core raises a useful `ValueError`. In this Windows runtime, `longdouble` has
float64 precision; a retained `uint64(2**64-1)` and a fractional fill cannot share
a lossless dtype. The workflow must surface this limitation, not round raw data.

## Distance geometry

Distances use physical spacing and **voxel centers**. They are not distances to
a continuous voxel-box surface, and no interpolated zero-level membrane is
implied.

* `outside_distance`: nearest selected foreground center; selected voxels are
  zero. Empty or unknown-only foreground raises `ValueError`. Full foreground
  returns all zero without invoking EDT.
* `inside_distance`: nearest unselected center or adjacent exterior lattice
  center, whichever is nearer; unselected voxels are zero. Exterior distance
  along axis coordinate `i`, extent `n`, spacing `s` is the minimum of
  `(i+1)*s` and `(n-i)*s`. Empty foreground returns zero; full foreground uses
  exterior distances only, without invoking EDT.
* `signed_distance`: outside positive, selected foreground negative inside
  distance. Empty foreground raises; full foreground is negative exterior
  distance.

The exterior minimum is calculated on blocks of at most 65,536 positions; no
padded full volume is allocated. SciPy never receives an all-true/no-zero
input. Signed transforms run sequentially, and the first float64 result is
released before requesting the second. No feature indices are requested.

Distances are computed with SciPy float64 arithmetic. Output float32 conversion
intentionally rounds finite distances, independently of `lossless_cast`.
Float32 underflow/rounding follows NumPy; a finite-to-infinite conversion raises
and recommends float64 or smaller physical units. Nonfinite EDT results also
raise rather than returning a fictitious physical field.

The local `scipy.ndimage.distance_transform_edt` docstring and complete Python
implementation were read for SciPy **1.17.1**. It uses distances to zero-valued
elements, array-axis sampling and float64 results. Its internal feature-transform
buffers exist even with `return_indices=False`; the core does not claim to
eliminate those internal allocations. The current official manual identified by
the spec is 1.18: [SciPy EDT documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.distance_transform_edt.html).
No SciPy upgrade was made. Formal evidence retains the inspected local source.

## Summary and cancellation

Summary keys are `mode`, `dtype` (NumPy dtype name), `selected_voxel_count`,
`selected_ids` (present selected labels), `missing_ids` (requested absent labels),
`finite_min`, `finite_max`, `nonfinite_count`, `geometry_definition`, `unit_role`.
Ranges exclude NaN/Inf; both extrema are `None` when no finite value remains.
Integer extrema and IDs remain exact JSON integers. Unit role is
`source_intensity` or `physical_distance`; the calling dataset supplies the
actual intensity/distance unit name. No arrays are embedded in summaries.

An optional zero-argument cancellation predicate raises `InterruptedError`
without returning partial output. It is polled at entry, in bounded Python
processing blocks, around dtype candidate scans, before and immediately after
every EDT invocation, and before return. SciPy's compiled transform itself is
not interruptible mid-call. Inputs are not modified on success or failure.

## Verification and reproducibility

Run only the core and existing CPU mask regressions for this task:

```powershell
# Child-only TMP/TEMP/TMPDIR point to temp/mask-channel-20261029/core;
# PYTHONIOENCODING=utf-8, no pytest cache, a fresh basetemp for each run.
.venv/Scripts/python.exe -B -m pytest tests/test_mask_channel_core.py tests/test_object_ops.py -k mask -q --basetemp=temp/mask-channel-20261029/core/pytest-UNIQUE -p no:cacheprovider
```

The tests include literal anisotropy/deep-center/full/empty/nonfinite cases,
exact int64/uint64 limits, large-ID sorting, source immutability, cancellation,
EDT result lifetime and lack of requested indices/padding. Independent brute
force enumerates all 4,096 unions in a 2×2×3 lattice for each distance mode,
comparing every voxel with physical center-to-center distances and explicit
exterior centers. Float64 oracle comparison uses `rtol=1e-14`.

Formal `mask-core-*` files live in `results/mask-channel-20261029`. They retain
raw RED and GREEN output, exact argv/child environment/exits, local SciPy source,
benchmark recipe and samples, direct-byte source freeze, and handoff. The
benchmark constructs a 48×128×160 anisotropic ellipsoid plus an unselected
border object, using uint16 intensities, XYZ spacing `(0.37, 0.61, 1.9)` and ID17.
Three repetitions measure the complete API including validation and summaries;
input creation and imports are excluded. `tracemalloc` peaks include NumPy
tracked data and returned output, not all native malloc or process RSS.
The initial representative medians were 0.036 s intensity, 0.084 s outside,
0.135 s inside and 0.208 s signed; signed traced peak was about 54.1 MB,
comparable to outside's single EDT. Consult the final performance JSON for
the measurements corresponding to the frozen source.

Scratch and reusable one-off scripts remain only under
`temp/mask-channel-20261029/core`. Per the phase owner's explicit instruction,
this task performs **no cleanup**, queue edits, whole-suite or native GUI runs.

## Parent integration and contiguous-volume performance

The original owner's source archive above is historical. Parent integration
keeps the three public APIs and all exact conversion checks. Normal C-contiguous
input chunks are views; strided inputs still use bounded C-order flatiter copies,
so reshaping a strided source never allocates a full-volume copy. Newly allocated
C-contiguous outputs use flat array views for assignment. A last chunk view of
the outside EDT is explicitly released before the inside EDT starts; the original
weak-reference regression caught and now guards that lifetime boundary.

Bool source intensity is adapted by the host/workflow to logical uint8 0/1,
including noncanonical True bytes. Core still accepts only real i/u/f volumes.
The source Bool bytes are not rewritten. Parent's `mask-perf-*` evidence and
release summary identify the final integrated source and timings separately
from the original owner benchmark and freeze.
