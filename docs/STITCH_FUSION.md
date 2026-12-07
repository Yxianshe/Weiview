# Stitch fusion

Owner: fusion. Implementation: `weiview/stitch_fusion.py`; maintained tests:
`tests/test_stitch_fusion.py`; reproducible memory experiment:
`tools/fusion-benchmark.py`. Geometry and dataset compatibility are delegated
to `stitch_layout.mosaic_geometry` and `stitch_layout.validate_datasets`.

## API and coordinates

```python
fuse_tiles(datasets, positions_xyz, *, blend='feather',
           interpolation='linear', dtype='float64', fill_value=0.,
           output=None, coverage_output=None, block_shape=(8, 256, 256),
           cancel=None, progress=None) -> dict
```

Inputs are canonical TCZYX `VolumeDataset` arrays or read-only memmaps.
Positions and spacing are XYZ; positions are the physical centers of the
first source voxels. Inputs, positions and metadata are not modified.
All frames and channels are fused using the same translation. The layout
validator requires compatible T/C, exact spacing, synonymous unit spellings
and already aligned complete unique channel names (or all unnamed).
Fusion does not reorder channels or convert physical units.

Returns `data` (TCZYX), `coverage` (ZYX uint32), `origin_xyz`,
`positions_xyz`, `spacing`, `unit`, `channel_names`, and `report`.
The origin is also a first-voxel center. Shape, including any unused terminal
centers from a subpixel translation, comes directly from layout geometry.

`output` must be an existing writable ndarray/memmap of exactly the output
shape and requested floating dtype. `coverage_output` must have the geometry
shape and uint32 dtype. Supplied arrays are returned by identity. Strides are
allowed. Aliasing an input/another output is rejected; different mappings of
the same file are also conservatively rejected. Fusion does not flush, close
or persist caller-owned maps. With `None`, the corresponding output is
allocated in memory; large workflows should supply file-backed output maps.

## Support, finite-mask resampling, coverage

A tile contributes geometrically only where each local coordinate lies in
the closed interval `[0, size-1]`. There is no half-voxel support extension,
outside extrapolation or padding contribution. A subpixel singleton can have
no output center inside its support. Fusion consumes layout's canonical
`offsets_zyx`: layout alone derives the near-integer normalization bound
from the original physical positions and spacing. Fusion never recomputes
raw offsets from those positions and has no independent snapping epsilon
or support extension. The same canonical offset determines geometric
coverage, source corner indices and interpolation weights. The returned
`positions_xyz` retains the caller's original physical values.
Layout also returns `offset_tolerance_zyx` and `offsets_snapped_zyx` for
diagnosis; fusion does not treat these as support or intensity thresholds.
See `STITCH_LAYOUT.md` for its outward-rounded physical-coordinate error
bound, integer-lattice reconstruction condition and refusal of unresolved
half-voxel uncertainty.

`nearest` selects `floor(local_coordinate + 0.5)` (ties toward the larger
index). `linear` uses the eight separable ZYX corner weights. The scalar rule
for each tile and each T/C is

```text
m = sum(corner_weight * isfinite(source_corner))
v = sum(corner_weight * finite_source_corner_or_zero) / m, if m > 0
```

The value and mask use the same interpolation and ROI. Zero-weight NaN/Inf
corners cannot contaminate a finite sample. `m == 0` means no intensity vote
from this tile for this T/C. Finite-mask normalization occurs before tile
blending: a tile with one remaining finite interpolation corner gets one
tile vote, rather than a reliability weight proportional to `m`.
There is no arbitrary positive-mass cutoff: a true fractional translation
with finite support as small as `2**-30` still contributes. Roundoff-sized
integer-placement artifacts are corrected by the shared geometry convention,
not by discarding genuinely small positive interpolation weights.

Translation leaves one constant interpolation phase per axis on the integer
output lattice. Fusion splits a canonical offset into `n=floor(offset)` and
`f=offset-n`. For `f>0`, source lower/upper indices are `k-n-1`/`k-n`, with
weights `f`/`1-f`; for `f=0` the lower index is `k-n` with weight 1. This avoids
rounding a real small phase to zero in `k-offset` followed by `q-floor(q)`.
Nearest selects `k-n-int(f>0.5)`, preserving its defined tie rule. Geometric
support uses `ceil(offset)` through `floor(offset)+size-1`, rather than adding
size before floor and possibly losing the fractional part. Approximate
continuous local coordinates are used only for the smooth feather taper;
source corner selection and the finite mask retain the original phase.

Coverage counts geometrically supported **tiles**, independently of mode,
finite mask and T/C. It can be positive while all intensities are fill. It is
not a count of valid source corners, successful intensity votes, or a
confidence measure. Zero valid votes produce `fill_value`, even where
coverage is nonzero. NaN and either infinity are ignored per local sample;
an entire source tile is never dropped because one voxel is invalid.

## Four modes and numerical precision

* `first`: the first finite interpolated tile vote in input order.
* `max`: the greatest finite tile vote; all-negative values remain negative.
* `mean`: the equal-weight mean of finite tile votes.
* `feather`: a weighted mean using the positive separable tent weight
  `product(1 + min(q_axis, size_axis-1-q_axis))` in local voxel coordinates.
  Edges have nonzero weight; a singleton axis contributes weight 1.
  This is an explicit voxel-distance convention, not physical-distance
  weighting or a claim to reproduce a vendor's fusion algorithm.

Only nearest/linear and float32/float64 outputs are supported. Resampling and
running means use float64; a convex running mean avoids overflowing a raw
sum of otherwise finite large values. Output is derived floating data:
interpolation, averaging and float32 conversion can round values. A finite
source/interpolated/result value outside the working/output floating range
raises `ValueError`; silent finite-to-infinity conversion is not allowed.
`fill_value` must be finite and within the selected output range.

Every int64/uint64 source value must be exactly representable in the selected
output floating dtype **before interpolation**. This check scans all source
T/C in bounded regions before writing either output, including tiles hidden
by `first` and voxels not sampled on the output lattice. It compares a safe
integer round trip, checking the upper range first to avoid overflow on
int64.max/uint64.max. For float64, `2**53 + 1` is rejected, whereas `2**53 + 2`,
`-2**63` and the representable uint64 value `2**64 - 2048` are allowed.
For float32, int64 value `2**24 + 1` is rejected. This is deliberately
stricter for 64-bit integer inputs; smaller integer and floating inputs have
the declared derived floating precision. It does not assert that a blended
64-bit integer result remains an exact integer.

## Bounded work, cancellation and progress

Spatial blocks are processed independently, one T/C at a time. Every tile
intersection reads only a source bounding ROI; linear interpolation adds
at most one source voxel per axis. Source dtype conversion and the finite
mask are confined to that ROI. Accumulated values, valid flags, coverage,
weights, resampling arrays and corner weights are bounded by one spatial
block. Corner arrays are reused iteration by iteration. There is no
whole-tile floating conversion, T/C-wide temporary stack or full-mosaic
floating accumulator. Small per-tile coordinate vectors and T/C statistics
remain in memory. The two result arrays are necessarily mosaic-sized;
choosing `None` for them does not provide constant total memory.

`block_shape` is three positive integers in ZYX. Cancellation is polled
before validation, during each 64-bit precision-check region, at block and
T/C boundaries, before each tile sample and after the final progress event.
An active cancellation raises `InterruptedError`. Processing and callback
exceptions propagate. Neither cancellation nor an error returns a success
dict; caller-owned output may be partial and must not be presented as a
completed volume. Precision validation precedes output writes.

`progress` runs synchronously in the calling worker with a dict containing
`stage='fusion'`, `phase='fusion'`, `completed_blocks`, `total_blocks`,
`completed` and `total`. It is emitted after each completed spatial block,
including all T/C. There are no Qt imports, windows or background threads.

Report fields distinguish:

* `geometrically_covered_voxels`, `uncovered_voxels`, `coverage_max` and
  `geometric_contribution_count` (sum of spatial coverage, independent of T/C).
* `valid_output_voxels_tc` and `no_valid_output_voxels_tc`, T-by-C lists.
  The latter includes geometric holes and geometrically covered invalid-only
  samples.
* `invalid_tile_samples_tc`, T-by-C counts of supported output samples at
  which a tile's interpolation mask has no positive finite support. These
  count tile samples, so they may exceed the number of output voxels.
* Effective mode, interpolation, dtype/precision conventions, block count,
  `max_work_block_voxels` and `max_source_region_zyx`. The last two describe
  observed dimensions, not a substitute for measured process memory.
* `coordinate_convention`, identifying the shared canonical layout offsets
  and the absence of a separate fusion offset or mass cutoff.

## Verification and limits

The maintained tests use a scalar output-center/source-corner oracle that
does not call fusion/layout helpers. They cover all four modes, both
interpolations, all six T/C pairs, anisotropic spacing, negative coordinates,
subpixel XYZ, unequal sizes, NaN/Inf, geometric-only coverage, literal feather
weights, negative maxima, singleton support, real NPY map outputs, precision
rejection and exact large integers, finite range, cancellation and ROI bounds.
An ndarray source probe rejects any read larger than block plus halo, also
during int64/uint64 prevalidation.

The common-origin regression uses literal expected values and coverage for
physical origins `0, 1, -35.2, 100`, all four modes, both interpolations,
XYZ placements, both input orders and 2T/3C. NaN and positive/negative infinity
are placed in non-reference T/C while another T/C remains finite. It checks
`invalid_tile_samples_tc` as well as intensity: first/max can otherwise hide
an incorrect finite-mask vote. Real offsets `1 +/- 2**-30`, `1.25` and `1.375`
must retain their fractional support and finite-mask behavior. In particular,
an actual tiny positive interpolation mass may not be discarded to make the
integer-origin regression pass. The original finding and subsequent red/green
evidence remain in `results/stitcher-20261029/fusion-registration-review.md`.
Additional literal tests preserve distinct representable offsets
`nextafter(1,0)`, `nextafter(1,2)` and `2**-60`, including their exact geometric
support and tiny positive NaN/Inf-mask contribution. The first demonstrates
why the order of floor and size addition matters; the last demonstrates why
subtracting an offset from a destination index must not define mask weights.

`tools/fusion-benchmark.py --scratch <fresh-task-directory> --output <json>`
starts three fresh project-Python processes: small/fixed block, large/fixed
block and large/8-times-block-volume. Each process uses two real uint16 NPY
source maps, 2T/2C, subpixel XYZ, feather+linear, writable NPY output and
coverage maps, and an independent constant-image/edge-weight oracle.
Imports and fixture construction precede the measurement. All fusion work,
including validation and all T/C, is included. It records actual child exit
codes, PIDs, NumPy/Python versions, tracemalloc peaks and Windows private
commit/working-set snapshots. Working set includes mapped file pages and
must not be read as an anonymous working-memory bound. The experiment
checks bounded fixed-block allocation, increased memory with increased
block volume, and large-case peak below half a single full tile float64
copy. This is a controlled allocation experiment; it does not prove a
universal RSS ceiling or benchmark independent acquired tile accuracy.

Formal evidence is restricted to `results/stitcher-20261029/fusion-*`.
Scratch remains under `temp/stitcher-20261029/fusion/` for the host's unified
handoff, as requested. No GUI acceptance, vendor equivalence, registration
accuracy, compression performance or full-project test-suite result is
claimed by this owner.
