# Flat-field CPU core

`weiview.flatfield_core` exports two NumPy-only scientific APIs (the reused
`mask_channel_core.lossless_cast` owner also depends on SciPy). No Qt, VTK,
dataset module, image I/O, registration, resampling or host mutation is used.

```python
prepare_reference(flat, dark=0.0, *, minimum_reference=0.0, cancel=None)
correct_volume(volume, flat=None, dark=0.0, *, prepared=None,
               minimum_reference=0.0, out=None, cancel=None)
```

## Formula and reference snapshot

`corrected = (raw - dark) * gain`, where `gain = mu / (flat - dark)`.
`mu` is the mean over the **whole reference field** of finite positive
`flat - dark` values strictly greater than `minimum_reference`. The threshold
must be finite and nonnegative. No valid reference raises `ValueError`.

Flat and array dark inputs are nonempty real numeric or boolean XY or ZYX arrays. XY
must match exactly; only singleton Z can broadcast. A scalar dark must be
finite and losslessly representable as float64. Nonfinite array dark values
invalidate the corresponding reference pixels. Integer and floating inputs
are checked with the existing public `lossless_cast`; unrepresentable values
raise `ValueError` instead of silently rounding. Boolean arrays have numeric
zero/one semantics; complex data are not accepted. Scalar bool dark and scalar
bool minimum_reference remain disallowed. NaN representation semantics follow `lossless_cast`; no NaN
payload-bit guarantee is made.

`prepare_reference` returns a plain dict:

| Key | Meaning |
| --- | --- |
| `gain` | Owned float64 ZYX coefficients, NaN at invalid reference pixels |
| `dark` | Read-only float64 ZYX broadcast view of an owned dark snapshot |
| `scale` | Finite positive Python float `mu` |
| `valid_reference` | Python int count over the full reference field |
| `invalid_reference` | Python int count over the full reference field |
| `minimum_reference` | Validated Python float threshold |

Original flat/dark arrays may subsequently change without changing this
snapshot. Treat the returned coefficients as read-only resources: the caller
can technically modify `gain`, and doing so intentionally changes the snapshot.

The prepared dict is authoritative. With `prepared=...`, the `dark` and
`minimum_reference` arguments are unused (the default `dark=0.0` works).
Passing both `flat` and `prepared` raises `ValueError`. The host can reuse
one snapshot for an actual flat/dark TC pair; the core has no global cache.

For ROI correction, shallow-copy the dict and slice its coefficients, retaining
the full-field scale, reference counts and threshold. Counts are **not** checked
against the sliced gain size. Example for a 3D ROI (use `slice(None)` in Z
for a singleton reference):

```python
roi = dict(prepared,
           gain=prepared['gain'][:, y0:y1, x0:x1],
           dark=prepared['dark'][:, y0:y1, x0:x1])
result = correct_volume(raw_roi, prepared=roi)
```

Prepared gain/dark must be float64 ZYX arrays with exactly matching XY and
compatible singleton/full Z. Relative to the target, their combined Z is
either 1 or the target Z. Scalar dark belongs to `prepare_reference`; prepared
dict dark uses the ZYX array form. Prepared scale must be finite and positive.

## Output, arithmetic and cancellation

`volume` is nonempty real numeric or boolean ZYX. The result is
`dict(data=..., summary=...)`. Without `out`, data is an owned float64 ZYX
array. With `out`, data is that exact array, including strided output views.
Output must be writable float64, match the volume shape, and share no memory
with the volume or any flat/dark/coefficient input to that call. Strided and
read-only source arrays are supported.

Invalid raw/reference pixels become NaN. Negative corrected values remain
negative; no clipping or normalization to an integer range occurs. Arithmetic
overflow from finite operands raises `ValueError` at reference subtraction,
gain division, raw subtraction or correction multiplication. Input infinities
are invalid data, not arithmetic overflow. Intermediate finite arithmetic is
checked too: an overflowing subtraction is rejected even if a later multiply
could mathematically reduce its magnitude.

Positive-reference averaging divides by the largest valid denominator before
pairwise chunk summation and `math.fsum` of those sums. Multiplication by the
maximum occurs after averaging, avoiding overflow in the unscaled sum.

All value conversion/math loops use blocks of at most 65,536 elements (intentionally
below the 262,144-element upper bound), including
strided and broadcast inputs via bounded C-order flat slices. There are no
full broadcast tiles or voxel coordinate grids. Persistent reference storage
is the gain plus a snapshot of the original dark array (one scalar for scalar
dark); full-volume output is the only volume-sized allocation. Caller-owned
`out` avoids that allocation. The parent owns the full TCZYX exact derived
copy, TC mapping, last-pair cache and ROI selection.

`cancel` is an optional zero-argument predicate. It is checked before work,
between bounded conversion/math blocks, and before return. True raises
`InterruptedError`. Cancellation/errors may partially fill the disposable
output buffer. Input volume and reference arrays are never modified; the host
commits only a fully successful result.

The summary contains exactly JSON-safe Python values:
`valid_pixels`, `invalid_pixels`, `negative_pixels`, `scale`. Pixel counts
describe the corrected volume/ROI; reference counts belong to the snapshot.

## CPU-only validation

Run with plugin autoload disabled and no pytest cache, using `.venv/Scripts/python.exe -B`:

```text
python -B -m pytest tests/test_flatfield_core.py tests/test_mask_channel_core.py
  -q -p no:cacheprovider
  --basetemp=temp/flatfield-20261030/core/pytest-final
```

Task evidence belongs in `results/flatfield-20261030/core`; transient pytest
output belongs in `temp/flatfield-20261030/core`. The core tests exercise known
truth, invalid/negative values, singleton Z, stable mean near float limits,
finite overflow, exact uint64 conversion, immutable snapshots, ROI reuse,
strided arrays, output aliases, cancellation, bool source/reference arrays with
scalar bool parameters rejected, and one preparation across eight
volume corrections. Timing is recorded without a machine-dependent speed
threshold; it does not measure rendering or GPU performance.
