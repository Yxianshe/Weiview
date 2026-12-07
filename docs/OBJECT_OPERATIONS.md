# Object operations

`weiview.object_ops` contains NumPy operations with lazy SciPy/scikit-image growth backends. It imports no Qt,
rendering, window, data, or analysis module. These are bounded numerical building
blocks, not claims of equivalence to Imaris or any proprietary algorithm.

## Exact public API

```python
filter_result(result, rules) -> dict
matching_ids(rows, rules) -> tuple[int, ...]
select_result(result, ids, keep=True) -> dict
edit_labels(labels, operation, ids, *, axis=None, index=None) -> numpy.ndarray
paint_labels(labels, plane, slice_index, points_xy, radius, label_id) -> numpy.ndarray
mask_volume(volume, labels, ids=None, inside=True, fill=0) -> numpy.ndarray
grow_region(volume, seed_zyx, low, high, labels=None, label_id=None, *, cancel=None) -> numpy.ndarray
```

All calls leave inputs unchanged, including read-only and strided arrays. Array outputs
are independently owned and writable; returned result rows and metadata are deep copied.
`matching_ids` instead borrows rows and returns only an exact ordered ID tuple.
"Immutable" describes the operation, not a read-only flag on the returned value.
Arrays use **ZYX** order. Labels must be nonnegative integer arrays (not boolean);
zero is background. Existing label dtype and IDs are preserved. ID arguments are
iterables of positive integers, with duplicates ignored and no float coercion.
IDs through the uint64 maximum are supported; invalid IDs raise `ValueError`.

## Selecting and filtering results

0.84 adds `matching_ids(rows, rules)` for metadata-only preview. It shares the
same inclusive AND mask as `filter_result`, validates unique positive uint64 IDs,
and returns matching IDs in source-row order. It accepts no label/point/radius
arrays and copies no scientific geometry. Empty rules return all row IDs; invalid
fields/bounds have the same numerical errors as filtering. The editor uses this
before explicit application; see [operation](OBJECT_FILTER_PREVIEW.md).

Accepted results match existing analysis outputs:

- Surfaces/cells: `{"rows": [...], "labels": integer_zyx_array}`.
- Spots: `{"rows": [...], "points": Nx3_numeric_array, "radii": N_numeric_array}`.

Rows have unique positive `id` values. Points and radii must match row order and
count. Spot coordinates/radii retain their original physical units. A result with
`edges` is treated as a filament graph: **both functions raise
`NotImplementedError`**, even for empty rules or IDs. They do not attempt graph
pruning. Other result schemas and misaligned spot arrays raise `ValueError`.

`select_result(result, ids, keep=True)` keeps rows whose original IDs are selected;
`keep=False` excludes them. Selection order does not reorder rows. Unknown IDs are
ignored. `ids=[]` keeps nothing, or copies everything with `keep=False`. Label
voxels outside the remaining row IDs become zero; retained labels are never
compacted. Rows are authoritative: orphan label IDs with no row are also removed.
The caller should supply a coherent analysis result. Measurements are unchanged.

`filter_result` combines all rules with **AND** and inclusive comparisons:

```python
filtered = filter_result(result, [
    {"field": "volume", "min": 20, "max": 200},
    {"field": "mean_intensity", "min": 100},
])
selected = select_result(filtered, [17, 91, 4000000000])
```

Each rule needs a field name and at least one finite numeric bound. Missing or
`None` bounds are open. Reversed bounds, strings, booleans and nonfinite bounds
are invalid. Missing/nonnumeric row fields raise `ValueError`; `None`, NaN and Inf
row values fail that rule. An empty rule list copies all rows. Empty results retain
label shape/dtype and `(0, 3)`/`(0,)` spot shapes. Integer comparisons remain exact
above 2**53, including rules on `id`.

## Editing labels and exact cut semantics

- `remove`: selected object voxels become zero.
- `keep`: every voxel outside selected IDs becomes zero.
- `merge`: selected IDs become **min(requested IDs)**, including when that target
  has no existing voxels. Requires at least one ID; the target must fit the dtype.
- `cut`: split selected IDs at an internal voxel boundary as defined below.

Absent IDs otherwise have no effect. Empty remove/cut selections return copies;
empty keep returns background. `axis` and `index` are only used by cut.

For `edit_labels(labels, "cut", ids, axis="x", index=k)`:

1. Axis names `x`, `y`, `z` map to array dimensions 2, 1, 0 (case insensitive).
2. `index` is an integer satisfying **1 <= index < axis length**. Zero, the axis
   length, outside indices, fractional indices, and missing axes/indices raise
   `ValueError`; the API never clamps them.
3. A selected ID is split only if it has at least one voxel on **each** side.
4. Voxels with **coordinate < index** retain the original ID. Voxels with
   **coordinate >= index** receive a new ID.
5. Crossing original IDs are processed in ascending numeric order. Their new IDs
   are **max(all input labels) + 1, +2, ...**, regardless of selection order.
6. Unselected labels, background and selected objects entirely on one side retain
   their IDs. There is no gap, discarded plane, geometric interpolation, or extra
   connected-component split. Each side may contain disconnected pieces.
7. If new IDs exceed the original dtype's capacity, raise `OverflowError` before
   returning any result. No wrapping, dtype promotion, or ID recycling occurs.

Example: `[2, 2, 2, 9, 9, 9]`, selected `[9, 2]`, cut x at 2 becomes
`[2, 2, 10, 9, 9, 9]`. Object 9 is entirely on the high side and stays 9.

The cut boundary lies **between voxel centers index-1 and index**. Under the
existing analysis convention (center zero is the origin), its physical location
is `(index - 0.5) * spacing_axis`. The boundary index itself is a voxel coordinate,
not a physical distance.

Geometry edits return labels only. The caller remeasures against the original
volume and XYZ spacing:

```python
from weiview.analysis import measure_labels
from weiview.object_ops import edit_labels, mask_volume

edited = edit_labels(result["labels"], "merge", selected_ids)
updated_result = measure_labels(edited, volume, spacing)
masked_volume = mask_volume(volume, edited, ids=selected_ids, fill=0)
```

After a merge, selection may instead be `[min(selected_ids)]`; after a cut, the
caller can obtain all retained/new IDs from the remeasured rows. The historical
uint32-only integration limit is obsolete: current `analysis.measure_labels`
preserves IDs above uint32 in detached uint64 labels. The actual high-ID cut,
scene apply and project roundtrip were verified in [cut preview checks](CUT_PREVIEW_SOURCE.md).
No measurement, window, rendering, or analysis implementation is changed by this documentation correction.

## Painting and physical coordinates

Painting stamps closed disks on exactly one slice:

| Plane | Fixed `slice_index` | Displayed `points_xy` = (horizontal, vertical) |
|---|---|---|
| XY | z | (x, y) |
| XZ | y | (x, z) |
| YZ | x | (y, z) |

Points are finite voxel-center coordinates, allowing subvoxel positions. Radius
is a nonnegative **voxel-coordinate distance**. A voxel is painted when its center
is within radius (inclusive) of any supplied point. Radius zero paints only exact
integer-center hits. The method stamps points independently; it does not connect
sparse points into a stroke. An empty list returns a copy.

Disks are clipped at image edges; centers outside the image are allowed. Invalid
slice indices raise `ValueError`. `label_id=0` explicitly erases; a positive ID
paints and explicitly overwrites any old ID within the brush footprint. The ID
must fit the existing dtype.

This API has no spacing parameter. For anisotropic spacing, a circular voxel
brush is a **physical ellipse**, with radii `radius * spacing_horizontal` and
`radius * spacing_vertical`; it changes one voxel-thick slice. The UI must first
convert screen/physical positions into the displayed voxel coordinates above,
accounting for zoom, orientation and calibration. Painting does not resample data.

## Masking volume pixels

`mask_volume` requires matching 3D volume/label shapes. `ids=None` selects every
nonzero label; `ids=[]` selects none. `inside=True` retains selected-object pixels
and fills the rest. `inside=False` retains the complement and fills selected
objects. Thus an empty selection with `inside=False` returns an unchanged copy.

Supported volume dtypes are bool, signed/unsigned integers, and real floating
point. Original dtype, shape and retained pixel values (including NaN, Inf and
large integer values) remain intact. There is no normalization or float detour.
Fill must be a finite numeric scalar. Integer fills must be integral and in range;
bool fills are 0/1 only. Float fills may undergo ordinary dtype rounding but may
not overflow to infinity. Invalid fill raises `ValueError` even for a no-op mask.

## Prototype region growth

`grow_region` returns a **bool ZYX mask**, never new labels. The threshold interval
`low <= intensity <= high` is inclusive and excludes nonfinite volume samples.
Bounds must be finite, with low <= high. A seed has three integer ZYX indices;
out-of-bounds seeds raise `ValueError`. An in-bounds but ineligible seed returns
an all-false mask.

Connectivity is **26-neighbor**, including edge and corner contacts. Without
labels, all threshold-eligible voxels are traversable. With labels, only background
is traversable unless a positive `label_id` is explicitly supplied; then background
and that ID are traversable. Every other ID is a barrier, including at the seed.
The target ID must fit the supplied label dtype. `label_id` without labels raises
`ValueError`. No target is inferred from the seed, and there is no implicit
overwrite. Omitting labels intentionally requests an unrestricted threshold mask;
applying any returned mask to label data remains the caller's explicit operation.

Propagation retains the same 3x3x3 graph. Fully eligible rectangles return bool
ones. Few-background masks use bounded uint8/uint16 temporary connected labels;
these are scratch component numbers, never source IDs. Other masks use
`skimage.morphology.flood` only within both working-size and eligible-count
limits, otherwise the previous `scipy.ndimage.binary_propagation` path remains.

Current growth bounds native work by all eligible voxels, using owned
C-contiguous storage and restoring the original output shape afterwards.
The complete eligibility array is released before cropped propagation;
whole-extent output is returned directly. Private eligibility storage is canonical
uint8 0/1 and the public result is independently owned bool. See [current dispatch,
measured gains and memory tradeoffs](WAND_BACKEND.md); [prior ROI results](WAND_PROPAGATION.md)
remain historical evidence, not current timing claims.

An optional `cancel()` callback is checked before work, between bounded
eligibility blocks and before/after native propagation. Cancellation raises
`InterruptedError` without returning a partial mask; a native call already in
progress must finish first. Read-only/strided inputs and uint64 IDs keep the
same rules. See [measured scope and limits](WAND_REGION_PERFORMANCE.md).

## Bounds and measured performance

Label mapping uses a dense LUT only when its size is at most 262,144 entries and
appropriate for the input size. Otherwise, each block of at most 262,144 voxels is
compressed with `unique(..., return_inverse=True)` and mapped through sorted IDs.
There is no allocation proportional to an unbounded maximum ID, no float ID
conversion, and no per-object full-volume mask/scan loop. Dense mapping is O(V+K);
sparse mapping is O(V log B + V log K + K) worst case with block size B. Copying
rows adds O(rows); filtering adds O(rules * rows).

A returned label volume necessarily costs O(V). Sparse mapping scratch is O(B+K).
Cut also computes unique IDs in both half-volumes (O(V) temporary storage), then
remaps only the high half. Painting allocates the returned copy plus a local 2D
brush crop per stamp, never a full-volume coordinate grid. Growth uses bool
volumes plus SciPy's propagation work buffers, not a global integer label volume.
Masking allocates one bool selection volume and the returned pixel copy.

Local measurements on 2026-10-28: Python 3.13.13, NumPy 2.4.6, SciPy 1.17.1.
Input: 128x128x128 uint32 labels, 20,000 sparse positive IDs up to 2,000,060,000,
and uint16 intensities. Labels were uniform random integers 0..20,000 times
100,003, NumPy RNG seed 20261028. Timings are the median of three calls; peak
increments were measured in a separate call with `tracemalloc`, including output
allocations but excluding existing inputs. These are local observations, not
cross-machine latency guarantees or total process RSS (native buffers may differ).

| Operation | Median seconds | Tracked peak increment (MiB) |
|---|---:|---:|
| Filter approximately one third of rows | 0.1627 | 21.08 |
| Merge all 20,000 IDs | 0.1062 | 19.96 |
| Cut all IDs at x=64 | 0.1056 | 20.04 |
| Mask 6,667 selected IDs | 0.0994 | 13.63 |
| Paint 64 stamps, radius 4 | 0.0015 | 8.01 |
| Grow through entire volume | 0.0861 | 8.00 |

## Verification

`tests/test_object_ops.py` contains 100 passing cases covering independent copies,
inclusive filters, original row IDs, spot alignment, all three cut/paint planes,
read-only/strided arrays, dtype fidelity, overflows, growth barriers, 26-connectivity,
GUI-free import, existing `measure_labels` integration, and 20,000 adjacent uint64
IDs above 2**63. Thresholds are checked against known geometry and literal values;
there is no flaky wall-clock assertion.

For a fresh run, choose an unused scratch leaf so pytest cannot clear older work:

```powershell
$run = Join-Path 'temp/feature-object-core' ('run-' + [DateTime]::UtcNow.ToString('yyyyMMdd-HHmmss-ffff'))
New-Item -ItemType Directory -Path $run | Out-Null
$env:TMP = (Resolve-Path $run).Path
$env:TEMP = $env:TMP
$env:TMPDIR = $env:TMP
$env:PYTHONDONTWRITEBYTECODE = '1'
& '.\.venv\Scripts\python.exe' -B -m pytest tests/test_object_ops.py tests/test_analysis.py -q -p no:cacheprovider --basetemp "$run/pytest"
```

Only this task's newly created scratch is disposable. Pre-existing temp paths,
including earlier rejected-cleanup paths, must be preserved.

Verification of the wider project was also attempted. A run excluding
`tests/test_desktop.py` reported **294 passed** (exit 0), but emitted native Windows
COM exception diagnostics. The first desktop test passed individually with the
default Windows Qt platform. The complete suite did **not** finish: offscreen
mode encountered an access violation in `rendering.py:initialize` while setting
up `test_fifth_channel_is_same_in_sections_and_volume`; a default-platform full
run also exited with access violation status -1073741819 after emitting
0x80010108/0x80010012 diagnostics. No assertion failure was reported before the
abort, and this task does not establish the native failure's cause. Window and
rendering code were left untouched. The full-suite result is not a clean pass.

For those broad runs only, the existing data-test `io_dir` fixture was replaced
in the test process with a `tmp_path` fixture, directing new IO artifacts into
this task's scratch tree. The fixture source and existing `temp/io-tests` files
were not edited or removed.

The parent reported concurrent GUI acceptance during these broad runs. Their
native-context behavior was not isolated, so those runs are historical diagnostics,
not object-core acceptance evidence. No further MainWindow/Qt/VTK runs were made
after that instruction. The final bounded run was **140 passed in 1.12 s** for
`tests/test_object_ops.py tests/test_analysis.py`, including 100 new core cases.
Exact broad commands and the retained failure log are recorded under this task's
`temp/feature-object-core/VERIFICATION_HISTORY.md` and `full-native.log`.
