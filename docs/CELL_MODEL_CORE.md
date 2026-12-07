# Numerical cell model

`weiview.cell_model` is a pure NumPy/SciPy/scikit-image core. It imports no Qt,
VTK, rendering or window modules. Algorithms are independent implementations;
there is no claim of numerical equivalence to proprietary software.

Imported vesicles may carry row-aligned `radii_xyz` (equal XY matching `radii`, independent positive Z, or an all-zero point). Shared geometry validation rejects malformed axes; owned output preserves axes and exact IDs. Cell/nucleus association still samples the centroid label, without redefining association as ellipsoid overlap. See [Cells ellipsoid integration](CELL_ELLIPSOID.md) for ROI, bundle compatibility and evidence.

## API

```python
segment_cell_model(body, *, spacing=(1, 1, 1), body_mode='cytoplasm', body_labels=None,
    body_threshold=0, body_sigma=0, body_background_sigma=0,
    body_seed_distance=5, min_cell_voxels=20,
    nucleus=None, nucleus_labels=None, nucleus_threshold=0,
    nucleus_sigma=0, nucleus_background_sigma=0,
    nucleus_split_distance=0, min_nucleus_voxels=20,
    vesicles=()) -> dict
```

Inputs are real numeric **ZYX** arrays. `spacing` is three finite positive **XYZ**
values. Coordinates are voxel indices multiplied by spacing; index zero is the
origin. Sigma, seed/split distances and vesicle diameters use those physical
units; volumes use their cube. The core does not infer or convert units.

Thresholds are finite and strict `>`. Sigma/background/split distances are
finite and nonnegative; body seed distance is finite and positive. Minimum sizes
are inclusive nonnegative integer voxel counts (zero still retains only positive
objects). Invalid geometry, labels or numeric parameters raise `ValueError`.

Optional `nucleus` and all vesicle volumes must match `body.shape`.

Optional `body_labels` (0.75) preserves supplied nonnegative integer labels,
dtype and exact IDs through uint64 maximum. Only reductions use compact working
indices. It bypasses body response/segmentation/minimum-size filtering; numeric
detector drafts are still validated. Intensities are remeasured on `body` and
associations map back to the original cell IDs. The summary additionally records
`body_source='imported_labels'`; old detection summaries are unchanged. See
[body import](CELL_BODY_IMPORT.md). When the nuclear mask is empty, cytoplasm
means reuse the already measured whole-cell means; raw nucleus-channel means
are still computed independently across each whole body.

`nucleus_labels` replaces nuclear detection and accepts nonnegative integer/bool
arrays with IDs fitting uint32. Imported labels preserve every voxel and positive
ID, including `4294967295`; `min_nucleus_voxels` filters **computed** nuclei only.
If both nuclear inputs are supplied, labels define the instances and `nucleus`
supplies their raw intensity statistics. Detection parameters are still validated.

Each vesicle entry is:

```python
dict(name='type name', volume=source_zyx, diameter=physical_diameter,
     threshold=raw_threshold, background_sigma=0, result=None)
```

Names are stripped and must be distinct/nonempty. Diameter must be finite and
positive; threshold may be `None` for the existing Spot auto-threshold. Required
volume/diameter/threshold and matching source geometry are checked even when a
result replaces detection. A result requires finite numeric `points` of shape
`(N, 3)` in physical XYZ, finite nonnegative `radii` of shape `(N,)`, and N mapping
rows. Existing XYZ/radius row fields must agree with their aligned arrays
(`rtol=1e-7`, `atol=1e-9`); absent XYZ fields are supplied from points. Out-of-image
points are retained as unassigned, rather than clipped. Caller-provided point
calibration must use the same origin and units; a bare Spots result cannot prove
its original dataset/frame identity.

## Algorithms and boundaries

Body and detected nuclear responses reuse `analysis.surface_response` and
`analysis.segment_surface`: float64 filtering with physical Gaussian widths and
reflect boundaries, optional subtraction of a Gaussian background of the
smoothed response, then clipping negative residuals to zero. Nonfinite source
voxels become zero **only for filtering** and are excluded from segmentation.
Raw arrays, labels and existing result records are never mutated. Returned
arrays and nested imported records are independent of the inputs.

**Cytoplasm:** strictly threshold the finite response, fill bounded holes with
face-connected background, and exclude original invalid voxels again. Without
nuclei, reuse the physical padded EDT/peak suppression/watershed helper. The
exterior of the image counts as EDT background. With nuclei, each positive
`(body component, nucleus instance)` overlap supplies a marker; nuclei partition
the body by watershed of negative physical EDT. A nucleus intersecting disconnected
body components supplies separate markers, so it cannot merge those components.
Every component without a nuclear marker obtains physical EDT seeds using the
same helper. Foreground components and watersheds use 26-connectivity.

**Membrane:** selected membrane voxels have elevation
`response - body_threshold`; other finite voxels have elevation zero. Watershed
runs over finite body voxels with explicit background markers on all six image
faces. Nuclear markers take precedence over background where they touch a face.
An entirely empty selected membrane response yields no cells, even with nuclei.
Without positive nuclei, markers instead come from enclosed cavities
`fill_holes(selected_membrane) & ~selected_membrane`, intersected with the finite
domain. Wall-only components cannot seed cells. Watershed assigns wall voxels to
cell/background basins; the reported cell volume is not simply the filled wall
volume. The seed distance setting applies to cytoplasm, not membrane basins.

An empty detected/imported nuclear set also uses the cavity fallback in membrane
mode, while remaining an empty nuclear result in the return value. Membrane
cavities must be enclosed in 3D, not just one slice. Open or cropped membranes
without nuclei often produce no cells. With nuclei, gaps can leak into surrounding
space; an exterior nuclear marker may create an exterior basin. Border-touching
cells can lose area to the explicit background. Invalid voxels can interrupt
barriers. No automatic membrane closing, synthetic outside padding or nearest-cell
assignment is performed.

Cells smaller than `min_cell_voxels` are removed, remaining IDs compacted, and
all associations computed **after** this filtering.

## Exact return contract

```python
{
    'cells': {'labels': uint32_zyx, 'rows': [...]},
    'nuclei': None,  # or {'labels': uint32_zyx, 'rows': [...]}
    'vesicles': [{'name': type_name, 'result': spots_result}, ...],
    'summary': {
        'body_mode': 'cytoplasm',  # or 'membrane'
        'spacing': (sx, sy, sz),
        'cell_count': int,
        'nucleus_count': int,
        'assigned_nucleus_count': int,
        'orphan_nucleus_count': int,
        'vesicle_counts': {type_name: int},
        'vesicle_count': int,
        'assigned_vesicle_count': int,
        'orphan_vesicle_count': int,
    },
}
```

Labels retain input shape, use zero background and have dtype uint32. Cell IDs
are `1..cell_count`. Computed nuclei are compact; imported nuclei retain original
IDs. Rows follow increasing ID. No nuclear input yields `nuclei=None`; an empty
provided nuclear input yields labels/rows with no instances. Vesicle types retain
input order, including empty types. Empty spots have points `(0,3)`, radii `(0,)`
and rows `[]`.

Common cell/nucleus row fields follow existing analysis names:

| Field | Meaning |
| --- | --- |
| `id` | Positive instance ID, Python int |
| `x`, `y`, `z` | Physical geometric centroid, independent of intensity |
| `voxel_count`, `volume` | Whole instance geometry and calibrated volume |
| `intensity_voxel_count` | Number of finite raw-channel values measured |
| `mean_intensity`, `max_intensity`, `sum_intensity` | Raw-channel statistics using finite values only |

Cells measure the raw body channel. Nuclei measure the optional raw nuclear
channel. Imported nuclear geometry remains intact even over nonfinite body or
nuclear voxels. Without a nuclear channel, or with no finite values in an
instance, all three intensity statistics are `None` and intensity count is zero.
Missing values never bias means/maxima toward zero. Zero is a valid finite
intensity. Geometry includes finite, filled body holes even if their raw signal
is below threshold.

Additional cell fields:

| Field | Meaning |
| --- | --- |
| `nuclei_count` | Number of nuclei whose selected parent is this cell |
| `nucleus_overlap_volume` | Volume of all positive nuclear voxels intersecting this cell |
| `cytoplasm_volume` | Cell volume minus that intersection volume |
| `cytoplasm_mean_intensity` | Finite raw body mean on cell voxels outside all nuclear labels; `None` if empty |
| `nucleus_mean_intensity` | Finite raw **nuclear channel** mean over the whole cell; `None` if absent/empty |
| `vesicle_counts` | Dictionary containing an assigned count for every configured type |
| `vesicle_count` | Sum of that cell's assigned counts across types |

Each nucleus row adds `cell_id` and `cell_overlap_volume`. The parent is the cell
with maximum positive voxel overlap; equal overlaps choose the lowest final cell
ID. No positive overlap means `cell_id=0` and overlap volume zero. Whole nucleus
volume and parent overlap volume are distinct. A spanning nucleus contributes
intersection volume to every cell it intersects, but contributes a nucleus count
only to its single selected parent. This also handles nuclei orphaned by cell-size
filtering.

Vesicle detection directly reuses `analysis.detect_spots` with nominal radii and
preserves **all** public result fields, including `quality`, raw sphere statistics,
`fitted_sphere_volume`, points and radii. Imported result fields/row IDs/quality
are copied and retained; no remeasurement or redetection occurs. Each row gains:

| Field | Meaning |
| --- | --- |
| `cell_id` | Cell sampled at the center voxel; zero if absent/out of bounds |
| `nucleus_id` | Original nuclear ID sampled there; zero if absent/out of bounds |
| `location` | `nucleus` when nucleus ID is positive, otherwise `cytoplasm` for a positive cell ID, otherwise `outside` |

The center voxel is `floor(point_xyz / spacing_xyz + 0.5)`, then reordered to ZYX;
half-voxel ties round upward. Bounds are checked before integer conversion. Radius
overlap and nucleus parent do not change the spot's cell assignment. A spot in an
orphan nucleus has location `nucleus` and `cell_id=0`. Orphan counts use `cell_id=0`,
regardless of location. Summary per-type counts include **all** records, while
cell per-type counts include only assigned records. No nearest-cell guess is made.

## Complexity and verification

Statistics use batched label counts, sums, maxima and centers of mass, with a
fixed number of volume passes; no per-cell full-volume masks/scans are used.
Original nuclear IDs are compacted by `unique` before all markers, lookups and
reductions. Storage scales with voxels plus actual object/type counts, never the
maximum imported ID. Pair sorting for overlap association is bounded by occupied
voxels and can cost `O(V log V)`. Spot sampling is vectorized; the reused detector
measures intensities in bounded local crops. Watershed/EDT require full-volume
working arrays; inputs are neither resampled nor downsampled.

Regression coverage includes known filled geometry, physical filtering and EDT
splitting, seeded/unseeded components, sparse IDs through uint32 maximum,
overlap ties/maximums, orphan nuclei/spots, both membrane seed modes and border
priority, imported/detected vesicle types with retained quality, empty axes,
nonfinite and read-only raw inputs, finite-only negative-channel statistics,
independent imported records, and input geometry/alignment errors.

Run from the project root using the existing runtime (no environment creation):

```powershell
New-Item -ItemType Directory -Path 'temp/cell-model-20261028/core' -Force | Out-Null
$env:TMP = Join-Path $PWD 'temp/cell-model-20261028/core'
$env:TEMP = $env:TMP
$env:TMPDIR = $env:TMP
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
.\.venv\Scripts\python.exe -m pytest tests/test_cell_model.py tests/test_analysis.py tests/test_surface_options.py tests/test_spot_options.py tests/test_object_ops.py tests/test_spot_edit.py -q -W error --basetemp=temp/cell-model-20261028/core/pytest -o cache_dir=temp/cell-model-20261028/core/pytest-cache
```

Initial RED: 42 expected failures for the absent implementation. Final GREEN:
44 cell-model cases and 232 existing numerical regressions, **276 passed in
1.41 s**, with warnings treated as errors and a guard against GUI imports.
The selected suite contains no GUI tests; the full project suite would import
Qt/VTK/window code and was intentionally not run for this numerical task.

## Real-data cost measurement

One full-resolution run on 2026-10-28 used the bundled
`samples/cells3d.ome.tif`: uint16 ZCYX `(60,2,256,256)`, 3,932,160 voxels per
channel. Physical spacing was XYZ `(0.26,0.26,0.29)`. Parameters:

```python
segment_cell_model(source[:, 0], spacing=(.26, .26, .29),
    body_mode='membrane', body_threshold=3000, body_sigma=.26,
    body_seed_distance=3, min_cell_voxels=200,
    nucleus=source[:, 1], nucleus_threshold=10000,
    nucleus_sigma=.4, nucleus_split_distance=3, min_nucleus_voxels=80)
```

The final implementation took **2.95 s**, returned **119 cells and 122 nuclei**
(119 assigned, 3 orphaned), and reached a **377.2 MiB** process peak working set.
Initial resident memory was 97.4 MiB; the peak exceeded that by 279.8 MiB. The two
returned uint32 label volumes occupy 30.0 MiB in total. Inputs were read-only.

Timing excludes imports and TIFF loading. Memory is Windows process working set,
including runtime, source arrays and transient arrays, rather than an allocator
estimate. The machine has an Intel Core i7-14700KF; runtime Python 3.13.13,
NumPy 2.4.6, SciPy 1.17.1, scikit-image 0.26.0. An import guard was enabled for
Qt/VTK/window/rendering modules; no forbidden import was attempted.

This is a cost/example run, not a parameter recommendation or accuracy estimate.
The sample provides no cell/vesicle ground truth. Vesicle detection performance
is not measured by this run.
