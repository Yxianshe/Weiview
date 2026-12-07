# Spot membership in label surfaces

`weiview.spot_label_membership` is a NumPy-only, Qt-free calculation module.
Its sole public API is:

```python
split_spots_by_labels(points, spot_ids, labels, spacing=(1, 1, 1), *, cancel=None)
```

The result is a dictionary with `rows`, `groups`, and `summary`. The module
does not modify the source arrays or IDs. It does not import or change the
existing relation implementation.

## Geometry

Points and spacing use physical XYZ coordinates. Labels use integer ZYX
indices, with voxel centers at `index * spacing`. The box for XYZ index
`(x, y, z)` has inclusive bounds `(index - 0.5) * spacing` and
`(index + 0.5) * spacing`, evaluated in physical coordinates. Each positive
label represents the union of its voxel boxes; zero is background.

Faces, edges, corners, and the outer boundary are closed. A point on a
boundary shared by different labels belongs to each label. Several touching
voxels of the same label contribute only one membership. No tolerance is
added: adjacent representable points outside the physical box remain outside.
This also fixes the operation order for decimal spacings such as `0.1`;
membership is not determined by rounding a point to one voxel index.

Spot radii do not enter this calculation. Assigned witnesses are zero-length
segments at the input physical center. They encode containment and must not
be described as measurements of nearest-surface distance. This is an explicit
label-box definition, not a claim about proprietary mesh algorithms.

## Input validation

- `points`: a finite, real numeric NumPy-compatible `N x 3` array; no boolean,
  complex, string, or object dtype. Empty points have shape `(0, 3)`.
- `spot_ids`: exactly `N` positive, unique integer values no greater than
  `2**64 - 1`. Python and NumPy integers, including object arrays of integers,
  are accepted. Booleans, floats (even integral floats), duplicate IDs,
  nested values, zero, and out-of-range values raise `ValueError`. An iterable
  is read directly, without an intermediate floating-point array.
- `labels`: a nonnegative integer 3D ZYX array; boolean, float, and object
  dtypes raise `ValueError`. Signed labels are checked in bounded chunks.
  Zero-length dimensions and all-background arrays are supported.
- `spacing`: three positive finite real XYZ values representable as Python
  floats. Physical half extents, nonempty array axis extents, voxel volume,
  and each positive label's volume must remain positive and finite.
  Volume multiplication avoids intermediate anisotropic overflow. Volumes
  come from actual label voxel counts, never from supplied surface metadata.
- Derived statistics must be finite. A nonfinite label density raises
  `ValueError("derived label density must be finite")`, just as an overflowed
  physical volume raises `ValueError`. No result or partial result with an
  infinite/NaN density is returned, and no `None` or zero is substituted.
  A tiny positive finite volume remains valid when its actual spot count is
  zero, giving density `0.0`.
- `cancel`: `None` or a callable. A truthy result raises `InterruptedError`.
  Callback exceptions propagate. Checks occur before work, between ID/label/
  point/group blocks, and before return. Cancellation returns no partial result.

## Records

Rows retain input point order, then exact numeric target-ID order. One row
is emitted per membership. An unassigned point emits one row with
`target_id=None`.

| Key | Meaning |
| --- | --- |
| `id` | Original spot ID, a Python `int` |
| `point_index` | Original zero-based input index, a Python `int` |
| `target_id` | Python `int` label ID, or `None` |
| `membership_count` | Number of distinct labels containing this point |
| `within_distance` | `True` for assigned rows, otherwise `False` |
| `distance` | `0` for assigned rows, otherwise `None` |
| `a_x/a_y/a_z`, `b_x/b_y/b_z` | Same original physical center for assigned rows; all `None` otherwise |

Groups include **all** present positive labels, even those without spots,
sorted by Python integer `id_b`. Each group contains `id_b`, `spot_count`,
`voxel_count`, `volume = voxel_count * voxel_volume`, and
`density = spot_count / volume`. Counts are Python integers. A label is
counted at most once per spot, even when several candidate voxels match.
Returned volumes and densities are finite; volumes are strictly positive,
and densities may be zero. If any density is nonfinite, the call fails with
`ValueError` rather than returning a JSON-unsafe group.

Summary fields are `source_count`, `target_count`, `assignment_count` (total
memberships), `assigned_count`, `unassigned_count`,
`multiple_assignment_count` (number of spots with more than one membership),
and a human-readable `geometry_definition`.

## Resource bounds and scope

The label scan uses at most 65,536 values per chunk, including for reversed,
strided, and memory-mapped arrays. Queries use at most 4,096 points per chunk.
Each point checks only the eight combinations of `floor(point / spacing)`
and `+1`, discards out-of-array candidates before indexing, and then checks
the physical closed box. Far-away finite points are rejected before division.

There is no full-volume coordinate array, dense maximum-ID lookup, or
point-by-label matrix. Auxiliary working arrays are bounded by chunk size;
ID validation and result storage still scale with the number of input spots,
present labels, and output rows. The required Python records can therefore
consume substantial memory for very large spot collections. Cancellation is
cooperative, not an interrupt inside one NumPy operation or sort.

This module provides a single-volume calculation. Workflow, Qt/native UI,
scene insertion, serialization integration, and project round trips belong
to the other owners and are not validated by its tests. It does not handle
overlapping independent masks, meshes, radii, time remapping, or nearest
distances. As with other floating-point physical measurements, values are
subject to representation and rounding; ID precision is never reduced.
In particular, spacing `(1e-107, 1e-107, 1e-107)` gives a positive finite
one-voxel volume near `1e-321`. With one assigned spot, its density would
exceed the float range, so the call raises the clear density `ValueError`.
The same label with no assigned spots remains valid with density `0.0`.

## Verification evidence

The narrow test file is `tests/test_spot_label_membership.py`. It checks
exhaustive small volumes against an independent oracle that visits every
voxel, shared faces/edges/corners, outer boundaries and adjacent representable
points, anisotropic decimal spacing, empty inputs, deduplication, exact mixed
extreme IDs, invalid inputs, read-only strided arrays, cancellation, balanced
anisotropy, finite derived density enforcement, tiny-volume zero-count
strict JSON serialization, and sparse high-ID resource probes.

Use `.venv/Scripts/python.exe -B -m pytest -p no:cacheprovider`, with a fresh
`--basetemp` under `temp/spots-in-surfaces-20261029/core`. Set `TMP`, `TEMP`,
`TMPDIR`, `MPLCONFIGDIR`, and `XDG_CACHE_HOME` to that owner root and disable
bytecode writes. Formal logs are under `results/spots-in-surfaces-20261029/`
with the `core-` prefix. Original RED logs are retained. One initial memmap
fixture mistakenly selected odd, background-only columns; its retained
failure is a fixture correction, not evidence of a production defect.

The latest narrow-run evidence is `core-density-final-008.txt`; its handoff
record is `core-density-report.md`. `core-density-red-006.txt` and
`core-density-green-007.txt` preserve the unchanged regression's RED-to-GREEN
transition. The earlier `core-final-tests.txt`, `core-report.md`, and
`core-density-limit.txt` remain historical evidence of the initial freeze;
their infinite-density limitation is superseded by this finite-statistics
contract. The current freeze covers only the module, its test file, and this
document. No full suite or native application run is implied.
