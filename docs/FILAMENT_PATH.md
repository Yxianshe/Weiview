# Intensity-guided filament paths (CPU core)

`weiview.filament_path` implements an independently defined A* grid search.
It does not reproduce or claim equivalence to vendor Autopath, infer a biological
filament, estimate a diameter, or classify a spine. It imports NumPy and Python
standard-library modules only, with no graph, Qt, VTK, window, or GPU dependency.

## API and coordinate contract

```python
trace_path(volume, start, end, *, spacing=(1, 1, 1), threshold=None,
           intensity_weight=8, bounds=None, max_expansions=2000000,
           cancel=None) -> dict
```

- `volume`: nonempty real numeric 3D **ZYX** array. Read-only and strided inputs
  work. Input values, dtype, and storage are never modified.
- `spacing`: three finite positive **XYZ** voxel spacings in physical units.
  Index `(0,0,0)` is the physical origin; there is no additional origin transform.
- `start`, `end`: finite physical **XYZ** coordinates within the volume's
  voxel-center extent, `0 <= point <= (shape_xyz - 1) * spacing`. Each coordinate
  maps to `floor(point / spacing + 0.5)`, so half-voxel ties round upward.
  Returned samples lie at voxel centers, which can differ from the clicked
  coordinates. There is no nearest-bright-voxel search, endpoint clipping, or
  extension of the path to the original subvoxel click.
- `bounds`: `((xmin,ymin,zmin), (xmax,ymax,zmax))`, **inclusive integer XYZ voxel
  indices in the original volume**. Bounds must be ordered and wholly inside
  the volume; both selected endpoint voxels must be inside. `None` explicitly
  uses the full volume extent. The search never expands an insufficient ROI.
- `threshold`: optional finite raw-intensity cutoff. A voxel is traversable
  exactly when it is finite and, if a cutoff is given, `raw > threshold`.
  Equality is blocked. NaN and either infinity are always blocked. A blocked
  start or end is an input error, even when they map to the same voxel.
- `intensity_weight`: finite nonnegative contrast penalty weight. Zero gives
  physical shortest paths on the same gated grid.
- `max_expansions`: positive integer hard budget. An expansion settles a
  non-goal voxel and examines its neighbors. Stale heap entries and the goal
  itself are not counted. Reaching the goal after exactly the budget is valid;
  needing another expansion raises an error.
- `cancel`: optional no-argument callback; a truthy return cancels the operation.
  Polled before numerical workspace allocation, after ROI preprocessing, before
  each heap pop, and during path reconstruction. Callback exceptions propagate.

Successful output:

```python
{
    'points': float64_N_by_3,       # ordered start -> end, physical global XYZ
    'cost': float,                 # sum of weighted physical edge costs
    'expanded': int,               # settled non-goal voxel count
    'bounds': ((xmin,ymin,zmin), (xmax,ymax,zmax)),
    'start_voxel': (x,y,z),         # original-volume XYZ integer voxel indices
    'end_voxel': (x,y,z),
}
```

When the two clicks map to the same valid voxel, the path contains that one
center, with zero cost and zero expansions. Output points own their storage.

## Defined cost and optimality

Compute `lo`, `hi` from **all finite intensities in the selected crop**, before
applying the optional threshold. Values outside the ROI cannot affect the
normalization. For finite voxels define the dimensionless response:

```text
r(v) = clip((raw(v) - lo) / (hi - lo), 0, 1)    if hi > lo
r(v) = 1                                      if hi == lo
d(v) = 1 + intensity_weight * (1 - r(v))
```

The internal working copy is float64; the raw input is retained. If `hi - lo`
overflows despite finite extrema (for example `-1e308` and `+1e308`), intensities
and extrema are divided by their maximum absolute magnitude before subtraction.
Thus `r` stays in `[0,1]`, and `d` stays in `[1,1+intensity_weight]`. Constant
finite intensity has no contrast preference and uses `d = 1`.

For each of the 26 nonzero offsets `(dx,dy,dz)` in `{-1,0,1}^3`:

```text
length = hypot(dx*sx, dy*sy, dz*sz)
edge(u,v) = length * (d(u)/2 + d(v)/2)
h(v) = physical Euclidean distance from v to end
```

All edge lengths are positive and all densities are at least one, so this
Euclidean heuristic is admissible and consistent. A* returns a minimum-cost
path on this finite grid, subject to floating-point arithmetic, if it reaches
the goal before cancellation or the expansion budget. Heap ties use `(f, g,
flat_crop_index)` with fixed ZYX neighbor enumeration and strict cost
improvement, making equal-cost choices repeatable for the same inputs.
`cost` is intensity-weighted distance; it is not the unweighted centerline
length when the contrast penalty is nonzero.

## Workspace, failure, and UI integration

The raw array is sliced to the selected ROI before voxel-sized working arrays
are created. Dense workspace comprises float64 density and distance, int8
predecessor **direction**, and boolean traversable/closed arrays: approximately
**19 bytes per cropped voxel**, plus preprocessing temporaries and the heap.
The heap contains only discovered frontier entries (including stale updates),
and reconstruction allocates only the returned path samples. There is no
coordinate dictionary for every volume voxel, dense adjacency matrix, or
all-pairs graph. Input storage is additional. A non-contiguous mask may require
an additional crop-sized contiguous copy.

Failures never return a straight line, a partial path, a relocated endpoint, or
an enlarged ROI:

| Condition | Exception |
| --- | --- |
| Invalid volume/spacing/parameters/bounds/endpoints; blocked endpoints | `ValueError` |
| ROI frontier exhausted | `RuntimeError`, message contains `no path` |
| Hard budget would be exceeded | `RuntimeError`, message contains `expansion limit` |
| Callback requests cancellation | `InterruptedError`, message contains `canceled` |
| Physical edge/path cost is not representable as a finite float | `ValueError` |

Search errors report the expansion count in their messages. The API does not
return failure dictionaries. `InterruptedError` is separate from `RuntimeError`.

For an interactive editor, choose and display an explicit ROI, run this CPU
operation in a worker, set a suitable budget, and supply a cancellation
callback. This core does not select an ROI, start a thread, or process UI events.
Preprocessing/allocation are vectorized crop-sized operations; a cancellation
request cannot interrupt a NumPy call in progress. A large crop or unconstrained
background can take substantial time and heap memory; the default two-million
budget is a safety ceiling, not a responsiveness guarantee.

26-connectivity checks voxel endpoints of each edge: diagonal movement across
an obstacle corner is allowed. The output is a voxel-center polyline, with no
subvoxel fit, smoothing, continuous collision check, or biological accuracy
guarantee. Crop normalization and the chosen weight affect which path wins;
isolated bright outliers may suppress the contrast of a dim filament.

## Focused verification

Only `tests/test_filament_path.py` is needed for this core. Tests cover a known
bright U-shaped detour versus a dark shortcut, physical anisotropy, full XYZ
diagonals, inclusive ROI and global physical coordinates, decimal-spacing
boundary roundoff, raw preservation, strict finite gates, extreme finite
normalization, same-voxel clicks, no path, cancellation, hard expansion limits,
reproducible ties, invalid inputs, and crop-sized allocation.

Example CPU-only test invocation (PowerShell, from the project root):

```powershell
$scratch = Join-Path (Get-Location) 'temp/filaments-20261028/path'
New-Item -ItemType Directory -Path $scratch -Force | Out-Null
$env:TMP = $scratch
$env:TEMP = $scratch
$env:TMPDIR = $scratch
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = '1'
python -m pytest tests/test_filament_path.py -q -p no:cacheprovider --basetemp "$scratch/pytest"
```

These environment assignments should be confined to the test process/shell.
No full suite, GPU, or GUI benchmark is part of this verification.

## Measured small-volume baseline (2026-10-28)

On the local Intel64 Family 6 Model 183 host, Python 3.13.13 / NumPy 2.4.6,
three CPU calls per case gave the following medians. Traced peak allocation
was measured in a separate call, excludes the existing input, and includes
the Python frontier and output; the timed calls did not run under tracemalloc.

| Case | Crop ZYX | Expanded | Median | Traced peak |
| --- | --- | ---: | ---: | ---: |
| Uniform uint16, spacing `(1,1,3)` | `24×48×72` | 36,716 | 275.3 ms | 4.36 MiB |
| Bright curve, threshold `None`, weight 8 | `19×31×92` | 1,788 | 14.8 ms | 1.60 MiB |
| Same curve, strict raw threshold 50 | `19×31×92` | 87 | 1.2 ms | 1.00 MiB |

The uniform case uses all ones with physical endpoints `(2,8,12)` and
`(69,39,54)`. The curve input is uint16 zeros of shape `(32,64,96)`, with value
100 at integer samples `x=4..91`, `y=round(32+12*sin(2*pi*t))`,
`z=round(16+6*sin(2*pi*t))`, `t=(x-4)/87`. Its endpoints are `(4,32,16)` and
`(91,32,16)`, with unit spacing and inclusive XYZ bounds
`((2,17,7),(93,47,25))`. Both curve runs returned 88 samples and cost
115.85961331908962.

A disconnected `24×48×72` ones volume with blocked plane `x=36`, raw threshold
0, and opposite-corner endpoints raised the expansion-limit error at exactly
2,500 expansions in 18.7 ms. A callback returning true on its 1,000th poll raised
`InterruptedError` in 5.3 ms total. That is total test runtime, not a measured
UI cancellation latency. These synthetic cases are implementation timings,
not a biological accuracy benchmark or a guarantee for larger images.

The focused regression run passed **35 tests**. The initial detour/diagonal
tests were observed RED before implementation, then GREEN. A separate RED/GREEN
regression caught and fixed last-voxel boundary rejection caused by decimal
spacing division roundoff. Runtime inspection found no Qt/VTK/window/graph
imports.
