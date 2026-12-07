# Filament rendering helper

`weiview/filaments/filament_rendering.py` consumes the **Data contract** in
`docs/superpowers/plans/2026-10-28-filament-editing.md` independently of the UI.
It imports NumPy and VTK, with no Qt, graph-core, `rendering.py`, or `window.py`
imports. Construction runs CPU geometry filters and creates an actor/mapper;
it never creates a render window, renderer, interactor, or OpenGL context.
Integration into the application belongs to the main agent.

## API

```python
from weiview.filaments.filament_rendering import make_graph_actor

actor = make_graph_actor(
    result, color,
    tubes=False,
    show_segments=True,
    show_spines=True,
    color_by='uniform',
)  # vtkActor
```

`result` supplies `points` (N×3 physical XYZ), `edges` (M×2 zero-based point
indices), `radii` (N physical **radii**), `node_ids` (N), `edge_ids` (M),
`edge_types` (M, 0=segment and 1=manual spine annotation), and `segment_ids` (M).
The graph must conform to the core contract, including finite nonnegative
radii and valid indices; this display helper does not repeat graph validation.
Open branch paths use the canonical `branches` records. There is no
voxel-spacing argument: coordinates and radii are already calibrated.

Every returned actor is an independent display snapshot. VTK arrays own copies,
including point coordinates, connectivity and IDs. Read-only NumPy inputs work;
neither construction nor subsequent edits to VTK storage mutate the input graph.
Create a new actor when graph data or display settings change. The helper does
not add it to a scene or schedule a render.

## Geometry and visibility

- Line mode builds one two-point cell per visible edge using bulk
  `vtkCellArray.SetData(offsets, connectivity)`, with no Python per-edge insertion.
  Lines have a display width of 2 pixels; their width does not encode radius.
- Tube mode uses `vtkTubeFilter`, 20 sides, shared rings along each open branch, capped ends,
  and `SetVaryRadiusToVaryRadiusByAbsoluteScalar()` on point `Radius`.
  A radius of 2 means a physical diameter of 4. There is no scalar-range
  normalization, radius multiplier, or diameter-to-radius conversion.
  `vtkTriangleFilter` converts output strips into triangle **polys**. Coordinates
  use double precision through the tube filter.
- Segment/spine flags independently select edge types before building geometry.
  Unreferenced points are removed from this display snapshot, so hidden branches
  cannot inflate bounds. Both flags false returns zero points and zero cells.
  Filtering an existing edge graph down to zero edges also returns empty geometry.
- If the original graph has no edges and either flag is true, all nodes appear
  as 5-pixel vertex glyphs (`vtkVertexGlyphFilter`). These are point markers with
  no inferred type or branch, and remain displayable at zero physical radius.
  `tubes` does not change this fallback. Since 0.21, a canonical mixed graph's
  `node_degrees == 0` nodes are also appended as real vertex markers in line/tube
  mode. Their graph cell IDs/types are -1, point NodeId/Radius remain real, and
  markers use the object color because they have no branch. Both graph flags
  false hides them. Legacy snapshots without node_degrees retain the previous
  edge-only behavior; hidden edges do not create new isolated nodes.

VTK's tube filter normally produces triangle strips, and may omit a line with
coincident consecutive points. Its behavior and radius API were checked against
the installed VTK 9.7.1 and the [official vtkTubeFilter documentation](https://vtk.org/doc/nightly/html/classvtkTubeFilter.html).
No coordinate cleanup, radius floor, or invented size threshold is applied.
Zero radii can produce collapsed tube surfaces. Use line mode to inspect such
centerlines. Open branches have no caps at interior nodes. At a junction the
straightest same-type pair can share a tube if its bend is under 60 degrees.
At a side attachment to a through path, the end cap seats inside the trunk
and a short roundover blends the visible side wall into the trunk lighting.
This changes only display vertices and normals near the join. Graph radii,
centerlines, edge IDs and ordinary tube sections keep their original values.
The display surfaces can still overlap at junctions. Cycles and paths with
coincident consecutive points retain their fallback pieces.
This display mesh is not a segmented biological surface or a volume estimate.

## Arrays, picking and colors

The final mesh is available as `actor.GetMapper().GetInput()` immediately.
Use the returned mesh's associations when resolving selections:

| Association | Array | Meaning |
| --- | --- | --- |
| Point | `NodeId` | Exact stable source node ID, including IDs above 2^53 |
| Point | `Radius` | Physical source node radius |
| Cell | `EdgeId` | Stable source edge ID |
| Cell | `SegmentId` | Homogeneous branch/path ID from the graph |
| Cell | `Type` | 0=segment, 1=manual spine annotation |
| Cell | `FilamentColor` | uint8 RGB, present for type/branch edge coloring |
| Point | `FilamentDiameterColor` | Viridis RGB for local physical diameter |

Tube vertices repeat the corresponding endpoint's `NodeId` and `Radius`;
every wall/cap triangle repeats its source edge's IDs and type. Thus a picked
triangle resolves to one original edge, and a picked point to one original
node, even after visibility filtering and triangulation. Geometry-local indices
are not stable graph IDs. Vertex glyph cells use **-1** for `EdgeId`, `SegmentId`,
and `Type`; resolve them via their point's `NodeId`. The glyph `Type` array is
signed to represent this sentinel. Empty outputs retain correctly sized arrays.

`color` is an RGB triple in [0, 1], applied to the actor property:

- `uniform`: scalar coloring off, use `color`.
- `type`: direct cell RGB, segment teal `(62,184,141)`, spine orange
  `(224,136,66)`, independent of source channel colors.
- `branch`: direct cell RGB from `INSTANCE_COLORS[SegmentId % 8]`, matching
  the existing instance palette and its stable-ID convention. Palette colors
  repeat; different branches need not have different colors. This module keeps
  a small palette snapshot to avoid importing the UI renderer.
- `diameter`: interpolated point RGB from twice the stored node radius. The
  Viridis range uses positive radii of visible connections in this object.
  Somas, seed markers and spine-head candidates retain accessory colors.

Untyped edgeless nodes use `color` for every mode. Unknown `color_by` values
raise `ValueError`. Existing renderer palettes and channel-color data are untouched.

## Verification and resource measurements

RED: all 32 parameterized tests failed with the module absent. GREEN: all 32
passed after implementation. Coverage includes all four edge visibility modes
in line/tube geometry, filtering to no matches, empty graphs, edgeless glyphs
and zero-radius node arrays, exact large IDs, physical tapered radii 0.5 and 2,
wall/cap provenance, direct color associations, read-only input preservation,
Qt-independent import, and bounded 100k-edge line geometry.

Run only this test file from the project root:

```powershell
$scratch = Join-Path $PWD 'temp/filaments-20261028/render'
New-Item -ItemType Directory -Path $scratch -Force | Out-Null
$env:TMP = $scratch; $env:TEMP = $scratch; $env:TMPDIR = $scratch
$env:PYTHONDONTWRITEBYTECODE = '1'
& '.\.venv\Scripts\python.exe' -B -m pytest tests/test_filament_rendering.py `
    -q -s -p no:cacheprovider --basetemp "$scratch\pytest"
```

Measured on 2026-10-28, Windows, Python 3.13.13, VTK 9.7.1. Each mode ran once
in its own process after imports and graph allocation. Input: a straight chain
of 100,001 physical points `(i,0,0)`, 100,000 consecutive two-point edges,
radius 0.5 at every node, sequential stable IDs, one segment, type 0, uniform
color. Input NumPy arrays total 6.962 MiB.

| Mode | Build + mapper update | Output points | Cells | VTK geometry | Process RSS increase | Process peak working set |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Line | 6.33 ms | 100,001 | 100,000 lines | 7,915 KiB | 8.67 MiB | 145.69 MiB |
| Tube | 456.07 ms | 3,200,000 | 2,800,000 triangle polys | 296,486 KiB | 290.93 MiB | 497.29 MiB |

`GetActualMemorySize()` reports VTK geometry KiB, not total process usage or
GPU memory. RSS increases use psutil working set before/after construction;
process peaks include Python/VTK and transient pipeline allocations. Single-run
times are observations, not latency guarantees. Tubes materially expand memory;
the helper imposes no guessed graph-size limit or automatic line-mode fallback.
The 100k-edge regression bounds geometry counts/connectivity and storage rather
than timing. Native UI behavior, OpenGL appearance, render speed, picking events,
and application integration were not exercised. No native/MainWindow tests or
full suite were run; other agents share this workspace.
0.99主窗及动画可通过[原网格配色adapter](GRAPH_COLOR_ANIMATION.md)只更新显示RGB；`make_graph_actor`仍负责独立几何快照，几何／过滤变更继续走原构建路径。

