# Tracking VTK display adapter

`weiview.tracking_rendering` builds a detached display actor from the CPU
tracking graph. It imports NumPy, VTK and `tracking_graph`, without Qt or
application modules. It does not create a window or OpenGL context.

```python
from weiview.tracking_rendering import make_tracks_actor

actor = make_tracks_actor(
    result,
    (0.2, 0.4, 0.9),
    color_by='track',
    show_points=True,
    show_links=True,
    show_divisions=True,
    current_frame=None,
)
```

Graphs containing `track_meta` are consumed directly as canonical snapshots;
the adapter does not normalize or recompute their measurements. Graph validity
belongs to the [CPU API](TRACK_GRAPH.md). Results without `track_meta`, including
legacy `tracking.track_points` output, pass through `normalize_tracks` first.
Inputs, scientific measurements, source metadata and display metadata remain
unchanged. Arguments control the returned actor; this function does not read or
write `track_meta.display`.

## Geometry and visibility

Coordinates remain **float64 physical XYZ**, with no rescaling, voxel rounding,
interpolation or coordinate transformation. Every visible observation marker
has its own `VTK_VERTEX` cell, including isolates and observations incident to
lines. Every enabled graph edge has one directed two-point `VTK_LINE` cell.
Direction is represented by endpoint order and ID arrays, without arrowheads.
A gap remains one line between its recorded observations; no observations are
invented for missing frames.

- `show_points` enables observation markers.
- `show_links` independently enables nonbranching continuation links, including
  links across missing frames.
- `show_divisions` independently enables **both** outgoing links from a parent
  observation with two outgoing graph links. Hiding one link class does not
  reclassify the remaining graph.
- `current_frame=None` shows markers throughout history. A nonnegative integer
  restricts **only vertex markers** to that zero-based frame. All enabled links
  throughout history remain visible, including links after the current frame.
  This is a current-frame marker overlay, not a cumulative-time clipping mode.
  Negative, fractional and boolean frames raise `ValueError`.

VTK points include the union of marker observations and enabled line endpoints,
in original row order. A hidden marker can therefore still have a point entry
as a line endpoint. Hidden isolates have no point entry and cannot enlarge
bounds. All flags false produces empty geometry. Empty input graphs and graphs
containing only isolates are supported.

Vertex cells come first in row order; line cells follow in original edge order,
after visibility filtering. Points and connectivity are compacted for display;
render indices and cell indices are never stable IDs. Construction uses sparse
adjacency counts, masks and indexed connectivity, with O(N+M) work/storage for
canonical input. It builds no pairwise observation matrix. Legacy normalization
has its own deterministic segment sorting as documented by the CPU API.

## Exact IDs and cell arrays

**All ID fields are `vtkStringArray` values containing exact decimal integers.**
This is consistent even for small IDs or empty graphs, and supports Python
integers beyond signed or unsigned 64-bit ranges. No ID is cast to float or to
a fixed-width integer. Connectivity indices are ordinary VTK indices, separate
from stable identity.

| Association | Array | Meaning |
| --- | --- | --- |
| Point | `ObservationId` | Stable observation ID at that coordinate. |
| Point | `TrackId` | Observation's nonbranching segment ID. |
| Point | `LineageId` | Observation's root segment ID. |
| Cell | `SourceObservationId` | Vertex's observation ID, or line's source ID. |
| Cell | `TargetObservationId` | Same ID for a vertex, or line's target ID. |
| Cell | `TrackId` | Vertex's segment ID, or line source's segment ID. |
| Cell | `LineageId` | Vertex's root ID, or line source's root ID. |
| Cell | `LinkType` | `uint8`: 0 vertex marker, 1 continuation, 2 division. |
| Cell | `TrackColor` | RGB `uint8`, three components, for nonuniform modes. |

Each point array has one tuple per VTK point. Each cell array has one tuple per
cell, covering vertices **and** lines in the order above. In particular a
division line carries the parent's track ID; the daughter's point carries its
own new segment ID. Even empty geometry has the complete ID/LinkType schema
and, for nonuniform color modes, an empty three-component `TrackColor` array.

VTK string arrays must be read with `GetAbstractArray`, not the numeric-only
`GetArray` accessor. For example, given an actor and picked cell index:

```python
poly = actor.GetMapper().GetInput()
cell_data = poly.GetCellData()
source_id = int(cell_data.GetAbstractArray('SourceObservationId').GetValue(cell_index))
target_id = int(cell_data.GetAbstractArray('TargetObservationId').GetValue(cell_index))
link_type = int(cell_data.GetArray('LinkType').GetValue(cell_index))
```

Convert strings directly to Python `int` when calling graph edit APIs. Passing
through floating point loses identity for sufficiently large IDs.

## Display colors and ownership

`color_by` accepts:

| Mode | Actual mapper behavior |
| --- | --- |
| `uniform` | Scalar coloring off; actor property uses the supplied RGB color. |
| `track` (default) | Cell colors use the source/vertex TrackId modulo the eight-class instance palette. |
| `lineage` | Cell colors use the source/vertex LineageId modulo the same palette. |
| `type` | Markers blue `(56,143,219)`, continuations teal `(62,184,141)`, divisions orange `(224,136,66)`. |

The class palette matches `rendering.INSTANCE_COLORS`, including its ID-modulo
convention; a local snapshot avoids importing the Qt host. Modulo is evaluated
on Python integers before indexing, so arbitrary-size IDs retain stable colors
under row reordering and visibility filtering. Eight classes mean colors can
repeat for different IDs. In `type` mode both division links receive the
division color in the array actually selected by the VTK mapper. Other modes
follow their selected grouping and need not distinguish divisions by color.
Unknown modes raise `ValueError`.

Nonuniform modes select `TrackColor` as direct RGB **cell field data**, covering
both vertex markers and lines. Markers use a fixed size of 5 display pixels;
lines use width 2. Lighting is disabled for these display primitives.

The actor owns deep copies of coordinates, connectivity, ID arrays and colors.
`actor._owners` explicitly retains the polydata, points, native arrays, cell
arrays and mapper. The input graph need not remain alive; later input edits do
not update this snapshot. Hosts rebuild the actor when graph or display
settings change and preserve its mapper coloring when inserting it into a
scene. VolumeView/editor/window/pipeline integration belongs to the main owner.

## Focused verification and limits

From the project root, use the project virtual environment:

```text
.venv/Scripts/python.exe -B -m pytest tests/test_tracking_rendering.py --basetemp=temp/tracking-ui-20261028/render/<unique> -p no:cacheprovider
```

The 33 focused tests inspect actual VTK geometry, string IDs, cell alignment,
float64 off-grid coordinates, division/gap topology, visibility combinations,
frame overlays, mapper-produced colors, empty/isolate graphs, ownership and
legacy compatibility. A subprocess import guard rejects Qt and application
imports during actor creation. Test-driven verification observed 33 failures
before implementation and 33 passes afterward (exit 0), using Python 3.13.13,
NumPy 2.4.6 and VTK 9.7.1.

No native OpenGL image, desktop interaction, host integration or full-suite run
was performed for this adapter task. The adapter displays recorded graph
associations; it makes no biological validation or proprietary-equivalence claim.
0.99主窗及动画可通过[原网格配色adapter](GRAPH_COLOR_ANIMATION.md)只更新显示RGB，精确Track／Lineage ID及历史图元保持；`make_tracks_actor`的独立快照构建契约不变。

