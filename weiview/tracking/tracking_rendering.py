"""Owned VTK display snapshots of physical tracking graphs, without Qt.

Stable IDs are decimal vtkStringArray values, including arbitrary-size Python
integers. See docs/TRACK_RENDERING.md for cell order and visibility semantics.
"""
from numbers import Integral

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

from weiview.tracking.tracking_graph import normalize_tracks
from weiview.scene.graph_coloring_core import INSTANCE_COLORS, TRACK_TYPE_COLORS as TYPE_COLORS


# Same class palette and stable-ID modulo convention as rendering.INSTANCE_COLORS.
# Importing that host module would import Qt, so keep this small snapshot local.

__all__ = ['make_tracks_actor']


def _id_array(attributes, name, values):
    array = vtk.vtkStringArray()
    array.SetName(name)
    for value in values:
        array.InsertNextValue(str(value))
    attributes.AddArray(array)
    return array


def _numeric_array(attributes, name, values):
    array = numpy_to_vtk(np.ascontiguousarray(values), deep=True)
    array.SetName(name)
    attributes.AddArray(array)
    return array


def _cells(connections, width):
    offsets = numpy_to_vtkIdTypeArray(
        np.arange(0, connections.size + 1, width, dtype=np.int64), deep=True)
    indices = numpy_to_vtkIdTypeArray(
        np.ascontiguousarray(connections, dtype=np.int64).ravel(), deep=True)
    cells = vtk.vtkCellArray()
    cells.SetData(offsets, indices)
    return cells, offsets, indices


def make_tracks_actor(result, color, *, color_by='track', show_points=True,
                      show_links=True, show_divisions=True, show_merges=True, current_frame=None):
    """Build an independent VTK actor without creating a rendering context.

    Canonical ``track_meta`` snapshots are consumed directly; legacy tracker
    output is normalized. Coordinates are already physical XYZ. Markers follow
    row order; lines follow input edge order, after visibility filtering.

    ``show_links`` enables continuations; ``show_divisions`` enables outgoing
    branch links and ``show_merges`` incoming merge links. An edge that does
    both uses merge visibility/type. ``current_frame=None`` shows
    all markers; an integer restricts markers only, retaining all enabled links
    throughout history. Hidden markers may still supply line endpoint points.

    Point IDs and cell IDs are exact decimal strings. A vertex's source and
    target are its observation ID; a line's TrackId/LineageId belong to its
    source. LinkType is uint8: 0 marker, 1 continuation, 2 division, 3 merge. Color modes
    are uniform, track, lineage and type; only display arrays are constructed.
    """
    if color_by not in ('uniform', 'track', 'lineage', 'type'):
        raise ValueError("color_by must be 'uniform', 'track', 'lineage', or 'type'")
    if current_frame is not None and (
            isinstance(current_frame, (bool, np.bool_))
            or not isinstance(current_frame, Integral) or current_frame < 0):
        raise ValueError('current_frame must be None or a nonnegative integer')

    graph = result if 'track_meta' in result else normalize_tracks(result)
    rows = graph['rows']
    points = np.asarray(graph['points'], dtype=np.float64).reshape(-1, 3)
    edges = np.asarray(graph['edges'], dtype=np.intp).reshape(-1, 2)
    outgoing = np.bincount(edges[:, 0], minlength=len(rows))
    edge_types = np.where(outgoing[edges[:, 0]] > 1, 2, 1).astype(np.uint8)
    if graph.get('track_meta',{}).get('topology')=='overlap_network':
        incoming=np.bincount(edges[:,1],minlength=len(rows))
        edge_types[incoming[edges[:,1]]>1]=3
    enabled = ((edge_types == 1) & show_links) | ((edge_types == 2) & show_divisions) | ((edge_types == 3) & show_merges)
    connections = edges[enabled]
    markers = np.array([
        i for i, row in enumerate(rows)
        if show_points and (current_frame is None or row['frame'] == current_frame)
    ], dtype=np.intp)

    used = np.zeros(len(rows), dtype=bool)
    used[markers] = True
    used[connections.ravel()] = True
    nodes = np.flatnonzero(used)
    remap = np.empty(len(rows), dtype=np.intp)
    remap[nodes] = np.arange(len(nodes), dtype=np.intp)

    poly = vtk.vtkPolyData()
    vtk_points = vtk.vtkPoints()
    coordinates = numpy_to_vtk(np.ascontiguousarray(points[nodes]), deep=True)
    vtk_points.SetData(coordinates)
    poly.SetPoints(vtk_points)
    verts, vertex_offsets, vertex_indices = _cells(remap[markers], 1)
    lines, line_offsets, line_indices = _cells(remap[connections], 2)
    poly.SetVerts(verts)
    poly.SetLines(lines)
    owners = [poly, vtk_points, coordinates, verts, vertex_offsets, vertex_indices,
              lines, line_offsets, line_indices]

    for name, field in (('ObservationId', 'id'), ('TrackId', 'track_id'),
                        ('LineageId', 'lineage_id')):
        owners.append(_id_array(poly.GetPointData(), name, (rows[i][field] for i in nodes)))

    # vtkPolyData orders all vertex cells before all line cells.
    sources = np.concatenate((markers, connections[:, 0]))
    targets = np.concatenate((markers, connections[:, 1]))
    cell_data = poly.GetCellData()
    for name, indices, field in (
            ('SourceObservationId', sources, 'id'),
            ('TargetObservationId', targets, 'id'),
            ('TrackId', sources, 'track_id'),
            ('LineageId', sources, 'lineage_id')):
        owners.append(_id_array(cell_data, name, (rows[i][field] for i in indices)))
    link_types = np.concatenate((np.zeros(len(markers), dtype=np.uint8), edge_types[enabled]))
    owners.append(_numeric_array(cell_data, 'LinkType', link_types))

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(poly)
    if color_by == 'uniform':
        mapper.ScalarVisibilityOff()
    else:
        if color_by == 'type':
            colors = TYPE_COLORS[link_types]
        else:
            field = 'track_id' if color_by == 'track' else 'lineage_id'
            # Modulo Python integers before indexing: no fixed-width ID casts.
            colors = np.array([INSTANCE_COLORS[rows[i][field] % len(INSTANCE_COLORS)]
                               for i in sources], dtype=np.uint8).reshape(-1, 3)
        owners.append(_numeric_array(cell_data, 'TrackColor', colors))
        mapper.SetScalarModeToUseCellFieldData()
        mapper.SelectColorArray('TrackColor')
        mapper.SetColorModeToDirectScalars()
        mapper.ScalarVisibilityOn()

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetLineWidth(2.)
    actor.GetProperty().SetPointSize(5.)
    actor.GetProperty().LightingOff()
    actor._owners = (*owners, mapper)
    actor._annotation_visibility=dict(nodes=used,edges=enabled)
    actor._graph_coloring=color_by
    actor._graph_color_base=tuple(actor.GetProperty().GetDiffuseColor())
    return actor
