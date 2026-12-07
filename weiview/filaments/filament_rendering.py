"""Standalone, CPU-built VTK display snapshots of physical filament graphs.

No Qt, window, or existing renderer imports. See docs/FILAMENT_RENDERING.md
for point/cell associations, isolated-node markers, and tube limitations.
"""
from collections import defaultdict
from itertools import combinations

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy
from weiview.scene.graph_coloring_core import (
    normalize_graph_mode, INSTANCE_COLORS, FILAMENT_TYPE_COLORS as TYPE_COLORS,
    FILAMENT_SOMA_COLOR as SOMA_COLOR,
)


def _add_array(attributes, name, values):
    array = numpy_to_vtk(np.ascontiguousarray(values), deep=True)
    array.SetName(name)
    attributes.AddArray(array)


def _soma_attributes(poly, point_ids, cell_ids):
    """Fill graph-only attributes with neutral sentinels on soma geometry."""
    n, m = poly.GetNumberOfPoints(), poly.GetNumberOfCells()
    _add_array(poly.GetPointData(), 'NodeId', np.full(n, -1, np.int64))
    _add_array(poly.GetPointData(), 'Radius', np.zeros(n, np.float64))
    _add_array(poly.GetPointData(), 'SomaId', np.asarray(point_ids, dtype=np.int64))
    _add_array(poly.GetCellData(), 'SomaId', np.asarray(cell_ids, dtype=np.int64))
    for name in ('EdgeId', 'SegmentId', 'Type'):
        _add_array(poly.GetCellData(), name, np.full(m, -1, np.int64))
    _add_array(poly.GetCellData(), 'FilamentColor', np.tile(SOMA_COLOR, (m, 1)))


def _soma_surface(result):
    spacing = np.asarray(result.get('filament_meta', {}).get('soma', {}).get('spacing', (1., 1., 1.)), dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('soma spacing must contain three finite positive XYZ values')
    labels = np.pad(result['soma_labels'], 1, mode='constant')
    image = vtk.vtkImageData()
    image.SetDimensions(*labels.shape[::-1])
    # Compute in voxel coordinates, then scale in float64. The filter emits
    # float32 coordinates; pre-scaling it would lose physical precision.
    image.SetOrigin(-1., -1., -1.)
    image.GetPointData().SetScalars(numpy_to_vtk(labels.ravel(), deep=True))
    surface = vtk.vtkDiscreteFlyingEdges3D()
    surface.SetInputData(image)
    surface.ComputeNormalsOff()
    surface.SetNumberOfContours(len(result['soma_ids']))
    for index, soma_id in enumerate(result['soma_ids']):
        surface.SetValue(index, int(soma_id))
    surface.Update()
    poly = surface.GetOutput()
    xyz = np.asarray(vtk_to_numpy(poly.GetPoints().GetData()), dtype=np.float64) * spacing
    poly.GetPoints().SetData(numpy_to_vtk(xyz, deep=True))
    point_ids = vtk_to_numpy(poly.GetPointData().GetScalars()).astype(np.int64)
    triangles = vtk_to_numpy(poly.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    # Flying edges duplicates contact vertices between labels. All three
    # vertices of a triangle belong to one label, including touching somas.
    cell_ids = point_ids[triangles[:, 0]]
    poly.GetPointData().Initialize()
    _soma_attributes(poly, point_ids, cell_ids)
    return poly


def _soma_spheres(result):
    append = vtk.vtkAppendPolyData()
    append.SetOutputPointsPrecision(vtk.vtkAlgorithm.DOUBLE_PRECISION)
    for soma_id, center, radius in zip(result['soma_ids'], result['soma_points'], result['soma_radii']):
        sphere = vtk.vtkSphereSource()
        sphere.SetCenter(*center)
        sphere.SetRadius(float(radius))
        sphere.SetThetaResolution(24)
        sphere.SetPhiResolution(17)  # includes the equator and all axial extrema
        sphere.SetOutputPointsPrecision(vtk.vtkAlgorithm.DOUBLE_PRECISION)
        sphere.Update()
        poly = sphere.GetOutput()
        _soma_attributes(poly, np.full(poly.GetNumberOfPoints(), soma_id, np.int64),
                         np.full(poly.GetNumberOfCells(), soma_id, np.int64))
        append.AddInputData(poly)
    append.Update()
    return append.GetOutput()


def _merge_somas(poly, result, color, soma_mode):
    # Normalize types only for extension-bearing scenes. Old graphs retain
    # their exact existing geometry, array dtypes and mapper behavior.
    _add_array(poly.GetPointData(), 'NodeId', vtk_to_numpy(poly.GetPointData().GetArray('NodeId')).astype(np.int64))
    for name in ('EdgeId', 'SegmentId', 'Type'):
        _add_array(poly.GetCellData(), name, vtk_to_numpy(poly.GetCellData().GetArray(name)).astype(np.int64))
    _add_array(poly.GetPointData(), 'SomaId', np.zeros(poly.GetNumberOfPoints(), np.int64))
    _add_array(poly.GetCellData(), 'SomaId', np.zeros(poly.GetNumberOfCells(), np.int64))
    if poly.GetCellData().GetArray('FilamentColor') is None:
        rgb = np.rint(np.clip(color, 0., 1.) * 255).astype(np.uint8)
        _add_array(poly.GetCellData(), 'FilamentColor', np.tile(rgb, (poly.GetNumberOfCells(), 1)))
    somas = _soma_surface(result) if soma_mode == 'surface' else _soma_spheres(result)
    append = vtk.vtkAppendPolyData()
    append.SetOutputPointsPrecision(vtk.vtkAlgorithm.DOUBLE_PRECISION)
    append.AddInputData(poly)
    append.AddInputData(somas)
    append.Update()
    return append.GetOutput()


def _merge_isolated_nodes(poly, result, color):
    """Canonical degree-zero nodes remain visible alongside connected geometry."""
    nodes=np.flatnonzero(np.asarray(result['node_degrees'])==0)
    if not len(nodes):return poly
    points=vtk.vtkPoints();points.SetData(numpy_to_vtk(np.ascontiguousarray(result['points'][nodes]),deep=True))
    markers=vtk.vtkPolyData();markers.SetPoints(points)
    _add_array(markers.GetPointData(),'NodeId',np.asarray(result['node_ids'])[nodes])
    _add_array(markers.GetPointData(),'Radius',np.asarray(result['radii'],dtype=np.float64)[nodes])
    glyph=vtk.vtkVertexGlyphFilter();glyph.SetInputData(markers);glyph.Update();markers=glyph.GetOutput()
    for name in ('EdgeId','SegmentId','Type'):
        _add_array(poly.GetCellData(),name,vtk_to_numpy(poly.GetCellData().GetArray(name)).astype(np.int64))
        _add_array(markers.GetCellData(),name,np.full(len(nodes),-1,np.int64))
    rgb=np.rint(np.clip(color,0.,1.)*255).astype(np.uint8)
    if poly.GetCellData().GetArray('FilamentColor') is None:
        _add_array(poly.GetCellData(),'FilamentColor',np.tile(rgb,(poly.GetNumberOfCells(),1)))
    _add_array(markers.GetCellData(),'FilamentColor',np.tile(rgb,(len(nodes),1)))
    append=vtk.vtkAppendPolyData();append.SetOutputPointsPrecision(vtk.vtkAlgorithm.DOUBLE_PRECISION)
    append.AddInputData(poly);append.AddInputData(markers);append.Update()
    return append.GetOutput()


def _join_tube_paths(paths, end_edges, coordinates, radii, types):
    """Continue the straightest same-type pair at a junction for display."""
    incident = defaultdict(list)
    for i, path in enumerate(paths):
        incident[path[0]].append((i, 0))
        incident[path[-1]].append((i, 1))

    links = {}
    for node, ends in incident.items():
        if len(ends) < 2 or radii[node] <= 0:
            continue
        directions = []
        for index, side in ends:
            neighbor = paths[index][1 if side == 0 else -2]
            tangent = coordinates[neighbor] - coordinates[node]
            directions.append(tangent / np.linalg.norm(tangent))
        best = None
        best_dot = -0.5  # Continue through bends of up to 60 degrees.
        for a, b in combinations(range(len(ends)), 2):
            i, side_a = ends[a]
            j, side_b = ends[b]
            if types[end_edges[i][side_a]] != types[end_edges[j][side_b]]:
                continue
            direction_dot = float(directions[a] @ directions[b])
            if direction_dot < best_dot:
                best_dot = direction_dot
                best = (ends[a], ends[b])
        if best is not None:
            a, b = best
            links[a], links[b] = b, a
    if not links:
        return paths, end_edges

    joined, joined_ends, visited = [], [], set()
    for i in range(len(paths)):
        for side in (0, 1):
            endpoint = (i, side)
            if i in visited or endpoint in links:
                continue
            parts, members = [], []
            while endpoint is not None:
                index, entry = endpoint
                path = paths[index] if entry == 0 else paths[index][::-1]
                parts.append(path[1:] if parts else path)
                members.append(index)
                visited.add(index)
                exit_edge = end_edges[index][1 - entry]
                endpoint = links.get((index, 1 - entry))
            if parts[0][0] == parts[-1][-1]:
                joined.extend(paths[j] for j in members)
                joined_ends.extend(end_edges[j] for j in members)
            else:
                joined.append(np.concatenate(parts) if len(parts) > 1 else parts[0])
                joined_ends.append((end_edges[i][side], exit_edge))
    # Fully linked rings have no free endpoint. Keep their original pieces.
    for i in range(len(paths)):
        if i not in visited:
            joined.append(paths[i])
            joined_ends.append(end_edges[i])
    return joined, joined_ends


def _branch_tubes(poly, branches):
    """Sweep open paths and recover the source graph edge for each triangle."""
    point_data=poly.GetPointData();cell_data=poly.GetCellData()
    coordinates=vtk_to_numpy(poly.GetPoints().GetData())
    edges=vtk_to_numpy(poly.GetLines().GetConnectivityArray()).reshape(-1,2)
    node_index={int(node):index for index,node in enumerate(vtk_to_numpy(point_data.GetArray('NodeId')))}
    edge_index={int(edge):index for index,edge in enumerate(vtk_to_numpy(cell_data.GetArray('EdgeId')))}
    paths=[];end_edges=[];covered=np.zeros(len(edges),dtype=bool)
    for branch in branches:
        ids=branch.get('edge_ids',())
        nodes=branch.get('node_ids',())
        if not len(ids) or len(nodes)!=len(ids)+1 or nodes[0]==nodes[-1] or any(edge not in edge_index for edge in ids):
            continue
        if any(node not in node_index for node in nodes):continue
        path=np.asarray([node_index[node] for node in nodes],dtype=np.int64)
        members=[edge_index[edge] for edge in ids]
        if covered[members].any() or not np.array_equal(np.sort(edges[members],axis=1),
                np.sort(np.column_stack((path[:-1],path[1:])),axis=1)):
            continue
        if np.any(np.all(coordinates[path[1:]]==coordinates[path[:-1]],axis=1)):
            continue
        paths.append(path);end_edges.append((members[0],members[-1]));covered[members]=True
    radii=vtk_to_numpy(point_data.GetArray('Radius'))
    types=vtk_to_numpy(cell_data.GetArray('Type'))
    paths,end_edges=_join_tube_paths(paths,end_edges,coordinates,radii,types)
    # Cycles and degenerate or legacy branches keep their edge geometry.
    for edge in np.flatnonzero(~covered):
        paths.append(edges[edge]);end_edges.append((edge,edge))

    offsets=np.concatenate(([0],np.cumsum([len(path) for path in paths],dtype=np.int64)))
    lines=vtk.vtkCellArray()
    lines.SetData(numpy_to_vtkIdTypeArray(offsets,deep=True),numpy_to_vtkIdTypeArray(np.concatenate(paths),deep=True))
    source=vtk.vtkPolyData();source.SetPoints(poly.GetPoints());source.SetLines(lines)
    source.GetPointData().ShallowCopy(point_data)
    _add_array(source.GetPointData(),'SourcePoint',np.arange(len(coordinates),dtype=np.int64))
    _add_array(source.GetCellData(),'SourcePath',np.arange(len(paths),dtype=np.int64))

    tube=vtk.vtkTubeFilter();tube.SetInputData(source)
    tube.SetInputArrayToProcess(0,0,0,vtk.vtkDataObject.FIELD_ASSOCIATION_POINTS,'Radius')
    tube.SetVaryRadiusToVaryRadiusByAbsoluteScalar();tube.SetNumberOfSides(20);tube.CappingOn()
    tube.SetOutputPointsPrecision(vtk.vtkAlgorithm.DOUBLE_PRECISION)
    triangles=vtk.vtkTriangleFilter();triangles.SetInputConnection(tube.GetOutputPort())
    triangles.PassVertsOff();triangles.PassLinesOff();triangles.Update()
    result=triangles.GetOutput()
    output_points=result.GetPointData();output_cells=result.GetCellData()
    if result.GetNumberOfCells():
        indices=vtk_to_numpy(result.GetPolys().GetConnectivityArray()).reshape(-1,3)
        nodes=vtk_to_numpy(output_points.GetArray('SourcePoint'))[indices]
        low,high=nodes.min(axis=1),nodes.max(axis=1)
        end=low==high
        owners=np.empty(len(nodes),dtype=np.int64)
        # Wall triangles contain vertices from two neighboring tube rings.
        stride=len(coordinates)
        keys=edges.min(axis=1)+edges.max(axis=1)*stride
        order=np.argsort(keys)
        owners[~end]=order[np.searchsorted(keys[order],low[~end]+high[~end]*stride)]
        path_ids=vtk_to_numpy(output_cells.GetArray('SourcePath'))[end]
        starts=np.asarray([path[0] for path in paths])
        owners[end]=np.asarray(end_edges)[path_ids,(low[end]!=starts[path_ids]).astype(np.intp)]
        from weiview.filaments.filament_junctions import smooth_tube_junctions
        smooth_tube_junctions(result,indices,paths,coordinates,radii,types[np.asarray(end_edges)[:,0]])
    else:
        owners=np.empty(0,dtype=np.int64)
    for index in range(cell_data.GetNumberOfArrays()):
        field=cell_data.GetArray(index)
        _add_array(output_cells,field.GetName(),vtk_to_numpy(field)[owners])
    output_points.RemoveArray('SourcePoint');output_cells.RemoveArray('SourcePath')
    return result


def make_graph_actor(result, color, *, tubes=False, show_segments=True,
                     show_spines=True, color_by='uniform', show_somas=True,
                     soma_mode='surface',show_seeds=True,seed_response_cutoff=0,
                     seed_probability_cutoff=.5,seed_only_kept=False,show_spine_heads=True,
                     spine_response_cutoff=0,spine_probability_cutoff=.5,spine_only_kept=False) -> vtk.vtkActor:
    """Return an owned geometry snapshot; never create a rendering context.

    ``result`` follows the filament Data contract: physical XYZ points, physical
    node radii, indexed edges, stable node/edge IDs, edge types and segment IDs.
    ``color_by`` supports uniform, connection type, branch ID and local diameter.

    Line cells and tube triangles carry EdgeId/SegmentId/Type; points carry
    NodeId/Radius. Edgeless graphs use fixed-size vertex glyphs, with -1 for
    all three cell IDs/types. Both graph visibility flags false hides graph
    geometry; soma visibility is independent. Optional soma geometry has its
    own point/cell SomaId, with neutral graph IDs. See FILAMENT_SOMA_DISPLAY_IO.md.
    Conforming graph arrays are assumed; graph validation belongs to the core.
    """
    normalize_graph_mode(color_by,kind='filaments')
    if soma_mode not in ('surface', 'points'):
        raise ValueError("soma_mode must be 'surface' or 'points'")

    points = np.asarray(result['points'], dtype=np.float64).reshape(-1, 3)
    edges = np.asarray(result['edges'], dtype=np.int64).reshape(-1, 2)
    edge_types = np.asarray(result['edge_types'])
    keep = ((edge_types == 0) & show_segments) | ((edge_types == 1) & show_spines)
    connections = edges[keep]
    isolated = len(edges) == 0 and (show_segments or show_spines)

    if isolated:
        nodes = np.arange(len(points))
    else:
        used = np.zeros(len(points), dtype=bool)
        used[connections.ravel()] = True
        nodes = np.flatnonzero(used)
        remap = np.empty(len(points), dtype=np.int64)
        remap[nodes] = np.arange(len(nodes), dtype=np.int64)
        connections = remap[connections]

    poly = vtk.vtkPolyData()
    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(numpy_to_vtk(np.ascontiguousarray(points[nodes]), deep=True))
    poly.SetPoints(vtk_points)
    _add_array(poly.GetPointData(), 'NodeId', np.asarray(result['node_ids'])[nodes])
    visible_radii=np.asarray(result['radii'],dtype=np.float64)[nodes]
    _add_array(poly.GetPointData(), 'Radius', visible_radii)

    if isolated:
        # Fixed-size point markers remain visible even for a zero physical radius.
        glyph = vtk.vtkVertexGlyphFilter()
        glyph.SetInputData(poly)
        glyph.Update()
        poly = glyph.GetOutput()
        for name in ('EdgeId', 'SegmentId', 'Type'):
            _add_array(poly.GetCellData(), name, np.full(len(nodes), -1, dtype=np.int64))
    else:
        lines = vtk.vtkCellArray()
        offsets = np.arange(0, connections.size + 1, 2, dtype=np.int64)
        lines.SetData(numpy_to_vtkIdTypeArray(offsets, deep=True),
                      numpy_to_vtkIdTypeArray(connections.ravel(), deep=True))
        poly.SetLines(lines)
        for key, name in (('edge_ids', 'EdgeId'), ('segment_ids', 'SegmentId'),
                          ('edge_types', 'Type')):
            _add_array(poly.GetCellData(), name, np.asarray(result[key])[keep])
        if color_by in ('type','branch'):
            if color_by == 'type':
                colors = TYPE_COLORS[edge_types[keep]]
            else:
                branch_ids = np.asarray(result['segment_ids'])[keep]
                colors = INSTANCE_COLORS[branch_ids % len(INSTANCE_COLORS)]
            _add_array(poly.GetCellData(), 'FilamentColor', colors)

        if tubes and len(connections):
            poly=_branch_tubes(poly,result.get('branches',()))

    annotation_visibility=dict(nodes=nodes,edges=keep,show_isolated=bool(show_segments or show_spines),soma=False,seed=None,spine_head=None)
    if not isolated and (show_segments or show_spines) and 'node_degrees' in result:
        poly=_merge_isolated_nodes(poly,result,color)
    merged = show_somas and 'soma_labels' in result and len(result['soma_ids']) > 0
    annotation_visibility['soma']=bool(merged)
    if merged:
        poly = _merge_somas(poly, result, color, soma_mode)
    if show_seeds and len(result.get('seed_ids',[])):
        visible,kept=_seed_visibility(result,seed_response_cutoff,seed_probability_cutoff,seed_only_kept);annotation_visibility['seed']=visible
        poly=_merge_seeds(poly,result,color,seed_response_cutoff,seed_probability_cutoff,seed_only_kept,visible=visible,keep=kept);merged=True
    if show_spine_heads and len(result.get('spine_seed_ids',[])):
        cloud={key:result['spine_'+key] for key in ('seed_points','seed_radii','seed_ids','seed_scores','seed_labels','seed_predictions')}
        visible,kept=_seed_visibility(cloud,spine_response_cutoff,spine_probability_cutoff,spine_only_kept);annotation_visibility['spine_head']=visible
        poly=_merge_seeds(poly,cloud,color,spine_response_cutoff,spine_probability_cutoff,spine_only_kept,id_name='SpineHeadId',visible=visible,keep=kept);merged=True

    # Keep a complete typed identity schema even when candidates are absent or
    # hidden. Graphs without any accessories retain their legacy array/storage path.
    if any(len(result.get(key, ())) for key in ('soma_ids', 'seed_ids', 'spine_seed_ids')):
        for attributes, count in ((poly.GetPointData(), poly.GetNumberOfPoints()),
                                  (poly.GetCellData(), poly.GetNumberOfCells())):
            for name in ('SomaId', 'SeedId', 'SpineHeadId'):
                if attributes.GetArray(name) is None:
                    _add_array(attributes, name, np.zeros(count, np.int64))

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputData(poly)
    if merged or (color_by in ('type','branch') and not isolated):
        mapper.SetScalarModeToUseCellFieldData()
        mapper.SelectColorArray('FilamentColor')
        mapper.SetColorModeToDirectScalars()
        mapper.ScalarVisibilityOn()
    else:
        mapper.ScalarVisibilityOff()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(*color)
    actor.GetProperty().SetLineWidth(2.0)
    actor.GetProperty().SetPointSize(5.0)
    actor._annotation_visibility=annotation_visibility
    actor._graph_coloring='uniform' if color_by=='diameter' else color_by
    actor._graph_color_base=tuple(actor.GetProperty().GetDiffuseColor())
    positive=visible_radii[visible_radii>0] if len(connections) else ()
    actor._graph_diameter_range=(2*float(positive.min()),2*float(positive.max())) if len(positive) else None
    if color_by=='diameter':
        from weiview.scene.graph_coloring import PreparedGraphColors
        PreparedGraphColors(actor,'filaments').apply(color_by,color)
    return actor


def _seed_visibility(result,response_cutoff,probability_cutoff,only_kept):
    labels=result['seed_labels'];scores=result['seed_predictions']
    keep=(labels==1)|((labels==0)&(scores>=probability_cutoff))
    visible=result['seed_scores']>=response_cutoff
    if only_kept:visible &= keep
    return visible,keep


def _merge_seeds(poly,result,color,response_cutoff,probability_cutoff,only_kept,id_name='SeedId',*,visible=None,keep=None):
    if visible is None or keep is None:visible,keep=_seed_visibility(result,response_cutoff,probability_cutoff,only_kept)
    labels=result['seed_labels'];scores=result['seed_predictions']
    n,m=poly.GetNumberOfPoints(),poly.GetNumberOfCells()
    # Append only after normalizing shared graph/soma attribute dtypes.
    for attributes,names in ((poly.GetPointData(),('NodeId',)),(poly.GetCellData(),('EdgeId','SegmentId','Type'))):
        for name in names:_add_array(attributes,name,vtk_to_numpy(attributes.GetArray(name)).astype(np.int64))
    for attributes,count in ((poly.GetPointData(),n),(poly.GetCellData(),m)):
        for name in ('SomaId','SeedId','SpineHeadId'):
            if attributes.GetArray(name) is None:_add_array(attributes,name,np.zeros(count,np.int64))
    if poly.GetCellData().GetArray('FilamentColor') is None:
        rgb=np.rint(np.clip(color,0,1)*255).astype(np.uint8);_add_array(poly.GetCellData(),'FilamentColor',np.tile(rgb,(m,1)))
    count=int(np.count_nonzero(visible))
    # An all-empty append drops the schema needed by the next candidate cloud.
    if not count:return poly
    cloud=vtk.vtkPolyData();points=vtk.vtkPoints();points.SetData(numpy_to_vtk(np.ascontiguousarray(result['seed_points'][visible]),deep=True));cloud.SetPoints(points)
    vertices=vtk.vtkCellArray()
    vertices.SetData(numpy_to_vtkIdTypeArray(np.arange(count+1,dtype=np.int64),deep=True),numpy_to_vtkIdTypeArray(np.arange(count,dtype=np.int64),deep=True));cloud.SetVerts(vertices)
    _add_array(cloud.GetPointData(),'NodeId',np.full(count,-1,np.int64));_add_array(cloud.GetPointData(),'Radius',result['seed_radii'][visible])
    for attributes in (cloud.GetPointData(),cloud.GetCellData()):
        for name in ('SomaId','SeedId','SpineHeadId'):_add_array(attributes,name,result['seed_ids'][visible] if name==id_name else np.zeros(count,np.int64))
    for name in ('EdgeId','SegmentId','Type'):_add_array(cloud.GetCellData(),name,np.full(count,-1,np.int64))
    colors=np.tile(np.array([109,170,203],np.uint8),(count,1));discard=(labels==2)|((labels==0)&(scores>=0)&~keep)
    colors[keep[visible]]=[36,178,154];colors[discard[visible]]=[220,104,111];_add_array(cloud.GetCellData(),'FilamentColor',colors)
    append=vtk.vtkAppendPolyData();append.SetOutputPointsPrecision(vtk.vtkAlgorithm.DOUBLE_PRECISION)
    append.AddInputData(poly);append.AddInputData(cloud);append.Update();return append.GetOutput()
