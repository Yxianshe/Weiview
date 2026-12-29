"""Display normals for voxel-boundary meshes; never move the measured surface."""
import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy


def _repair_junction_normals(mesh, normals):
    # At a point contact opposite faces can cancel exactly. Use the first
    # incident voxel face in mesh order instead of a zero lighting vector.
    vectors = vtk_to_numpy(normals)
    missing = np.einsum('ij,ij->i', vectors, vectors) < 1.e-10
    if not missing.any():
        return
    cells = mesh.GetPolys()
    vertices = vtk_to_numpy(cells.GetConnectivityArray())
    offsets = vtk_to_numpy(cells.GetOffsetsArray())
    occurrences = np.flatnonzero(missing[vertices])
    points, first = np.unique(vertices[occurrences], return_index=True)
    faces = np.searchsorted(offsets, occurrences[first], side='right') - 1
    start = offsets[faces]
    xyz = vtk_to_numpy(mesh.GetPoints().GetData())
    p0 = xyz[vertices[start]]
    normal = np.cross(xyz[vertices[start + 1]] - p0, xyz[vertices[start + 2]] - p0)
    vectors[points] = normal / np.linalg.norm(normal, axis=1, keepdims=True)
    normals.Modified()


def set_label_shading(actor, style):
    """Only actors made from a label grid opt in. Imported normals stay intact."""
    current = getattr(actor, '_label_shading', None)
    if current is None or current == style:
        return
    mesh = actor.GetMapper().GetInput()
    normals = None
    if style != 'facets' and mesh.GetNumberOfPolys():
        # Use only positions and connectivity, not labels or active color arrays.
        # A separate mesh keeps all existing cell IDs and picking data in place.
        proxy = vtk.vtkPolyData()
        proxy.SetPoints(mesh.GetPoints())
        proxy.SetPolys(mesh.GetPolys())
        directions = vtk.vtkPolyDataNormals()
        directions.ComputePointNormalsOn()
        directions.ComputeCellNormalsOff()
        directions.SplittingOff()
        directions.ConsistencyOff()
        if style == 'soft':
            # Attenuate the voxel-scale stair steps on this temporary grid only.
            smooth = vtk.vtkWindowedSincPolyDataFilter()
            smooth.SetInputData(proxy)
            smooth.SetNumberOfIterations(28)
            smooth.SetPassBand(.1)
            smooth.NormalizeCoordinatesOn()
            smooth.BoundarySmoothingOff()
            smooth.FeatureEdgeSmoothingOff()
            smooth.NonManifoldSmoothingOn()
            directions.SetInputConnection(smooth.GetOutputPort())
        else:
            directions.SetInputData(proxy)
        directions.Update()
        normals = directions.GetOutput().GetPointData().GetNormals()
        _repair_junction_normals(mesh, normals)
    mesh.GetPointData().SetNormals(normals)
    actor._label_shading = style
