"""Display normals and contact shading. Never move the measured surface."""
from math import hypot

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy


def apply_contact_shadows(view):
    """Use a consistent physical radius across camera moves and ROI changes."""
    renderer = view.renderer
    percent = view.scene_appearance.get('surface_shadow_percent')
    # VTK's SSAO pass requires shaded volumes. Keep it out of all volume
    # rendering, including FLIM and unshaded MIP, even in a mixed scene.
    if (not percent or view.scene_appearance['volume_visible'] or view.adaptive.active
            or (view.scalar_result is None and view._volume_grid is None)):
        renderer.SetUseSSAO(False)
        return
    if view.scalar_result is not None:
        bounds = view.scalar_result['bounds']
        spacing = view.scalar_result['source_spacing']
        span = [b - a for a, b in zip(bounds[::2], bounds[1::2])]
    else:
        grid = view._volume_grid
        spacing = grid.spacing
        span = [(b - a) * s for (a, b), s in zip(grid.full, spacing)]
    radius = max(hypot(*span), min(spacing)) * percent / 100.
    renderer.SetSSAORadius(radius)
    # Suppress shadowing caused by the individual steps in voxel surfaces.
    renderer.SetSSAOBias(min(.2 * radius, max(.04 * radius, min(spacing))))
    renderer.SetSSAOKernelSize(64)
    renderer.SetSSAOBlur(True)
    renderer.SetUseSSAO(True)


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
