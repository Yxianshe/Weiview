"""Local lighting transitions for rendered filament junctions."""
import numpy as np
from vtk.util.numpy_support import vtk_to_numpy


def smooth_tube_junctions(mesh, triangles, paths, coordinates, radii, path_types):
    ends = {int(path[end]) for path in paths for end in (0, -1)}
    trunks = {}
    for index, path in enumerate(paths):
        for node, before, after in zip(path[1:-1], path[:-2], path[2:]):
            if node not in ends or radii[node] <= 0:
                continue
            incoming = coordinates[node] - coordinates[before]
            outgoing = coordinates[after] - coordinates[node]
            lengths = np.linalg.norm(incoming), np.linalg.norm(outgoing)
            axis = incoming / lengths[0] + outgoing / lengths[1]
            axis_length = np.linalg.norm(axis)
            if axis_length > 1e-6:
                taper = (radii[after] - radii[before]) / sum(lengths)
                trunks[node, path_types[index]] = (axis / axis_length, taper)

    attachments = [(index, path[end], trunks[path[end], path_types[index]])
                   for index, path in enumerate(paths) for end in (0, -1)
                   if (path[end], path_types[index]) in trunks]
    if not attachments:
        return

    point_data = mesh.GetPointData()
    xyz_array = mesh.GetPoints().GetData()
    normal_array = point_data.GetNormals()
    xyz = vtk_to_numpy(xyz_array)
    normals = vtk_to_numpy(normal_array)
    source_nodes = vtk_to_numpy(point_data.GetArray('SourcePoint'))
    source_paths = vtk_to_numpy(mesh.GetCellData().GetArray('SourcePath'))
    point_paths = np.full(len(xyz), -1, dtype=np.int64)
    point_paths[triangles] = source_paths[:, None]
    order = np.argsort(point_paths, kind='stable')
    offsets = np.searchsorted(point_paths[order], np.arange(len(paths) + 1))

    for path, node, (axis, taper) in attachments:
        rows = order[offsets[path]:offsets[path + 1]]
        radius = radii[node]
        delta = xyz[rows] - coordinates[node]
        along = delta @ axis
        radial = delta - along[:, None] * axis
        distance = np.linalg.norm(radial, axis=1)
        wall = np.maximum(radius + taper * along, radius * .5)

        # Seat the end cap just inside the trunk so its flat rim cannot catch light.
        cap = (source_nodes[rows] == node) & (distance > wall * .94)
        xyz[rows[cap]] -= (1 - wall[cap] * .94 / distance[cap])[:, None] * radial[cap]

        # Round the visible root over a short band. The small skirt is supported
        # by the trunk, and the measured radii and the remaining rings stay fixed.
        gap = distance - wall
        separation = np.maximum(gap, 0.) / (radius * .62)
        proximity = np.linalg.norm(delta, axis=1) / radius
        weight = _falloff(separation) * _falloff((proximity - 1.45) / .7)
        use = (weight > 0) & (distance > radius * .3) & (source_nodes[rows] != node)
        ids = rows[use]
        skirt = np.minimum(radius * .12, radii[source_nodes[ids]] * .14)
        skirt *= weight[use] ** 2 * _falloff(-gap[use] / (radius * .45))
        xyz[ids] += skirt[:, None] * normals[ids]
        trunk_normal = radial[use] / distance[use, None] - taper * axis
        trunk_normal /= np.linalg.norm(trunk_normal, axis=1)[:, None]
        blend = normals[ids] + weight[use, None] * (trunk_normal - normals[ids])
        norm = np.linalg.norm(blend, axis=1)
        valid = norm > 1e-6
        normals[ids[valid]] = blend[valid] / norm[valid, None]
    xyz_array.Modified()
    mesh.GetPoints().Modified()
    normal_array.Modified()


def _falloff(value):
    t = np.clip(value, 0., 1.)
    return 1. - t * t * (3. - 2. * t)
