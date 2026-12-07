"""Slice drawing on integer instance labels; independent of the Qt adapter."""
import numpy as np
from scipy import ndimage as ndi
from skimage.draw import polygon
from weiview.scene.object_ops import paint_labels, _labels, _integer


def plane_selection(plane, index):
    selection = [slice(None)] * 3
    selection[{'XY': 0, 'XZ': 1, 'YZ': 2}[plane]] = index
    return tuple(selection)


def voxel_seed(plane, index, point):
    a, b = (int(np.floor(v)) for v in point)
    return {'XY': (index, b, a), 'XZ': (b, index, a), 'YZ': (b, a, index)}[plane]


def _apply_mask(labels, mask, label_id, erase, protect):
    if labels.ndim != 2 or labels.dtype.kind not in 'ui':
        raise ValueError('Expected a two-dimensional integer label slice')
    if not 1 <= label_id <= np.iinfo(labels.dtype).max:
        raise ValueError('Instance ID is outside label dtype capacity')
    result = labels.copy()
    if erase:
        mask &= labels == label_id
    elif protect:
        mask &= (labels == 0) | (labels == label_id)
    result[mask] = 0 if erase else label_id
    return result


def stroke_plane(labels, points, radius, label_id, erase=False, protect=True):
    """Interpolate at <= half-voxel steps, including fast sparse mouse moves.

    Radius is in displayed voxel coordinates, so anisotropic pixels produce
    an ellipse in physical space. Only the current slice is copied.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if not np.isfinite(points).all():
        raise ValueError('Stroke coordinates must be finite')
    dense = []
    if len(points):
        dense.append(points[:1])
    for first, last in zip(points[:-1], points[1:]):
        count = max(1, int(np.ceil(np.linalg.norm(last-first)*2)))
        dense.append(np.linspace(first, last, count+1)[1:])
    centers = np.concatenate(dense) if dense else np.empty((0, 2))
    mask = paint_labels(np.zeros((1, *labels.shape), np.uint8), 'XY', 0,
                        centers, radius, 1)[0].astype(bool)
    return _apply_mask(labels, mask, label_id, erase, protect)


def contour_plane(labels, points, label_id, erase=False, protect=True):
    """Fill a closed polygon on this slice; no interpolation between slices."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
        raise ValueError('A contour requires at least three finite XY vertices')
    rr, cc = polygon(points[:, 1], points[:, 0], shape=labels.shape)
    mask = np.zeros(labels.shape, bool)
    mask[rr, cc] = True
    return _apply_mask(labels, mask, label_id, erase, protect)


def interpolate_labels(labels, plane, start, end, label_id, spacing=(1,1,1), protect=True):
    """Return a ZYX label copy with one ID interpolated strictly between endpoints.

    ``start``/``end`` are zero-based slice indices (either order), spacing is XYZ.
    Both endpoint slices must contain the ID. Linearly blend signed Euclidean
    distances with physical in-plane sampling; strictly positive values are inside.
    One background pixel pads each endpoint, including fully occupied planes.
    Other IDs are barriers unless ``protect=False`` explicitly allows overwriting.
    Endpoints, exterior slices, source labels and source dtype are preserved.
    """
    labels = _labels(labels)
    axes = {'XY': 0, 'XZ': 1, 'YZ': 2}
    if plane not in axes:
        raise ValueError('plane must be XY, XZ or YZ')
    axis = axes[plane]
    start = _integer(start, 'start', 0, labels.shape[axis]-1)
    end = _integer(end, 'end', 0, labels.shape[axis]-1)
    if start == end:
        raise ValueError('Interpolation requires two distinct endpoint slices')
    start, end = sorted((start, end))
    label_id = _integer(label_id, 'label_id', 1, int(np.iinfo(labels.dtype).max))
    spacing = np.asarray(spacing, dtype=float)
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError('spacing must contain three finite positive XYZ values')
    masks = [labels[plane_selection(plane, index)] == label_id for index in (start, end)]
    if not all(mask.any() for mask in masks):
        raise ValueError('Both endpoint slices must contain the requested label ID')
    result = labels.copy()
    if end-start == 1:
        return result
    sampling = np.delete(spacing[::-1], axis)
    distances = []
    for mask in masks:
        padded = np.pad(mask, 1, constant_values=False)
        signed = (ndi.distance_transform_edt(padded, sampling=sampling)
                  - ndi.distance_transform_edt(~padded, sampling=sampling))
        distances.append(signed[1:-1, 1:-1])
    for index in range(start+1, end):
        fraction = (index-start)/(end-start)
        mask = ((1-fraction)*distances[0] + fraction*distances[1]) > 0
        target = result[plane_selection(plane, index)]
        if protect:
            mask &= (target == 0) | (target == label_id)
        target[target == label_id] = 0
        target[mask] = label_id
    return result
