"""XY exclusions on an inclusive range of source Z layers, stored as polygons."""

from numbers import Integral

import numpy as np
from skimage.draw import polygon


def normalize_regions(regions, n_z):
    if not isinstance(regions, (tuple, list)):
        raise ValueError('区域遮罩需要轮廓列表。')
    result = []
    for region in regions:
        try:
            frame, start, stop, vertices = region
            points = np.asarray(vertices, dtype=float)
        except (TypeError, ValueError) as error:
            raise ValueError('无法读取区域遮罩的轮廓或切片范围。') from error
        if (any(isinstance(value, bool) or not isinstance(value, Integral)
                for value in (frame, start, stop))
                or frame < 0 or not 0 <= start < stop <= n_z):
            raise ValueError('区域遮罩的切片范围无效。')
        if (points.ndim != 2 or points.shape[1] != 2 or not 3 <= len(points) <= 8192
                or not np.isfinite(points).all()):
            raise ValueError('请绘制包含至少三个顶点的闭合轮廓。')
        result.append((int(frame), int(start), int(stop), tuple(map(tuple, points.tolist()))))
    return tuple(result)


def rasterize_region(vertices, shape):
    points = np.asarray(vertices, dtype=float)
    rows, columns = polygon(points[:, 1], points[:, 0], shape=shape)
    mask = np.zeros(shape, dtype=bool)
    mask[rows, columns] = True
    return mask


class ScalarExclusion:
    """Keep one XY raster per active region, shared by every covered Z layer."""

    def __init__(self, shape, regions, frame):
        self.planes = tuple((start, stop, rasterize_region(vertices, shape[1:]))
                            for time, start, stop, vertices in regions if time == frame)

    def exclude(self, valid, z, region=...):
        for start, stop, mask in self.planes:
            if start <= z < stop:
                valid[mask[region]] = False

    def clear_volume(self, rgba, first, step):
        stop = first + len(rgba)
        for start, end, mask in self.planes:
            lo, hi = max(start, first), min(end, stop)
            if lo < hi:
                rgba[lo - first:hi - first, mask[::step, ::step]] = 0

    def clear_slice(self, rgba, plane, index):
        for start, stop, mask in self.planes:
            if plane == 'XY':
                if start <= index < stop:
                    rgba[mask] = 0
            elif plane == 'XZ':
                rgba[start:stop, mask[index, :]] = 0
            else:
                rgba[start:stop, mask[:, index]] = 0
