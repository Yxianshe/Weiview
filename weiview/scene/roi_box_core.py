"""Pure metadata conversion between inclusive voxel indices and ROI faces."""

from collections.abc import Mapping
from math import floor, isfinite
from numbers import Integral, Real

__all__ = ["validate_bounds", "world_edges", "indices_from_world"]


def _items(value, count, name):
    """Read only a fixed-size metadata sequence, never an arbitrary iterable."""
    if isinstance(value, (str, bytes, Mapping)):
        raise ValueError(f"{name} must contain {count} items")
    try:
        if len(value) != count:
            raise ValueError(f"{name} must contain {count} items")
        return tuple(value[index] for index in range(count))
    except (TypeError, IndexError, KeyError) as exc:
        raise ValueError(f"{name} must contain {count} items") from exc


def _shape_xyz(shape_zyx):
    shape = _items(shape_zyx, 3, "shape_zyx")
    if any(isinstance(size, bool) or not isinstance(size, Integral) or size <= 0
           for size in shape):
        raise ValueError("shape_zyx must contain positive integer dimensions")
    return tuple(int(size) for size in reversed(shape))


def _finite_real(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must contain finite real numbers")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite real numbers") from exc
    if not isfinite(result):
        raise ValueError(f"{name} must contain finite real numbers")
    return result


def _spacing(spacing_xyz):
    spacing = tuple(_finite_real(value, "spacing_xyz")
                    for value in _items(spacing_xyz, 3, "spacing_xyz"))
    if any(value <= 0 for value in spacing):
        raise ValueError("spacing_xyz must be positive")
    return spacing


def validate_bounds(bounds, shape_zyx):
    """Return XYZ integer pairs; reject unordered or out-of-grid bounds."""
    sizes = _shape_xyz(shape_zyx)
    pairs = _items(bounds, 3, "bounds")
    result = []
    for pair, size in zip(pairs, sizes):
        low, high = _items(pair, 2, "bounds pair")
        if any(isinstance(value, bool) or not isinstance(value, Integral)
               for value in (low, high)):
            raise ValueError("bounds must contain integer indices")
        if not 0 <= low <= high < size:
            raise ValueError("bounds must be ordered and within the grid")
        result.append((int(low), int(high)))
    return tuple(result)


def read_regions(records, shape_zyx):
    """按工程当前体积的网格校验所有选区，不裁短或合并重叠范围。"""
    regions = []
    names = set()
    if not isinstance(records, (tuple, list)):
        raise ValueError('工程中的 ROI 列表格式无效。')
    for record in records:
        name, bounds = _items(record, 2, 'ROI')
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError('工程中有空白或重名的 ROI。')
        names.add(name)
        regions.append((name, validate_bounds(bounds, shape_zyx)))
    return tuple(regions)


def world_edges(bounds, shape_zyx, spacing_xyz):
    """Return (xmin, xmax, ymin, ymax, zmin, zmax) at voxel faces."""
    pairs = validate_bounds(bounds, shape_zyx)
    spacing = _spacing(spacing_xyz)
    try:
        edges = tuple(face for (low, high), step in zip(pairs, spacing)
                      for face in ((low - 0.5) * step, (high + 0.5) * step))
    except OverflowError as exc:
        raise ValueError("world edges must be finite") from exc
    if not all(isfinite(face) for face in edges):
        raise ValueError("world edges must be finite")
    return edges


def _nearest_clamped(edge, step, offset, last):
    value = edge / step + offset
    # Saturation is equivalent to rounding then clamping, and handles overflow
    # of the quotient for finite, far-outside faces with tiny spacing.
    if value <= 0:
        return 0
    if value >= last:
        return last
    return min(last, floor(value + 0.5))


def indices_from_world(edges, shape_zyx, spacing_xyz):
    """Snap ordered world faces to nonempty, independently clamped XYZ pairs."""
    sizes = _shape_xyz(shape_zyx)
    spacing = _spacing(spacing_xyz)
    faces = tuple(_finite_real(value, "edges")
                  for value in _items(edges, 6, "edges"))
    if any(faces[index] > faces[index + 1] for index in (0, 2, 4)):
        raise ValueError("world edges must be ordered on each axis")
    result = []
    for axis, (size, step) in enumerate(zip(sizes, spacing)):
        low = _nearest_clamped(faces[2 * axis], step, 0.5, size - 1)
        high = _nearest_clamped(faces[2 * axis + 1], step, -0.5, size - 1)
        result.append((low, max(low, high)))
    return tuple(result)
