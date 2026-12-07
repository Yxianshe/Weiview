"""Stitcher geometry and metadata contracts, independent of IO and Qt.

Arrays/shapes use TCZYX/ZYX; spacing and physical positions use XYZ.
Positions, origins and bounds refer to voxel centres, never outer faces.
"""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from weiview.data_io.data import VolumeDataset

__all__ = ["grid_positions", "mosaic_geometry", "validate_datasets"]


def _finite_array(values, name):
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain finite real numbers") from exc
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain finite real numbers")
    array = np.asarray(array, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain finite real numbers")
    return array


def _spacing(values):
    spacing = _finite_array(values, "spacing")
    if spacing.shape != (3,) or np.any(spacing <= 0):
        raise ValueError("spacing must contain three finite positive XYZ values")
    return spacing


def _shapes(values):
    shapes = _finite_array(values, "shapes_zyx")
    if (shapes.ndim != 2 or shapes.shape[0] == 0 or shapes.shape[1] != 3
            or np.any(shapes <= 0) or np.any(shapes != np.floor(shapes))):
        raise ValueError("shapes_zyx must be nonempty Nx3 positive integer ZYX sizes")
    return shapes


def _positive_integer(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive integer")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if result <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return result


def grid_positions(shapes_zyx, spacing, rows, columns, *, pattern="snake_rows",
                   direction="right_down", overlap=(.1, .1)) -> np.ndarray:
    """Return Nx3 float64 physical XYZ positions in input/acquisition order.

    Rows scan X first, columns scan Y first; snake variants reverse alternate
    sweeps. Direction signs apply to X/Y independently. The first tile is zero.
    XY steps are ``size * spacing * (1 - overlap)``; Z stays zero.
    """
    shapes = _shapes(shapes_zyx)
    spacing = _spacing(spacing)
    rows = _positive_integer(rows, "rows")
    columns = _positive_integer(columns, "columns")
    if rows * columns != len(shapes):
        raise ValueError("rows * columns must equal the number of tiles")
    if not np.all(shapes == shapes[0]):
        raise ValueError("a regular grid requires identical XYZ tile sizes")
    if pattern not in ("snake_rows", "snake_columns", "rows", "columns"):
        raise ValueError("pattern must be snake_rows, snake_columns, rows or columns")
    if direction not in ("right_down", "left_down", "right_up", "left_up"):
        raise ValueError("direction must be right_down, left_down, right_up or left_up")
    overlap = _finite_array(overlap, "overlap")
    if overlap.shape != (2,) or np.any(overlap < 0) or np.any(overlap >= 1):
        raise ValueError("overlap must contain two XY fractions in [0, 1)")

    indices = np.arange(len(shapes), dtype=np.int64)
    if pattern in ("snake_rows", "rows"):
        y, x = np.divmod(indices, columns)
        if pattern == "snake_rows":
            x = np.where(y % 2, columns - 1 - x, x)
    else:
        x, y = np.divmod(indices, rows)
        if pattern == "snake_columns":
            y = np.where(x % 2, rows - 1 - y, y)
    signs = (-1 if direction.startswith("left") else 1,
             -1 if direction.endswith("up") else 1)
    result = np.zeros((len(shapes), 3), dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        step = shapes[0, ::-1][:2] * spacing[:2] * (1 - overlap)
        result[:, 0] = x * step[0] * signs[0]
        result[:, 1] = y * step[1] * signs[1]
    if not np.isfinite(result).all():
        raise ValueError("grid physical positions exceed finite float64 geometry")
    return result


def _roundoff_bound(values):
    """Outward-rounded half ULP for a correctly rounded float64 scalar."""
    return np.nextafter(np.spacing(np.abs(values)) * .5, np.inf)


def _canonical_offsets(positions, origin, spacing):
    """Bound input quantisation plus subtraction/division roundoff in pixels.

    For d=fl(p-o), q=fl(d/s), e_x=half_ulp(x), a conservative bound is
      e_q + (e_p + e_o + e_d + (abs(q)+e_q)*e_s) / (s-e_s).
    Each nonnegative arithmetic step rounds outward. Integer snapping also
    requires fl(o + nearest(q)*s) == p: uncertainty alone must not erase a
    distinct, representable fractional physical position.
    """
    up = lambda value: np.nextafter(value, np.inf)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
        delta = positions - origin
        offsets = delta / spacing
        ep, eo = _roundoff_bound(positions), _roundoff_bound(origin)
        ed, eq, es = _roundoff_bound(delta), _roundoff_bound(offsets), _roundoff_bound(spacing)
        lower_spacing = np.nextafter(spacing - es, -np.inf)
        numerator = up(up(ep + eo) + ed)
        numerator = up(numerator + up(up(np.abs(offsets) + eq) * es))
        tolerance = up(eq + up(numerator / lower_spacing))
    if (not np.isfinite(offsets).all() or not np.isfinite(tolerance).all()
            or np.any(lower_spacing <= 0) or np.any(tolerance >= .5)):
        raise ValueError("physical-coordinate precision cannot resolve a half-voxel offset; "
                         "use local physical coordinates before precision is lost")
    nearest = np.rint(offsets)
    with np.errstate(over="ignore", invalid="ignore"):
        reconstructed = origin + nearest * spacing
    canonical = (np.abs(offsets - nearest) <= tolerance) & (reconstructed == positions)
    snapped = canonical & (offsets != nearest)
    return np.where(canonical, nearest, offsets), tolerance, snapped


def mosaic_geometry(shapes_zyx, positions_xyz, spacing) -> dict:
    """Describe a translated mosaic without reading or allocating any voxels.

    ``origin_xyz`` is the minimum first-centre position on each axis.
    ``offsets_zyx`` use common-origin-aware integer normalisation; true
    resolvable fractions remain floats. Shape and physical centre bounds use
    these SAME offsets. ``offset_tolerance_zyx`` gives the derived error bound,
    ``offsets_snapped_zyx`` marks values changed. Neither is a fusion support
    or finite-mask threshold. Half-voxel-or-worse uncertainty is refused.
    """
    shapes = _shapes(shapes_zyx)
    spacing = _spacing(spacing)
    positions = _finite_array(positions_xyz, "positions_xyz")
    if positions.shape != (len(shapes), 3):
        raise ValueError("positions_xyz must contain one XYZ position per tile (Nx3)")
    origin = positions.min(axis=0)
    offsets_xyz, tolerance, snapped = _canonical_offsets(positions, origin, spacing)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        last_xyz = np.max(offsets_xyz + (shapes[:, ::-1] - 1), axis=0)
        bounds = np.stack((origin, origin + last_xyz * spacing))
    if not (np.isfinite(offsets_xyz).all() and np.isfinite(last_xyz).all()
            and np.isfinite(bounds).all()):
        raise ValueError("mosaic exceeds finite float64 geometry")
    # ceil(off + integer_size - 1) + 1 == ceil(off) + integer_size.
    # Evaluate in this order so adding a large size cannot erase a small
    # genuine fractional offset and silently shrink the canvas.
    shape = tuple(max(int(np.ceil(off)) + int(size)
                      for off, size in zip(offsets_xyz[:, axis], shapes[:, 2 - axis]))
                  for axis in (2, 1, 0))
    return dict(origin_xyz=origin.copy(), shape_zyx=shape,
                offsets_zyx=offsets_xyz[:, ::-1].copy(), bounds_xyz=bounds,
                offset_tolerance_zyx=tolerance[:, ::-1].copy(),
                offsets_snapped_zyx=snapped[:, ::-1].copy())


# These are spelling aliases only. Different physical scales are never converted.
_UNIT_ALIASES = {"px": "px", "pixel": "px", "pixels": "px",
                 "um": "um", "µm": "um", "μm": "um",
                 "micron": "um", "microns": "um"}
for _symbol, _root in (("um", "micro"), ("nm", "nano"), ("mm", "milli"),
                       ("cm", "centi"), ("m", ""), ("pm", "pico")):
    _UNIT_ALIASES[_symbol] = _symbol
    for _suffix in ("meter", "meters", "metre", "metres"):
        _UNIT_ALIASES[_root + _suffix] = _symbol


def _unit_key(unit):
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("unit must be a nonempty string")
    text = unit.strip()
    return _UNIT_ALIASES.get(text, text)


def _channel_names(values, n_channels):
    if isinstance(values, str):
        raise ValueError("channel_names must be a list of complete unique names or empty")
    try:
        names = list(values)
    except TypeError as exc:
        raise ValueError("channel_names must be a list of names or empty") from exc
    if not names:
        return []
    if (len(names) != n_channels
            or any(not isinstance(name, str) or not name.strip() for name in names)
            or len(set(names)) != len(names)):
        raise ValueError("channel_names must contain one nonempty unique name per channel")
    return names


def validate_datasets(datasets: list[VolumeDataset]) -> dict:
    """Validate metadata for already aligned TCZYX datasets; change no inputs.

    T/C counts and spacing must match exactly. Unit spellings may be synonymous,
    but no numeric unit conversion is done. Named channels must be complete,
    unique and already in the first tile's order. All-unnamed datasets keep
    their stored channel indices; a mixture of named/unnamed tiles is refused.
    Pixel intensities are never accessed (NaN handling belongs to fusion).
    """
    if len(datasets) == 0:
        raise ValueError("datasets must contain at least one tile")
    reference = None
    reference_unit = None
    for index, dataset in enumerate(datasets):
        shape = _finite_array(dataset.shape, f"tile {index} shape")
        if (shape.shape != (5,) or np.any(shape <= 0)
                or np.any(shape != np.floor(shape))):
            raise ValueError(f"tile {index} must have a nonempty TCZYX shape")
        spacing = tuple(_spacing(dataset.spacing))
        unit = _unit_key(dataset.unit)
        n_frames, n_channels = int(shape[0]), int(shape[1])
        names = _channel_names(dataset.channel_names, n_channels)
        if index and (getattr(dataset,'frame_times',None),getattr(dataset,'time_origin',''))!=(getattr(datasets[0],'frame_times',None),getattr(datasets[0],'time_origin','')):
            raise ValueError(f'tile {index} time axes must match the first tile')
        if reference is None:
            reference = dict(spacing=spacing, unit=dataset.unit, channel_names=names,
                             n_frames=n_frames, n_channels=n_channels)
            reference_unit = unit
            continue
        if (n_frames, n_channels) != (reference["n_frames"], reference["n_channels"]):
            raise ValueError(f"tile {index} T/C counts must match the first tile")
        if spacing != reference["spacing"]:
            raise ValueError(f"tile {index} spacing must match the first tile exactly")
        if unit != reference_unit:
            raise ValueError(f"tile {index} unit must match the first tile; no unit conversion")
        if names != reference["channel_names"]:
            raise ValueError(f"tile {index} channel_names must already match the first tile order")
    return reference
