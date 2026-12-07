"""Read-only mask intensity and physical lattice-center distance computations.

No Qt, dataset, cache or IO state belongs here. See docs/MASK_CHANNEL_CORE.md.
"""
from collections.abc import Mapping
import math

import numpy as np
from scipy import ndimage

__all__ = ['normalize_parameters', 'compute_channel', 'lossless_cast']

_CHUNK = 65536
_DEFAULTS = dict(mode='intensity', inside_mode='keep', outside_mode='constant',
                 inside_value=0, outside_value=0, distance_dtype='float32',
                 source_channel=0, frames='object')
_MODES = ('intensity', 'outside_distance', 'inside_distance', 'signed_distance')
_GEOMETRY = ('Euclidean distance between voxel centers; inside includes adjacent '
             'image-exterior lattice centers as background; signed is negative '
             'inside and positive outside (not a voxel-box membrane distance).')


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise InterruptedError('Mask channel computation cancelled')


def _number(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be a finite real number, not boolean')
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        result = float(value)
        if math.isfinite(result) and result == value:
            return result
    raise ValueError(f'{name} must be a finite int/float without precision loss')


def normalize_parameters(parameters):
    """Return a fresh dict with exactly eight canonical, JSON-safe settings."""
    if not isinstance(parameters, Mapping):
        raise ValueError('parameters must be a mapping')
    unknown = set(parameters) - _DEFAULTS.keys()
    if unknown:
        raise ValueError(f'Unsupported parameter keys: {list(unknown)!r}')
    p = dict(_DEFAULTS, **parameters)
    for key, choices in [('mode', _MODES), ('inside_mode', ('keep', 'constant')),
                         ('outside_mode', ('keep', 'constant')),
                         ('distance_dtype', ('float32', 'float64')),
                         ('frames', ('object', 'all'))]:
        if not isinstance(p[key], str) or p[key] not in choices:
            raise ValueError(f'{key} must be one of {choices}')
        p[key] = str(p[key])
    for key in ('inside_value', 'outside_value'):
        p[key] = _number(p[key], key)
    channel = p['source_channel']
    if isinstance(channel, (bool, np.bool_)) or not isinstance(channel, (int, np.integer)) or channel < 0:
        raise ValueError('source_channel must be a nonnegative integer')
    p['source_channel'] = int(channel)
    return p


def _real_dtype(dtype):
    try:
        result = np.dtype(dtype)
    except (TypeError, ValueError) as exc:
        raise ValueError('dtype must be a real integer or floating dtype') from exc
    if result.kind not in 'iuf':
        raise ValueError('dtype must be a real integer or floating dtype')
    return result


def _blocks(array, cancel):
    # Normal volumes need only views; flatiter is the bounded C-order fallback
    # for strided inputs (reshape there could copy the entire source).
    flat = array.reshape(-1) if array.flags.c_contiguous else array.flat
    for start in range(0, array.size, _CHUNK):
        _check_cancel(cancel)
        yield start, min(start + _CHUNK, array.size), flat[start:start + _CHUNK]


def _checked_cast(block, dtype):
    """Exact conversion of one bounded real block; never unsafe float cast-back."""
    if block.dtype == dtype:
        return block.copy()
    source_kind = block.dtype.kind
    target_kind = dtype.kind
    if not block.size:
        return block.astype(dtype)
    if target_kind in 'iu':
        info = np.iinfo(dtype)
        if source_kind in 'biu':
            valid = int(block.min()) >= int(info.min) and int(block.max()) <= int(info.max)
        else:
            # Powers of two are exact floating bounds. int64.max/uint64.max
            # round UP as floats: comparing against those would admit overflow.
            wide = block.astype(np.longdouble)
            lower = 0 if target_kind == 'u' else -(2 ** (info.bits - 1))
            upper = 2 ** (info.bits if target_kind == 'u' else info.bits - 1)
            valid = (np.isfinite(wide).all() and (wide >= lower).all()
                     and (wide < upper).all() and (wide == np.trunc(wide)).all())
        if valid:
            return block.astype(dtype)
    else:
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            converted = block.astype(dtype)
        if source_kind in 'biu':
            # Check rounded floating values BEFORE casting back. In particular,
            # rounded 2**64 and 2**63 must never enter uint64/int64 astype.
            info = np.iinfo(block.dtype) if source_kind != 'b' else np.iinfo(np.uint8)
            wide = converted.astype(np.longdouble)
            lower = 0 if source_kind in 'bu' else -(2 ** (info.bits - 1))
            upper = 2 ** (info.bits if source_kind in 'bu' else info.bits - 1)
            valid = (np.isfinite(wide).all() and (wide >= lower).all() and (wide < upper).all())
            if valid and np.array_equal(converted.astype(block.dtype), block):
                return converted
        else:
            # Both operands promote to a common real float, never to integer.
            equal = (converted == block) | (np.isnan(converted) & np.isnan(block))
            if equal.all():
                return converted
    raise ValueError(f'No lossless exact cast from {block.dtype.name} to {dtype.name}; '
                     'integer range, fractional values or floating precision would be lost')


def lossless_cast(values, dtype, *, cancel=None):
    """Return an owned exact-value copy, checking/cancelling in bounded chunks.

    NaNs compare equal for representation checks, with no payload-bit promise.
    This helper deliberately rejects ordinary inexact float32 distance rounding.
    """
    _check_cancel(cancel)
    values = np.asarray(values)
    if values.dtype.kind not in 'biuf':
        raise ValueError('values must contain real numeric values')
    dtype = _real_dtype(dtype)
    result = np.empty(values.shape, dtype=dtype)
    flat = result.reshape(-1)
    for start, stop, block in _blocks(values, cancel):
        flat[start:stop] = _checked_cast(block, dtype)
    _check_cancel(cancel)
    return result


def _constant(value, dtype):
    """Check Python ints directly, including ints beyond the NumPy int64 range."""
    if dtype.kind in 'iu':
        info = np.iinfo(dtype)
        if isinstance(value, float) and not value.is_integer():
            raise ValueError('fractional fill needs a floating dtype')
        integer = int(value)
        if not int(info.min) <= integer <= int(info.max):
            raise ValueError('fill outside integer dtype range')
        return dtype.type(integer)
    try:
        with np.errstate(over='ignore', under='ignore', invalid='ignore'):
            converted = dtype.type(value)
        if np.isfinite(converted) and ((int(converted) == value) if isinstance(value, int)
                                      else (float(converted) == value)):
            return converted
    except (OverflowError, ValueError):
        pass
    raise ValueError('fill is not exactly representable in floating dtype')


def _selection(labels, ids, cancel):
    requested = None
    if ids is not None:
        try:
            iterator = iter(ids)
        except TypeError as exc:
            raise ValueError('ids must be an iterable of positive exact integers') from exc
        requested = set()
        for index, value in enumerate(iterator):
            if index % _CHUNK == 0:
                _check_cancel(cancel)
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
                    or not 0 < int(value) <= 2**64 - 1):
                raise ValueError('ids must be positive exact integers <= uint64 maximum')
            requested.add(int(value))
    wanted = None if requested is None else np.asarray(sorted(requested), np.uint64)
    mask = np.empty(labels.shape, bool)
    flat = mask.reshape(-1)
    present = set()
    count = 0
    for start, stop, block in _blocks(labels, cancel):
        if block.dtype.kind == 'i' and block.min() < 0:
            raise ValueError('labels must be nonnegative integers or bool')
        # Mixed int64/uint64 sorting promotes to float64 in np.isin. Labels
        # were validated nonnegative, so this bounded uint64 cast is exact.
        chosen = block != 0 if wanted is None else np.isin(block.astype(np.uint64, copy=False), wanted)
        flat[start:stop] = chosen
        count += int(np.count_nonzero(chosen))
        present.update(int(v) for v in np.unique(block[chosen]))
    return mask, count, sorted(present), [] if requested is None else sorted(requested - present)


def _intensity(volume, mask, count, p, cancel):
    mask_flat = mask.reshape(-1)
    candidates = [volume.dtype] + [np.dtype(d) for d in
        ('int8', 'uint8', 'int16', 'uint16', 'int32', 'uint32', 'int64', 'uint64',
         'float16', 'float32', 'float64', np.longdouble)]
    candidates = list(dict.fromkeys(candidates))
    dtype = None
    for candidate in candidates:
        _check_cancel(cancel)
        try:
            constants = {}
            for side, size in [('inside', count), ('outside', volume.size - count)]:
                if size and p[side + '_mode'] == 'constant':
                    constants[side] = _constant(p[side + '_value'], candidate)
            for start, stop, block in _blocks(volume, cancel):
                chosen = mask_flat[start:stop]
                if p['inside_mode'] == p['outside_mode'] == 'keep':
                    _checked_cast(block, candidate)
                else:
                    if p['inside_mode'] == 'keep':
                        _checked_cast(block[chosen], candidate)
                    if p['outside_mode'] == 'keep':
                        _checked_cast(block[~chosen], candidate)
        except ValueError:
            continue
        dtype = candidate
        break
    if dtype is None:
        raise ValueError('No supported homogeneous real dtype can exactly represent retained '
                         'intensities and active fills; lossless integer/fractional preservation is required')
    result = np.empty(volume.shape, dtype)
    flat = result.reshape(-1)
    for start, stop, block in _blocks(volume, cancel):
        chosen = mask_flat[start:stop]
        output = np.empty(stop - start, dtype)
        for side, selected in [('inside', chosen), ('outside', ~chosen)]:
            if p[side + '_mode'] == 'keep':
                output[selected] = _checked_cast(block[selected], dtype)
            elif side in constants:
                output[selected] = constants[side]
        flat[start:stop] = output
    return result


def _exterior(start, stop, shape, sampling):
    zsize, ysize, xsize = shape
    index = np.arange(start, stop, dtype=np.int64)
    z = index // (ysize * xsize)
    y = (index // xsize) % ysize
    x = index % xsize
    with np.errstate(over='ignore'):
        distance = np.minimum((z + 1) * sampling[0], (zsize - z) * sampling[0])
        np.minimum(distance, np.minimum((y + 1) * sampling[1], (ysize - y) * sampling[1]), out=distance)
        np.minimum(distance, np.minimum((x + 1) * sampling[2], (xsize - x) * sampling[2]), out=distance)
    return distance


def _edt(mask, sampling, cancel):
    _check_cancel(cancel)
    with np.errstate(over='ignore', invalid='ignore'):
        distance = ndimage.distance_transform_edt(mask, sampling=sampling, return_indices=False)
    _check_cancel(cancel)
    return distance


def _distance_block(block, dtype):
    if not np.isfinite(block).all():
        raise ValueError('Distance overflow: physical distances must remain finite')
    with np.errstate(over='ignore', under='ignore'):
        result = block.astype(dtype)
    if not np.isfinite(result).all():
        raise ValueError(f'Distance overflow in {dtype.name}; choose float64 or smaller physical units')
    return result


def _distance(mask, count, sampling, p, cancel):
    mode = p['mode']
    dtype = np.dtype(p['distance_dtype'])
    if count == 0 and mode != 'inside_distance':
        raise ValueError('Empty selected foreground: outside/signed distance is undefined')
    result = np.empty(mask.shape, dtype)
    flat = result.reshape(-1)
    full = count == mask.size
    if mode in ('outside_distance', 'signed_distance'):
        if full:
            for start, stop, _ in _blocks(mask, cancel):
                flat[start:stop] = 0
        else:
            distance = _edt(np.logical_not(mask), sampling, cancel)
            for start, stop, block in _blocks(distance, cancel):
                flat[start:stop] = _distance_block(block, dtype)
            del block  # A chunk view must not retain the first full EDT.
            del distance
    if mode in ('inside_distance', 'signed_distance'):
        # No-zero EDT results are never used. Full masks have exterior only.
        distance = _edt(mask, sampling, cancel) if count and not full else None
        distance_flat = None if distance is None else distance.reshape(-1)
        for start, stop, chosen in _blocks(mask, cancel):
            inside = _exterior(start, stop, mask.shape, sampling)
            if distance is not None:
                np.minimum(inside, distance_flat[start:stop], out=inside)
            inside[~chosen] = 0
            if mode == 'signed_distance':
                # Select before precision conversion: unselected exterior values
                # cannot cause spurious float32 overflow in the returned result.
                part = flat[start:stop]
                part[chosen] = -_distance_block(inside[chosen], dtype)
            else:
                part = _distance_block(inside, dtype)
            flat[start:stop] = part
        del distance_flat
        del distance
    return result


def _summary(data, mode, count, selected, missing, cancel):
    low = high = None
    nonfinite = 0
    for _, _, block in _blocks(data, cancel):
        finite = np.isfinite(block)
        nonfinite += block.size - int(np.count_nonzero(finite))
        if finite.any():
            values = block[finite]
            lo, hi = values.min().item(), values.max().item()
            low = lo if low is None else min(low, lo)
            high = hi if high is None else max(high, hi)
    return dict(mode=mode, dtype=data.dtype.name, selected_voxel_count=count,
                selected_ids=selected, missing_ids=missing, finite_min=low,
                finite_max=high, nonfinite_count=nonfinite,
                geometry_definition=_GEOMETRY if mode != 'intensity' else 'Selected label union; independent inside/outside intensity policy.',
                unit_role='source_intensity' if mode == 'intensity' else 'physical_distance')


def compute_channel(volume, labels, spacing, parameters, *, ids=None, cancel=None):
    """Compute one owned ZYX result from immutable inputs and physical XYZ spacing.

    Cancellation cannot interrupt SciPy's compiled EDT, but is checked immediately
    before/after it and at most every 65536 values in Python processing loops.
    """
    _check_cancel(cancel)
    p = normalize_parameters(parameters)
    volume, labels = np.asarray(volume), np.asarray(labels)
    if volume.ndim != 3 or not volume.size or volume.dtype.kind not in 'iuf':
        raise ValueError('volume must be a nonempty real-numeric ZYX array')
    if labels.shape != volume.shape or labels.dtype.kind not in 'biu':
        raise ValueError('labels must be nonnegative integral/bool with matching ZYX shape')
    try:
        xyz = tuple(spacing)
    except TypeError as exc:
        raise ValueError('spacing must contain three positive finite XYZ values') from exc
    if len(xyz) != 3:
        raise ValueError('spacing must contain three positive finite XYZ values')
    xyz = tuple(_number(v, 'spacing') for v in xyz)
    try:
        sampling = tuple(float(v) for v in xyz[::-1])
    except OverflowError as exc:
        raise ValueError('spacing must be positive finite XYZ values') from exc
    if not all(math.isfinite(v) and v > 0 for v in sampling):
        raise ValueError('spacing must be positive finite XYZ values')
    mask, count, selected, missing = _selection(labels, ids, cancel)
    if p['mode'] == 'intensity':
        data = _intensity(volume, mask, count, p, cancel)
    else:
        data = _distance(mask, count, sampling, p, cancel)
    summary = _summary(data, p['mode'], count, selected, missing, cancel)
    _check_cancel(cancel)
    return dict(data=data, parameters=p, summary=summary)
