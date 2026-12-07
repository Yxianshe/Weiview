"""Host-free flat-field arithmetic. See docs/FLATFIELD_CORE.md."""
import math

import numpy as np

from weiview.preprocessing.mask_channel_core import lossless_cast

__all__ = ['prepare_reference', 'correct_volume']

_CHUNK = 65536


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise InterruptedError('Flat-field computation cancelled')


def _blocks(size, cancel):
    for start in range(0, size, _CHUNK):
        _check_cancel(cancel)
        yield start, min(start + _CHUNK, size)


def _zyx(values, name, *, reference=False):
    array = np.asarray(values)
    if reference and array.ndim == 2:
        array = array[np.newaxis]
    if array.ndim != 3 or not array.size or array.dtype.kind not in 'biuf':
        dims = '2D XY or 3D ZYX' if reference else '3D ZYX'
        raise ValueError(f'{name} must be a nonempty real numeric or boolean {dims} array')
    return array


def _finite_scalar(value, name, cancel):
    array = np.asarray(value)
    if array.ndim != 0 or array.dtype.kind not in 'iuf':
        raise ValueError(f'{name} must be a finite real scalar')
    result = float(lossless_cast(array, np.float64, cancel=cancel))
    if not math.isfinite(result):
        raise ValueError(f'{name} must be finite')
    return result


def _reference_shape(first, second):
    if first[1:] != second[1:] or (first[0] != second[0] and 1 not in (first[0], second[0])):
        raise ValueError('Reference XY must match exactly; only singleton Z may broadcast')
    return (max(first[0], second[0]), *first[1:])


def prepare_reference(flat, dark=0.0, *, minimum_reference=0.0, cancel=None):
    """Prepare an owned coefficient snapshot; scalar dark uses a broadcast view.

    Invalid reference pixels have NaN gain. Scale is the stable full-reference
    mean of finite positive flat-dark values strictly above minimum_reference.
    """
    _check_cancel(cancel)
    minimum = _finite_scalar(minimum_reference, 'minimum_reference', cancel)
    if minimum < 0:
        raise ValueError('minimum_reference must be nonnegative')
    flat = _zyx(flat, 'flat', reference=True)
    dark_array = np.asarray(dark)
    if dark_array.ndim == 0:
        dark_copy = np.array(_finite_scalar(dark, 'dark', cancel)).reshape(1, 1, 1)
        shape = flat.shape
    else:
        dark_array = _zyx(dark_array, 'dark', reference=True)
        shape = _reference_shape(flat.shape, dark_array.shape)
        dark_copy = lossless_cast(dark_array, np.float64, cancel=cancel)
    dark_view = np.broadcast_to(dark_copy, shape)
    flat_view = np.broadcast_to(flat, shape)
    gain = np.empty(shape, np.float64)
    gain_flat = gain.reshape(-1)
    count = 0
    maximum = 0.0
    for start, stop in _blocks(gain.size, cancel):
        light = lossless_cast(flat_view.flat[start:stop], np.float64, cancel=cancel)
        black = dark_view.flat[start:stop]
        finite = np.isfinite(light) & np.isfinite(black)
        difference = np.full(stop - start, np.nan)
        with np.errstate(over='ignore', invalid='ignore'):
            np.subtract(light, black, out=difference, where=finite)
        if np.any(finite & ~np.isfinite(difference)):
            raise ValueError('Reference subtraction overflow from finite inputs')
        valid = finite & (difference > minimum)
        difference[~valid] = np.nan
        count += int(np.count_nonzero(valid))
        if valid.any():
            maximum = max(maximum, float(difference[valid].max()))
        gain_flat[start:stop] = difference
    if not count:
        raise ValueError('No finite positive reference pixels above minimum_reference')

    def normalized_sums():
        for start, stop in _blocks(gain.size, cancel):
            block = gain_flat[start:stop]
            yield float(np.sum(block[np.isfinite(block)] / maximum, dtype=np.float64))

    # Dividing by the largest positive denominator prevents sum overflow. The
    # normalized mean is <= 1, so the final multiplication is also bounded.
    scale = maximum * min(1.0, math.fsum(normalized_sums()) / count)
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError('Reference mean is not representable as positive float64')
    for start, stop in _blocks(gain.size, cancel):
        block = gain_flat[start:stop]
        valid = np.isfinite(block)
        with np.errstate(over='ignore', invalid='ignore'):
            np.divide(scale, block, out=block, where=valid)
        if np.any(valid & ~np.isfinite(block)):
            raise ValueError('Reference gain overflow from finite inputs')
    _check_cancel(cancel)
    return dict(gain=gain, dark=dark_view, scale=float(scale),
                valid_reference=count, invalid_reference=int(gain.size - count),
                minimum_reference=minimum)


def _output(out, volume, references):
    if out is None:
        return np.empty(volume.shape, np.float64)
    if (not isinstance(out, np.ndarray) or out.shape != volume.shape
            or out.dtype != np.float64 or not out.flags.writeable):
        raise ValueError('out must be writable float64 with volume ZYX shape')
    if any(np.shares_memory(out, array) for array in (volume, *references)):
        raise ValueError('out must be disjoint from volume and all reference arrays')
    return out


def correct_volume(volume, flat=None, dark=0.0, *, prepared=None,
                   minimum_reference=0.0, out=None, cancel=None):
    """Correct ZYX volume into an owned result or disjoint caller output.

    Prepared coefficients are authoritative: dark/minimum_reference arguments
    are unused in this mode. ROI snapshots may retain full-field metadata.
    Errors/cancellation can partly fill out, but never modify any input.
    """
    _check_cancel(cancel)
    volume = _zyx(volume, 'volume')
    if prepared is not None and flat is not None:
        raise ValueError('Supply flat or prepared, never both')
    references = []
    if prepared is None:
        if flat is None:
            raise ValueError('flat or prepared is required')
        references = [np.asarray(flat), np.asarray(dark)]
        # Reject caller aliases to the original references before preparing
        # copies; those original arrays are still immutable inputs to this call.
        if out is not None:
            _output(out, volume, references)
        prepared = prepare_reference(flat, dark, minimum_reference=minimum_reference,
                                     cancel=cancel)
    try:
        gain = _zyx(prepared['gain'], 'prepared gain')
        black = _zyx(prepared['dark'], 'prepared dark')
        scale = float(prepared['scale'])
    except (KeyError, TypeError) as exc:
        raise ValueError('prepared must contain gain, dark and scale') from exc
    if gain.dtype != np.float64 or black.dtype != np.float64 or not math.isfinite(scale) or scale <= 0:
        raise ValueError('Prepared coefficients must be float64 with finite positive scale')
    shape = _reference_shape(gain.shape, black.shape)
    if shape[1:] != volume.shape[1:] or shape[0] not in (1, volume.shape[0]):
        raise ValueError('Reference XY must match volume; Z must match or be singleton')
    result = _output(out, volume, [*references, gain, black])
    gain_view = np.broadcast_to(gain, volume.shape)
    dark_view = np.broadcast_to(black, volume.shape)
    valid_count = negative_count = 0
    for start, stop in _blocks(volume.size, cancel):
        raw = lossless_cast(volume.flat[start:stop], np.float64, cancel=cancel)
        coefficient = gain_view.flat[start:stop]
        offset = dark_view.flat[start:stop]
        valid = np.isfinite(raw) & np.isfinite(coefficient) & np.isfinite(offset)
        corrected = np.full(stop - start, np.nan)
        with np.errstate(over='ignore', invalid='ignore'):
            np.subtract(raw, offset, out=corrected, where=valid)
            if np.any(valid & ~np.isfinite(corrected)):
                raise ValueError('Correction subtraction overflow from finite inputs')
            np.multiply(corrected, coefficient, out=corrected, where=valid)
        if np.any(valid & ~np.isfinite(corrected)):
            raise ValueError('Correction multiplication overflow from finite inputs')
        result.flat[start:stop] = corrected
        valid_count += int(np.count_nonzero(valid))
        negative_count += int(np.count_nonzero(corrected < 0))
    _check_cancel(cancel)
    return dict(data=result, summary=dict(valid_pixels=valid_count,
                invalid_pixels=int(volume.size - valid_count),
                negative_pixels=negative_count, scale=scale))
