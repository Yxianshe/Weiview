"""CPU-only image processing of one real ZYX volume; no host or IO state.

XYZ sigma/radius may be voxel or image units. Filters use reflect boundaries;
Gaussian PSF RL is an explicit model, not measured-PSF or vendor equivalence.
"""
from collections.abc import Mapping
import math
from numbers import Real

import numpy as np
from scipy import ndimage as ndi

from weiview.preprocessing.mask_channel_core import lossless_cast

__all__ = ['normalize_parameters', 'sigma_zyx', 'process_volume']

_DEFAULTS = dict(method='gaussian', sigma_xyz=(1., 1., 1.), sigma_units='voxel',
                 iterations=10, channels='current', frames='current', use_roi=False)
_METHODS = ('gaussian', 'median', 'background', 'normalize', 'deconvolution')


def _number(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f'{name} must be a finite real number, not boolean')
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f'{name} must be finite') from exc
    if not math.isfinite(number):
        raise ValueError(f'{name} must be finite')
    return number


def _triple(values, name, *, positive=False):
    try:
        values = list(values)
    except TypeError as exc:
        raise ValueError(f'{name} must contain three XYZ values') from exc
    if len(values) != 3:
        raise ValueError(f'{name} must contain three XYZ values')
    result = [_number(value, name) for value in values]
    if any(value <= 0 if positive else value < 0 for value in result):
        raise ValueError(f'{name} must be finite and {"positive" if positive else "nonnegative"}')
    return result


def normalize_parameters(options):
    """Return exactly seven canonical JSON-safe settings, with a fresh XYZ list.

    Integral numeric iteration values are accepted; boolean numbers are not.
    Disabled UI draft fields still validate and retain their values here.
    """
    if not isinstance(options, Mapping):
        raise ValueError('options must be a mapping')
    unknown = set(options) - _DEFAULTS.keys()
    if unknown:
        raise ValueError(f'Unsupported parameter keys: {list(unknown)!r}')
    p = dict(_DEFAULTS, **options)
    for key, choices in [('method', _METHODS), ('sigma_units', ('voxel', 'physical')),
                         ('channels', ('current', 'all')), ('frames', ('current', 'all'))]:
        if not isinstance(p[key], str) or p[key] not in choices:
            raise ValueError(f'{key} must be one of {choices}')
        p[key] = str(p[key])
    p['sigma_xyz'] = _triple(p['sigma_xyz'], 'sigma_xyz')
    iterations = p['iterations']
    if isinstance(iterations, (bool, np.bool_)) or not isinstance(iterations, Real):
        raise ValueError('iterations must be a nonnegative integer')
    try:
        integer = int(iterations)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError('iterations must be a nonnegative integer') from exc
    if integer < 0 or iterations != integer:
        raise ValueError('iterations must be a nonnegative integer')
    p['iterations'] = integer
    if not isinstance(p['use_roi'], (bool, np.bool_)):
        raise ValueError('use_roi must be boolean')
    p['use_roi'] = bool(p['use_roi'])
    return p


def sigma_zyx(parameters, spacing):
    """Validate positive XYZ spacing in both modes, calibrate, then reverse."""
    p = normalize_parameters(parameters)
    spacing = _triple(spacing, 'spacing', positive=True)
    sigma = p['sigma_xyz']
    if p['sigma_units'] == 'physical':
        sigma = [value / step for value, step in zip(sigma, spacing)]
        if not all(math.isfinite(value) for value in sigma):
            raise ValueError('calibrated sigma must be finite (spacing division overflow)')
    return tuple(sigma[::-1])


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise InterruptedError('Image processing cancelled')


def _gaussian(source, sigma, output, cancel):
    _check_cancel(cancel)
    ndi.gaussian_filter(source, sigma, output=output, mode='reflect', truncate=4.)
    _check_cancel(cancel)


def _normalize(data, valid):
    values = data[valid]
    if not values.size:
        data.fill(0)
        return
    low, high = float(values.min()), float(values.max())
    if low == high:
        data.fill(0)
        return
    # Avoid high-low overflow while preserving ordinary finite-range behavior.
    if low < 0 < high and high > np.finfo(float).max + low:
        scale = max(abs(low), high)
        data /= scale
        low, high = low / scale, high / scale
    # Invalid zeros must not participate in arithmetic outside the finite range.
    data[~valid] = low
    data -= low
    data /= high - low
    data[~valid] = 0


def _richardson_lucy(data, sigma, iterations, cancel):
    np.maximum(data, 0, out=data)
    scale = float(data.max())
    if not scale or not any(sigma) or not iterations:
        return data, 0
    # Preserve the old floating-point order for ordinary intensities. Only
    # extreme values need max scaling to keep mean/epsilon representable.
    limits=np.finfo(float)
    ordinary=limits.tiny <= scale <= limits.max/max(data.size,1)/4
    intensity_scale=1. if ordinary else scale
    if not ordinary:data /= intensity_scale
    estimate = np.full_like(data, data.mean())
    prediction_ratio = np.empty_like(data)
    correction = np.empty_like(data)
    epsilon = limits.eps * (scale if ordinary else 1.)
    completed = 0
    for _ in range(iterations):
        _check_cancel(cancel)
        _gaussian(estimate, sigma, prediction_ratio, cancel)
        np.maximum(prediction_ratio, epsilon, out=prediction_ratio)
        np.divide(data, prediction_ratio, out=prediction_ratio)
        _gaussian(prediction_ratio, sigma, correction, cancel)
        np.multiply(estimate, correction, out=estimate)
        completed += 1
        _check_cancel(cancel)
    if not ordinary:estimate *= intensity_scale
    return estimate, completed


def process_volume(volume, parameters, *, spacing=(1, 1, 1), cancel=None):
    """Return owned float64 data, canonical parameters and output/input counts.

    Nonfinite samples become zero; normalization excludes them from min/max.
    RL additionally clips negative observations to zero. Empty ZYX is valid.
    Reject inexact input conversion and finite arithmetic overflow. Cancellation
    brackets native calls but cannot interrupt an individual SciPy call.
    """
    _check_cancel(cancel)
    p = normalize_parameters(parameters)
    sigma = sigma_zyx(p, spacing)
    source = np.asarray(volume)
    if source.ndim != 3 or source.dtype.kind not in 'buif':
        raise ValueError('volume must be a real numeric or boolean ZYX array')
    data = lossless_cast(source, np.float64, cancel=cancel)
    valid = np.isfinite(data)
    nonfinite_input = int(data.size - np.count_nonzero(valid))
    negative_input = int(np.count_nonzero(valid & (data < 0)))
    data[~valid] = 0
    completed = 0
    method = p['method']
    try:
        with np.errstate(over='raise', invalid='raise', divide='raise', under='ignore'):
            if data.size:
                if method == 'normalize':
                    _normalize(data, valid)
                elif method == 'median':
                    size = tuple(2 * math.ceil(value) + 1 for value in sigma)
                    _check_cancel(cancel)
                    ndi.median_filter(data, size=size, output=data, mode='reflect')
                    _check_cancel(cancel)
                elif method == 'gaussian':
                    _gaussian(data, sigma, data, cancel)
                elif method == 'background':
                    blurred = np.empty_like(data)
                    _gaussian(data, sigma, blurred, cancel)
                    np.subtract(data, blurred, out=data)
                    np.maximum(data, 0, out=data)
                else:
                    data, completed = _richardson_lucy(data, sigma, p['iterations'], cancel)
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError('Image processing arithmetic overflow: result must be finite') from exc
    _check_cancel(cancel)
    output_valid = np.isfinite(data)
    invalid_pixels = int(data.size - np.count_nonzero(output_valid))
    if invalid_pixels:
        raise ValueError('Image processing arithmetic overflow: result must be finite')
    summary = dict(nonfinite_input=nonfinite_input, negative_input=negative_input,
                   valid_pixels=int(data.size), invalid_pixels=0,
                   negative_pixels=int(np.count_nonzero(data < 0)),
                   iterations_completed=completed, sigma_zyx=list(sigma))
    return dict(data=data, parameters=p, summary=summary)
