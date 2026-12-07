"""Qt-free slice composition and owned all-visible contour source snapshots."""

from collections.abc import Mapping

import numpy as np

from weiview.animation.animation_display import normalize_channels


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise InterruptedError('Display composition cancelled.')


def composite_slice(arrays, states, *, cancel=None):
    """Compose using the original widgets arithmetic, without new validation.

    Existing two-argument callers keep the same defaults and RGB output.
    The optional zero-argument cancellation predicate raises InterruptedError.
    """
    _check_cancel(cancel)
    shape = arrays[0].shape
    rgb = np.zeros((*shape,3), dtype=np.float32)
    for array, state in zip(arrays, states):
        _check_cancel(cancel)
        if not state.get('visible',True):
            continue
        lo, hi = float(state['low']), float(state['high'])
        # Normalize scientific values before reducing precision to RGB. This is
        # a 2D display copy; the underlying image is never modified.
        values = np.nan_to_num(array.astype(np.float64), nan=lo, posinf=hi, neginf=lo,copy=False)
        np.clip(values,lo,hi,out=values)
        width=hi-lo
        if not np.isfinite(width):
            scale=max(abs(lo),abs(hi));values/=scale;lo/=scale;width=hi/scale-lo
        np.subtract(values,lo,out=values)
        np.divide(values,width if width>0 else 1e-12,out=values)
        np.clip(values,0,1,out=values)
        np.power(values,1/max(state.get('gamma',1),0.05),out=values)
        values=values.astype(np.float32)
        rgb += values[...,None]*np.asarray(state['color'],dtype=np.float32)*state.get('opacity',1)
    _check_cancel(cancel)
    return (np.clip(rgb,0,1)*255).astype(np.uint8)


def visible_configuration(states):
    """Return detached visible channel indices and six-field display states.

    Legacy absent gamma/opacity/visible fields default to 1/1/True before
    using the existing validator, including its four-visible-channel limit.
    No array or host is consulted. An empty visible selection is an error.
    """
    normalized = normalize_channels([
        {'gamma': 1., 'opacity': 1., 'visible': True, **state}
        if isinstance(state, Mapping) else state
        for state in states
    ])
    indices = [index for index, state in enumerate(normalized) if state['visible']]
    if not indices:
        raise ValueError('At least one visible channel is required.')
    return dict(channels=indices, display=[normalized[index] for index in indices])


def visible_source(arrays, states, *, cancel=None):
    """Return visible metadata, uint8 RGB, max-RGB intensity and range (0, 255).

    Arrays correspond to all states by index; only visible current 2D planes
    are inspected. Hidden entries may be inaccessible sentinels. Inputs stay
    untouched. Cancellation is checked between channels and output stages.
    """
    states = list(states)
    configuration = visible_configuration(states)
    _check_cancel(cancel)
    if len(arrays) != len(states):
        raise ValueError('Array count must match display state count.')
    planes = []
    shape = None
    for index in configuration['channels']:
        _check_cancel(cancel)
        plane = arrays[index]
        plane_shape = getattr(plane, 'shape', ())
        if len(plane_shape) != 2 or any(size <= 0 for size in plane_shape):
            raise ValueError(f'Visible channel {index} must be a nonempty 2D plane.')
        if shape is not None and plane_shape != shape:
            raise ValueError('Visible channel plane shapes must match.')
        shape = plane_shape
        planes.append(plane)
    rgb = composite_slice(planes, configuration['display'], cancel=cancel)
    _check_cancel(cancel)
    intensity = np.max(rgb, axis=-1)
    _check_cancel(cancel)
    return dict(**configuration, rgb=rgb, intensity=intensity, intensity_range=(0, 255))
