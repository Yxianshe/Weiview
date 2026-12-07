"""Metadata planning and exact all-T/C channel edits; no Qt, VTK or IO."""
import math

import numpy as np

from weiview.measurements.calibration_core import can_convert_units, convert_spacing, validate_spacing
from weiview.data_io.data import VolumeDataset
from weiview.preprocessing.mask_channel_core import lossless_cast

__all__ = ['plan_add_channels', 'append_channels', 'delete_channels']


def _check(cancel):
    if cancel is not None and cancel():
        raise InterruptedError('Channel edit cancelled')


def _names(dataset):
    return (list(dataset.channel_names) if dataset.channel_names else
            [f'Channel{c + 1}' for c in range(dataset.shape[1])])


def _check_size(shape, dtype):
    if math.prod(shape) > np.iinfo(np.intp).max // dtype.itemsize:
        raise ValueError('Channel output bytes exceed the platform array limit')


def plan_add_channels(target, source, *, align_by_index=False):
    """Plan all source channels using only metadata, without reading pixels.

    Physical calibration must match after a known unit conversion, unless the
    caller explicitly accepts source voxel indices in the target calibration.
    The dtype is a metadata proposal; append still checks each promoted value.
    """
    if type(align_by_index) is not bool:
        raise ValueError('align_by_index must be a Python boolean')
    target_shape = tuple(int(size) for size in target.shape)
    source_shape = tuple(int(size) for size in source.shape)
    a=getattr(target,'frame_times',None);b=getattr(source,'frame_times',None)
    if a is not None and b is not None and (a!=b or target.time_origin!=source.time_origin):
        raise ValueError('Channel time axes differ; explicit time alignment is required')
    if target_shape[:1] + target_shape[2:] != source_shape[:1] + source_shape[2:]:
        raise ValueError('Target and source TZYX dimensions must match exactly')

    target_spacing = validate_spacing(target.spacing)
    source_spacing = validate_spacing(source.spacing)
    calibration_matches = False
    if can_convert_units(source.unit, target.unit):
        try:
            converted = convert_spacing(source_spacing, source.unit, target.unit)
        except ValueError:
            # Finite input spacing can overflow or underflow a unit conversion.
            # Explicit index alignment also permits this calibration mismatch.
            pass
        else:
            calibration_matches = bool(np.allclose(converted, target_spacing,
                                                   rtol=1e-9, atol=0))
    elif source.unit == target.unit:
        calibration_matches = bool(np.allclose(source_spacing, target_spacing,
                                               rtol=1e-9, atol=0))
    if not calibration_matches and not align_by_index:
        raise ValueError('Channel calibration differs; explicit align_by_index=True is required')

    shape = (target_shape[0], target_shape[1] + source_shape[1]) + target_shape[2:]
    dtype = np.result_type(target.data.dtype, source.data.dtype)
    _check_size(shape, dtype)
    return dict(shape=shape, dtype=str(dtype),
                channel_names=_names(target) + _names(source),
                calibration_overridden=not calibration_matches)


def append_channels(target, source, *, align_by_index=False, cancel=None):
    """Return a complete derived dataset, or raise without changing either input.

    Allocate one full output. Same-dtype volumes copy directly; every other
    volume uses lossless_cast, retaining only its temporary ZYX result.
    """
    plan = plan_add_channels(target, source, align_by_index=align_by_index)
    old_channels = int(target.shape[1])
    summary = dict(plan, noop=False, kept_channels=tuple(range(old_channels)),
                   added_channels=tuple(range(old_channels, plan['shape'][1])))
    dtype = np.dtype(plan['dtype'])
    _check(cancel)
    data = np.empty(plan['shape'], dtype=dtype)
    for t in range(plan['shape'][0]):
        for dataset, offset in ((target, 0), (source, old_channels)):
            for c in range(dataset.shape[1]):
                _check(cancel)
                volume = dataset.volume(t, c)
                _check(cancel)
                if volume.dtype == dtype:
                    data[t, offset + c] = volume
                else:
                    data[t, offset + c] = lossless_cast(volume, dtype, cancel=cancel)
                _check(cancel)
    _check(cancel)
    derived = VolumeDataset(data, spacing=target.spacing, unit=target.unit,
                            channel_names=plan['channel_names'],
                            source=target.source, name=target.name,
                            frame_times=target.frame_times,time_origin=target.time_origin,
                            spatial_provenance=target.spatial_provenance)
    return dict(dataset=derived, summary=summary)


def delete_channels(dataset, remove, *, cancel=None):
    """Delete validated unique channel indices in all frames, preserving dtype.

    Empty selections return the original dataset. All validation precedes pixel
    reads and output allocation; at least one channel must remain.
    """
    count = int(dataset.shape[1])
    try:
        indices = iter(remove)
    except TypeError as exc:
        raise ValueError('remove must be an iterable of unique integer channel indices') from exc
    selected = set()
    for value in indices:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError('Channel indices must be integers, excluding booleans')
        index = int(value)
        if not 0 <= index < count:
            raise ValueError('Channel index is outside the source channel range')
        if index in selected:
            raise ValueError('Duplicate channel indices are not allowed')
        selected.add(index)
    if len(selected) == count:
        raise ValueError('At least one channel must remain')

    removed = tuple(sorted(selected))
    kept = tuple(c for c in range(count) if c not in selected)
    shape = tuple(int(size) for size in dataset.shape)
    shape = (shape[0], len(kept)) + shape[2:]
    dtype = np.dtype(dataset.data.dtype)
    summary = dict(kept_channels=kept, removed_channels=removed,
                   shape=shape, dtype=str(dtype), noop=not removed)
    _check(cancel)
    if not removed:
        return dict(dataset=dataset, summary=summary)
    _check_size(shape, dtype)
    data = np.empty(shape, dtype=dtype)
    for t in range(shape[0]):
        for new_c, old_c in enumerate(kept):
            _check(cancel)
            volume = dataset.volume(t, old_c)
            _check(cancel)
            data[t, new_c] = volume
            _check(cancel)
    _check(cancel)
    names = _names(dataset)
    derived = VolumeDataset(data, spacing=dataset.spacing, unit=dataset.unit,
                            channel_names=[names[c] for c in kept],
                            source=dataset.source, name=dataset.name,
                            frame_times=dataset.frame_times,time_origin=dataset.time_origin,
                            spatial_provenance=dataset.spatial_provenance)
    return dict(dataset=derived, summary=summary)
