"""Bounded, Qt-independent TCZYX translation fusion.

Only outputs have mosaic size. Source conversion, resampling, accumulators and
weights are bounded by one spatial block (+ one source voxel for linear).
See docs/STITCH_FUSION.md for the center support and finite-mask conventions.
"""

import itertools
import math
import os

import numpy as np

__all__ = ['fuse_tiles']


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise InterruptedError('Stitch fusion cancelled; output may be partial')


def _blocks(shape, block_shape):
    for start in itertools.product(*(range(0, n, b) for n, b in zip(shape, block_shape))):
        yield tuple(slice(s, min(s + b, n)) for s, b, n in zip(start, block_shape, shape))


def _mapped_file(array):
    current = array
    while current is not None:
        if isinstance(current, np.memmap) and current.filename is not None:
            return os.path.normcase(os.path.realpath(current.filename))
        current = getattr(current, 'base', None)
    return None


def _validate_output(array, shape, dtype, name, sources):
    if array is None:
        return
    if (not isinstance(array, np.ndarray) or array.shape != shape or array.dtype != dtype
            or not array.flags.writeable):
        raise ValueError(f'{name} must be a writable ndarray of shape {shape}, dtype {dtype}')
    filename = _mapped_file(array)
    for source in sources:
        if np.may_share_memory(array, source) or (filename is not None and filename == _mapped_file(source)):
            raise ValueError(f'{name} must not alias inputs or another output')


def _check_integer_precision(datasets, dtype, block_shape, cancel):
    """Check ALL 64-bit source integers, including unsampled/hidden tiles.

    Range tests precede the reverse cast: uint64.max/int64.max can round to
    2**64/2**63, for which a reverse cast would overflow or wrap.
    """
    for index, dataset in enumerate(datasets):
        source = dataset.data
        if source.dtype.kind not in 'iu' or source.dtype.itemsize != 8:
            continue
        for t, c in np.ndindex(source.shape[:2]):
            for region in _blocks(source.shape[-3:], block_shape):
                _check_cancel(cancel)
                raw = np.asarray(source[(t, c, *region)])
                converted = raw.astype(dtype)
                upper = 2**(64 if source.dtype.kind == 'u' else 63)
                if (np.any(converted >= upper) or
                        not np.array_equal(converted.astype(raw.dtype), raw)):
                    raise ValueError(f'tile {index} T{t} C{c}: 64-bit integer precision is not exact in {dtype}')


def _window(offset, shape, block):
    coordinates, destination, phases = [], [], []
    for off, size, sl in zip(offset, shape, block):
        # Layout canonicalizes offsets from original physical-coordinate
        # roundoff bounds. Use that single convention for support AND mask
        # interpolation; a second epsilon here would extend real fractions.
        integer = math.floor(float(off))
        fraction = float(off) - integer
        lo = max(sl.start, integer + int(fraction > 0))
        # floor(off + size - 1) + 1 == floor(off) + size. Adding size
        # first could round away a distinct, representable fraction.
        hi = min(sl.stop, integer + size)
        if hi <= lo:
            return None
        base = np.arange(lo-integer, hi-integer, dtype=np.intp)
        coordinates.append(np.clip(base.astype(float) - fraction, 0., size - 1))
        phases.append((base, fraction))
        destination.append(slice(lo - sl.start, hi - sl.start))
    return tuple(destination), coordinates, phases


def _resample(source, t, c, phases, interpolation):
    """Read one ROI, retaining the canonical offset's fractional phase.

    Output centers are integer lattice points, so each translation axis has
    a constant interpolation phase. Deriving weights from that phase avoids
    losing a real tiny fraction in ``output_index - offset`` subtraction.
    """
    if interpolation == 'nearest':
        indices = [base - int(fraction > .5) for base, fraction in phases]
        starts = [int(q[0]) for q in indices]
        region = tuple(slice(start, int(q[-1]) + 1) for start, q in zip(starts, indices))
    else:
        lows = [base - int(fraction > 0) for base, fraction in phases]
        highs = [np.minimum(lo + 1, n - 1) for lo, n in zip(lows, source.shape[-3:])]
        starts = [int(q[0]) for q in lows]
        region = tuple(slice(start, int(hi[-1]) + 1) for start, hi in zip(starts, highs))
    raw = np.asarray(source[(t, c, *region)])
    finite = np.isfinite(raw)
    with np.errstate(over='ignore', invalid='ignore'):
        values = raw.astype(np.float64)
    if np.any(finite & ~np.isfinite(values)):
        raise ValueError('finite source values exceed float64 working precision range')
    values[~finite] = 0.
    if interpolation == 'nearest':
        index = np.ix_(*(q - start for q, start in zip(indices, starts)))
        return values[index], finite[index], raw.shape
    shape = tuple(len(base) for base, _ in phases)
    numerator, mass = np.zeros(shape), np.zeros(shape)
    choices = []
    for (_, fraction), lo, hi, start in zip(phases, lows, highs, starts):
        lower_weight, upper_weight = (fraction, 1-fraction) if fraction > 0 else (1., 0.)
        choices.append(((lo - start, lower_weight), (hi - start, upper_weight)))
    for corners in itertools.product(*choices):
        weight = math.prod(corner[1] for corner in corners)
        if weight == 0:
            continue
        index = np.ix_(*(corner[0] for corner in corners))
        numerator += values[index] * weight
        mass += finite[index] * weight
    valid = mass > 0
    np.divide(numerator, mass, out=numerator, where=valid)
    if np.any(valid & ~np.isfinite(numerator)):
        raise ValueError('finite interpolation exceeded float64 working precision range')
    return numerator, valid, raw.shape


def _feather(coordinates, shape):
    axes = [1 + np.minimum(q, n - 1 - q) for q, n in zip(coordinates, shape)]
    return axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]


def fuse_tiles(datasets, positions_xyz, *, blend='feather', interpolation='linear',
               dtype='float64', fill_value=0., output=None, coverage_output=None,
               block_shape=(8, 256, 256), cancel=None, progress=None):
    """Fuse translated datasets, returning output arrays, metadata and report.

    ``output`` is TCZYX float32/float64 and ``coverage_output`` is ZYX uint32.
    Caller-owned buffers are returned by identity; they may be partly written
    on an exception. Cancellation raises InterruptedError, never a result.
    """
    from weiview.preprocessing.stitch_layout import mosaic_geometry, validate_datasets

    _check_cancel(cancel)
    if blend not in ('first', 'max', 'mean', 'feather'):
        raise ValueError('blend must be first, max, mean or feather')
    if interpolation not in ('nearest', 'linear'):
        raise ValueError('interpolation must be nearest or linear')
    dtype = np.dtype(dtype)
    if dtype.kind != 'f' or dtype.itemsize not in (4, 8):
        raise ValueError('output dtype must be float32 or float64')
    if (len(block_shape) != 3 or any(isinstance(n, (bool, np.bool_)) or
            not isinstance(n, (int, np.integer)) or n < 1 for n in block_shape)):
        raise ValueError('block_shape must contain three positive integers (ZYX)')
    block_shape = tuple(int(n) for n in block_shape)
    fill_value = float(fill_value)
    if not np.isfinite(fill_value) or abs(fill_value) > np.finfo(dtype).max:
        raise ValueError('fill_value must be finite and within output dtype range')
    datasets = list(datasets)
    metadata = validate_datasets(datasets)
    geometry = mosaic_geometry([ds.shape[-3:] for ds in datasets], positions_xyz, metadata['spacing'])
    positions = np.array(positions_xyz, dtype=float, copy=True)
    shape = tuple(int(n) for n in geometry['shape_zyx'])
    tc_shape = (int(metadata['n_frames']), int(metadata['n_channels']))
    output_shape = (*tc_shape, *shape)
    sources = [ds.data for ds in datasets]
    if len(sources) > np.iinfo(np.uint32).max:
        raise ValueError('geometric tile count exceeds uint32 coverage range')
    _validate_output(output, output_shape, dtype, 'output', sources)
    _validate_output(coverage_output, shape, np.dtype('uint32'), 'coverage_output',
                     sources + ([] if output is None else [output]))
    _check_integer_precision(datasets, dtype, block_shape, cancel)
    if output is None:
        output = np.empty(output_shape, dtype=dtype)
    if coverage_output is None:
        coverage_output = np.empty(shape, dtype=np.uint32)
    total_blocks = math.prod((n + b - 1) // b for n, b in zip(shape, block_shape))
    valid_counts = np.zeros(tc_shape, dtype=np.int64)
    invalid_tile_samples = np.zeros(tc_shape, dtype=np.int64)
    covered, contribution_count, coverage_max, max_work = 0, 0, 0, 0
    max_source = np.zeros(3, dtype=int)
    for completed, block in enumerate(_blocks(shape, block_shape), 1):
        _check_cancel(cancel)
        work_shape = tuple(sl.stop - sl.start for sl in block)
        max_work = max(max_work, math.prod(work_shape))
        coverage = np.zeros(work_shape, dtype=np.uint32)
        windows = []
        for ds, offset in zip(datasets, geometry['offsets_zyx']):
            window = _window(offset, ds.shape[-3:], block)
            if window is not None:
                destination, coordinates, phases = window
                coverage[destination] += 1
                windows.append((ds, destination, coordinates, phases))
        coverage_output[block] = coverage
        covered += int(np.count_nonzero(coverage))
        contribution_count += int(coverage.sum(dtype=np.uint64))
        coverage_max = max(coverage_max, int(coverage.max()))
        for t, c in np.ndindex(tc_shape):
            _check_cancel(cancel)
            accumulated = np.zeros(work_shape)
            valid_any = np.zeros(work_shape, dtype=bool)
            total_weight = np.zeros(work_shape) if blend in ('mean', 'feather') else None
            for ds, destination, coordinates, phases in windows:
                _check_cancel(cancel)
                sampled, valid, source_shape = _resample(ds.data, t, c, phases, interpolation)
                max_source = np.maximum(max_source, source_shape)
                invalid_tile_samples[t, c] += valid.size - int(np.count_nonzero(valid))
                values = accumulated[destination]
                seen = valid_any[destination]
                if blend == 'first':
                    np.copyto(values, sampled, where=valid & ~seen)
                elif blend == 'max':
                    np.maximum(values, sampled, out=values, where=valid & seen)
                    np.copyto(values, sampled, where=valid & ~seen)
                else:
                    # A convex running mean avoids overflowing a sum of finite
                    # large inputs (e.g. mean([1e308, 1e308])).
                    weight = _feather(coordinates, ds.shape[-3:]) if blend == 'feather' else 1.
                    totals = total_weight[destination]
                    totals += np.where(valid, weight, 0.)
                    fraction = np.zeros(valid.shape)
                    np.divide(weight, totals, out=fraction, where=valid)
                    values *= 1 - fraction
                    values += sampled * fraction
                seen |= valid
            valid_counts[t, c] += int(np.count_nonzero(valid_any))
            accumulated[~valid_any] = fill_value
            if (not np.all(np.isfinite(accumulated)) or
                    np.any(np.abs(accumulated) > np.finfo(dtype).max)):
                raise ValueError('fused finite values exceed output dtype range')
            output[(t, c, *block)] = accumulated
        if progress is not None:
            progress(dict(stage='fusion', phase='fusion', completed_blocks=completed, total_blocks=total_blocks,
                          completed=completed, total=total_blocks))
    _check_cancel(cancel)
    voxel_count = math.prod(shape)
    report = dict(blend=blend, interpolation=interpolation, output_dtype=str(dtype),
                  working_dtype='float64', derived_precision=True,
                  coordinate_convention='canonical offsets_zyx from stitch_layout.mosaic_geometry; no fusion offset or mass cutoff',
                  integer_precision='all 64-bit source integers exactly representable in selected output dtype',
                  coverage_definition='geometric tile count on closed voxel-center support; independent of T/C validity',
                  finite_mask='interpolate finite values and mask with identical weights, then normalize; one tile vote',
                  feather_weight='product over ZYX of (1 + min(local_coordinate, size-1-local_coordinate))',
                  block_shape=list(block_shape), total_blocks=total_blocks,
                  max_work_block_voxels=max_work, max_source_region_zyx=max_source.tolist(),
                  geometrically_covered_voxels=covered, uncovered_voxels=voxel_count-covered,
                  geometric_contribution_count=contribution_count, coverage_max=coverage_max,
                  valid_output_voxels_tc=valid_counts.tolist(),
                  no_valid_output_voxels_tc=(voxel_count-valid_counts).tolist(),
                  invalid_tile_samples_tc=invalid_tile_samples.tolist())
    return dict(data=output, coverage=coverage_output, origin_xyz=geometry['origin_xyz'],
                positions_xyz=positions, spacing=metadata['spacing'], unit=metadata['unit'],
                channel_names=list(metadata['channel_names']), report=report)
