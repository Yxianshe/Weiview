"""OME frame timing only; stdlib parsing and metadata-only TCZYX export."""
from math import isfinite

from weiview.time.time_axis import validate_time_axis


_SECONDS = {
    's': 1., 'second': 1., 'seconds': 1.,
    'ms': 1e-3, 'millisecond': 1e-3, 'milliseconds': 1e-3,
    'µs': 1e-6, 'μs': 1e-6, 'us': 1e-6,
    'microsecond': 1e-6, 'microseconds': 1e-6,
    'ns': 1e-9, 'nanosecond': 1e-9, 'nanoseconds': 1e-9,
    'min': 60., 'minute': 60., 'minutes': 60.,
    'h': 3600., 'hour': 3600., 'hours': 3600.,
    'd': 86400., 'day': 86400., 'days': 86400.,
}


def _seconds(element, name):
    unit = element.get(name + 'Unit', 's')
    if unit not in _SECONDS:
        raise ValueError(f'OME {name} uses incompatible time unit {unit!r}')
    try:
        value = float(element.get(name)) * _SECONDS[unit]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'OME {name} must contain finite seconds') from exc
    if not isfinite(value):
        raise ValueError(f'OME {name} must contain finite seconds')
    return value


def _index(value, name, limit=None):
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'OME {name} must be an integer') from exc
    if number < 0 or (limit is not None and number >= limit):
        raise ValueError(f'OME {name} is outside the declared dimensions')
    return number


def read_ome_time(image_element) -> dict:
    """Read one Image Element, using explicit Z=0/C=0 frame representatives.

    Incomplete representatives require a declared TimeIncrement consistent
    with every available representative at T * increment. Otherwise time
    stays unknown. AcquisitionDate is preserved verbatim in either case.
    """
    origin = image_element.findtext('{*}AcquisitionDate', default='')
    pixels = image_element.find('{*}Pixels')
    if pixels is None:
        times, origin = validate_time_axis(None, origin, 0)
        return dict(frame_times=times, time_origin=origin)

    sizes = {}
    for axis in 'TCZ':
        name = 'Size' + axis
        sizes[axis] = _index(pixels.get(name), name)
        if sizes[axis] == 0:
            raise ValueError(f'OME {name} must be positive')

    increment = None
    if 'TimeIncrement' in pixels.attrib:
        increment = _seconds(pixels, 'TimeIncrement')
        if increment < 0:
            raise ValueError('OME TimeIncrement must be nonnegative')

    representatives = {}
    seen = {}
    for plane in pixels.findall('{*}Plane'):
        indices = tuple(
            _index(plane.get('The' + axis), 'The' + axis, sizes[axis])
            if 'The' + axis in plane.attrib else None
            for axis in 'TCZ'
        )
        if 'DeltaT' not in plane.attrib:
            continue
        value = _seconds(plane, 'DeltaT')
        # Missing coordinates are not implied to be zero.
        if None in indices:
            continue
        if indices in seen and seen[indices] != value:
            raise ValueError('OME conflicting duplicate Plane DeltaT for the same TCZ')
        seen[indices] = value
        t, c, z = indices
        if c == 0 and z == 0:
            representatives[t] = value

    count = sizes['T']
    available = tuple(representatives[t] for t in sorted(representatives))
    validate_time_axis(available, origin, len(available))
    times = None
    if len(representatives) == count:
        times = tuple(representatives[t] for t in range(count))
    elif increment is not None:
        declared = tuple(t * increment for t in range(count))
        declared, _ = validate_time_axis(declared, origin, count)
        if all(declared[t] == value for t, value in representatives.items()):
            times = declared

    times, origin = validate_time_axis(times, origin, count)
    return dict(frame_times=times, time_origin=origin)


def write_ome_time(dataset) -> dict:
    """Build tifffile timing metadata for canonical TCZYX, without pixel access.

    Each C/Z plane receives its frame's representative time in seconds;
    this does not assert equal acquisition times of the original planes.
    """
    times, origin = validate_time_axis(
        dataset.frame_times, dataset.time_origin, dataset.n_frames)
    metadata = {}
    if origin:
        metadata['AcquisitionDate'] = origin
    if times is not None:
        planes_per_frame = dataset.n_channels * dataset.shape[2]
        values = [time for time in times for _ in range(planes_per_frame)]
        metadata['Plane'] = {'DeltaT': values, 'DeltaTUnit': ['s'] * len(values)}
    return metadata
