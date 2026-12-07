"""Metadata-only IMS TimeInfo IO; see docs/IMS_TIME.md for compatibility."""
from datetime import datetime
from decimal import Decimal, ROUND_FLOOR, localcontext
import json
from numbers import Integral
import re

from weiview.time.time_axis import validate_time_axis


_VERSION = 'WeiviewTimeAxisVersion'
_TIMES = 'WeiviewFrameTimesSeconds'
_ORIGIN = 'WeiviewTimeOrigin'
_NATIVE = (_VERSION, _TIMES, _ORIGIN)
_STAMP = re.compile(
    r'(?P<whole>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})'
    r'(?:\.(?P<fraction>\d+))?(?P<zone>Z|[+-]\d{2}:\d{2})?'
)


def _count(count):
    if isinstance(count, bool) or not isinstance(count, Integral) or count < 1:
        raise ValueError('IMS frame count must be a positive integer')


def _stamp(text):
    """Return exact ordinal seconds and awareness, without float timestamps.

    datetime validates the calendar and zone only. Its microsecond parser is
    deliberately bypassed for the fractional seconds.
    """
    match = _STAMP.fullmatch(text) if isinstance(text, str) else None
    if match is None:
        raise ValueError('IMS time must be an ISO date and time with seconds')
    try:
        whole = datetime.fromisoformat(match['whole'] + (match['zone'] or ''))
    except ValueError as exc:
        raise ValueError('IMS time has an invalid calendar date or timezone') from exc
    seconds = (whole.toordinal() * 86400 + whole.hour * 3600
               + whole.minute * 60 + whole.second)
    offset = whole.utcoffset()
    if offset is not None:
        seconds -= offset.days * 86400 + offset.seconds
    fraction = Decimal('0.' + match['fraction']) if match['fraction'] else Decimal(0)
    return Decimal(seconds) + fraction, offset is not None


def _axis(times, origin, count):
    times, origin = validate_time_axis(times, origin, count)
    if origin:
        _stamp(origin)
    if times is not None and any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError('IMS frame times must be strictly increasing')
    return times, origin


def _standard_string(seconds):
    # Aware input has already been shifted to UTC by _stamp. The standard
    # string has no timezone suffix; the native origin keeps its original text.
    if not (Decimal(86400) <= seconds
            < Decimal((datetime.max.toordinal() + 1) * 86400)):
        raise ValueError('IMS standard timestamp is outside calendar years 1..9999')
    whole = int(seconds.to_integral_value(rounding=ROUND_FLOOR))
    ordinal, remainder = divmod(whole, 86400)
    date = datetime.fromordinal(ordinal)
    hour, remainder = divmod(remainder, 3600)
    minute, second = divmod(remainder, 60)
    fraction = format(seconds - Decimal(whole), 'f').partition('.')[2].rstrip('0')
    fraction = fraction.ljust(3, '0')
    return (f'{date.year:04d}-{date.month:02d}-{date.day:02d} '
            f'{hour:02d}:{minute:02d}:{second:02d}.{fraction}')


def read_ims_time(attrs, count, decode=str) -> dict:
    """Read /DataSetInfo/TimeInfo attributes, with injectable HDF5 decoding.

    External dates need a complete TimePoint1..count clock; missing dates
    remain unknown. Native values preserve the original float seconds and
    origin. Any available standard dates must agree in relative differences.
    """
    _count(count)

    def text(key):
        value = decode(attrs[key])
        if not isinstance(value, str):
            raise ValueError(f'IMS {key} decoder must return a string')
        return value

    standard = [(i, text(f'TimePoint{i + 1}')) for i in range(count)
                if f'TimePoint{i + 1}' in attrs]
    has_native = any(key in attrs for key in _NATIVE)
    native = {}
    if has_native:
        if not all(key in attrs for key in _NATIVE):
            raise ValueError('IMS Weiview time extension must contain all three fields')
        native = {key: text(key) for key in _NATIVE}
        if native[_VERSION] != '1':
            raise ValueError('Unsupported IMS WeiviewTimeAxisVersion')

    # Enough significant digits for float64's full decimal exponent range and
    # any longer ISO fraction. Do not depend on the caller's Decimal context.
    texts = [value for _, value in standard] + [native.get(_ORIGIN, '')]
    with localcontext() as context:
        context.prec = max(400, max(map(len, texts), default=0) + 32)
        parsed = [(i, *_stamp(value)) for i, value in standard]
        if parsed:
            awareness = parsed[0][2]
            if any(aware != awareness for _, _, aware in parsed):
                raise ValueError('IMS cannot compare aware and naive timepoints')
            if any(a[1] >= b[1] for a, b in zip(parsed, parsed[1:])):
                raise ValueError('IMS standard timepoints must be strictly increasing')

        if has_native:
            try:
                times = json.loads(native[_TIMES])
            except (ValueError, TypeError) as exc:
                raise ValueError('Invalid IMS WeiviewFrameTimesSeconds JSON') from exc
            # JSON null is an explicit unknown axis, never a synthetic clock.
            if times is not None and not isinstance(times, list):
                raise ValueError('IMS native frame times must be a JSON array or null')
            times, origin = _axis(times, native[_ORIGIN], count)
            if parsed:
                if times is None:
                    raise ValueError('IMS standard dates conflict with an unknown native axis')
                first_index, first_stamp, _ = parsed[0]
                first_time = Decimal(str(times[first_index]))
                for index, stamp, _ in parsed[1:]:
                    if stamp - first_stamp != Decimal(str(times[index])) - first_time:
                        raise ValueError('IMS standard dates conflict with native frame times')
        else:
            origin = standard[0][1] if standard and standard[0][0] == 0 else ''
            times = None
            if len(parsed) == count:
                first_stamp = parsed[0][1]
                times = tuple(float(stamp - first_stamp) for _, stamp, _ in parsed)
            times, origin = _axis(times, origin, count)
    return dict(frame_times=times, time_origin=origin)


def write_ims_time(dataset) -> dict:
    """Build string attributes without accessing pixels or writing a file.

    Known seconds always use the Weiview extension for exact float roundtrip.
    Standard dates are emitted only when both seconds and an origin exist.
    """
    count = dataset.n_frames
    _count(count)
    origin = dataset.time_origin
    with localcontext() as context:
        context.prec = max(400, len(origin) + 32 if isinstance(origin, str) else 400)
        times, origin = _axis(dataset.frame_times, origin, count)
        if times is None and not origin:
            return {}
        attrs = {_VERSION: '1',
                 _TIMES: json.dumps(times, allow_nan=False, separators=(',', ':')),
                 _ORIGIN: origin}
        if times is not None and origin:
            baseline, _ = _stamp(origin)
            attrs.update({f'TimePoint{i + 1}': _standard_string(baseline + Decimal(str(time)))
                          for i, time in enumerate(times)})
    return attrs
