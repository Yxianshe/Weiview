"""Optional acquisition-relative seconds and explicit ISO reference origins."""
from datetime import datetime
from math import isfinite
from numbers import Real
from decimal import Decimal,localcontext
import re


def iso_time_seconds(text):
    """Exact ISO reference seconds; keep fractions beyond datetime microseconds."""
    match=re.fullmatch(r'(.+?)(?:[.,](\d+))?(Z|[+-]\d{2}(?::?\d{2})?(?::?\d{2}(?:[.,]\d+)?)?)?',text)
    if match is None:raise ValueError('Invalid ISO time origin')
    base,fraction,zone=match.groups()
    whole=datetime.fromisoformat(base+(zone or ''))
    seconds=Decimal(whole.toordinal()*86400+whole.hour*3600+whole.minute*60+whole.second)
    if fraction:seconds+=Decimal('0.'+fraction)
    else:seconds+=Decimal(whole.microsecond)/1000000
    offset=whole.utcoffset()
    if offset is not None:seconds-=Decimal(offset.days*86400+offset.seconds)+Decimal(offset.microseconds)/1000000
    return seconds,offset is not None


def validate_time_axis(times,origin,count):
    if not isinstance(origin,str):raise ValueError('time_origin must be an ISO8601 string or empty')
    if origin:
        try:datetime.fromisoformat(origin)
        except ValueError as exc:raise ValueError('time_origin must be an ISO8601 date/time') from exc
    if times is None:return None,origin
    try:values=tuple(times)
    except TypeError as exc:raise ValueError('frame_times must be a complete sequence of seconds') from exc
    if len(values)!=count:raise ValueError('frame_times must contain exactly one time per T')
    if any(isinstance(v,bool) or not isinstance(v,Real) for v in values):raise ValueError('frame_times must contain real seconds excluding booleans')
    try:values=tuple(float(v) for v in values)
    except (OverflowError,ValueError) as exc:raise ValueError('frame_times must be finite seconds') from exc
    if not all(isfinite(v) for v in values) or any(a>b for a,b in zip(values,values[1:])):
        raise ValueError('frame_times must be finite and nondecreasing')
    return values,origin


def appended_axis(target,source,small_gap=True):
    if type(small_gap) is not bool:raise ValueError('append_small_gap must be a boolean')
    a,origin=validate_time_axis(target.frame_times,target.time_origin,target.n_frames)
    b,other=validate_time_axis(source.frame_times,source.time_origin,source.n_frames)
    if a is None and b is None:return None,origin
    if a is None or b is None:raise ValueError('Cannot append known and unknown frame times; supply the missing timeline first')
    offset=0.
    if not small_gap:
        if bool(origin)!=bool(other):raise ValueError('Cannot compare missing time origins')
        if origin:
            with localcontext() as context:
                context.prec=max(400,len(origin)+32,len(other)+32)
                a_origin,a_aware=iso_time_seconds(origin);b_origin,b_aware=iso_time_seconds(other)
                if a_aware!=b_aware:raise ValueError('Cannot compare aware and naive time origins')
                offset=float(b_origin-a_origin)
    if small_gap or b[0]+offset<=a[-1]:
        first=a[-1]+1.
        if not first>a[-1]:raise ValueError('One second gap is below timeline float resolution')
        appended=tuple(first+(v-b[0]) for v in b)
    else:appended=tuple(v+offset for v in b)
    return validate_time_axis(a+appended,origin,len(a)+len(b))
