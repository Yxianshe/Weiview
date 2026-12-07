"""Qt-free, owned channel-display snapshots and deterministic sampling.

Channel identity is its sequence index. No source metadata, camera state,
renderer, or mutable input container is adopted by this module.
"""
from bisect import bisect_right
from collections.abc import Mapping
import math
from numbers import Integral, Real


_FIELDS = ('low', 'high', 'gamma', 'opacity', 'color', 'visible')


def _finite_real(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f'{name} must be a finite real number')
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f'{name} must be a finite real number') from exc
    if not math.isfinite(number):
        raise ValueError(f'{name} must be a finite real number')
    return number


def _items(value, name):
    if isinstance(value, (str, bytes, Mapping)):
        raise ValueError(f'{name} must be a sequence')
    try:
        return list(value)
    except TypeError as exc:
        raise ValueError(f'{name} must be a sequence') from exc


def normalize_channels(channels, *, count=None):
    """Return fresh six-field dicts with float scalars, RGB lists and bools.

    Extra metadata is ignored. Malformed fields, count mismatches and more
    than four visible channels raise ValueError, without changing inputs.
    """
    source = _items(channels, 'channels')
    if count is not None:
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
            raise ValueError('channel count must be a nonnegative integer')
        if len(source) != count:
            raise ValueError(f'channel count {len(source)} does not match expected count {count}')
    result = []
    for index, channel in enumerate(source):
        prefix = f'channel {index}'
        if not isinstance(channel, Mapping):
            raise ValueError(f'{prefix} must be a mapping')
        for field in _FIELDS:
            if field not in channel:
                raise ValueError(f'{prefix} is missing {field}')
        low = _finite_real(channel['low'], f'{prefix} low')
        high = _finite_real(channel['high'], f'{prefix} high')
        if low >= high:
            raise ValueError(f'{prefix} low must be less than high')
        gamma = _finite_real(channel['gamma'], f'{prefix} gamma')
        if gamma <= 0:
            raise ValueError(f'{prefix} gamma must be positive')
        opacity = _finite_real(channel['opacity'], f'{prefix} opacity')
        if not 0 <= opacity <= 1:
            raise ValueError(f'{prefix} opacity must be in [0, 1]')
        color = _items(channel['color'], f'{prefix} color')
        if len(color) != 3:
            raise ValueError(f'{prefix} color must have three RGB components')
        color = [_finite_real(component, f'{prefix} color') for component in color]
        if any(component < 0 or component > 1 for component in color):
            raise ValueError(f'{prefix} color components must be in [0, 1]')
        visible = channel['visible']
        if type(visible) is not bool:
            raise ValueError(f'{prefix} visible must be an actual bool')
        result.append(dict(low=low, high=high, gamma=gamma, opacity=opacity,
                           color=color, visible=visible))
        if 'volume_transfer' in channel:
            from weiview.rendering.volume_transfer import normalize_profiles
            profiles=normalize_profiles(channel['volume_transfer'])
            if profiles:result[-1]['volume_transfer']=profiles
    if sum(channel['visible'] for channel in result) > 4:
        raise ValueError('at most four channels may be visible')
    return result


def _convex(a, b, q):
    # Avoid b-a overflow; equal values also keep subnormal gamma positive.
    return a if a == b else (1 - q) * a + q * b


class ChannelTimeline:
    """Validate and own display tracks once; samples never revisit original keys."""
    def __init__(self,keyframes,default_channels):
        frames=_items(keyframes,'keyframes')
        if len(frames)<2:raise ValueError('animation requires at least two keyframes')
        baseline=normalize_channels(default_channels);keys=[];self._count=len(baseline)
        for index,frame in enumerate(frames):
            if not isinstance(frame,Mapping):raise ValueError(f'keyframe {index} must be a mapping')
            at=_finite_real(frame.get('at',index/(len(frames)-1)),f'keyframe {index} position')
            if not 0<=at<=1:raise ValueError('keyframe positions must be in [0, 1]')
            snapshot=normalize_channels(frame['channels'] if 'channels' in frame else baseline,count=self._count)
            keys.append((at,snapshot))
        keys.sort(key=lambda item:item[0]);self._times=tuple(at for at,_ in keys)
        if any(a==b for a,b in zip(self._times,self._times[1:])):raise ValueError('keyframe positions must be unique')
        self._keys=tuple(snapshot for _,snapshot in keys)

    def _snapshot(self,index):
        out=[{**channel,'color':list(channel['color'])} for channel in self._keys[index]]
        for channel in out:
            if 'volume_transfer' in channel:
                channel['volume_transfer']={mode:dict(profile) for mode,profile in channel['volume_transfer'].items()}
        return out

    def at(self,position,*,smooth=False):
        position=_finite_real(position,'animation position');times=self._times
        if position<=times[0]:return self._snapshot(0)
        if position>=times[-1]:return self._snapshot(-1)
        right=bisect_right(times,position);left=right-1
        if position==times[left]:return self._snapshot(left)
        fraction=(position-times[left])/(times[right]-times[left]);q=fraction*fraction*(3-2*fraction) if smooth else fraction
        result=[]
        for a,b in zip(self._keys[left],self._keys[right]):
            channel={field:_convex(a[field],b[field],q) for field in ('low','high','gamma','opacity')}
            channel['color']=[_convex(x,y,q) for x,y in zip(a['color'],b['color'])];channel['visible']=a['visible'];result.append(channel)
            if 'volume_transfer' in a or 'volume_transfer' in b:
                from weiview.rendering.volume_transfer import interpolate_profiles
                profiles=interpolate_profiles(a.get('volume_transfer',{}),b.get('volume_transfer',{}),q)
                if profiles:channel['volume_transfer']=profiles
        return normalize_channels(result,count=self._count)


def channels_at(keyframes,position,default_channels,*,smooth=False):
    """Stateless compatibility sampler; repeated sampling should reuse a track."""
    return ChannelTimeline(keyframes,default_channels).at(position,smooth=smooth)
