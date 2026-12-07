"""Owned display-setting snapshots, independent of text content, Qt and geometry."""
from bisect import bisect_right
from collections.abc import Mapping
import math
from weiview.animation.animation_display import _finite_real, _items, _convex
from weiview.scene.scene_text_core import normalize_settings


def normalize_text_keys(keyframes):
    """None denotes an absent old field, not a saved display default."""
    result=[]
    for key in _items(keyframes,'keyframes'):
        if not isinstance(key,Mapping):raise ValueError('关键帧须为映射。')
        result.append(normalize_settings(key['scene_text']) if 'scene_text' in key else None)
    return result


class TextTimeline:
    def __init__(self,keyframes,default_settings):
        baseline=normalize_settings(default_settings);frames=_items(keyframes,'keyframes')
        if len(frames)<2:raise ValueError('文字显示动画至少需要两个关键帧。')
        keys=[]
        for i,(key,settings) in enumerate(zip(frames,normalize_text_keys(frames))):
            at=_finite_real(key.get('at',i/(len(frames)-1)),'keyframe position')
            if not 0<=at<=1:raise ValueError('关键帧位置须在0–1。')
            keys.append((at,dict(baseline if settings is None else settings)))
        keys.sort(key=lambda pair:pair[0]);self._times=tuple(at for at,_ in keys);self._settings=tuple(p for _,p in keys)
        if any(a==b for a,b in zip(self._times,self._times[1:])):raise ValueError('关键帧位置不能重复。')

    def at(self,position,*,smooth=False):
        position=_finite_real(position,'animation position')
        if position<=self._times[0]:return dict(self._settings[0])
        if position>=self._times[-1]:return dict(self._settings[-1])
        right=bisect_right(self._times,position);left=right-1
        result=dict(self._settings[left])
        if position==self._times[left]:return result
        q=(position-self._times[left])/(self._times[right]-self._times[left])
        if smooth:q=q*q*(3-2*q)
        result['font_size']=int(math.floor(_convex(result['font_size'],self._settings[right]['font_size'],q)+.5))
        return result
