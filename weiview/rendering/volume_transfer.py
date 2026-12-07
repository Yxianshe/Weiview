"""Mode-specific display opacity; no image, GUI or renderer ownership.

Profiles operate on 0..255 levels AFTER the common color window and gamma.
Absent profiles retain the original 32-node ramp exactly.
"""
from collections.abc import Mapping
from copy import deepcopy
from math import isfinite
from numbers import Real,Integral
import numpy as np

TRANSFER_MODES=('blend','shaded','shadow')


def _number(value,name,low,high):
    if isinstance(value,bool) or not isinstance(value,Real):raise ValueError(f'{name}必须是有限数值。')
    try:value=float(value)
    except (OverflowError,ValueError) as exc:raise ValueError(f'{name}必须是有限数值。') from exc
    if not isfinite(value) or not low<=value<=high:raise ValueError(f'{name}必须在{low:g}–{high:g}之间。')
    return value


def default_profile(opacity=.65):
    return dict(shape='step',low=0.,high=255.,peak=127.5,opacity=_number(opacity,'不透明度',0,1))


def normalize_profile(profile,mode):
    if mode not in TRANSFER_MODES:raise ValueError('此模式不支持体不透明度曲线。')
    if profile is None:return None
    if not isinstance(profile,Mapping):raise ValueError('体不透明度曲线必须为参数表。')
    if set(profile)-{'shape','low','high','peak','opacity'}:raise ValueError('未知体不透明度参数。')
    shape=profile.get('shape','step')
    if shape not in ('step','peak') or shape=='peak' and mode!='blend':raise ValueError('Peak曲线仅适用于Blend。')
    out=dict(shape=shape)
    for name,default in (('low',0.),('high',255.),('peak',127.5),('opacity',1.)):
        out[name]=_number(profile.get(name,default),name,0,1 if name=='opacity' else 255)
    if out['low']>=out['high']:raise ValueError('曲线下限必须小于上限。')
    if shape=='peak' and not out['low']<out['peak']<out['high']:raise ValueError('峰值位置必须在上下限之间。')
    return out


def normalize_profiles(bundle):
    if not isinstance(bundle,Mapping):raise ValueError('体不透明度模式必须为参数表。')
    if set(bundle)-set(TRANSFER_MODES):raise ValueError('未知体不透明度模式。')
    return {mode:value for mode in TRANSFER_MODES if mode in bundle
            and (value:=normalize_profile(bundle[mode],mode)) is not None}


def profile_for(channel,mode):
    profiles=normalize_profiles(channel.get('volume_transfer',{}))
    return profiles.get(mode)


def with_profile(channel,mode,profile):
    value=normalize_profile(profile,mode);profiles=normalize_profiles(channel.get('volume_transfer',{}))
    if value is None:profiles.pop(mode,None)
    else:profiles[mode]=value
    out=deepcopy(channel)
    if profiles:out['volume_transfer']=profiles
    else:out.pop('volume_transfer',None)
    return out


def effective_opacity(channel,mode):
    profile=profile_for(channel,mode)
    return profile['opacity'] if profile else channel.get('opacity',.65)


def with_opacity(channel,mode,value):
    value=_number(value,'不透明度',0,1);profile=profile_for(channel,mode)
    if profile is not None:return with_profile(channel,mode,{**profile,'opacity':value})
    out=deepcopy(channel);out['opacity']=value;return out


def profile_key(profile):
    return None if profile is None else tuple(profile[name] for name in ('shape','low','high','peak','opacity'))


def _alpha(profile,q):
    low,high=profile['low']/255.,profile['high']/255.
    value=(q-low)/(high-low)
    if profile['shape']=='peak':
        peak=profile['peak']/255.
        value=np.minimum((q-low)/(peak-low),(high-q)/(high-peak))
    return np.clip(value,0.,1.)*profile['opacity']


def opacity_values(profile,levels):
    profile=normalize_profile(profile,'blend')
    if profile is None:raise ValueError('请提供体不透明度曲线。')
    return _alpha(profile,np.asarray(levels,dtype=float)/255.)


def opacity_nodes(lo,hi,gamma,base_opacity,profile=None):
    # The caller retains the established display-window/gamma validation.
    nodes={}
    for p in np.linspace(0,1,32):
        q=float(p**(1/gamma))
        nodes[lo+p*(hi-lo)]=base_opacity*q if profile is None else float(_alpha(profile,q))
    if profile is not None:
        knots=[(profile['low'],0.),(profile['high'],profile['opacity'] if profile['shape']=='step' else 0.)]
        if profile['shape']=='peak':knots.append((profile['peak'],profile['opacity']))
        for level,alpha in knots:nodes[lo+(level/255.)**gamma*(hi-lo)]=alpha
    return sorted(nodes.items())


def interpolate_profiles(left,right,q):
    left=normalize_profiles(left);right=normalize_profiles(right)
    if q>=1:return right
    if q<=0:return left
    out={}
    for mode,a in left.items():
        b=right.get(mode)
        if b is not None and a['shape']==b['shape']:
            out[mode]={'shape':a['shape'],**{key:a[key] if a[key]==b[key] else (1-q)*a[key]+q*b[key]
                                        for key in ('low','high','peak','opacity')}}
        else:out[mode]=a
    return out


def display_histogram(counts,edges,low,high,gamma,*,bins=256):
    """Rebin cached raw counts by bin midpoint, never by reading source voxels.

    This is an explicit approximation of the sampled distribution. Clipped
    weights accumulate in the first/last display bin; no sample is discarded.
    """
    if isinstance(bins,bool) or not isinstance(bins,Integral) or bins<=0:
        raise ValueError('直方图箱数必须是正整数。')
    try:
        counts=np.asarray(counts,dtype=float);edges=np.asarray(edges,dtype=float)
    except (TypeError,ValueError) as exc:raise ValueError('直方图必须为有限数值数组。') from exc
    if (counts.ndim!=1 or edges.ndim!=1 or len(edges)!=len(counts)+1
            or not np.all(np.isfinite(counts)) or np.any(counts<0)
            or not np.all(np.isfinite(edges)) or np.any(edges[1:]<=edges[:-1])):
        raise ValueError('直方图须为非负计数与严格递增的N+1个边界。')
    low=_number(low,'黑场',-np.inf,np.inf);high=_number(high,'白场',-np.inf,np.inf)
    gamma=_number(gamma,'Gamma',0.,np.inf)
    if high<=low or gamma==0:raise ValueError('白场必须大于黑场，Gamma必须为正数。')
    if not len(counts):return np.zeros(bins,dtype=float)
    centers=edges[:-1]/2.+edges[1:]/2.
    # Scale before subtracting so opposite finite extremes do not overflow.
    scale=max(abs(low),abs(high),1.)
    fraction=np.empty_like(centers)
    fraction[centers<=low]=0.;fraction[centers>=high]=1.
    inside=(centers>low)&(centers<high)
    fraction[inside]=(centers[inside]/scale-low/scale)/(high/scale-low/scale)
    levels=np.clip(fraction,0.,1.)**(1./gamma)
    indices=np.minimum((levels*bins).astype(np.intp),bins-1)
    return np.bincount(indices,weights=counts,minlength=bins)
