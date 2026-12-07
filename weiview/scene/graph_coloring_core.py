"""Shared display categories and palettes; no Qt, VTK, geometry or file IO."""
import math
from numbers import Real
import numpy as np

MODES={'filaments':('uniform','type','branch','diameter'),'tracks':('uniform','track','lineage','type')}
INSTANCE_COLORS=np.array([[56,143,219],[224,136,66],[62,184,141],[155,110,214],[218,110,159],[112,173,65],[78,192,206],[205,173,61]],dtype=np.uint8)
FILAMENT_TYPE_COLORS=np.array([[62,184,141],[224,136,66]],dtype=np.uint8)
FILAMENT_SOMA_COLOR=np.array([116,112,174],dtype=np.uint8)
TRACK_TYPE_COLORS=np.array([[56,143,219],[62,184,141],[224,136,66],[155,110,214]],dtype=np.uint8)


def normalize_graph_mode(value,*,kind=None):
    if kind is not None and kind not in MODES:raise ValueError('图配色仅适用于Filaments或Tracks。')
    allowed=MODES[kind] if kind is not None else tuple(mode for modes in MODES.values() for mode in modes)
    if not isinstance(value,str) or value not in allowed:raise ValueError('不支持的图配色模式。')
    return value


def normalize_base_color(value):
    try:items=tuple(value)
    except TypeError:raise ValueError('图基色须为三个0–1有限数值。') from None
    if len(items)!=3 or any(isinstance(v,(bool,np.bool_)) or not isinstance(v,Real) or not 0<=v<=1 or not math.isfinite(v) for v in items):
        raise ValueError('图基色须为三个0–1有限数值。')
    return tuple(float(v) for v in items)
