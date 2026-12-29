"""Statistic display colors from borrowed row metadata; no Qt, VTK or image IO."""
from collections.abc import Mapping
import math
from numbers import Integral,Real
import numpy as np
from weiview.app.color_palettes import OBJECT_PALETTES

PALETTES=OBJECT_PALETTES
_DEFAULT=dict(palette='viridis',reverse=False,range_mode='auto',minimum=None,maximum=None)
_PALETTE_TABLES={}


def _number(value):
    if isinstance(value,(bool,np.bool_)) or not isinstance(value,Real):return math.nan
    try:return float(value)
    except (OverflowError,ValueError):return math.nan


def normalize_settings(value=None):
    if value is None:return dict(_DEFAULT)
    if not isinstance(value,Mapping) or set(value)-set(_DEFAULT):raise ValueError('统计色带配置字段无效。')
    p=dict(_DEFAULT,**value)
    if p['palette'] not in PALETTES:raise ValueError('请选择支持的统计色带。')
    if type(p['reverse']) is not bool:raise ValueError('色带反向须为布尔值。')
    if p['range_mode'] not in ('auto','fixed'):raise ValueError('范围须为自动或固定。')
    if p['range_mode']=='auto':p.update(minimum=None,maximum=None)
    else:
        lo,hi=(_number(p[k]) for k in ('minimum','maximum'))
        if not math.isfinite(lo) or not math.isfinite(hi) or lo>=hi:raise ValueError('固定范围须为有限数值，且最小值小于最大值。')
        p.update(minimum=lo,maximum=hi)
    return p


def normalize_palette_blend(value):
    """Transient display-only target; ordinary coloring/project schemas stay fixed."""
    if value is None:return None
    if not isinstance(value,Mapping) or set(value)!={'palette','reverse','fraction'}:raise ValueError('色带过渡须包含palette、reverse和fraction。')
    fraction=_number(value['fraction'])
    if value['palette'] not in PALETTES or type(value['reverse']) is not bool or not math.isfinite(fraction) or not 0<=fraction<=1:
        raise ValueError('色带过渡需要有效色带、布尔方向和0–1有限比例。')
    return dict(palette=value['palette'],reverse=value['reverse'],fraction=fraction)


def _palette_table(palette,reverse):
    key=(palette,reverse)
    if key not in _PALETTE_TABLES:
        from matplotlib import colormaps
        table=colormaps[palette+('_r' if reverse else '')](np.arange(256))[:,:3].copy()
        table.flags.writeable=False;_PALETTE_TABLES[key]=table
    return _PALETTE_TABLES[key]


def numeric_fields(rows):
    """First-seen real numeric fields, including fields currently all NaN/Inf."""
    fields = {}
    for row in rows:
        for key, value in row.items():
            if key in fields or key in ('uniform', 'id', 'classification'):
                continue
            if isinstance(value, Real) and not isinstance(value, (bool, np.bool_)):
                fields[key] = None
    return list(fields)


def normalize_coloring(value):
    if not isinstance(value,Mapping) or set(value)!={'field','settings'}:raise ValueError('着色状态须包含field和settings。')
    if not isinstance(value['field'],str) or not value['field'].strip():raise ValueError('着色字段须为非空文字。')
    return dict(field=value['field'],settings=None if value['settings'] is None else normalize_settings(value['settings']))


def color_summary(rows,field,settings=None):
    p=normalize_settings(settings);lo=math.inf;hi=-math.inf;count=0;total=0
    for row in rows:
        total+=1;v=_number(row.get(field))
        if math.isfinite(v):lo=min(lo,v);hi=max(hi,v);count+=1
    return dict(minimum=p['minimum'] if p['range_mode']=='fixed' else lo if count else None,
        maximum=p['maximum'] if p['range_mode']=='fixed' else hi if count else None,finite_count=count,missing_count=total-count)


def colors_for_instances(ids,rows,field,settings=None,*,palette_blend=None):
    """Exact integer ID association; only numeric display values become float64."""
    return _colors_from_values(_values_for_ids(ids,rows,field),settings,palette_blend=palette_blend)


def _values_for_ids(ids,rows,field):
    by_id={int(row['id']):_number(row.get(field)) for row in rows}
    return np.array([by_id.get(int(i),math.nan) for i in ids],dtype=np.float64)


def _colors_from_values(values,settings,*,palette_blend=None):
    p=normalize_settings(settings);blend=normalize_palette_blend(palette_blend)
    finite=np.isfinite(values);scaled=np.zeros(len(values))
    if finite.any():
        usable=values[finite]
        lo,hi=(p['minimum'],p['maximum']) if p['range_mode']=='fixed' else (float(usable.min()),float(usable.max()))
        if hi==lo:scaled[finite]=.5
        else:
            usable=np.clip(usable,lo,hi);span=hi-lo
            if math.isfinite(span):scaled[finite]=(usable-lo)/span
            else:
                scale=max(abs(lo),abs(hi));scaled[finite]=(usable/scale-lo/scale)/(hi/scale-lo/scale)
    table=_palette_table(p['palette'],p['reverse'])
    if blend is not None and (blend['palette'],blend['reverse'])!=(p['palette'],p['reverse']):
        q=blend['fraction']
        if q==1:table=_palette_table(blend['palette'],blend['reverse'])
        elif q:table=(1-q)*table+q*_palette_table(blend['palette'],blend['reverse'])
    indices=np.minimum((scaled*256).astype(np.intp),255)
    colors=(table*255).astype(np.uint8)[indices]
    colors[~finite]=150
    return colors


class PreparedInstanceColors:
    """Session-owned exact layout and one current statistic, not a frame history."""
    def __init__(self,instance_ids,rows):
        self.source_ids=instance_ids;self.rows=rows
        ids=instance_ids if isinstance(instance_ids,np.ndarray) else np.asarray(instance_ids,dtype=object)
        if ids.ndim!=1 or ids.dtype.kind not in 'iuO':raise ValueError('颜色准备需要精确整数ID向量。')
        if ids.dtype.kind=='O' and any(isinstance(i,(bool,np.bool_)) or not isinstance(i,Integral) for i in ids):raise ValueError('颜色准备ID不能是布尔或浮点。')
        self.unique,self.inverse=np.unique(ids,return_inverse=True)
        self._field=None;self._values=None

    def unique_rgb(self,field,settings=None,*,palette_blend=None):
        if field!=self._field or self._values is None:
            self._values=_values_for_ids(self.unique,self.rows,field);self._field=field
        return _colors_from_values(self._values,settings,palette_blend=palette_blend)

    def rgb(self,field,settings=None,*,palette_blend=None):return self.unique_rgb(field,settings,palette_blend=palette_blend)[self.inverse]
