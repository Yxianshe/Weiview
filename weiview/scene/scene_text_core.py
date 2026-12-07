"""Bounded annotation display records; no image, Qt, VTK or host imports."""
from collections.abc import Mapping
import math
from numbers import Integral,Real

_DEFAULT=dict(enabled=False,mode='custom',scope='selected',maximum=200,font_size=12)


def normalize_settings(value=None):
    if value is None:return dict(_DEFAULT)
    if not isinstance(value,Mapping) or set(value)-set(_DEFAULT):raise ValueError('三维文字配置字段无效。')
    p=dict(_DEFAULT,**value)
    if type(p['enabled']) is not bool:raise ValueError('文字显示开关须为布尔值。')
    if p['mode'] not in ('custom','id','both'):raise ValueError('不支持的文字内容模式。')
    if p['scope'] not in ('selected','all'):raise ValueError('不支持的文字显示范围。')
    for key,lo,hi in (('maximum',1,2000),('font_size',8,32)):
        v=p[key]
        if isinstance(v,bool) or not isinstance(v,Integral) or not lo<=v<=hi:raise ValueError(f'{key}须为{lo}–{hi}的整数。')
        p[key]=int(v)
    return p


def prepare_records(rows,*,mode='custom',maximum=200):
    normalize_settings(dict(mode=mode,maximum=maximum));records=[]
    for row in rows:
        identity=row['id']
        if isinstance(identity,bool) or not isinstance(identity,Integral):raise ValueError('文字标记ID须为精确整数。')
        identity=int(identity);label=row.get('custom_label',row.get('label',''))
        label=label if isinstance(label,str) else ''
        if mode=='custom' and not label:continue
        text=label if mode=='custom' else str(identity) if mode=='id' or not label else label+' · '+str(identity)
        point=[]
        for axis in ('x','y','z'):
            v=row.get(axis)
            if isinstance(v,bool) or not isinstance(v,Real):break
            try:v=float(v)
            except (ValueError,OverflowError):break
            if not math.isfinite(v):break
            point.append(v)
        if len(point)!=3:continue
        if len(records)==maximum:return records,True
        records.append(dict(id=identity,text=text,position=tuple(point)))
    return records,False
