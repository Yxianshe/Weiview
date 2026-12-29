"""Owned object display properties; no geometry, image IO, Qt or VTK imports."""
from collections.abc import Mapping
import math
from numbers import Real

_NUMBERS={'ambient':(0.,1.),'diffuse':(0.,1.),'specular':(0.,1.),'specular_power':(0.,128.)}
_ENUMS={'interpolation':('flat','gouraud','phong'),'representation':('surface','wireframe','points')}
MATERIAL_PRESETS=(('default','默认实体'),('subject','柔光主体'),('context','半透明外层'),
    ('matte','柔和哑光'),('glossy','亮面'),('reflective','高反光'),('unlit','无光照纯色'),('wireframe','线框'),
    ('transparent25','透明实体 · 不透明度25%'),('transparent50','透明实体 · 不透明度50%'),('transparent75','透明实体 · 不透明度75%'),('transparent90','透明实体 · 不透明度90%'))


def _number(value,name,lo,hi):
    if isinstance(value,bool) or not isinstance(value,Real):raise ValueError(name+'须为有限数值。')
    try:value=float(value)
    except (OverflowError,ValueError):raise ValueError(name+'须为有限数值。') from None
    if not math.isfinite(value) or not lo<=value<=hi:raise ValueError(f'{name}须在{lo:g}–{hi:g}。')
    return value


def validate_material(value):
    if not isinstance(value,Mapping) or set(value)!=set(_NUMBERS)|set(_ENUMS)|{'lighting'}:raise ValueError('材质须包含完整七字段。')
    result={key:_number(value[key],key,*bounds) for key,bounds in _NUMBERS.items()}
    if type(value['lighting']) is not bool:raise ValueError('光照开关须为布尔值。')
    result['lighting']=value['lighting']
    for key,allowed in _ENUMS.items():
        if value[key] not in allowed:raise ValueError('不支持的材质选项：'+key)
        result[key]=value[key]
    return result


def validate_style(value):
    if not isinstance(value,Mapping) or set(value)!={'material','opacity'}:raise ValueError('外观须包含material和opacity。')
    return dict(material=validate_material(value['material']),opacity=_number(value['opacity'],'不透明度',0.,1.))


def default_material(kind):
    if kind not in ('surface','cells','spots','filaments','tracks','external'):raise ValueError('不支持的对象类型。')
    return dict(ambient=0.,diffuse=1.,specular=.18 if kind in ('surface','cells') else .25 if kind=='spots' else 0.,
        specular_power=1.,lighting=kind!='tracks',interpolation='gouraud',representation='surface')


def material_preset(key,kind):
    if key not in dict(MATERIAL_PRESETS):raise ValueError('不支持的材质预设。')
    p=default_material(kind);opacity=.85 if kind in ('surface','cells') else 1.
    if key=='subject':
        p.update(ambient=.26,diffuse=.79,specular=.2,specular_power=24.,interpolation='phong',lighting=True)
        opacity=1.
    elif key=='context':
        p.update(ambient=.32,diffuse=.67,specular=.07,specular_power=20.,interpolation='phong',lighting=True)
        opacity=.18
    elif key=='matte':p.update(ambient=.25,diffuse=.75,specular=.02,specular_power=8.,lighting=True);opacity=1.
    elif key=='glossy':p.update(ambient=.1,diffuse=.8,specular=.65,specular_power=60.,interpolation='phong',lighting=True);opacity=1.
    elif key=='reflective':p.update(ambient=.18,diffuse=.45,specular=.9,specular_power=96.,interpolation='phong',lighting=True);opacity=1.
    elif key=='unlit':p['lighting']=False;opacity=1.
    elif key=='wireframe':p['representation']='wireframe';opacity=1.
    elif key.startswith('transparent'):opacity=int(key[len('transparent'):])/100
    return dict(material=p,opacity=opacity)


def material_from_actor(actor):
    prop=actor.GetProperty()
    return validate_material(dict(ambient=prop.GetAmbient(),diffuse=prop.GetDiffuse(),specular=prop.GetSpecular(),specular_power=prop.GetSpecularPower(),
        lighting=bool(prop.GetLighting()),interpolation=prop.GetInterpolationAsString().lower(),representation=prop.GetRepresentationAsString().lower()))


def apply_material(actor,material):
    p=validate_material(material);before=material_from_actor(actor)
    if p==before:return False
    prop=actor.GetProperty()
    setters=dict(ambient='SetAmbient',diffuse='SetDiffuse',specular='SetSpecular',specular_power='SetSpecularPower',lighting='SetLighting')
    for key,method in setters.items():
        if p[key]!=before[key]:getattr(prop,method)(p[key])
    for key in _ENUMS:
        if p[key]!=before[key]:getattr(prop,'Set'+key.title()+'To'+p[key].title())()
    return True
