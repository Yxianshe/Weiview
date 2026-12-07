"""Portable External source-color and partial material overrides."""
from collections.abc import Mapping
from weiview.scene.object_materials import default_material, validate_material


def normalize_external_style(value=None):
    if value is None:return dict(color_mode='source',material={})
    if not isinstance(value,Mapping) or set(value)-{'color_mode','material'}:raise ValueError('外部对象外观字段无效。')
    mode=value.get('color_mode','source');material=value.get('material',{})
    if mode not in ('source','uniform'):raise ValueError('外部对象只能使用来源色或统一颜色。')
    baseline=default_material('surface')
    if not isinstance(material,Mapping) or set(material)-set(baseline):raise ValueError('外部对象材质字段无效。')
    checked=validate_material({**baseline,**material})
    return dict(color_mode=mode,material={key:checked[key] for key in material})


def external_style_at(a,b,q):
    result=normalize_external_style(a)
    if set(a['material'])==set(b['material']):
        from weiview.animation.animation_display import _convex
        for key in ('ambient','diffuse','specular','specular_power'):
            if key in a['material']:result['material'][key]=_convex(a['material'][key],b['material'][key],q)
    return result
