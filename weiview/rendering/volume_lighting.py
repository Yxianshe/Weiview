"""Volume-rendering presets and portable lighting parameters."""
from math import isfinite
from numbers import Real


LIGHTING_FIELDS = (
    ('ambient', '环境光', 0., 1.),
    ('diffuse', '漫反射', 0., 1.),
    ('specular', '高光强度', 0., 1.),
    ('specular_power', '高光集中度', 1., 128.),
    ('shadow_mix', '阴影强度', 0., 1.),
    ('shadow_reach', '阴影范围', 0., 1.),
)
CLASSIC_LIGHTING = dict(ambient=.10, diffuse=.70, specular=.20, specular_power=10.)
LIT_VOLUME_MODES = ('shaded', 'shadow')
VOLUME_PRESETS = {
    'mip': ('亮信号 · MIP', 'mip', None),
    'blend': ('透明观察 · Blend', 'blend', None),
    'cells': ('细胞柔光 · Normal Shading', 'shaded',
              dict(ambient=.49, diffuse=.61, specular=.044, specular_power=22., shadow_mix=.17, shadow_reach=.27)),
    'shadow': ('柔和阴影 · Shadow', 'shadow',
               dict(ambient=.37, diffuse=.60, specular=.035, specular_power=24., shadow_mix=.12, shadow_reach=.23)),
}


def default_volume_lighting(quality):
    return dict(CLASSIC_LIGHTING, shadow_mix=.17 if quality == 'fine' else .25,
                shadow_reach=.27 if quality == 'fine' else .35)


def normalize_volume_lighting(value):
    if not isinstance(value, dict) or value.keys() != {key for key, *_ in LIGHTING_FIELDS}:
        raise ValueError('体光照需要完整的六个参数。')
    result = {}
    for key, label, low, high in LIGHTING_FIELDS:
        number = value[key]
        if isinstance(number, bool) or not isinstance(number, Real) or not isfinite(number) or not low <= number <= high:
            raise ValueError(f'{label}须在 {low:g}–{high:g} 之间。')
        result[key] = float(number)
    return result
