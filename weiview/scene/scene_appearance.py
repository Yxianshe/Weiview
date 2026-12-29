"""Portable scene display settings, independent of image calibration and pixels."""
from math import isfinite

QUALITY_STEPS={'fast':1.4,'balanced':.8,'fine':.4}
SCENE_RENDERING_MODES=(('standard','标准'),('structure','结构增强'))
LABEL_SHADING = (('facets', '原始棱面'), ('smooth', '平滑受光'), ('soft', '细腻柔光'))


def normalize_scene_appearance(value=None):
    result=dict(volume_visible=True,frame_visible=True,light_visible=True,light_intensity=1.,volume_quality='balanced',frame_style='box',background='gradient',scene_rendering='standard')
    if value is None:return result
    if not isinstance(value,dict):raise ValueError('场景显示设置必须为字典。')
    result.update({k:value[k] for k in result if k in value})
    if 'lights' in value:
        from weiview.scene.scene_lights import appearance_with_lights
        result=appearance_with_lights(result,value['lights'])
    if 'volume_lighting' in value:
        from weiview.rendering.volume_lighting import normalize_volume_lighting
        result['volume_lighting'] = normalize_volume_lighting(value['volume_lighting'])
    if 'volume_style' in value:
        from weiview.rendering.volume_style import normalize_styles
        result['volume_style'] = normalize_styles(value['volume_style'])
    if 'label_shading' in value:
        if not isinstance(value['label_shading'], str) or value['label_shading'] not in dict(LABEL_SHADING):
            raise ValueError('不支持的标签表面着色方式。')
        result['label_shading'] = value['label_shading']
    if 'surface_shadow_percent' in value:
        radius = value['surface_shadow_percent']
        if type(radius) not in (int, float) or not 1 <= radius <= 20:
            raise ValueError('接触阴影半径须为数据对角线的 1% 至 20%。')
        result['surface_shadow_percent'] = float(radius)
    for key in ('volume_visible','frame_visible','light_visible'):
        if type(result[key]) is not bool:raise ValueError('场景可见性必须为布尔值。')
    strength=result['light_intensity']
    if isinstance(strength,bool) or not isinstance(strength,(int,float)) or not isfinite(strength) or not 0<=strength<=5:
        raise ValueError('光源强度须为 0–5 的有限数值。')
    if result['volume_quality'] not in QUALITY_STEPS:raise ValueError('未知体渲染质量。')
    if not isinstance(result['frame_style'],str) or result['frame_style'] not in ('box','ticks','grid'):raise ValueError('未知边框样式。')
    if result['background'] not in ('gradient','black'):raise ValueError('未知场景背景。')
    mode=result['scene_rendering']
    if not isinstance(mode,str) or mode not in dict(SCENE_RENDERING_MODES):raise ValueError('未知场景渲染模式。')
    result['light_intensity']=float(strength)
    return result
