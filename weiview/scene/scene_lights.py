"""Detached scene-light metadata and directions, without Qt/VTK/images or IO."""
from collections.abc import Mapping
from copy import deepcopy
from math import isfinite,radians,sin,cos
from numbers import Integral,Real

MAX_LIGHTS=8
_UNSET=object()

def _number(value,title,low,high):
    if isinstance(value,bool) or not isinstance(value,Real) or not isfinite(value) or not low<=value<=high:
        raise ValueError(f'{title}须为{low}–{high}的有限数值。')
    return float(value)

def normalize_lights(values):
    if not isinstance(values,(list,tuple)) or len(values)>MAX_LIGHTS:raise ValueError(f'光源列表最多{MAX_LIGHTS}项。')
    result=[];ids=set()
    for value in values:
        if not isinstance(value,Mapping):raise ValueError('每个光源须为设置字典。')
        identity=value.get('id')
        if isinstance(identity,bool) or not isinstance(identity,Integral) or not 1<=identity<=2**64-1 or identity in ids:
            raise ValueError('光源ID须为不重复的正整数。')
        identity=int(identity);ids.add(identity);name=value.get('name',f'光源{identity}')
        if not isinstance(name,str) or not name.strip():raise ValueError('请填写光源名称。')
        enabled=value.get('enabled',True)
        if type(enabled) is not bool:raise ValueError('光源开关须为布尔值。')
        color=value.get('color',[1.,1.,1.])
        try:
            if isinstance(color,(str,bytes)) or len(color)!=3:raise ValueError()
            color=[_number(v,'颜色分量',0,1) for v in color]
        except (TypeError,ValueError):raise ValueError('光源颜色需要三个0–1分量。') from None
        space=value.get('space','camera')
        if space not in ('camera','data'):raise ValueError('光源坐标须为跟随相机或固定于数据。')
        result.append(dict(id=identity,name=name,enabled=enabled,color=color,
            intensity=_number(value.get('intensity',1.),'光源强度',0,5),space=space,
            azimuth=_number(value.get('azimuth',0.),'水平转角',-180,180),
            elevation=_number(value.get('elevation',0.),'仰角',-90,90)))
    return result

def lights_from_appearance(state=None):
    if state is None:state={}
    if not isinstance(state,Mapping):raise ValueError('场景显示设置须为字典。')
    if 'lights' in state:return normalize_lights(state['lights'])
    enabled=state.get('light_visible',True)
    strength=_number(state.get('light_intensity',1.),'光源强度',0,5)
    key=dict(id=1,enabled=enabled,intensity=strength)
    if state.get('scene_rendering')!='structure':return normalize_lights([key])
    key.update(name='主光',azimuth=-35.,elevation=32.)
    fill=dict(id=2,name='补光',enabled=enabled,intensity=.28*strength,azimuth=35.,elevation=-8.)
    return normalize_lights([key,fill])

def appearance_with_lights(state,values):
    if not isinstance(state,Mapping):raise ValueError('场景显示设置须为字典。')
    values=normalize_lights(values);result=deepcopy(dict(state));result['lights']=values
    result['light_visible']=values[0]['enabled'] if values else False
    result['light_intensity']=values[0]['intensity'] if values else 1.
    return result

def edit_first_light(state,*,enabled=_UNSET,intensity=_UNSET):
    if enabled is not _UNSET and type(enabled) is not bool:raise ValueError('光源开关须为布尔值。')
    if intensity is not _UNSET:intensity=_number(intensity,'光源强度',0,5)
    values=lights_from_appearance(state)
    if values:
        if enabled is not _UNSET:values[0]['enabled']=enabled
        if intensity is not _UNSET:values[0]['intensity']=intensity
    if 'lights' in state:return appearance_with_lights(state,values)
    result=deepcopy(dict(state));result['light_visible']=values[0]['enabled'];result['light_intensity']=values[0]['intensity']
    return result

def light_direction(value):
    value=normalize_lights([value])[0];yaw=radians(value['azimuth']);pitch=radians(value['elevation'])
    return sin(yaw)*cos(pitch),sin(pitch),cos(yaw)*cos(pitch)
