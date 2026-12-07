"""Owned UID-keyed color/opacity/material tracks; no geometry, Qt or file access."""
from bisect import bisect_right
from collections.abc import Mapping
from weiview.animation.animation_display import normalize_channels, _finite_real, _items, _convex
from weiview.scene.object_materials import validate_material
from weiview.scene.object_scalar_colors import normalize_coloring, normalize_settings
from weiview.scene.graph_coloring_core import normalize_graph_mode


def normalize_appearance(snapshot):
    if not isinstance(snapshot,Mapping):raise ValueError('对象外观须为 UID 映射。')
    result={}
    for uid,style in snapshot.items():
        if not isinstance(uid,str) or not uid.strip():raise ValueError('对象外观 UID 须为非空文字。')
        if not isinstance(style,Mapping) or not {'color','opacity'}<=set(style) or set(style)-{'color','opacity','material','coloring','graph_coloring','external_style'}:
            raise ValueError('对象外观须包含color / opacity，可选material和coloring。')
        checked=normalize_channels([dict(low=0.,high=1.,gamma=1.,visible=True,color=style['color'],opacity=style['opacity'])])[0]
        result[uid]=dict(color=checked['color'],opacity=checked['opacity'])
        if 'material' in style:result[uid]['material']=validate_material(style['material'])
        if 'coloring' in style:result[uid]['coloring']=normalize_coloring(style['coloring'])
        if 'graph_coloring' in style:result[uid]['graph_coloring']=normalize_graph_mode(style['graph_coloring'])
        if 'external_style' in style:
            from weiview.scene.external_styles import normalize_external_style
            result[uid]['external_style']=normalize_external_style(style['external_style'])
    return result


def _own_coloring(value):
    return dict(field=value['field'],settings=None if value['settings'] is None else dict(value['settings']))


def _coloring_at(a,b,q):
    value=_own_coloring(a);ap,bp=a['settings'],b['settings']
    if (a['field']==b['field'] and a['field'] not in ('uniform','id','classification') and ap is not None and bp is not None
            and ap['range_mode']==bp['range_mode']=='fixed'):
        lo,hi=(_convex(ap[k],bp[k],q) for k in ('minimum','maximum'))
        if lo<hi:value['settings'].update(minimum=lo,maximum=hi)
    return value


def _owned(snapshot):
    return {uid:dict(color=list(style['color']),opacity=style['opacity'],
        **({'material':dict(style['material'])} if 'material' in style else {}),
        **({'coloring':_own_coloring(style['coloring'])} if 'coloring' in style else {}),
        **({'graph_coloring':style['graph_coloring']} if 'graph_coloring' in style else {}),
        **({'external_style':dict(color_mode=style['external_style']['color_mode'],material=dict(style['external_style']['material']))} if 'external_style' in style else {})) for uid,style in snapshot.items()}


class MaterialTimeline:
    """Validate once; sample only current UID styles, with explicit old-key fallback."""
    def __init__(self,keyframes,default_appearance):
        self._baseline=normalize_appearance(default_appearance)
        frames=_items(keyframes,'keyframes')
        if len(frames)<2:raise ValueError('对象外观动画至少需要两个关键帧。')
        keys=[]
        for i,key in enumerate(frames):
            if not isinstance(key,Mapping):raise ValueError('关键帧须为映射。')
            at=_finite_real(key.get('at',i/(len(frames)-1)),'keyframe position')
            if not 0<=at<=1:raise ValueError('关键帧位置须在0–1。')
            styles=normalize_appearance(key['object_appearance']) if 'object_appearance' in key else {}
            styles={uid:style for uid,style in styles.items() if uid in self._baseline}
            for uid,style in styles.items():
                base=self._baseline[uid]
                if 'material' in base:style.setdefault('material',dict(base['material']))
                elif 'material' in style:raise ValueError('材质关键帧需要当前对象的基准 material。')
                if 'coloring' in base:style.setdefault('coloring',_own_coloring(base['coloring']))
                elif 'coloring' in style:raise ValueError('着色关键帧需要当前对象的基准coloring。')
                if 'graph_coloring' in base:style.setdefault('graph_coloring',base['graph_coloring'])
                elif 'graph_coloring' in style:raise ValueError('图配色关键帧需要当前对象的基准模式。')
                if 'external_style' in base:
                    from weiview.scene.external_styles import normalize_external_style
                    style.setdefault('external_style',normalize_external_style(base['external_style']))
                elif 'external_style' in style:raise ValueError('外部对象样式需要当前对象的基准状态。')
            keys.append((at,styles))
        keys.sort(key=lambda pair:pair[0]);self._times=tuple(at for at,_ in keys)
        if any(a==b for a,b in zip(self._times,self._times[1:])):raise ValueError('关键帧位置不能重复。')
        self._styles=tuple(styles for _,styles in keys)
        self._palette_segment=None;self._palette_targets={}

    def _snapshot(self,index):
        return {uid:self._styles[index].get(uid,base) for uid,base in self._baseline.items()}

    def palette_blends_at(self,position,*,smooth=False):
        """Only current-segment target metadata; no per-frame color history."""
        position=_finite_real(position,'animation position')
        if position<=self._times[0] or position>=self._times[-1]:return {}
        right=bisect_right(self._times,position);left=right-1
        if position==self._times[left]:return {}
        if self._palette_segment!=left:
            targets={}
            for uid,base in self._baseline.items():
                a=self._styles[left].get(uid,base).get('coloring');b=self._styles[right].get(uid,base).get('coloring')
                if a is None or b is None or a['field']!=b['field'] or a['field'] in ('uniform','id','classification'):continue
                ap,bp=normalize_settings(a['settings']),normalize_settings(b['settings'])
                if ap['range_mode']==bp['range_mode'] and (ap['palette'],ap['reverse'])!=(bp['palette'],bp['reverse']):
                    targets[uid]=dict(palette=bp['palette'],reverse=bp['reverse'])
            self._palette_segment=left;self._palette_targets=targets
        q=(position-self._times[left])/(self._times[right]-self._times[left])
        if smooth:q=q*q*(3-2*q)
        return {uid:dict(target,fraction=q) for uid,target in self._palette_targets.items()}

    def at(self,position,*,smooth=False):
        position=_finite_real(position,'animation position')
        if position<=self._times[0]:return _owned(self._snapshot(0))
        if position>=self._times[-1]:return _owned(self._snapshot(-1))
        right=bisect_right(self._times,position);left=right-1
        if position==self._times[left]:return _owned(self._snapshot(left))
        q=(position-self._times[left])/(self._times[right]-self._times[left])
        if smooth:q=q*q*(3-2*q)
        result={}
        for uid,base in self._baseline.items():
            a=self._styles[left].get(uid,base);b=self._styles[right].get(uid,base)
            result[uid]=dict(color=[_convex(x,y,q) for x,y in zip(a['color'],b['color'])],opacity=_convex(a['opacity'],b['opacity'],q))
            if 'material' in base:
                am,bm=a['material'],b['material']
                result[uid]['material']={field:_convex(am[field],bm[field],q) for field in ('ambient','diffuse','specular','specular_power')}
                result[uid]['material'].update({field:am[field] for field in ('lighting','interpolation','representation')})
            if 'coloring' in base:result[uid]['coloring']=_coloring_at(a['coloring'],b['coloring'],q)
            if 'graph_coloring' in base:result[uid]['graph_coloring']=a['graph_coloring']
            if 'external_style' in base:
                from weiview.scene.external_styles import external_style_at
                result[uid]['external_style']=external_style_at(a['external_style'],b['external_style'],q)
        return result
