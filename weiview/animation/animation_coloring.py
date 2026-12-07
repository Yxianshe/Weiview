"""Host coloring adapter; prepared geometry layouts live only for one playback."""
from weiview.scene.object_scalar_colors import PreparedInstanceColors, normalize_coloring, normalize_palette_blend, numeric_fields

SUPPORTED=('spots','surface','cells')
RESERVED=('uniform','id','classification')


def effective_coloring(obj,actor=None):
    value=getattr(actor,'_instance_coloring',None) if actor is not None else None
    return normalize_coloring(value if value is not None else dict(field=obj.get('color_by','uniform'),settings=obj.get('scalar_colors')))


class AnimationColorContext:
    def __init__(self):self._entries={};self._fields={};self._graphs={}

    def __enter__(self):return self

    def __exit__(self,*_):self.close()

    def validate(self,obj,coloring,actor=None):
        if obj['kind'] not in SUPPORTED:raise ValueError('统计着色关键帧仅适用于Spots、Surface或Cells。')
        rows=obj['result'].get('rows',());key=obj['scene_uid'];cached=self._fields.get(key)
        if cached is None or cached[0] is not rows:
            cached=(rows,None,effective_coloring(obj,actor)['field']);self._fields[key]=cached
        if coloring['field'] in RESERVED:return
        if cached[1] is None:
            cached=(rows,frozenset(numeric_fields(rows)),cached[2]);self._fields[key]=cached
        # Old projects may already display an unavailable field as missing gray.
        # Preserve that captured baseline, without admitting new absent fields.
        if coloring['field'] not in cached[1] and coloring['field']!=cached[2]:raise ValueError('关键帧着色字段不存在或不是数值：'+coloring['field'])

    def apply(self,obj,actor,coloring,*,palette_blend=None):
        from weiview.rendering.rendering import color_instances
        blend=normalize_palette_blend(palette_blend)
        rows=obj['result'].get('rows',());field=coloring['field'];prepared=None;ids=actor._instance_ids
        key=obj['scene_uid'];cached=self._entries.get(key)
        valid=cached is not None and cached[0] is actor and cached[1] is rows and cached[2].source_ids is ids
        if cached is not None and not valid:self._entries.pop(key)
        if effective_coloring(obj,actor)==coloring and getattr(actor,'_instance_palette_blend',None)==blend and (field=='uniform' or getattr(actor,'_instance_color_binding',None)==(id(rows),id(ids))):return False
        if field not in RESERVED:
            if not valid:
                cached=(actor,rows,PreparedInstanceColors(ids,rows));self._entries[key]=cached
            prepared=cached[2]
        color_instances(actor,rows,field if field in RESERVED else 'statistic',field,settings=coloring['settings'],prepared=prepared,palette_blend=blend)
        return True

    def validate_graph(self,obj,mode,actor=None):
        from weiview.scene.graph_coloring import supports_graph_coloring
        from weiview.scene.graph_coloring_core import normalize_graph_mode
        normalize_graph_mode(mode,kind=obj['kind'])
        if not supports_graph_coloring(obj):raise ValueError('图配色需要规范的Filament或Track元数据。')

    def apply_graph(self,obj,actor,mode,color):
        from weiview.scene.graph_coloring import PreparedGraphColors, effective_graph_coloring
        self.validate_graph(obj,mode,actor)
        if (effective_graph_coloring(obj,actor)==mode and tuple(actor.GetProperty().GetDiffuseColor())==tuple(color)
                and getattr(actor,'_graph_color_base',tuple(color))==tuple(color)):return False
        key=obj['scene_uid'];prepared=self._graphs.get(key)
        if prepared is None or prepared.actor is not actor or prepared.poly is not actor.GetMapper().GetInput():
            prepared=PreparedGraphColors(actor,obj['kind']);self._graphs[key]=prepared
        return prepared.apply(mode,color)

    def close(self):self._entries.clear();self._fields.clear();self._graphs.clear()


def validate_keyframe_colorings(objects,keyframes):
    """Preflight decoded scene records; return normalized optional style maps."""
    from weiview.animation.animation_materials import normalize_appearance
    if not keyframes:return []
    current={o.get('scene_uid'):o for o in objects if isinstance(o.get('scene_uid'),str)};normalized=[]
    with AnimationColorContext() as context:
        for key in keyframes:
            styles=normalize_appearance(key['object_appearance']) if 'object_appearance' in key else None
            normalized.append(styles)
            for uid,style in (styles or {}).items():
                if uid in current and 'coloring' in style:context.validate(current[uid],style['coloring'])
                if uid in current and 'graph_coloring' in style:context.validate_graph(current[uid],style['graph_coloring'])
    return normalized
