"""Display-only updates on borrowed graph meshes; no Qt or scientific result writes."""
import numpy as np
from vtk.util.numpy_support import numpy_to_vtk,vtk_to_numpy
from weiview.scene.graph_coloring_core import (
    normalize_graph_mode, normalize_base_color, INSTANCE_COLORS, FILAMENT_TYPE_COLORS,
    FILAMENT_SOMA_COLOR, TRACK_TYPE_COLORS,
)


def graph_geometry_stamp(mesh):
    """Track geometry/identity changes, excluding only the two owned RGB arrays."""
    points=mesh.GetPoints();data=mesh.GetCellData()
    cells=tuple((a.GetName(),a.__this__,a.GetMTime()) for i in range(data.GetNumberOfArrays())
        if (a:=data.GetAbstractArray(i)).GetName() not in ('FilamentColor','TrackColor'))
    topology=tuple((a.GetMTime(),a.GetConnectivityArray().GetMTime(),a.GetOffsetsArray().GetMTime())
        for a in (mesh.GetVerts(),mesh.GetLines(),mesh.GetPolys(),mesh.GetStrips()))
    return (mesh.__this__,points.GetMTime() if points else 0,topology,mesh.GetPointData().GetMTime(),cells)


def supports_graph_coloring(obj):return obj['kind'] in ('filaments','tracks') and ('filament_meta' if obj['kind']=='filaments' else 'track_meta') in obj['result']


def effective_graph_coloring(obj,actor=None):
    if not supports_graph_coloring(obj):return None
    default='uniform' if obj['kind']=='filaments' else 'track';meta='filament_meta' if obj['kind']=='filaments' else 'track_meta'
    value=getattr(actor,'_graph_coloring',None) if actor is not None else None
    return normalize_graph_mode(value if value is not None else obj['result'][meta].get('display',{}).get('color_by',default),kind=obj['kind'])


def persist_graph_coloring(obj,mode):
    mode=normalize_graph_mode(mode,kind=obj['kind'])
    if not supports_graph_coloring(obj):raise ValueError('图配色需要规范图元数据。')
    meta='filament_meta' if obj['kind']=='filaments' else 'track_meta'
    obj['result'][meta].setdefault('display',{})['color_by']=mode;obj['color_by']=mode


class PreparedGraphColors:
    """One mesh, borrowed ID/type arrays, invariant accessory RGB and one ID field."""
    def __init__(self,actor,kind):
        if kind not in ('filaments','tracks'):raise ValueError('图配色仅适用于Filaments或Tracks。')
        normalize_graph_mode('uniform',kind=kind)
        self.actor=actor;self.kind=kind;self.poly=actor.GetMapper().GetInput();self.count=self.poly.GetNumberOfCells();data=self.poly.GetCellData()
        self._field=None;self._slots=None;self._aux_indices=np.empty(0,np.intp);self._aux_colors=np.empty((0,3),np.uint8)
        def values(name):
            array=data.GetArray(name)
            if array is None or array.GetNumberOfTuples()!=self.count or array.GetNumberOfComponents()!=1:raise ValueError('图配色缺少完整的'+name+'。')
            result=vtk_to_numpy(array)
            if result.dtype.kind not in 'iu':raise ValueError('图身份／类型数组须为精确整数。')
            return result
        if kind=='filaments':
            self.name='FilamentColor';self._types=values('Type');self._segments=values('SegmentId');self._edges=self._types>=0
            if np.any(self._types[self._edges]>1):raise ValueError('Filament类型须为0或1。')
            aux=np.zeros(self.count,bool)
            for name in ('SomaId','SeedId','SpineHeadId'):
                if data.GetArray(name) is not None:aux|=values(name)!=0
            self._has_base=bool(np.any(~self._edges&~aux));self._has_edges=bool(np.any(self._edges));self._aux_indices=np.flatnonzero(aux)
            if len(self._aux_indices):
                array=data.GetArray(self.name)
                if array is None:raise ValueError('附件缺少独立颜色。')
                self._aux_colors=vtk_to_numpy(array)[self._aux_indices].copy()
            visibility=getattr(actor,'_annotation_visibility',{})
            self._merged=bool(visibility.get('soma')) or visibility.get('seed') is not None or visibility.get('spine_head') is not None
            self._not_isolated=len(visibility.get('edges',()))>0
        else:
            self.name='TrackColor';self._types=values('LinkType')
            if np.any(self._types>3):raise ValueError('Track连接类型须在0–3。')

    def _scalar_mode(self,mode):
        return mode!='uniform' if self.kind=='tracks' else self._merged or (mode!='uniform' and self._not_isolated)

    def _base_dependent(self,mode):
        return self.kind=='filaments' and (self._has_base or (mode=='uniform' and self._has_edges))

    def _diameter_rgb(self,color):
        from matplotlib import colormaps

        if not self.poly.GetNumberOfPoints():return np.empty((0,3),np.uint8)
        points=self.poly.GetPointData()
        node_ids=vtk_to_numpy(points.GetArray('NodeId'))
        radius=vtk_to_numpy(points.GetArray('Radius'))
        rgb=np.rint(np.asarray(color)*255).astype(np.uint8)
        colors=np.tile(rgb,(len(radius),1))
        bounds=self.actor._graph_diameter_range
        if bounds is not None:
            valid=(node_ids>0)&(radius>0)
            low,high=bounds
            normalized=np.clip((2*radius[valid]-low)/(high-low),0.,1.) if high>low else np.full(np.count_nonzero(valid),.5)
            colors[valid]=colormaps['viridis'](normalized,bytes=True)[:,:3]
        colors[(node_ids>0)&(radius<=0)]=[128,128,128]
        soma=points.GetArray('SomaId')
        if soma is not None:
            colors[vtk_to_numpy(soma)!=0]=FILAMENT_SOMA_COLOR
        # Seed and spine-head accessory cells are single-point vertex cells.
        vertices=self._aux_indices<self.poly.GetNumberOfVerts()
        if vertices.any():
            cells=self.poly.GetVerts()
            offsets=vtk_to_numpy(cells.GetOffsetsArray())[self._aux_indices[vertices]]
            colors[vtk_to_numpy(cells.GetConnectivityArray())[offsets]]=self._aux_colors[vertices]
        return colors

    def _rgb(self,mode,color):
        rgb=np.rint(np.array(color)*255).astype(np.uint8)
        if self.kind=='filaments':
            if mode in ('type','branch'):
                slots=np.empty(self.count,np.uint8)
                if mode=='branch':
                    # Original integers participate in modulo; only its 0..7
                    # result is stored in the small output dtype.
                    np.remainder(self._segments,len(INSTANCE_COLORS),out=slots,casting='unsafe');palette=INSTANCE_COLORS
                else:
                    np.maximum(self._types,0,out=slots,casting='unsafe');palette=FILAMENT_TYPE_COLORS
                colors=palette[slots];colors[~self._edges]=rgb
            else:
                colors=np.tile(rgb,(self.count,1))
            colors[self._aux_indices]=self._aux_colors
        elif mode=='type':
            self._field=None;self._slots=None;colors=TRACK_TYPE_COLORS[self._types]
        elif mode in ('track','lineage'):
            field='TrackId' if mode=='track' else 'LineageId'
            if field!=self._field:
                array=self.poly.GetCellData().GetAbstractArray(field)
                if array is None or not array.IsA('vtkStringArray') or array.GetNumberOfValues()!=self.count:raise ValueError('轨迹配色需要精确十进制'+field+'。')
                self._slots=np.fromiter((int(array.GetValue(i))%len(INSTANCE_COLORS) for i in range(self.count)),dtype=np.uint8,count=self.count);self._field=field
            colors=INSTANCE_COLORS[self._slots]
        else:self._field=None;self._slots=None;colors=np.tile(rgb,(self.count,1))
        return colors

    def apply(self,mode,color):
        mode=normalize_graph_mode(mode,kind=self.kind);color=normalize_base_color(color);mapper=self.actor.GetMapper()
        if mapper.GetInput() is not self.poly:raise ValueError('图配色准备不属于当前网格。')
        previous=getattr(self.actor,'_graph_coloring',None);base=tuple(self.actor.GetProperty().GetDiffuseColor());encoded_base=getattr(self.actor,'_graph_color_base',base);scalar=bool(self._scalar_mode(mode))
        point_colors=mode=='diameter'
        attributes=self.poly.GetPointData() if point_colors else self.poly.GetCellData()
        name='FilamentDiameterColor' if point_colors else self.name
        array=attributes.GetArray(name)
        upload=scalar and (previous!=mode or array is None or mapper.GetArrayName()!=name or (encoded_base!=color and self._base_dependent(mode)))
        changed=upload or previous!=mode or base!=color or bool(mapper.GetScalarVisibility())!=scalar
        if upload:
            colors=self._diameter_rgb(color) if point_colors else self._rgb(mode,color)
            array=numpy_to_vtk(np.ascontiguousarray(colors),deep=True);array.SetName(name);attributes.AddArray(array)
            if point_colors:mapper.SetScalarModeToUsePointFieldData()
            else:mapper.SetScalarModeToUseCellFieldData()
            mapper.SelectColorArray(name);mapper.SetColorModeToDirectScalars()
        if scalar:mapper.ScalarVisibilityOn()
        else:
            mapper.ScalarVisibilityOff();self._field=None;self._slots=None
        self.actor.GetProperty().SetColor(*color);self.actor._graph_coloring=mode;self.actor._graph_color_base=color
        return bool(changed)
