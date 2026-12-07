"""CPU polygon/attribute preparation and a composite External display prop.

No render window, interactor, texture loading, native initialization or Render.
"""
import weakref
import numpy as np
from vtk.util.numpy_support import numpy_to_vtk,numpy_to_vtkIdTypeArray,vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from vtkmodules.vtkCommonDataModel import vtkPolyData,vtkCellArray
from vtkmodules.vtkFiltersCore import vtkPolyDataNormals
from vtkmodules.vtkRenderingCore import vtkActor,vtkAssembly,vtkPolyDataMapper,vtkProperty
from weiview.scene.external_objects import external_placement_matrix
from weiview.scene.external_styles import normalize_external_style


def _check(cancel):
    if cancel is not None and cancel():raise InterruptedError('外部对象显示准备已取消。')


def _vtk_matrix(value):
    if np.shape(value)!=(4,4) or not np.isfinite(value).all():raise ValueError('外部对象显示变换不是有限矩阵。')
    matrix=vtkMatrix4x4()
    for i in range(4):
        for j in range(4):matrix.SetElement(i,j,float(value[i,j]))
    return matrix


def _corners(obj,faces):
    counts=np.diff(obj['offsets'])[faces]
    offsets=np.r_[0,np.cumsum(counts)].astype(np.int64)
    if obj['ccw'] is False:corner=np.repeat(obj['offsets'][faces+1]-1+offsets[:-1],counts)-np.arange(offsets[-1])
    else:corner=np.repeat(obj['offsets'][faces]-offsets[:-1],counts)+np.arange(offsets[-1])
    return offsets,corner,np.repeat(faces,counts)


def _poly(vertices,offsets,indices):
    points=vtkPoints();points.SetData(numpy_to_vtk(np.ascontiguousarray(vertices,dtype=np.float64),deep=True))
    cells=vtkCellArray();cells.SetData(numpy_to_vtkIdTypeArray(np.ascontiguousarray(offsets,dtype=np.int64),deep=True),
        numpy_to_vtkIdTypeArray(np.ascontiguousarray(indices,dtype=np.int64),deep=True))
    poly=vtkPolyData();poly.SetPoints(points);poly.SetPolys(cells);return poly


def _generated_normals(obj):
    count=len(obj['offsets'])-1;faces=np.arange(count);offsets,order,_=_corners(obj,faces)
    angle=float(obj['crease_angle'])
    if not np.isfinite(angle) or angle<0:raise ValueError('外部几何折角需要有限非负弧度。')
    poly=_poly(obj['vertices'],offsets,obj['indices'][order])
    normals=vtkPolyDataNormals();normals.SetInputData(poly);normals.SetFeatureAngle(min(180.,np.rad2deg(angle)))
    normals.SplittingOn();normals.ConsistencyOff();normals.AutoOrientNormalsOff();normals.ComputePointNormalsOn();normals.ComputeCellNormalsOff()
    normals.Update()  # CPU geometry filter only; no mapper/window update.
    output=normals.GetOutput();connectivity=vtk_to_numpy(output.GetPolys().GetConnectivityArray())
    if len(connectivity)!=len(order):raise ValueError('法线准备改变了源多边形布局。')
    value=vtk_to_numpy(output.GetPointData().GetNormals())[connectivity]
    result=np.empty_like(value);result[order]=value;return result


def _material_value(material,key,index):
    values=material[key]
    if not len(values):raise ValueError('外部材质包含空属性。')
    return values[min(int(index),len(values)-1)]


def _mapped(values,indices,binding,faces,corners):
    if binding=='face':return values[indices[faces]],'cell'
    if binding=='overall' or len(indices)==1:return np.repeat(values[indices[0]][None,:],len(corners),axis=0),'point'
    return values[indices[corners]],'point'


def _face_groups(obj):
    """Batch face RGB/alpha; only different lighting needs separate props."""
    ids=obj['material_indices'];material=obj['material'];keys=[]
    for key in ('ambient_color','specular_color','shininess'):
        if key not in material:continue
        values=material[key]
        if not len(values):raise ValueError('外部材质包含空属性。')
        if not np.all(values==values[0]):keys.append(values[np.minimum(ids,len(values)-1)].reshape(len(ids),-1))
    if not keys:return [(int(ids[0]),np.arange(len(ids)))]
    _,first,inverse=np.unique(np.column_stack(keys),axis=0,return_index=True,return_inverse=True)
    inverse=inverse.reshape(-1);order=np.argsort(inverse,kind='stable');offsets=np.r_[0,np.cumsum(np.bincount(inverse))]
    return [(int(ids[first[group]]),order[offsets[group]:offsets[group+1]]) for group in np.argsort(first)]


def prepare_external_display(result,*,cancel=None):
    """Prepare detached arrays off the GUI thread; every polygon stays complete.

    Independent corner attributes require split display vertices. Original
    source arrays and IDs are retained separately, never changed or measured.
    """
    _check(cancel);parts=[];units=np.diag([result['external_meta']['unit_scale']]*3+[1.])
    for source_index,obj in enumerate(result['external_scene']['objects']):
        _check(cancel);face_count=len(obj['offsets'])-1
        if not face_count:continue
        binding=obj['material_binding'];material=obj['material'];vertex_material=binding.startswith('vertex')
        material_indices=obj.get('material_indices',np.array([0]))
        if vertex_material:
            used=np.unique(material_indices)
            for key in ('ambient_color','specular_color','emissive_color','shininess'):
                if key not in material:continue
                values=np.array([_material_value(material,key,index) for index in used])
                if not np.all(values==values[0]):raise ValueError('逐顶点光照材质尚未支持；不以平均值代替原材质。')
        if np.any(material['emissive_color']):raise ValueError('独立自发光材质显示尚未实现，原材质保留在来源中。')
        generated=_generated_normals(obj) if obj['normals'] is None and obj['light_model']!='BASE_COLOR' else None
        if binding.startswith('face'):
            groups=_face_groups(obj)
        else:groups=[(int(material_indices[0]),np.arange(face_count))]
        for material_index,faces in groups:
            _check(cancel);offsets,corners,corner_faces=_corners(obj,faces)
            source_vertices=obj['indices'][corners];normal=None;normal_kind=None;uv=None;rgba=None
            if obj['normals'] is not None:normal,normal_kind=_mapped(obj['normals'],obj['normal_indices'],obj['normal_binding'],faces,corners)
            elif generated is not None:normal=generated[corners];normal_kind='point'
            if obj['texcoords'] is not None:
                indices=obj['texcoord_indices']
                uv=obj['texcoords'][indices[corners] if len(indices)>1 else np.full(len(corners),indices[0])]
                transform=obj['texture_matrix'];uv=uv@transform[:2,:2].T+transform[:2,2]
            diffuse=np.asarray(_material_value(material,'diffuse_color',material_index),float)
            transparency=float(_material_value(material,'transparency',material_index));opacity=1-transparency
            if obj['colors'] is not None:
                indices=obj['color_indices'][corner_faces] if obj['color_binding']=='face' else obj['color_indices'][corners]
                rgb=obj['colors'][indices];rgba=np.column_stack((rgb,np.ones(len(rgb))))
            elif vertex_material or (binding.startswith('face') and np.any(material_indices[faces]!=material_index)):
                indices=material_indices[corners] if vertex_material else material_indices[corner_faces]
                rgb=material['diffuse_color'][np.minimum(indices,len(material['diffuse_color'])-1)]
                alpha=1-material['transparency'][np.minimum(indices,len(material['transparency'])-1)]
                rgba=np.column_stack((rgb,alpha));opacity=1.
            if rgba is not None and (not np.isfinite(rgba).all() or np.any((rgba<0)|(rgba>1))):raise ValueError('外部RGBA需要在0至1范围。')
            ambient=np.asarray(_material_value(material,'ambient_color',material_index),float) if 'ambient_color' in material else diffuse
            ambient_intensity=1. if 'ambient_color' in material else float(_material_value(material,'ambient_intensity',material_index))
            specular=np.asarray(_material_value(material,'specular_color',material_index),float)
            parts.append(dict(source_index=source_index,source_faces=np.asarray(faces,np.int64),source_vertices=source_vertices,
                vertices=obj['vertices'][source_vertices],offsets=offsets,indices=np.arange(len(corners),dtype=np.int64),
                normals=normal,normal_kind=normal_kind,texcoords=uv,rgba=rgba,matrix=units@obj['matrix'],
                properties=dict(diffuse=diffuse,ambient=ambient,ambient_intensity=ambient_intensity,specular=specular,
                    power=float(_material_value(material,'shininess',material_index))*128,opacity=opacity,
                    lighting=obj['light_model']!='BASE_COLOR',solid=bool(obj['solid']))))
    if not parts:raise ValueError('外部文件没有可显示的多边形。')
    return tuple(parts)


def _array(poly,association,name,values,role=None):
    if values is None:return None
    array=numpy_to_vtk(np.ascontiguousarray(values),deep=True);array.SetName(name)
    attributes=poly.GetPointData() if association=='point' else poly.GetCellData()
    if role is None:attributes.AddArray(array)
    else:getattr(attributes,'Set'+role)(array)
    return array


class _PropertyGroup:
    """Python-facing common display controls; native drawing uses each part."""
    def __init__(self,owner):self.owner=weakref.ref(owner);self.state=vtkProperty();self.state.SetColor(1,1,1)

    def __getattr__(self,name):
        method=getattr(self.state,name)
        if not name.startswith('Set') and not name.endswith(('On','Off')):return method
        def set_value(*args):
            owner=self.owner()
            if name in ('SetColor','SetDiffuseColor'):
                color=args[0] if len(args)==1 else args
                set_external_color(owner,color);return
            value=method(*args)
            for part in owner.external_parts:
                if name=='SetOpacity':part.GetProperty().SetOpacity(part._external_opacity*self.state.GetOpacity())
                else:getattr(part.GetProperty(),name)(*args)
            fields=dict(SetAmbient=('ambient','GetAmbient'),SetDiffuse=('diffuse','GetDiffuse'),SetSpecular=('specular','GetSpecular'),SetSpecularPower=('specular_power','GetSpecularPower'),SetLighting=('lighting','GetLighting'),LightingOn=('lighting','GetLighting'),LightingOff=('lighting','GetLighting'))
            if name in fields:
                key,getter=fields[name];current=getattr(self.state,getter)()
                owner._material_overrides[key]=bool(current) if key=='lighting' else current
            elif name.startswith('SetInterpolation'):owner._material_overrides['interpolation']=self.state.GetInterpolationAsString().lower()
            elif name.startswith('SetRepresentation'):owner._material_overrides['representation']=self.state.GetRepresentationAsString().lower()
            return value
        return set_value


class ExternalActor(vtkAssembly):
    def __init__(self,result,prepared):
        super().__init__();self._source_scene=result['external_scene'];self.external_parts=[];self._source_colors=True;self._material_overrides={}
        self._property=_PropertyGroup(self)
        for entry in prepared:
            poly=_poly(entry['vertices'],entry['offsets'],entry['indices'])
            _array(poly,'point','SourceVertex',entry['source_vertices'])
            _array(poly,'cell','SourceFace',entry['source_faces'])
            _array(poly,entry['normal_kind'],'Normals',entry['normals'],'Normals')
            _array(poly,'point','TextureCoordinates',entry['texcoords'],'TCoords')
            rgba=_array(poly,'point','external_rgba',entry['rgba'],'Scalars')
            mapper=vtkPolyDataMapper();mapper.SetInputData(poly)
            if rgba is None:mapper.ScalarVisibilityOff()
            else:mapper.SetScalarModeToUsePointData();mapper.SetColorModeToDirectScalars();mapper.ScalarVisibilityOn()
            part=vtkActor();part.SetMapper(mapper);part.SetUserMatrix(_vtk_matrix(entry['matrix']))
            p=entry['properties'];prop=part.GetProperty()
            prop.SetDiffuseColor(p['diffuse']);prop.SetAmbientColor(p['ambient']);prop.SetAmbient(p['ambient_intensity'])
            prop.SetSpecularColor(p['specular']);prop.SetSpecular(1. if np.any(p['specular']) else 0.)
            prop.SetSpecularPower(p['power']);prop.SetOpacity(p['opacity']);prop.SetLighting(p['lighting'])
            prop.SetBackfaceCulling(p['solid']);prop.SetInterpolationToPhong()
            part._external_base_property=vtkProperty();part._external_base_property.DeepCopy(prop)
            part._external_opacity=p['opacity'];part._external_source_rgba=None if entry['rgba'] is None else entry['rgba'].copy()
            part._external_rgba=rgba;part._external_diffuse=p['diffuse'].copy();part._external_ambient=p['ambient'].copy()
            self.external_parts.append(part);self.AddPart(part)
        self.external_parts=tuple(self.external_parts);reference=weakref.ref(self)
        def clipped(mapper,*_):
            owner=reference()
            if owner is not None:
                for part in owner.external_parts[1:]:part.GetMapper().SetClippingPlanes(mapper.GetClippingPlanes())
        self.external_parts[0].GetMapper().AddObserver('ModifiedEvent',clipped)
        update_external_placement(self,result)

    def GetProperty(self):return self._property
    def GetMapper(self):return self.external_parts[0].GetMapper()


def make_external_actor(result):
    prepared=result.get('_external_display')
    return ExternalActor(result,prepare_external_display(result) if prepared is None else prepared)


def update_external_placement(actor,result):
    if actor._source_scene is not result['external_scene']:raise ValueError('外部对象来源改变，需要重新准备显示。')
    with np.errstate(over='ignore',invalid='ignore'):value=external_placement_matrix(result)
    matrix=_vtk_matrix(value)  # Validate before touching existing native state.
    actor.SetUserMatrix(matrix)


def set_external_color(actor,color,*,force=False):
    value=np.asarray(color,float)
    if value.shape!=(3,) or not np.isfinite(value).all() or np.any((value<0)|(value>1)):raise ValueError('外部对象颜色需要0至1的RGB。')
    if not force and not actor._source_colors and tuple(value)==actor._property.state.GetColor():return
    actor._property.state.SetColor(value);actor._source_colors=False
    for part in actor.external_parts:
        if part._external_rgba is not None:
            vtk_to_numpy(part._external_rgba)[:,:3]=value;part._external_rgba.Modified()
        else:part.GetProperty().SetDiffuseColor(value);part.GetProperty().SetAmbientColor(value)


def restore_external_colors(actor,*,force=False):
    if actor._source_colors and not force:return
    actor._source_colors=True;actor._property.state.SetColor(1,1,1)
    for part in actor.external_parts:
        if part._external_rgba is not None:
            vtk_to_numpy(part._external_rgba)[:]=part._external_source_rgba;part._external_rgba.Modified()
        part.GetProperty().SetDiffuseColor(part._external_diffuse);part.GetProperty().SetAmbientColor(part._external_ambient)


def get_external_style(actor):
    return normalize_external_style(dict(color_mode='source' if actor._source_colors else 'uniform',material=actor._material_overrides))


def apply_external_style(actor,value,*,color=None,opacity=None):
    value=normalize_external_style(value);reset=actor._material_overrides!=value['material']
    if reset:
        state=actor._property.state;rgb=state.GetColor();alpha=state.GetOpacity()
        state.DeepCopy(vtkProperty());state.SetColor(rgb);state.SetOpacity(alpha);actor._material_overrides={}
        for part in actor.external_parts:
            part.GetProperty().DeepCopy(part._external_base_property)
            part.GetProperty().SetOpacity(part._external_opacity*alpha)
        setters=dict(ambient='SetAmbient',diffuse='SetDiffuse',specular='SetSpecular',specular_power='SetSpecularPower',lighting='SetLighting')
        for key,item in value['material'].items():
            if key in setters:getattr(actor.GetProperty(),setters[key])(item)
            else:getattr(actor.GetProperty(),'Set'+key.title()+'To'+item.title())()
    if value['color_mode']=='source':restore_external_colors(actor,force=reset)
    else:set_external_color(actor,actor._property.state.GetColor() if color is None else color,force=reset)
    if opacity is not None:actor.GetProperty().SetOpacity(opacity)
