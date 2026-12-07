"""Static external polygon scenes with immutable source arrays; CPU only."""
from pathlib import Path
import numpy as np
from weiview.scene.geometry_text import parse_geometry_text, _check


def _readonly(value,dtype=float,components=None):
    array=np.asarray(value,dtype=dtype)
    array.setflags(write=False)
    if components is not None:
        if array.size%components:raise ValueError('外部几何属性维数不匹配。')
        array=array.reshape(-1,components)
    if not np.isfinite(array).all():raise ValueError('外部几何含非有限数。')
    array.setflags(write=False);return array


def _translation(value):
    matrix=np.eye(4);matrix[:3,3]=value;return matrix


def _rotation(value):
    axis=np.asarray(value[:3],float);angle=float(value[3]);length=np.linalg.norm(axis)
    if not np.isfinite(value).all():raise ValueError('外部几何旋转不是有限数。')
    if angle==0:return np.eye(4)
    if length==0:raise ValueError('非零旋转需要有效的轴。')
    x,y,z=axis/length;c=np.cos(angle);s=np.sin(angle)
    cross=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    matrix=np.eye(4);matrix[:3,:3]=c*np.eye(3)+(1-c)*np.outer(axis/length,axis/length)+s*cross
    return matrix


def _transform(fields,iv=False):
    translation=fields.get('translation',[0,0,0]);center=np.asarray(fields.get('center',[0,0,0]))
    rotation=_rotation(fields.get('rotation',[0,0,1,0]));orientation=_rotation(fields.get('scaleOrientation',[0,0,1,0]))
    scale=np.eye(4);scale[np.arange(3),np.arange(3)]=fields.get('scaleFactor' if iv else 'scale',[1,1,1])
    return _translation(translation)@_translation(center)@rotation@orientation@scale@orientation.T@_translation(-center)


def _material(node=None,iv=False):
    if node is not None and node['type']!='Material':raise ValueError('外部材质节点类型无效。')
    fields=node['fields'] if node is not None else {}
    result={}
    for key,default in (('diffuseColor',[.8,.8,.8]),('specularColor',[0,0,0]),('emissiveColor',[0,0,0])):
        result[{'diffuseColor':'diffuse_color','specularColor':'specular_color','emissiveColor':'emissive_color'}[key]]=_readonly(fields.get(key,default),components=3)
    if iv:result['ambient_color']=_readonly(fields.get('ambientColor',[.2,.2,.2]),components=3)
    else:result['ambient_intensity']=_readonly([fields.get('ambientIntensity',.2)])
    for key,default in (('transparency',0.),('shininess',.2)):
        value=fields.get(key,[default] if iv else default)
        result[key]=_readonly(value if iv else [value])
    if any(np.any((array<0)|(array>1)) for array in result.values()):raise ValueError('外部材质数值需要在0至1范围。')
    return result


def _texture_transform(fields,iv=False):
    center=np.asarray(fields.get('center',[0,0]),float);translation=np.asarray(fields.get('translation',[0,0]),float)
    angle=fields.get('rotation',0.);c,s=np.cos(angle),np.sin(angle)
    rotation=np.array([[c,-s],[s,c]]);scale=np.asarray(fields.get('scaleFactor' if iv else 'scale',[1,1]),float)
    matrix=np.eye(3);matrix[:2,:2]=rotation@np.diag(scale)
    matrix[:2,2]=translation+center-matrix[:2,:2]@center
    return matrix


def _polygons(values,point_count):
    raw=np.asarray(values,dtype=np.int64)
    if raw.ndim!=1:raise ValueError('面索引需要一维整数。')
    if np.any(raw < -1) or np.any(raw>=point_count):raise ValueError('外部多边形顶点索引越界。')
    ends=np.flatnonzero(raw==-1)
    if raw.size and raw[-1]!=-1:ends=np.append(ends,len(raw))
    counts=np.diff(np.r_[-1,ends])-1
    if np.any((counts>0)&(counts<3)):raise ValueError('一个多边形至少需要三个顶点。')
    counts=counts[counts>0]
    offsets=np.empty(len(counts)+1,np.int64);offsets[0]=0
    np.cumsum(counts,out=offsets[1:]);indices=raw[raw!=-1]
    offsets.setflags(write=False);indices.setflags(write=False)
    return offsets,indices


def _mapping(raw,vertex,offsets,indices,count):
    if vertex:
        if raw:
            mapped_offsets,mapped=_polygons(raw,count)
            if not np.array_equal(mapped_offsets,offsets):raise ValueError('逐顶点属性和几何面的布局不一致。')
        else:mapped=indices
    else:mapped=_readonly(raw if raw else np.arange(len(offsets)-1),np.int64)
    if (not vertex and len(mapped)<len(offsets)-1) or np.any(mapped<0) or np.any(mapped>=count):
        raise ValueError('外部几何属性索引越界或数量不符。')
    if not vertex:mapped=mapped[:len(offsets)-1]
    return mapped


_BINDINGS={'OVERALL':'overall','PER_FACE':'face','PER_FACE_INDEXED':'face_indexed',
           'PER_VERTEX':'vertex','PER_VERTEX_INDEXED':'vertex_indexed'}
_UNITS={'METERS':1.,'CENTIMETERS':.01,'MILLIMETERS':.001,'MICRONS':1e-6,
        'MICROMETERS':1e-6,'NANOMETERS':1e-9,'KILOMETERS':1000.,'INCHES':.0254,
        'FEET':.3048,'YARDS':.9144,'MILES':1609.344}
_HINTS=dict(vertexOrdering='UNKNOWN_ORDERING',shapeType='UNKNOWN_SHAPE_TYPE',faceType='CONVEX',creaseAngle=0.)


class _Scene:
    def __init__(self,parsed,cancel):
        self.parsed,self.cancel=parsed,cancel;self.objects=[];self.arrays={}

    def array(self,node,key,components):
        if node is None:return None
        cache=(id(node),key,components)
        if cache not in self.arrays:self.arrays[cache]=_readonly(node['fields'].get(key,[]),components=components)
        return self.arrays[cache]

    def base_state(self):
        return dict(matrix=np.eye(4),coord=None,normal=None,texcoord=None,texture=None,
            material=_material(iv=True),material_binding='overall',normal_binding='vertex_indexed',
            texcoord_binding='vertex_indexed',texture_matrix=np.eye(3),hints=dict(_HINTS),unit_scale=1.,label=None,light_model='PHONG')

    def emit(self,node,state,path,shape=None):
        _check(self.cancel);fields=node['fields'];vrml=self.parsed['format']=='VRML2'
        coordinate=fields.get('coord') if vrml else state['coord']
        if coordinate is not None and coordinate['type'] not in ('Coordinate','Coordinate3'):raise ValueError('几何坐标节点类型不符。')
        points=self.array(coordinate,'point',3)
        if points is None:points=_readonly([],components=3)
        raw=fields.get('coordIndex',[])
        if node['type']=='FaceSet':
            start=fields.get('startIndex',0);raw=[]
            for count in fields.get('numVertices',[-1]):
                if count==-1:count=len(points)-start
                if count<3 or start<0 or start+count>len(points):raise ValueError('FaceSet顶点数量或起点无效。')
                raw.extend(range(start,start+count));raw.append(-1);start+=count
        offsets,indices=_polygons(raw,len(points));hints=state['hints']
        matrix=_readonly(state['matrix'].copy())
        if not np.array_equal(matrix[3],[0,0,0,1]):raise ValueError('外部几何变换不是仿射矩阵。')
        obj=dict(name=(shape or node).get('name') or state.get('label') or node.get('name') or f'Object {len(self.objects)+1}',
            path=list(path),source_index=len(self.objects),vertices=points,offsets=offsets,indices=indices,
            matrix=matrix,unit='m',ccw=fields.get('ccw',True) if vrml else {'CLOCKWISE':False,'COUNTERCLOCKWISE':True,'UNKNOWN_ORDERING':None}[hints['vertexOrdering']],
            solid=fields.get('solid',True if vrml else hints.get('shapeType')=='SOLID'),convex=fields.get('convex',True if vrml else hints.get('faceType')=='CONVEX'),
            crease_angle=fields.get('creaseAngle',hints.get('creaseAngle',0.)),material=state['material'],
            material_binding=state['material_binding'],texture=state.get('texture'),texture_matrix=_readonly(state['texture_matrix'].copy()),light_model=state['light_model'],
            vertex_ordering=hints['vertexOrdering'] if not vrml else None)
        if vrml:
            appearance=(shape or {}).get('fields',{}).get('appearance')
            if appearance is not None:
                if appearance['type']!='Appearance':raise ValueError('Shape外观类型无效。')
                a=appearance['fields'];material=a.get('material');obj['material']=_material(material);texture=a.get('texture')
                if texture is not None and texture['type']!='ImageTexture':raise ValueError('纹理节点尚未支持。')
                obj['texture']=dict(url=list(texture['fields'].get('url',[])),repeatS=texture['fields'].get('repeatS',True),repeatT=texture['fields'].get('repeatT',True)) if texture is not None else None
                transform=a.get('textureTransform')
                if transform is not None:
                    if transform['type']!='TextureTransform':raise ValueError('纹理变换节点类型不符。')
                    obj['texture_matrix']=_readonly(_texture_transform(transform['fields']))
            else:material=None;obj['material']=_material()
            obj['light_model']='PHONG' if material is not None else 'BASE_COLOR'
            if material is None:obj['material']['diffuse_color']=_readonly([1.,1.,1.],components=3)
            normal=fields.get('normal');color=fields.get('color');texcoord=fields.get('texCoord')
            if normal is not None and normal['type']!='Normal':raise ValueError('法线节点类型无效。')
            if color is not None and color['type']!='Color':raise ValueError('颜色节点类型无效。')
            if texcoord is not None and texcoord['type']!='TextureCoordinate':raise ValueError('纹理坐标节点类型无效。')
            for key,attribute,field in (('color',color,'color'),('normal',normal,'vector')):
                values=self.array(attribute,field,3)
                vertex=fields.get(key+'PerVertex',True)
                obj[key+'s']=values;obj[key+'_binding']='vertex' if vertex else 'face'
                obj[key+'_indices']=_mapping(fields.get(key+'Index',[]),vertex,offsets,indices,len(values)) if values is not None else None
        else:
            normal=state['normal'];texcoord=state['texcoord'];obj['colors']=None;obj['color_binding']=None;obj['color_indices']=None
            values=self.array(normal,'vector',3);binding=state['normal_binding']
            obj['normals']=values;obj['normal_binding']=binding.removesuffix('_indexed')
            obj['normal_indices']=self.iv_mapping(binding,fields.get('normalIndex',[]),offsets,indices,len(values),node['type']=='FaceSet') if values is not None else None
            binding=state['material_binding'];count=max(len(array) for array in obj['material'].values())
            obj['material_indices']=self.iv_mapping(binding,fields.get('materialIndex',[]),offsets,indices,count,node['type']=='FaceSet')
        uv=self.array(texcoord,'point',2);obj['texcoords']=uv
        obj['texcoord_indices']=(_mapping(fields.get('texCoordIndex',[]),True,offsets,indices,len(uv)) if vrml
            else self.iv_mapping(state['texcoord_binding'],fields.get('textureCoordIndex',[]),offsets,indices,len(uv),node['type']=='FaceSet')) if uv is not None else None
        self.objects.append(obj)

    @staticmethod
    def iv_mapping(binding,raw,offsets,indices,count,sequential=False):
        if raw==[-1]:raw=[]
        if sequential:binding=binding.removesuffix('_indexed')
        if binding=='overall':return _readonly([0],np.int64)
        vertex=binding.startswith('vertex')
        if binding.endswith('_indexed'):return _mapping(raw,vertex,offsets,indices,count)
        length=len(indices) if vertex else len(offsets)-1
        result=_readonly(np.arange(length),np.int64)
        if len(result) and int(result[-1])>=count:raise ValueError('Inventor属性数量不足。')
        return result

    def walk(self,node,state,path=()):
        if node is None:return
        _check(self.cancel);kind=node['type'];fields=node['fields'];path=(*path,node.get('name') or kind)
        vrml=self.parsed['format']=='VRML2'
        if vrml:
            if kind in ('Group','Transform'):
                nested=dict(state)
                if kind=='Transform':nested['matrix']=state['matrix']@_transform(fields)
                for child in fields.get('children',[]):self.walk(child,nested,path)
            elif kind=='Shape':
                geometry=fields.get('geometry')
                if geometry is not None:
                    if geometry['type']!='IndexedFaceSet':raise ValueError('尚未支持该外部几何类型。')
                    self.emit(geometry,state,path,node)
            elif kind=='Switch':
                choice=fields.get('choice',[]);index=fields.get('whichChoice',-1)
                if 0<=index<len(choice):self.walk(choice[index],state,path)
            elif kind!='WorldInfo':raise ValueError('该VRML节点不能独立作为静态场景对象：'+kind)
            return
        if kind in ('Separator','Group','TransformSeparator'):
            nested=dict(state) if kind=='Separator' else state
            old_matrix=state['matrix']
            for child in node['children']:self.walk(child,nested,path)
            if kind=='TransformSeparator':state['matrix']=old_matrix
        elif kind in ('Coordinate3','Normal','TextureCoordinate2'):
            state[{'Coordinate3':'coord','Normal':'normal','TextureCoordinate2':'texcoord'}[kind]]=node
        elif kind=='Material':state['material']=_material(node,True)
        elif kind=='BaseColor':state['material']={**state['material'],'diffuse_color':self.array(node,'rgb',3)}
        elif kind in ('MaterialBinding','NormalBinding','TextureCoordinateBinding'):
            value=fields.get('value','OVERALL' if kind=='MaterialBinding' else 'PER_VERTEX_INDEXED')
            if value not in _BINDINGS:raise ValueError('尚未支持的Inventor属性绑定：'+value)
            state[{'MaterialBinding':'material_binding','NormalBinding':'normal_binding','TextureCoordinateBinding':'texcoord_binding'}[kind]]=_BINDINGS[value]
        elif kind=='ShapeHints':
            choices=dict(vertexOrdering=('UNKNOWN_ORDERING','CLOCKWISE','COUNTERCLOCKWISE'),shapeType=('UNKNOWN_SHAPE_TYPE','SOLID'),faceType=('UNKNOWN_FACE_TYPE','CONVEX'))
            if any(key in fields and fields[key] not in values for key,values in choices.items()):raise ValueError('Inventor面提示枚举值无效。')
            state['hints']={**_HINTS,**fields}
        elif kind in ('Translation','Rotation','Scale','Transform','MatrixTransform'):
            if kind=='Translation':matrix=_translation(fields.get('translation',[0,0,0]))
            elif kind=='Rotation':matrix=_rotation(fields.get('rotation',[0,0,1,0]))
            elif kind=='Scale':matrix=np.diag([*fields.get('scaleFactor',[1,1,1]),1])
            elif kind=='Transform':matrix=_transform(fields,True)
            else:matrix=np.asarray(fields.get('matrix',np.eye(4).ravel())).reshape(4,4).T
            state['matrix']=state['matrix']@matrix
        elif kind=='Units':
            unit=fields.get('units','METERS')
            if unit not in _UNITS:raise ValueError('暂不支持的Inventor长度单位：'+unit)
            scale=_UNITS[unit]/state['unit_scale'];state['matrix']=state['matrix']@np.diag([scale,scale,scale,1]);state['unit_scale']=_UNITS[unit]
        elif kind in ('IndexedFaceSet','FaceSet'):self.emit(node,state,path)
        elif kind=='Label':state['label']=fields.get('label')
        elif kind=='Texture2':state['texture']=dict(fields)
        elif kind=='Texture2Transform':state['texture_matrix']=state['texture_matrix']@_texture_transform(fields,True)
        elif kind=='LightModel':
            model=fields.get('model','PHONG')
            if model not in ('PHONG','BASE_COLOR'):raise ValueError('Inventor光照模型无效。')
            state['light_model']=model
        elif kind=='Info':pass
        else:raise ValueError('该Inventor节点尚未实现静态语义：'+kind)


def geometry_from_text(text,*,source='',cancel=None):
    """Evaluate supported text, including embedded source with no file access.

    Positions stay in local coordinates. Matrix maps to standard metres;
    applications must explicitly map source units to their dataset convention.
    Text is preserved so unsupported future metadata are not reconstructed.
    """
    _check(cancel)
    parsed=parse_geometry_text(text,cancel=cancel);scene=_Scene(parsed,cancel)
    state=scene.base_state()
    for node in parsed['nodes']:scene.walk(node,state)
    return dict(source=str(source),source_text=text,format=parsed['format'],objects=scene.objects)


def read_geometry(path,*,cancel=None):
    """Read one source file; all semantics belong to geometry_from_text."""
    _check(cancel);path=Path(path)
    return geometry_from_text(path.read_bytes().decode('utf-8'),source=str(path.resolve()),cancel=cancel)
