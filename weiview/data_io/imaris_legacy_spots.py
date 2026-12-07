"""Observed Imaris7 Scene Points geometry, with original tables/XML snapshots."""
import base64
from copy import deepcopy
import re
import xml.etree.ElementTree as ET
import numpy as np
from weiview.data_io.imaris_scene import inspect_scene, _check
from weiview.data_io.imaris_scene_common import _parameters, _declared_unit, _plain, _archive, _unarchive, map_geometry


def support_error(obj):
    """Only the observed three-table static legacy layout, metadata alone."""
    if obj['kind']!='spots' or not obj['source_path'].startswith('Scene/Content/'):
        return '当前仅验证旧 Scene Spots；Scene8 斑点布局尚未映射。'
    tables=obj['datasets']
    if set(tables)!={'CoordsXYZR','Time','TimeInfos'}:
        return '来源不是已验证的三表旧 Scene Spots 布局；未知连接或其它表尚未映射。'
    coords,time,infos=[tables[n] for n in ('CoordsXYZR','Time','TimeInfos')]
    if any(entry['fields'] for entry in (coords,time,infos)):
        return '来源三表不是已验证的普通数组布局，复合字段尚未映射。'
    shape=coords['shape']
    if (len(shape)!=2 or shape[1]!=4 or np.dtype(coords['dtype']).kind!='f'
            or time['shape']!=[shape[0],1] or np.dtype(time['dtype']).kind not in 'iu'):
        return '来源 CoordsXYZR/Time 形状或数值类型与已验证布局不符。'
    if infos['shape']!=[1] or np.dtype(infos['dtype']).kind!='S':
        return '当前仅验证静态 Scene Spots；多时间记录不能折叠导入。'
    return None


def _xml_display(raw,source_id):
    """Use exact HDF5 object ID references; never infer identity from a name."""
    if not raw:return {},[]
    try:root=ET.fromstring(raw)
    except ET.ParseError:raise ValueError('来源 Scene XML 无法解析，未导入对象。') from None
    matched=[]
    for viewer in root.iter('bpPointsViewer'):
        identity=viewer.find('bpPointsId')
        if identity is not None:
            text=identity.get('Value','')
            if re.fullmatch(r'[0-9]+',text) and int(text)==source_id:matched.append(viewer)
    if len(matched)!=1:raise ValueError('Scene XML 中原始对象ID对应缺失或重复，不能按名称猜测显示属性。')
    viewer=matched[0];component=viewer.find('bpSurfaceComponent');display={};notes=[]
    if component is not None:
        hidden=component.findtext('isHidden')
        if hidden is not None:
            if hidden not in ('true','false'):raise ValueError('来源对象隐藏状态无效。')
            display['visible']=hidden=='false'
        material=component.find('material')
        if material is not None:
            def values(name,count):
                text=material.findtext(name)
                if text is None:return None
                try:values=[float(s) for s in text.translate(str.maketrans('','','() ')).split(',')]
                except ValueError:raise ValueError('来源显示材质数值无效。') from None
                if len(values)!=count or not np.isfinite(values).all() or any(v<0 or v>1 for v in values):
                    raise ValueError('来源显示材质数值无效。')
                return values
            color=values('diffuseColor',3);transparency=values('transparency',1)
            if color is not None:display['color']=color
            if transparency is not None:display['opacity']=1-transparency[0]
    properties=viewer.find('bpPointsProperties')
    if properties is not None:
        style=properties.get('mStyle')
        if style in ('eSphere','eCenterPoint'):
            from weiview.spots.spot_display import validate_spot_display
            display['spot_display']=validate_spot_display(dict(mode='points' if style=='eCenterPoint' else 'spheres',
                                                              point_size=float(properties.get('mCenterPointSize','5'))))
        elif style:notes.append('原始显示模式 '+style+' 尚未映射，当前以斑点球体显示；原始XML保留。')
        scale=properties.get('mRadiusScale')
        if scale is not None:
            from weiview.spots.spot_display import validate_spot_scale
            display['spot_display_scale']=validate_spot_scale(float(scale))
    return display,notes


def source_tables(result):
    """Detached readonly original tables; edits to current spots do not replace them."""
    return _unarchive(result['imaris_import']['source_tables_npz'])


def prepare_import(path,source_path,parameters,target, *, cancel=None):
    _parameters(parameters,target);_check(cancel)
    return _prepare_from_catalog(inspect_scene(path,cancel=cancel),source_path,parameters,target,cancel=cancel)


def _prepare_from_catalog(catalog,source_path,parameters,target, *, cancel=None):
    p,spacing,unit=_parameters(parameters,target);_check(cancel)
    obj=next((o for o in catalog['objects'] if o['source_path']==source_path),None)
    if obj is None:raise ValueError('所选旧 Scene Spots 不在目录中。')
    error=support_error(obj)
    if error:raise ValueError(error)
    p['source_unit']=_declared_unit(obj['unit'],p['source_unit'],'场景对象单位')
    import h5py
    with h5py.File(catalog['path'],'r') as file:
        group=file[source_path];tables={}
        for name in ('CoordsXYZR','Time','TimeInfos'):
            _check(cancel);tables[name]=group[name][...]
        attributes={name:_plain(group.attrs[name]) for name in group.attrs}
        xml=b'';node=file.get('Scene/Data')
        if node is not None:
            if node.shape!=(1,) or h5py.check_vlen_dtype(node.dtype)!=np.dtype('int8'):
                raise ValueError('来源 Scene XML 存储布局尚未验证，不能丢弃原记录。')
            xml=node[0].tobytes()
    _check(cancel)
    if np.any(tables['Time']!=0):raise ValueError('来源含未验证的时间索引，不能折叠成静态斑点。')
    coords=tables['CoordsXYZR'].astype(float)
    points,radii,factor,center,outside=map_geometry(catalog,p,target,spacing,unit,coords[:,:3],coords[:,3])
    display,notes=_xml_display(xml,obj['source_id']);encoded,hints=_archive(tables,cancel)
    details=dict(path=catalog['path'],source_path=source_path,source_id=obj['source_id'],parameters=deepcopy(p),intensity_remeasured=False)
    meta=dict(details,target=dict(deepcopy(target),spacing=list(spacing)),source_version='Scene',source_time_id=0,
        source_point_ids='not stored; runtime IDs are original row ordinal plus1; added points have no original ordinal',
        source_attributes=attributes,source_dtype_metadata=hints,source_tables_npz=encoded,source_archive_encoding='npz-base64',
        source_scene_xml=base64.b64encode(xml).decode('ascii'),source_scene_xml_encoding='base64-original-bytes',
        source_snapshot='original import, separate from current edited geometry and measurements',
        unit_factor=factor,source_center_offset_xyz=center.tolist(),outside_nodes=outside,display_notes=notes)
    rows=[dict(id=i+1,source_index=i,x=float(point[0]),y=float(point[1]),z=float(point[2]),radius=float(radius),diameter=float(2*radius),
               frame=p['frame'],channel=p['channel'],unit=unit,measurement='imported_imaris_geometry')
          for i,(point,radius) in enumerate(zip(points,radii))]
    points.setflags(write=False);radii.setflags(write=False);_check(cancel)
    return [dict(kind='spots',name=p['name'] or obj['name'],channel=p['channel'],frame=p['frame'],
                 params=dict(imaris_import=details),result=dict(points=points,radii=radii,rows=rows,imaris_import=meta),**display)]
