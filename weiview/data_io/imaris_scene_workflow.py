"""Metadata-only selection and source-bound atomic preparation, independent of Qt."""
from pathlib import Path
import numpy as np
from weiview.data_io.imaris_scene import inspect_scene, _check
from weiview.data_io.imaris_filament_import import _prepare_from_catalog
from weiview.data_io.imaris_scene_common import _parameters, _declared_unit, _factor
from weiview.measurements.calibration_core import validate_spacing


def _state(path):
    stat=Path(path).stat()
    return dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns)


def _unchanged(catalog):
    if _state(catalog['path'])!=catalog['file_state']:
        raise ValueError('来源文件已改变，请重新选择并检查对象目录。')


def inspect_import_scene(path, *, cancel=None):
    _check(cancel);before=_state(path)
    catalog=inspect_scene(path,cancel=cancel)
    catalog['file_state']=before
    _check(cancel);_unchanged(catalog)
    return catalog


_FIELDS={
    'Vertex':('PositionX','PositionY','PositionZ','Radius'),
    'Edge':('VertexA','VertexB'), 'Time':('ID',),
    'VertexTimeOffset':('ID','IndexBegin','IndexEnd'),
    'EdgeTimeOffset':('ID','IndexBegin','IndexEnd'),
    'Filament':('ID_Time','ID','IndexVertexRoot','IndexVertexBegin','IndexVertexEnd','IndexEdgeBegin','IndexEdgeEnd'),
    'DendriteSegmentEdge':('IndexEdge',), 'SpineEdge':('IndexEdge',),
}


def support_error(obj):
    """Eligibility from table metadata only; body integrity is checked later."""
    if obj['kind']=='spots':
        from weiview.data_io.imaris_legacy_spots import support_error as spots_error
        return spots_error(obj)
    if obj['kind']=='surface':
        from weiview.data_io.imaris_surface_import import support_error as surface_error
        return surface_error(obj)
    if obj['kind']!='filaments' or not obj['source_path'].startswith('Scene8/Content/'):
        return '当前支持已验证的静态 Scene8 Filaments 与旧 Scene Spots；该对象类型尚未映射。'
    tables=obj['datasets']
    for name,fields in _FIELDS.items():
        entry=tables.get(name)
        if entry is None or entry['record_count'] is None or not set(fields)<=set(entry['fields']):
            return '来源缺少已验证的静态丝状表或字段：'+name
    if tables['Time']['record_count']!=1:
        return '多时间场景映射尚待验证，不能折叠导入。'
    for name in ('Soma/Surface','Soma/SurfaceModel','SomaTable'):
        if name in tables and np.prod(tables[name]['shape'],dtype=object):
            return '该对象含尚未映射的胞体网格，不能静默丢弃。'
    return None


def _selected(catalog,source_paths):
    paths=list(source_paths)
    if not paths or len(set(paths))!=len(paths):
        raise ValueError('请选择至少一个对象，且不能重复选择。')
    objects=[o for o in catalog['objects'] if o['source_path'] in paths]
    if len(objects)!=len(paths):raise ValueError('所选对象不在来源目录中。')
    for obj in objects:
        reason=support_error(obj)
        if reason:raise ValueError(obj['name']+'：'+reason)
    return objects


def validate_selection(catalog,source_paths,parameters,target):
    """Normalize a common draft; source_unit supplies only missing object units."""
    objects=_selected(catalog,source_paths)
    p,_,unit=_parameters(parameters,target)
    if all(obj['unit'] for obj in objects):p['source_unit']=None
    try:
        for obj in objects:
            declared=_declared_unit(obj['unit'],None if obj['unit'] else p['source_unit'],'场景对象单位')
            _factor(declared,unit)
    except ValueError as exc:
        raise ValueError(str(exc)+' 请检查来源单位及当前图像校准。') from None
    if p['origin_mode']=='image_centers':
        low=catalog.get('image_origin_xyz');high=catalog.get('image_extent_max_xyz');image=catalog['image']
        if low is None or high is None or image is None:
            raise ValueError('来源缺少明确图像边界，请使用物理坐标及显式平移。')
        validate_spacing((np.asarray(high)-low)/np.asarray(image['shape_tczyx'][-3:][::-1]))
        image_unit=_declared_unit(catalog['image_unit'],p['image_unit'],'源图像单位')
        _factor(image_unit,unit)
        p['image_unit']=image_unit
    else:p['image_unit']=None
    return p


def prepare_selection(catalog,source_paths,parameters,target, *, cancel=None):
    """Return all prepared records, or raise; the caller alone commits the batch."""
    _check(cancel);_unchanged(catalog)
    p=validate_selection(catalog,source_paths,parameters,target)
    records=[]
    for obj in _selected(catalog,source_paths):
        _check(cancel);_unchanged(catalog)
        own=dict(p,source_unit=None if obj['unit'] else p['source_unit'])
        if obj['kind']=='spots':
            from weiview.data_io.imaris_legacy_spots import _prepare_from_catalog as prepare_spots
            records.extend(prepare_spots(catalog,obj['source_path'],own,target,cancel=cancel))
        elif obj['kind']=='surface':
            from weiview.data_io.imaris_surface_import import _prepare_from_catalog as prepare_surface
            records.extend(prepare_surface(catalog,obj['source_path'],own,target,cancel=cancel))
        else:records.extend(_prepare_from_catalog(catalog,obj['source_path'],own,target,cancel=cancel))
    _check(cancel);_unchanged(catalog)
    return records
