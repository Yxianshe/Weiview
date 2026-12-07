"""Embedded static External objects and source-relative placement; CPU only."""
from collections.abc import Mapping
from copy import deepcopy
import json,re
import numpy as np
from weiview.measurements.calibration_core import can_convert_units, convert_spacing
from weiview.scene.geometry_scene import geometry_from_text

ARRAY_KEYS=('external_source',)
RECORD_KEYS=('external_meta',)
_BLOCK=262144


def _check(cancel):
    if cancel is not None and cancel():raise InterruptedError('外部对象准备已取消。')


def _factor(value):
    try:
        if isinstance(value,(bool,np.bool_)):raise ValueError()
        value=float(value)
    except (TypeError,ValueError,OverflowError):raise ValueError('单位比例需要有限正数。') from None
    if not np.isfinite(value) or value<=0:raise ValueError('单位比例需要有限正数。')
    return value


def _vector(value,scale=False):
    try:
        if isinstance(value,(str,bytes)):raise ValueError()
        value=tuple(value)
        if len(value)!=3 or any(isinstance(v,(bool,np.bool_)) for v in value):raise ValueError()
        array=np.asarray(value,dtype=float)
        if array.shape!=(3,) or not np.isfinite(array).all() or (scale and np.any(array==0)):raise ValueError()
    except (TypeError,ValueError,OverflowError):raise ValueError('位置/角度需要三个有限数，缩放不能为零。') from None
    return array.tolist()


def _placement(value):
    if not isinstance(value,Mapping) or set(value)-{'translation','rotation','scale','fix_ratio'}:
        raise ValueError('外部对象位置参数无效。')
    fixed=value.get('fix_ratio',True)
    if type(fixed) is not bool:raise ValueError('等比例选项必须为布尔值。')
    return dict(translation=_vector(value.get('translation',[0,0,0])),
        rotation=_vector(value.get('rotation',[0,0,0])),scale=_vector(value.get('scale',[1,1,1]),True),fix_ratio=fixed)


def normalize_placement(value):
    """Validate detached editor/gesture drafts without reading source geometry."""
    return _placement(value)


def resolve_unit_scale(coordinate_unit,target_unit,unit_scale=None):
    if not isinstance(target_unit,str) or not target_unit.strip() or not isinstance(coordinate_unit,str) or not coordinate_unit.strip():
        raise ValueError('外部坐标和目标长度单位不能为空。')
    coordinate_unit=coordinate_unit.strip();target_unit=target_unit.strip()
    if unit_scale is None:
        if coordinate_unit==target_unit:unit_scale=1.
        elif can_convert_units(coordinate_unit,target_unit):unit_scale=convert_spacing([1,1,1],coordinate_unit,target_unit)[0]
        else:raise ValueError('未知单位换算需要明确指定坐标到图像的正比例。')
    return _factor(unit_scale)


def source_unit_hint(text):
    """Visible initial choice from this exporter's explicit per-object comments."""
    units=[]
    for line in re.findall(r'^\s*# Object (.*)$',text,re.MULTILINE):
        try:value=json.loads(line).get('unit')
        except (ValueError,AttributeError):continue
        if isinstance(value,str) and value.strip():units.append(value.strip())
    if not units:return None
    first=units[0]
    for unit in units[1:]:
        try:factor=resolve_unit_scale(unit,first)
        except ValueError:return None
        if factor!=1:return None
    return first


def _borrow(value):
    if isinstance(value,np.ndarray):
        if value.flags.writeable:value=value.copy();value.setflags(write=False)
        return value
    if isinstance(value,dict):return {key:_borrow(item) for key,item in value.items()}
    if isinstance(value,list):return [_borrow(item) for item in value]
    if isinstance(value,tuple):return tuple(_borrow(item) for item in value)
    return deepcopy(value)


def _bounds(objects,matrices,cancel=None):
    low=np.full(3,np.inf);high=np.full(3,-np.inf);found=False
    for obj,matrix in zip(objects,matrices):
        if matrix.shape!=(4,4) or not np.isfinite(matrix).all() or not np.array_equal(matrix[3],[0,0,0,1]):
            raise ValueError('外部对象需要有限仿射变换。')
        for start in range(0,len(obj['indices']),_BLOCK):
            _check(cancel)
            with np.errstate(over='ignore',invalid='ignore'):
                points=obj['vertices'][obj['indices'][start:start+_BLOCK]]@matrix[:3,:3].T+matrix[:3,3]
            if not np.isfinite(points).all():raise ValueError('外部对象变换后的坐标不是有限数。')
            low=np.minimum(low,points.min(0));high=np.maximum(high,points.max(0));found=True
    if not found:raise ValueError('外部文件没有可显示的几何面。')
    return np.column_stack((low,high))


def prepare_external(scene,target_unit,*,coordinate_unit='m',unit_scale=None,cancel=None):
    """Own metadata and embed source; borrow immutable arrays from the reader.

    coordinate_unit interprets parsed world numbers. An explicit unit_scale
    overrides conversion, including custom/px mappings; no image data are read.
    """
    _check(cancel)
    if not isinstance(scene,dict) or not isinstance(scene.get('source_text'),str) or not isinstance(scene.get('objects'),list):
        raise ValueError('外部对象需要读取器产生的完整场景。')
    unit_scale=resolve_unit_scale(coordinate_unit,target_unit,unit_scale)
    target_unit=target_unit.strip();coordinate_unit=coordinate_unit.strip()
    scene=_borrow(scene);matrix=np.diag([unit_scale,unit_scale,unit_scale,1.])
    bounds=_bounds(scene['objects'],[matrix@obj['matrix'] for obj in scene['objects']],cancel)
    center=bounds[:,0]*.5+bounds[:,1]*.5;center.setflags(write=False)
    meta=dict(version=1,source=str(scene.get('source','')),format=scene['format'],coordinate_unit=coordinate_unit,
        target_unit=target_unit,unit_scale=unit_scale,placement=_placement({}))
    return dict(rows=[],external_source=np.frombuffer(scene['source_text'].encode('utf-8'),dtype=np.uint8),
        external_meta=meta,external_scene=scene,_external_center=center)


def place_external(result,placement):
    """Return a detached placement; geometry/source arrays are not read or copied."""
    value=_placement(placement)
    meta=deepcopy(result['external_meta']);meta['placement']=value
    return dict(result,external_meta=meta)


def external_placement_matrix(result):
    """One target-unit placement for a composite actor, independent of children."""
    meta=result['external_meta'];value=_placement(meta['placement'])
    x,y,z=np.deg2rad(value['rotation']);cx,sx=np.cos(x),np.sin(x);cy,sy=np.cos(y),np.sin(y);cz,sz=np.cos(z),np.sin(z)
    rx=np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
    ry=np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])
    rz=np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])
    linear=rz@ry@rx@np.diag(value['scale']);center=result['_external_center']
    placement=np.eye(4);placement[:3,:3]=linear
    placement[:3,3]=center+value['translation']-linear@center
    return placement


def external_matrices(result):
    """Source-relative final matrices, no vertex scan or parser work per edit."""
    placement=external_placement_matrix(result)
    units=np.diag([result['external_meta']['unit_scale']]*3+[1.])
    return tuple(placement@units@obj['matrix'] for obj in result['external_scene']['objects'])


def external_bounds(result,*,cancel=None):
    """Exact target-unit bounds of referenced vertices, evaluated in chunks."""
    _check(cancel)
    return _bounds(result['external_scene']['objects'],external_matrices(result),cancel)


def restore_external(result,*,cancel=None):
    """Restore from embedded text and JSON metadata; never open source paths."""
    _check(cancel);source=np.asarray(result.get('external_source'));meta=result.get('external_meta')
    required={'version','source','format','coordinate_unit','target_unit','unit_scale','placement'}
    if (source.dtype!=np.uint8 or source.ndim!=1 or not isinstance(meta,dict)
            or not required<=set(meta) or type(meta['version']) is not int or meta['version']!=1):
        raise ValueError('外部对象归档版本或原文数组无效。')
    placement=_placement(meta['placement'])
    try:text=source.tobytes().decode('utf-8')
    except UnicodeDecodeError:raise ValueError('外部对象归档不是有效UTF-8文本。') from None
    scene=geometry_from_text(text,source=meta['source'],cancel=cancel)
    if scene['format']!=meta['format']:raise ValueError('外部对象归档格式与原文不一致。')
    prepared=prepare_external(scene,meta['target_unit'],coordinate_unit=meta['coordinate_unit'],unit_scale=_factor(meta['unit_scale']),cancel=cancel)
    return place_external(prepared,placement)
