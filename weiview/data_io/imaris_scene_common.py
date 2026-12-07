"""Shared original-scene mapping and numeric archive; no Qt or pixel reads."""
import base64
import io
import numpy as np
from weiview.measurements.calibration_core import convert_spacing, validate_spacing
from weiview.data_io.imaris_scene import _check


_DEFAULTS = dict(alignment_confirmed=False, channel=0, frame=0, name=None,
                 source_unit=None, origin_mode='physical', image_unit=None,
                 offset_xyz=(0., 0., 0.), allow_outside=False)


def _factor(source, target):
    return 1. if source == target else convert_spacing((1., 1., 1.), source, target)[0]


def _parameters(parameters, target):
    if not isinstance(parameters, dict) or parameters.keys() - _DEFAULTS.keys():
        raise ValueError('Imaris 场景导入参数字段无效。')
    p = dict(_DEFAULTS, **parameters)
    shape = target['shape']
    if len(shape) != 5 or any(type(n) is not int or n <= 0 for n in shape):
        raise ValueError('目标须为非空 TCZYX 网格。')
    spacing = validate_spacing(target['spacing'])
    unit = target['unit']
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError('目标长度单位不能为空。')
    if p['alignment_confirmed'] is not True:
        raise ValueError('请明确确认来源坐标、方向及目标通道/时间对齐。')
    if type(p['allow_outside']) is not bool or p['origin_mode'] not in ('physical', 'image_centers'):
        raise ValueError('坐标原点模式或图像外节点开关无效。')
    for key, size in [('channel', shape[1]), ('frame', shape[0])]:
        if type(p[key]) is not int or not 0 <= p[key] < size:
            raise ValueError('目标通道/时间超出范围。')
    offset = tuple(p['offset_xyz'])
    if len(offset) != 3 or any(isinstance(v, (bool, np.bool_)) for v in offset):
        raise ValueError('XYZ平移须为三个有限数值。')
    p['offset_xyz'] = [float(v) for v in offset]
    if not np.isfinite(p['offset_xyz']).all():
        raise ValueError('XYZ平移须为三个有限数值。')
    for key in ('name', 'source_unit', 'image_unit'):
        if p[key] is not None:
            if not isinstance(p[key], str) or not p[key].strip():
                raise ValueError('名称及显式单位必须为非空字符串。')
            p[key] = p[key].strip()
    return p, spacing, unit.strip()


def _declared_unit(declared, supplied, name):
    if declared:
        if supplied is not None and _factor(supplied, declared) != 1:
            raise ValueError(name + '与文件声明单位不同，不能静默重新解释。')
        return declared
    if supplied is None:
        raise ValueError(name + '未声明，请明确指定单位。')
    return supplied


def _plain(value):
    if isinstance(value, bytes): return value.decode('utf-8').rstrip('\0')
    if isinstance(value, np.generic): return _plain(value.item())
    if isinstance(value, np.ndarray): return _plain(value.tolist())
    if isinstance(value, dict): return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [_plain(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value): return dict(special_float=str(value))
    return value


def _clean_dtype(dtype):
    info = {}; metadata = dict(dtype.metadata or {})
    if metadata: info['metadata'] = _plain(metadata)
    if dtype.names:
        cleaned = {}; hints = {}
        for name in dtype.names:
            clean, hint = _clean_dtype(dtype.fields[name][0]); cleaned[name] = clean
            if hint: hints[name] = hint
        if hints: info['fields'] = hints
        return np.dtype(dict(names=list(dtype.names), formats=[cleaned[n] for n in dtype.names],
                             offsets=[dtype.fields[n][1] for n in dtype.names], itemsize=dtype.itemsize)), info
    if dtype.subdtype:
        clean, hint = _clean_dtype(dtype.subdtype[0])
        if hint: info['base'] = hint
        return np.dtype((clean, dtype.subdtype[1])), info
    return np.dtype(dtype.str), info


def _archive(tables, cancel):
    clean = {}; hints = {}
    for name, array in tables.items():
        _check(cancel)
        dtype, hint = _clean_dtype(array.dtype); clean[name] = array.view(dtype)
        if hint: hints[name] = hint
    stream = io.BytesIO(); np.savez_compressed(stream, **clean); _check(cancel)
    return base64.b64encode(stream.getvalue()).decode('ascii'), hints


def _unarchive(encoded):
    with np.load(io.BytesIO(base64.b64decode(encoded, validate=True)), allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    for array in arrays.values(): array.setflags(write=False)
    return arrays


def map_geometry(catalog, p, target, spacing, unit, points, radii):
    """Apply the same explicit source/target affine and rendering bounds to classes."""
    factor = _factor(p['source_unit'], unit)
    center_offset = np.zeros(3)
    if p['origin_mode'] == 'image_centers':
        low, high = catalog['image_origin_xyz'], catalog['image_extent_max_xyz']
        if catalog['image'] is None or low is None or high is None:
            raise ValueError('来源缺少明确图像边界，请使用物理坐标和显式平移。')
        p['image_unit'] = _declared_unit(catalog['image_unit'], p['image_unit'], '源图像单位')
        low = np.asarray(low)
        source_spacing = validate_spacing((np.asarray(high)-low) / np.asarray(catalog['image']['shape_tczyx'][-3:][::-1]))
        center_offset = (low + np.asarray(source_spacing)/2) * _factor(p['image_unit'], unit)
    with np.errstate(over='ignore', invalid='ignore', under='ignore'):
        points = points * factor - center_offset + np.asarray(p['offset_xyz']); radii *= factor
    for array in (points, radii):
        if not np.isfinite(array).all() or np.any(np.abs(array) > np.finfo(np.float32).max):
            raise ValueError('坐标/半径超出三维显示的有限范围。')
        with np.errstate(under='ignore'):
            if np.any((array != 0) & (array.astype(np.float32) == 0)):
                raise ValueError('坐标/半径低于三维显示精度。')
    if np.any(radii < 0): raise ValueError('来源半径不能为负。')
    lower = -np.asarray(spacing)/2; upper = (np.asarray(target['shape'][-3:][::-1])-.5)*spacing
    tolerance = 8*np.finfo(float).eps*np.maximum(np.abs(lower), np.abs(upper))
    outside = int(np.any((points < lower-tolerance) | (points > upper+tolerance), axis=1).sum())
    if outside and not p['allow_outside']:
        raise ValueError(f'{outside}个节点中心在目标图像范围外，请检查对齐或明确允许。')
    return points, radii, factor, center_offset, outside
