"""Explicit length-unit conversions for XYZ metadata; no Qt or pixel access."""
import math

_EXPONENTS={'m':0,'cm':-2,'mm':-3,'µm':-6,'μm':-6,'um':-6,'nm':-9}


def validate_spacing(values):
    try:
        original=tuple(values)
        if len(original)!=3 or any(isinstance(value,bool) for value in original):raise ValueError()
        spacing=tuple(float(value) for value in original)
    except (TypeError,ValueError,OverflowError):
        raise ValueError('XYZ体素间距必须为三个有限正数。') from None
    if not all(math.isfinite(value) and value>0 for value in spacing):
        raise ValueError('XYZ体素间距必须为三个有限正数。')
    return spacing


def saved_calibration(record, fallback=None):
    """Read spacing and the calibrated axes from saved display metadata."""
    provenance=record.get('spatial_provenance',fallback if fallback is not None else {})
    if not isinstance(provenance,dict):raise ValueError('空间标定记录无效。')
    axes=provenance.get('calibrated_axes',[])
    if not isinstance(axes,list) or any(axis not in ('X','Y','Z') for axis in axes):
        raise ValueError('空间标定坐标轴无效。')
    if 'calibration_before' in provenance and not isinstance(provenance['calibration_before'],dict):
        raise ValueError('原始空间标定记录无效。')
    calibration=dict(spatial_provenance=provenance)
    if 'spacing' in record or 'unit' in record:
        unit=record.get('unit')
        if not isinstance(unit,str) or not unit.strip():raise ValueError('空间单位无效。')
        calibration.update(spacing=validate_spacing(record.get('spacing')),unit=unit)
    return calibration


def _unit(value):
    return value.strip() if isinstance(value,str) else None


def can_convert_units(source,target):
    return _unit(source) in _EXPONENTS and _unit(target) in _EXPONENTS


def convert_spacing(values,source,target):
    """Convert finite positive XYZ values, rejecting unknown scales and overflow."""
    spacing=validate_spacing(values)
    if not can_convert_units(source,target):
        raise ValueError('只能换算m、cm、mm、µm、nm；px或自定义单位需手工指定物理间距。')
    factor=10.0**(_EXPONENTS[_unit(source)]-_EXPONENTS[_unit(target)])
    if factor==1:return spacing
    return validate_spacing(tuple(value*factor for value in spacing))


def calibration_conflict(reference, actual, *, axes='XYZ'):
    """Compare the declared spacing on the relevant axes in a common unit."""
    relevant = set(axes)
    expected_axes = relevant.intersection(reference['calibrated_axes'])
    actual_axes = relevant.intersection(actual['calibrated_axes'])
    if expected_axes != actual_axes:
        expected = ''.join(sorted(expected_axes)) or '未标定'
        found = ''.join(sorted(actual_axes)) or '未标定'
        return f'空间标定轴不同（应为 {expected}，实际 {found}）'
    if not expected_axes:
        return ''
    expected, spacing = reference['spacing_xyz'], actual['spacing_xyz']
    unit, actual_unit = reference['unit'], actual['unit']
    try:
        converted = convert_spacing(spacing, actual_unit, unit) if actual_unit != unit else spacing
    except ValueError:
        return f'空间标定单位不一致（应为 {unit}，实际 {actual_unit}）'
    indices = [i for i, axis in enumerate('XYZ') if axis in expected_axes]
    if any(not math.isclose(converted[i], expected[i], rel_tol=1e-9) for i in indices):
        checked = ' / '.join('XYZ'[i] for i in indices)
        target = ' / '.join(f'{expected[i]:g}' for i in indices)
        values = ' / '.join(f'{spacing[i]:g}' for i in indices)
        return f'空间标定间距不一致（{checked}：应为 {target} {unit}，实际 {values} {actual_unit}）'
    return ''
