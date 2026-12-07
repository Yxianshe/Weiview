"""Ordered volume-render choices; no Qt, VTK, scientific data or IO."""
RENDER_MODES=('mip','blend','shaded','shadow')
DEFAULT_RENDER_MODE='mip'
RENDER_MODE_LABELS=('最大强度投影 · MIP','透明体渲染 · Blend',
                    '光照体渲染 · Normal Shading','体内阴影 · Shadow（实验）')
_SCALAR_MODES=dict(zip(RENDER_MODES,('brightest','composite','shaded','shadow')))


def validate_render_mode(value):
    if not isinstance(value,str) or value not in RENDER_MODES:
        raise ValueError('未知体渲染方式。')
    return value


def scalar_volume_mode(mode):
    """Keep the two original Scalar session values while sharing host modes."""
    return _SCALAR_MODES[validate_render_mode(mode)]


def scalar_render_mode(value):
    for mode,stored in _SCALAR_MODES.items():
        if value==stored:return mode
    raise ValueError('不支持的三维预览方式。')
