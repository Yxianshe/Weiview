"""Scalar × physical Z color mapping, shared by volume, projection and legend.

Depth is relative to the first source slice, independent of the camera/slab.
Scalar selects the palette hue at full saturation; depth increases brightness.
Intensity modulates alpha only. Rendered opacity/occlusion is not a depth measure.
"""
import numpy as np
from matplotlib import colormaps


def scalar_depth_rgb(values, depth, *, lifetime_range, depth_range,
                     palette='rainbow', reverse=False):
    low, high = lifetime_range
    near, far = depth_range
    if not np.isfinite([low, high, near, far]).all() or high <= low or far <= near:
        raise ValueError('Scalar and depth ranges must have ordered finite bounds.')
    u = np.clip((np.asarray(values, dtype=float)-low)/(high-low), 0, 1)
    z = np.clip((np.asarray(depth, dtype=float)-near)/(far-near), 0, 1)[..., None]
    base = np.asarray(colormaps[palette+('_r' if reverse else '')](u))[..., :3]
    # Remove the common white component, retaining the palette hue. This is a
    # named bivariate transform, not a claim of canonical 1D palette RGB values.
    minimum = base.min(axis=-1, keepdims=True)
    span = base.max(axis=-1, keepdims=True)-minimum
    hue = np.divide(base-minimum, span, out=base.copy(), where=span>1e-12)
    return hue * (.35+.65*z)


def scalar_depth_rgba(intensity, scalar, depth, *, depth_range, **kwargs):
    """Retain threshold/alpha contract; replace RGB with the bivariate mapping."""
    from weiview.scalar.lifetime_display import map_rgba
    kwargs = dict(kwargs, brightness_rgb=False)
    rgba = map_rgba(intensity, scalar, **kwargs)
    depth = np.broadcast_to(depth, scalar.shape)
    planes = range(scalar.shape[0]) if scalar.ndim == 3 else (None,)
    for z in planes:
        values = scalar if z is None else scalar[z]
        depths = depth if z is None else depth[z]
        out = rgba if z is None else rgba[z]
        valid = (out[..., 3] > 0) & np.isfinite(depths)
        out[~valid] = 0
        rgb = scalar_depth_rgb(values[valid], depths[valid], depth_range=depth_range,
            **{k: kwargs[k] for k in ('lifetime_range', 'palette', 'reverse')})
        out[valid, :3] = np.rint(rgb*255).astype(np.uint8)
    return rgba


def scalar_depth_legend(config, unit, size=(640, 320)):
    """RGBA legend image; the same RGB function supplies every legend sample."""
    from PIL import Image, ImageDraw, ImageFont
    from pathlib import Path
    width, height = size
    im = Image.new('RGBA', size, (17, 20, 23, 245))
    draw = ImageDraw.Draw(im)
    font_path = Path('C:/Windows/Fonts/msyh.ttc')
    font = ImageFont.truetype(str(font_path), 23) if font_path.exists() else ImageFont.load_default()
    x0, x1, y0, y1 = 112, width-30, 48, height-65
    low, high = config['lifetime_range']; near, far = config['depth_range']
    scalar = np.linspace(low, high, x1-x0)[None, :]
    depth = np.linspace(far, near, y1-y0)[:, None]
    rgb = scalar_depth_rgb(scalar, depth, lifetime_range=(low, high), depth_range=(near, far),
                           palette=config['palette'], reverse=config['reverse'])
    im.paste(Image.fromarray(np.rint(rgb*255).astype(np.uint8)), (x0, y0))
    for frac in (0, .5, 1):
        draw.text((x0+frac*(x1-x0), 18), f'{low+frac*(high-low):.3g}', font=font, fill='white', anchor='mt')
        draw.text((x0-10, y1-frac*(y1-y0)), f'{near+frac*(far-near):.3g}', font=font, fill='white', anchor='rm')
    title = config['value_name']+(f" ({config['value_unit']})" if config['value_unit'] else '')
    draw.text(((x0+x1)/2, height-39), title, font=font, fill='white', anchor='mt')
    label = Image.new('RGBA', (height, 35)); ld = ImageDraw.Draw(label)
    unit = 'µm' if unit == 'um' else unit
    ld.text((height/2, 2), f'Depth ({unit})', font=font, fill='white', anchor='mt')
    label = label.rotate(90, expand=True); im.alpha_composite(label, (8, 0))
    return im
