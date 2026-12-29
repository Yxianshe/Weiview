"""Per-mode display response for ordinary intensity volumes.

All levels are relative to the channel's existing display window, after Gamma.
No values from this module are used for measurement, sections or FLIM.
"""
from math import isfinite
from numbers import Real

import numpy as np

from weiview.rendering.render_modes import RENDER_MODES


STYLE_FIELDS = (
    ('cutoff', '背景抑制', 0., .95),
    ('gain', '中间调亮度', .25, 4.),
    ('density', '体密度', .01, 1.),
    ('sigma', '显示平滑 σ', 0., 2.5),
    ('depth', '远处衰减', 0., 1.),
)


def preset_style(mode):
    # Separate dictionaries: users can tune one mode and return to another.
    return {
        'mip': dict(cutoff=.16, gain=1.12),
        'blend': dict(cutoff=.16, gain=1.85, density=.22, sigma=.55, depth=.08),
        'shaded': dict(cutoff=.30, gain=2.4, density=1., sigma=1.2, depth=.14),
        'shadow': dict(cutoff=.32, gain=2.7, density=1., sigma=1.3, depth=.8),
    }[mode]


def new_volume_appearance():
    """New acquisitions start conservatively. Old projects keep their response."""
    styles = {mode: preset_style(mode) for mode in RENDER_MODES}
    # Strong smoothing can obscure isolated emitters. Reserve that for the
    # explicit cell and shadow presets, and keep Blend unsmoothed at import.
    styles['blend'].update(sigma=0., depth=0.)
    for mode in ('shaded', 'shadow'):
        styles[mode].update(cutoff=.24, sigma=.5)
    return dict(background='black', volume_style=styles, label_shading='smooth',
                volume_lighting=dict(ambient=.53, diffuse=.76, specular=.075,
                                     specular_power=20., shadow_mix=.14, shadow_reach=.23))


def normalize_styles(styles):
    if not isinstance(styles, dict) or any(mode not in RENDER_MODES for mode in styles):
        raise ValueError('未知的体显示模式。')
    result = {}
    for mode, style in styles.items():
        if not isinstance(style, dict) or style.keys() != preset_style(mode).keys():
            raise ValueError('体显示参数与渲染模式不匹配。')
        result[mode] = {}
        for name, label, low, high in STYLE_FIELDS:
            if name not in style:
                continue
            value = style[name]
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not isfinite(value) or not low <= value <= high):
                raise ValueError(f'{label}须为 {low:g}–{high:g} 的有限数值。')
            result[mode][name] = float(value)
    return result


def display_nodes(mode, style, lo, hi, gamma):
    """Return raw coordinates, RGB levels, alpha factors and legend levels."""
    cutoff, gain = style['cutoff'], style['gain']
    # Include the knee and sample on both sides in raw and display space.
    grid = np.linspace(0., 1., 65)
    linear = np.unique(np.r_[grid, grid ** gamma, cutoff ** gamma])
    q = linear ** (1. / gamma)
    level = np.maximum((q - cutoff) / (1. - cutoff), 0.)
    if mode == 'mip':
        # VTK multiplies RGB by alpha *after* finding the ray maximum.
        # Split the intended response evenly, so the result is not squared.
        # A small toe keeps sub-knee peaks visible even on a black background.
        level = .10 * q + .90 * level
        legend = gain * level / (1. + (gain - 1.) * level)
        rgb = alpha = np.sqrt(legend)
    else:
        # Change midtone luminance without shifting the opacity threshold.
        legend = rgb = gain * q / (1. + (gain - 1.) * q)
        alpha = level * style['density']
    return lo + linear * (hi - lo), rgb, alpha, legend
