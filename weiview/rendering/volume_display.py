"""VTK display arrays and transfer functions for ordinary volume channels."""
from math import ceil

import numpy as np
import vtk

from weiview.rendering.volume_style import display_nodes
from weiview.rendering.volume_transfer import opacity_nodes, profile_for, profile_key


_DISPLAY = 'weiview_display_smooth'
_AMBIENT = 'in_ambient[lightingComponent] * ambient'

# Project the physical grid axes onto the eye's Z axis. Normalizing by the
# full projected thickness keeps the cue stable under zoom and camera pans.
# Keep the front bright without boosting it, and leave alpha untouched.
DEPTH_CUE = """
  if (wvDepthCue > 0.0) {
    mat4 eye = in_modelViewMatrix * in_volumeMatrix[0] * in_textureDatasetMatrix[0];
    vec3 z = vec3(eye[0].z, eye[1].z, eye[2].z);
    float front = dot(g_dataPos - vec3(0.5), z) / max(dot(abs(z), vec3(1.0)), 1.e-8);
    wvValue.rgb *= exp2(wvDepthCue * min(front - 0.14, 0.0) * 2.5);
  }
"""


def select_volume_array(view, sigma):
    """Filter only the uploaded grid. The active image scalars stay original.

    The mapper can select a named, derived point field without changing the
    array used for measurements, MIP, export of raw values or changing the
    image identity used by cropping and camera tools.
    """
    mapper, image = view.mapper, view.image
    if image is None or view.scalar_result is not None:
        mapper.SetScalarModeToDefault()
        view._display_sigma = 0.
        return
    if sigma == view._display_sigma:
        return
    mapper.SetScalarModeToDefault()
    fields = image.GetPointData()
    fields.RemoveArray(_DISPLAY)
    view._display_sigma = 0.
    if not sigma:
        return
    # Sigma is specified in units of the *original* smallest voxel pitch.
    # Keep the physical width fixed across anisotropic Z and preview strides.
    radii = [sigma * min(view.spacing) / pitch for pitch in image.GetSpacing()]
    if max(radii) < .2:
        return
    smooth = vtk.vtkImageGaussianSmooth()
    smooth.SetStandardDeviations(*radii)
    smooth.SetRadiusFactors(*(ceil(2.5 * r) / r for r in radii))
    # Integer convolution loses small signals by rounding after each axis.
    # Promote the display copy where the 192 MiB fine texture budget permits.
    from weiview.rendering.rendering import FINE_VOLUME_TEXTURE_BYTES
    if view.owner.dtype.kind in 'iu' and view.owner.size * 4 <= FINE_VOLUME_TEXTURE_BYTES:
        promote = vtk.vtkImageCast()
        promote.SetInputData(image)
        promote.SetOutputScalarTypeToFloat()
        smooth.SetInputConnection(promote.GetOutputPort())
    else:
        smooth.SetInputData(image)
    smooth.Update()
    display = smooth.GetOutput().GetPointData().GetScalars()
    display.SetName(_DISPLAY)
    fields.AddArray(display)
    mapper.SetScalarModeToUsePointFieldData()
    mapper.SelectScalarArray(_DISPLAY)
    view._display_sigma = sigma


def select_volume_style(view):
    style = None if view.scalar_result is not None else view.scene_appearance.get('volume_style', {}).get(view.mode)
    select_volume_array(view, style.get('sigma', 0.) if style else 0.)
    shader = view.volume.GetShaderProperty()
    if view.scalar_result is None:
        shader.GetFragmentCustomUniforms().SetUniformf('wvDepthCue', style.get('depth', 0.) if style else 0.)
    # The directional-light path in VTK uses the lights' ambient colors,
    # normally black. Preserve the same tinted fill used by the headlight.
    # Only replace this exact generated expression, never a custom FLIM shader.
    fill = style is not None and view.mode in ('shaded', 'shadow')
    if fill != view._volume_fill:
        if fill:
            shader.AddFragmentShaderReplacement(_AMBIENT, False,
                'in_ambient[lightingComponent] * (ambient + color.rgb)', False)
        else:
            shader.ClearFragmentShaderReplacement(_AMBIENT, False)
        view._volume_fill = fill


def apply_transfer(view, channels):
    """Rebuild only edited color/opacity functions, including mode switches."""
    mode = view.mode
    style = view.scene_appearance.get('volume_style', {}).get(mode)
    response = (mode, style['cutoff'], style['gain'], style.get('density')) if style else None
    for c, state in enumerate(channels):
        profile = profile_for(state, mode)
        lo = float(state['low'])
        hi = max(float(state['high']), lo + max(abs(lo) * 1e-6, 1e-6))
        gamma = max(float(state.get('gamma', 1.)), .05)
        opacity = float(state.get('opacity', .65))
        color = tuple(state['color'])
        color_key = (lo, hi, gamma, color, response)
        alpha_key = (lo, hi, gamma, opacity if profile is None else None, profile_key(profile), response)
        view._transfer_keys[c] = (lo, hi, gamma, opacity, color)
        if view._color_keys.get(c) == color_key and view._opacity_keys.get(c) == alpha_key:
            continue
        if style:
            x, levels, alpha, legend = display_nodes(mode, style, lo, hi, gamma)
        else:
            ramp = np.linspace(0., 1., 32)
            x = lo + ramp * (hi - lo)
            levels = legend = ramp ** (1. / gamma)
        if view._color_keys.get(c) != color_key:
            lut = vtk.vtkColorTransferFunction()
            legend_lut = vtk.vtkColorTransferFunction() if levels is not legend else lut
            for index, scalar in enumerate(x):
                lut.AddRGBPoint(scalar, *(levels[index] * value for value in color))
                if legend_lut is not lut:
                    legend_lut.AddRGBPoint(scalar, *(legend[index] * value for value in color))
            view.prop.SetColor(c, lut)
            view._legend_luts[c] = legend_lut
            view._color_keys[c] = color_key
        if view._opacity_keys.get(c) != alpha_key:
            # A hand-edited per-channel curve always wins over the preset.
            nodes = (zip(x, alpha * opacity) if style and profile is None else
                     opacity_nodes(lo, hi, gamma, opacity, profile))
            otf = vtk.vtkPiecewiseFunction()
            for scalar, value in nodes:
                otf.AddPoint(scalar, value)
            view.prop.SetScalarOpacity(c, otf)
            view._opacity_keys[c] = alpha_key
