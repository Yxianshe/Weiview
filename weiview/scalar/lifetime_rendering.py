"""Dependent RGBV display on the shared volume canvas; raw scalars stay separate."""
import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk
from matplotlib import colormaps
from weiview.rendering.rendering import VolumeView


def rgba_image(owner,spacing,origin):
    if owner.dtype!=np.uint8 or owner.ndim!=4 or owner.shape[-1]!=4 or not owner.flags.c_contiguous:
        raise ValueError('RGBA显示需要连续的uint8 ZYX4数组。')
    return _color_image(owner,spacing,origin)


def _color_image(owner,spacing,origin):
    image=vtk.vtkImageData();image.SetDimensions(*owner.shape[:3][::-1])
    image.SetSpacing(*spacing);image.SetOrigin(*origin)
    scalar=numpy_to_vtk(owner.reshape(-1,4),deep=False);scalar.SetName('lifetime_display_rgba')
    image.GetPointData().SetScalars(scalar)
    return image


def clear_scalar_input(view):
    from weiview.scalar.scalar_mip import MIP_SHADER

    previous=view._scalar_input
    if previous is not None and previous[1]:
        shader=view.volume.GetShaderProperty()
        for marker in MIP_SHADER:
            shader.ClearFragmentShaderReplacement(marker,True)
    view._scalar_input=None


def set_mip_clip(view):
    """Clamp both the peak test and its opacity filter to eligible voxel centers."""
    image = view.image
    low, high = np.zeros(3), np.asarray(image.GetDimensions()) - 1
    if view.mapper.GetCropping():
        planes = np.asarray(view.mapper.GetCroppingRegionPlanes()).reshape(3, 2)
        first, last = (planes.T - image.GetOrigin()) / image.GetSpacing()
        low = np.maximum(low, np.ceil(first - 1.e-6))
        high = np.minimum(high, np.floor(last + 1.e-6))
    uniforms = view.volume.GetShaderProperty().GetFragmentCustomUniforms()
    uniforms.SetUniform3f('wvCropLow', low)
    uniforms.SetUniform3f('wvCropHigh', high)


def set_scalar_input(view, mip, *, preview=False):
    from weiview.scalar.scalar_mip import MIP_SHADER, mip_grid, mip_roi

    result = view.scalar_result
    roi = None
    if mip and result['mip_step_xy'] > 1 and view.mapper.GetCropping() and not preview:
        roi = mip_roi(result, view.mapper.GetCroppingRegionPlanes())
    previous = view._scalar_input
    if previous is not None and previous[0] is result and previous[1:] == (mip, roi):
        if mip:
            set_mip_clip(view)
        return
    had_mip = previous is not None and previous[1]
    if had_mip and not mip:
        clear_scalar_input(view)
    owner = result['rgba']
    origin = result['origin']
    view.spacing = result['spacing']
    if mip:
        owner, view.spacing, origin, step = mip_grid(result, roi)
        result['mip_display_step'] = step
        result['mip_display_roi'] = roi
        if not had_mip:
            shader = view.volume.GetShaderProperty()
            for marker, code in MIP_SHADER.items():
                shader.AddFragmentShaderReplacement(marker, True, code, False)
    view.owner = owner
    view.image = _color_image(owner, view.spacing, origin)
    view.mapper.SetInputData(view.image)
    view._scalar_input = (result, mip, roi)
    if mip:
        set_mip_clip(view)
    if mip and previous is not None and previous[0] is result:
        view.scalarGridChanged.emit(result)


class LifetimeVolumeView(VolumeView):
    def __init__(self,parent=None):
        super().__init__(parent)
        self.bar=self.legend.bar;self.legend_title=self.legend.title
        self.legend.set_visible(True)

    def zoom(self,factor):
        if self.image is None:return
        factor=float(factor)
        if not np.isfinite(factor) or factor<=0:raise ValueError('缩放倍率需要为有限正数。')
        self.navigation.stop();camera=self.renderer.GetActiveCamera()
        if camera.GetParallelProjection():camera.SetParallelScale(camera.GetParallelScale()/factor)
        else:camera.Dolly(factor)
        self.renderer.ResetCameraClippingRange();self.request_render()

    def _layout_legend(self,*_):
        self.legend.layout()

    def set_display(self,result,*,reset=False):
        set_scalar_display(self,result,reset=reset)


def set_scalar_display(view,result,*,reset=False):
    view.initialize();view.navigation.stop()
    view._volume_grid = None
    view.scalar_result=result
    view.volumeGridChanged.emit()
    view.step=1
    # Raw intensity LUT-coordinate shader patches do not apply to RGBA bytes.
    shader=view.volume.GetShaderProperty()
    for name in ('Opacity','Color'):shader.ClearFragmentShaderReplacement(f'//VTK::Compute{name}::Dec',True)
    view._transfer_mapping=None
    view.prop.IndependentComponentsOff()
    opacity=vtk.vtkPiecewiseFunction();opacity.AddPoint(0,0);opacity.AddPoint(255,1)
    view.prop.SetScalarOpacity(opacity)
    # Define alpha over an original voxel even when the preview subsamples XY.
    view.prop.SetScalarOpacityUnitDistance(min(result['source_spacing']))
    view.volume.SetVisibility(view.scene_appearance['volume_visible'])
    c=result['config'];lo,hi=c['lifetime_range']
    from weiview.rendering.render_modes import scalar_render_mode
    view.set_mode(scalar_render_mode(c['volume_mode']))
    axes=view.axes.GetOrientationMarker()
    for name,axis in zip(c['axis_names'],'XYZ'):getattr(axes,f'Set{axis}AxisLabelText')(name)
    cmap=colormaps[c['palette']+('_r' if c['reverse'] else '')]
    lut=vtk.vtkLookupTable();lut.SetNumberOfTableValues(256);lut.SetTableRange(lo,hi);lut.Build()
    for n,color in enumerate(cmap(np.linspace(0,1,256))):lut.SetTableValue(n,*color)
    view.legend.set_lookup_table(lut,c['value_name']+(f" ({c['value_unit']})" if c['value_unit'] else ''))
    if c.get('color_mode')=='scalar_depth':view.legend.set_bivariate(c,result.get('unit',''))
    if view.frame is None:
        from weiview.scene.scene_frame import SceneFrame
        view.frame=SceneFrame(view.renderer);view.outline=view.frame.actor
    view.frame.set_bounds(result['bounds'],result.get('unit',''))
    view.frame.set_style(view.scene_appearance['frame_style'],visible=view.scene_appearance['frame_visible'])
    view._apply_sampling()
    if reset:view.fit(isometric=True)
    view.renderer.ResetCameraClippingRange();view.request_render()
