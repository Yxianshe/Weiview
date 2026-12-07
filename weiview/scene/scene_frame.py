"""Metadata-driven scene annotation; no Qt, image arrays, native rendering or IO."""
from math import isfinite
from numbers import Integral,Real
import vtk

FRAME_STYLES=('box','ticks','grid')


class _FrameOutline(vtk.vtkActor):
    """Keep the existing outline switch while axes remain a direct render prop."""
    def __init__(self):
        super().__init__();self.annotation=None;self.annotated=False

    def sync_annotation(self):
        if self.annotation is not None:self.annotation.SetVisibility(bool(self.GetVisibility()) and self.annotated)

    def SetVisibility(self,visible):
        super().SetVisibility(visible);self.sync_annotation()

    def VisibilityOn(self):self.SetVisibility(True)

    def VisibilityOff(self):self.SetVisibility(False)


def frame_bounds(shape_zyx,spacing_xyz):
    if len(shape_zyx)!=3 or len(spacing_xyz)!=3:raise ValueError('边框需要 ZYX 尺寸和 XYZ 间距。')
    if any(isinstance(n,bool) or not isinstance(n,Integral) or n<1 for n in shape_zyx):raise ValueError('边框尺寸必须为正整数。')
    if any(isinstance(s,bool) or not isinstance(s,Real) or not isfinite(s) or s<=0 for s in spacing_xyz):raise ValueError('边框间距必须为正有限数值。')
    bounds=tuple(v for n,s in zip(reversed(shape_zyx),spacing_xyz) for v in (0.,(int(n)-1)*float(s)))
    if not all(isfinite(v) for v in bounds):raise ValueError('边框物理范围溢出。')
    return bounds


class SceneFrame:
    def __init__(self,renderer):
        self.renderer=renderer;self.axes=None;self._key=None;self._bounds=None;self._unit=''
        self._style='box';self._visible=True
        self.source=vtk.vtkOutlineSource()
        self.source.SetOutputPointsPrecision(vtk.vtkAlgorithm.DOUBLE_PRECISION)
        mapper=vtk.vtkPolyDataMapper();mapper.SetInputConnection(self.source.GetOutputPort())
        self.wire=_FrameOutline();self.wire.SetMapper(mapper);self.wire.PickableOff()
        self.wire.GetProperty().SetColor(.36,.40,.43);self.wire.GetProperty().LightingOff()
        self.actor=self.wire;self.actor.SetVisibility(False)
        renderer.AddActor(self.actor)

    def set_grid(self,shape_zyx,spacing_xyz,unit=''):
        bounds=frame_bounds(shape_zyx,spacing_xyz)
        self.set_bounds(bounds,unit)

    def set_bounds(self,bounds,unit=''):
        bounds=tuple(float(v) for v in bounds)
        if len(bounds)!=6 or not all(isfinite(v) for v in bounds) or any(bounds[i]>bounds[i+1] for i in (0,2,4)):
            raise ValueError('边框需要有效的 XYZ 物理上下限。')
        if not isinstance(unit,str):raise ValueError('边框单位必须为文字。')
        key=(*bounds,unit)
        if self.axes is not None:self.axes.SetCamera(self.renderer.GetActiveCamera())
        if key==self._key:return
        self._key=key;self._bounds=bounds;self._unit=unit
        self.source.SetBounds(bounds)
        if self.axes is not None:self._update_axes()
        self._apply_style()

    def set_style(self,style,*,visible=True):
        if not isinstance(style,str) or style not in FRAME_STYLES:raise ValueError('未知边框样式。')
        if type(visible) is not bool:raise ValueError('边框可见性必须为布尔值。')
        if (style,visible)==(self._style,self._visible):return
        self._style=style;self._visible=visible;self._apply_style()

    def _create_axes(self):
        axes=vtk.vtkCubeAxesActor();axes.PickableOff()
        axes.SetFlyModeToOuterEdges();axes.SetGridLineLocation(vtk.vtkCubeAxesActor.VTK_GRID_LINES_FURTHEST)
        axes.SetTickLocationToOutside();axes.SetCornerOffset(0);axes.SetLabelScaling(False,0,0,0)
        axes.SetUseTextActor3D(True)
        for index,axis in enumerate(('X','Y','Z')):
            getattr(axes,'Set'+axis+'Title')(axis)
            getattr(axes,'Set'+axis+'LabelFormat')('%.4g')
            getattr(axes,'Set'+axis+'AxisMinorTickVisibility')(False)
            lines=getattr(axes,'Get'+axis+'AxesLinesProperty')();lines.SetColor(.36,.40,.43);lines.LightingOff()
            grid=getattr(axes,'Get'+axis+'AxesGridlinesProperty')();grid.SetColor(.28,.31,.34);grid.LightingOff()
            for prop in (axes.GetLabelTextProperty(index),axes.GetTitleTextProperty(index)):
                prop.SetColor(.76,.79,.82);prop.SetFontFamilyToArial();prop.SetFontSize(12)
        # Native assemblies PokeMatrix before/after every draw, invalidating
        # CubeAxes' BuildAxes cache. Its bounds are annotation, not fit geometry.
        self.axes=axes;self.wire.annotation=axes;axes.UseBoundsOff()
        self.renderer.AddActor(axes);self._update_axes()

    def _update_axes(self):
        self.axes.SetBounds(self._bounds);self.axes.SetCamera(self.renderer.GetActiveCamera())
        for index,axis in enumerate(('X','Y','Z')):
            lo,hi=self._bounds[index*2:index*2+2]
            getattr(self.axes,'Set'+axis+'Units')(self._unit)
            getattr(self.axes,'Set'+axis+'AxisRange')(lo,hi)
            getattr(self.axes,'Set'+axis+'AxisVisibility')(hi>lo)
            getattr(self.axes,'Set'+axis+'AxisTickVisibility')(hi>lo)
            getattr(self.axes,'Set'+axis+'AxisLabelVisibility')(hi>lo)

    def _apply_style(self):
        self.actor.SetVisibility(self._visible and self._bounds is not None)
        if self._style!='box' and self._bounds is not None and self.axes is None:self._create_axes()
        if self.axes is not None:
            self.wire.annotated=self._style!='box';self.wire.sync_annotation()
            for index,axis in enumerate(('X','Y','Z')):
                lo,hi=self._bounds[index*2:index*2+2]
                getattr(self.axes,'SetDraw'+axis+'Gridlines')(self._style=='grid' and hi>lo)
