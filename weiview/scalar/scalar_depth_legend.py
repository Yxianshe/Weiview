"""VTK screen-space adapter for the shared scalar-depth legend image."""
import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk
from weiview.scalar.scalar_depth import scalar_depth_legend


class ScalarDepthLegend:
    def __init__(self, view):
        self.view = view
        self.source = None
        self.key = None
        self.mapper = vtk.vtkImageMapper()
        self.mapper.SetColorWindow(255); self.mapper.SetColorLevel(127.5)
        self.actor = vtk.vtkActor2D(); self.actor.SetMapper(self.mapper)
        self.actor.PickableOff(); self.actor.UseBoundsOff(); self.actor.VisibilityOff()
        view.renderer.AddViewProp(self.actor)

    def configure(self, config, unit):
        self.source = scalar_depth_legend(config, unit)
        self.key = None
        self.layout()

    def layout(self):
        if self.source is None:return
        width, height = self.view.window.GetSize()
        if width < 1 or height < 1:return
        dpr = self.view.devicePixelRatioF()
        key = (width, height, dpr)
        if key == self.key:return
        self.key = key
        w = max(1, round(min(360*dpr, width*.48, height*.65)))
        h = max(1, round(w/2))
        from PIL import Image
        pixels = np.array(self.source.resize((w,h), Image.Resampling.LANCZOS))[::-1].copy()
        data = vtk.vtkImageData(); data.SetDimensions(w,h,1)
        data.GetPointData().SetScalars(numpy_to_vtk(pixels.reshape(-1,4), deep=True))
        self.mapper.SetInputData(data)
        pad = max(1, round(10*dpr)); self.actor.SetPosition(width-w-pad,pad)

    def dispose(self):
        self.view.renderer.RemoveViewProp(self.actor)
