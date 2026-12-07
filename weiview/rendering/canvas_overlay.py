"""Small transparent tool rasters composited by VTK, never over a native HWND."""
import math
from contextlib import contextmanager

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk
from PyQt5 import QtCore, QtGui


@contextmanager
def hidden_for_capture(view):
    """Still/movie readback omits tools, restoring nested/error paths exactly."""
    overlays = tuple(getattr(view, '_canvas_overlays', ()))
    states = [(overlay, overlay._suspended, overlay.actor.GetVisibility()) for overlay in overlays]
    for overlay, _, _ in states:
        overlay._suspended = True
        overlay.actor.VisibilityOff()
    try:
        yield
    finally:
        for overlay, suspended, visible in states:
            if not overlay._closed:
                overlay._suspended = suspended
                overlay.actor.SetVisibility(visible)


class NativeOverlay(QtCore.QObject):
    """Record existing QPainter glyphs, rasterize only their bounds per frame."""
    def __init__(self, view):
        super().__init__(view)
        self.view = view
        self._visible = False
        self._closed = False
        self._suspended = False
        self._owner = None
        self._image = None
        self._raster_key = None
        self.mapper = vtk.vtkImageMapper()
        self.mapper.SetColorWindow(255)
        self.mapper.SetColorLevel(127.5)
        self.actor = vtk.vtkActor2D()
        self.actor.SetMapper(self.mapper)
        self.actor.GetPositionCoordinate().SetCoordinateSystemToDisplay()
        self.actor.SetLayerNumber(10)
        self.actor.PickableOff()
        self.actor.UseBoundsOff()
        self.actor.VisibilityOff()
        view.renderer.AddViewProp(self.actor)
        self._tag = view.window.AddObserver('StartEvent', self._prepare, -.5)
        if not hasattr(view, '_canvas_overlays'):
            view._canvas_overlays = []
        view._canvas_overlays.append(self)

    def setGeometry(self, rect):
        self.update()

    def setVisible(self, visible):
        if self._closed or self._visible == bool(visible):
            return
        self._visible = bool(visible)
        if not self._visible:
            self.actor.VisibilityOff()
        self.update()

    def isVisible(self):
        return self._visible and not self._closed and self.view.vtk_widget.isVisible()

    def show(self):
        self.setVisible(True)

    def hide(self):
        self.setVisible(False)

    def update(self):
        if not self._closed:
            self.view.request_render()

    def draw(self, painter):
        raise NotImplementedError

    def _prepare(self, *_):
        if self._closed or self._suspended or not self._visible:
            return
        picture = QtGui.QPicture()
        painter = QtGui.QPainter(picture)
        self.draw(painter)
        painter.end()
        bounds = picture.boundingRect()
        if not bounds.isValid():
            self.actor.VisibilityOff()
            return
        bounds = bounds.adjusted(-2, -2, 2, 2)
        bounds = bounds.intersected(self.view.vtk_widget.rect())
        if picture.size() == 0 or not bounds.isValid():
            self.actor.VisibilityOff()
            return
        width, height = self.view.window.GetSize()
        sx = width / max(1, self.view.vtk_widget.width())
        sy = height / max(1, self.view.vtk_widget.height())
        raster_key = (width, height, sx, sy, bounds.getRect(), bytes(picture.data()))
        if raster_key == self._raster_key:
            self.actor.VisibilityOn()
            return
        left, top = math.floor(bounds.left()*sx), math.floor(bounds.top()*sy)
        rw = math.ceil((bounds.right()+1)*sx)-left
        rh = math.ceil((bounds.bottom()+1)*sy)-top
        image = QtGui.QImage(rw, rh, QtGui.QImage.Format_RGBA8888)
        image.fill(QtCore.Qt.transparent)
        painter = QtGui.QPainter(image)
        painter.translate(-left, -top)
        painter.scale(sx, sy)
        painter.drawPicture(0, 0, picture)
        painter.end()
        buffer = image.bits()
        buffer.setsize(image.byteCount())
        pixels = np.frombuffer(buffer, np.uint8).reshape(rh, image.bytesPerLine())[:, :rw*4].reshape(rh, rw, 4)
        self._owner = np.ascontiguousarray(pixels[::-1])
        self._image = vtk.vtkImageData()
        self._image.SetDimensions(rw, rh, 1)
        self._image.GetPointData().SetScalars(numpy_to_vtk(self._owner.reshape(-1, 4), deep=False))
        self.mapper.SetInputData(self._image)
        self.actor.SetPosition(left, height-top-rh)
        self.actor.VisibilityOn()
        self._raster_key = raster_key

    def close(self):
        if self._closed:
            return
        self._closed = True
        self.view.window.RemoveObserver(self._tag)
        self.view.renderer.RemoveViewProp(self.actor)
        self.view._canvas_overlays.remove(self)
        self._image = self._owner = None
        self._raster_key = None

    def deleteLater(self):
        self.close()
        super().deleteLater()
