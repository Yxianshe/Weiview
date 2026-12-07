"""Shift-line to a physical XYZ plane, independent of surface/volume data."""
import weakref

import numpy as np
import vtk
from PyQt5 import QtCore, sip


class SurfaceCutInteraction(QtCore.QObject):
    """Opt-in Qt gesture owner with a VTK capture-visible, non-pickable line.

    Construct after VolumeView's navigation/selection filters. No geometry or
    scientific data are changed; only a completed user gesture emits a plane.
    """
    planeDrawn = QtCore.pyqtSignal(object)

    def __init__(self, view):
        super().__init__(view)
        self._view_ref = weakref.ref(view)
        self._widget_ref = weakref.ref(view.vtk_widget)
        self._window = view.window
        self._renderer = view.renderer
        self._active = False
        self._start = None
        self._captured = False
        self._line = None

        self._points = vtk.vtkPoints()
        self._points.SetDataTypeToDouble()
        self._points.SetNumberOfPoints(2)
        cells = vtk.vtkCellArray()
        cells.InsertNextCell(2)
        cells.InsertCellPoint(0)
        cells.InsertCellPoint(1)
        data = vtk.vtkPolyData()
        data.SetPoints(self._points)
        data.SetLines(cells)
        coordinates = vtk.vtkCoordinate()
        coordinates.SetCoordinateSystemToDisplay()
        mapper = vtk.vtkPolyDataMapper2D()
        mapper.SetInputData(data)
        mapper.SetTransformCoordinate(coordinates)
        self._actor = vtk.vtkActor2D()
        self._actor.SetMapper(mapper)
        self._actor.GetProperty().SetColor(0, 1, 1)
        self._actor.PickableOff()
        self._actor.UseBoundsOff()
        self._actor.VisibilityOff()
        self._renderer.AddViewProp(self._actor)

        # VTK retains Python observers. Capture only a weak owner; destruction
        # cleanup captures VTK resources, never a QWidget or a bound Qt method.
        owner = weakref.ref(self)
        resources = self._resources = {"disposed": False, "observer": None}
        window, renderer, actor = self._window, self._renderer, self._actor

        def before_render(*_):
            adapter = owner()
            if not resources["disposed"] and adapter is not None and not sip.isdeleted(adapter):
                adapter._refresh_overlay()

        resources["observer"] = window.AddObserver("StartEvent", before_render)

        def release_resources(*_):
            if resources["disposed"]:
                return
            resources["disposed"] = True
            window.RemoveObserver(resources["observer"])
            actor.VisibilityOff()
            renderer.RemoveViewProp(actor)

        self.destroyed.connect(release_resources)
        view.vtk_widget.destroyed.connect(release_resources)
        view.installEventFilter(self)  # Escape can be delivered to the view.
        view.vtk_widget.installEventFilter(self)  # Last installed runs first.

    def _widget(self):
        widget = self._widget_ref()
        if self._resources["disposed"] or widget is None or sip.isdeleted(widget):
            return None
        return widget

    def set_active(self, active):
        """Enable Shift gestures, cancelling any draft/completed screen line."""
        self._active = bool(active)
        self.clear()

    def clear(self):
        """Cancel the line; swallow an already captured drag through release."""
        self._start = None
        self._line = None
        self._refresh_overlay()
        self._paint()

    @staticmethod
    def _pair(point):
        try:
            values = np.asarray(point, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("Line endpoints must be finite logical pixel pairs.") from exc
        if values.shape != (2,) or not np.isfinite(values).all():
            raise ValueError("Line endpoints must be finite logical pixel pairs.")
        return tuple(float(value) for value in values)

    def _display(self, point, widget):
        width, height = self._window.GetSize()
        if min(width, height, widget.width(), widget.height()) <= 0:
            raise ValueError("The viewport must have a positive pixel size.")
        # Same pixel-center convention as QVTK, but measure both actual ratios
        # instead of querying the screen under the desktop mouse.
        return (point[0]*width/widget.width(),
                (widget.height()-1-point[1])*height/widget.height())

    def plane_from_line(self, start, end):
        """Return a plane without signals/overlay changes; invalid lines raise ValueError."""
        start, end = self._pair(start), self._pair(end)
        if np.hypot(end[0]-start[0], end[1]-start[1]) < 6:
            raise ValueError("A cutting line must span at least 6 logical pixels.")
        widget = self._widget()
        if widget is None:
            raise RuntimeError("The cutting viewport has been disposed.")
        rays = []
        for point in (start, end):
            x, y = self._display(point, widget)
            ray = []
            for depth in (0., 1.):
                self._renderer.SetDisplayPoint(x, y, depth)
                self._renderer.DisplayToWorld()
                world = np.asarray(self._renderer.GetWorldPoint())
                if not np.isfinite(world).all() or world[3] == 0:
                    raise ValueError("The camera cannot unproject this cutting line.")
                ray.append(world[:3]/world[3])
            rays.append(ray)
        near, far = rays[0]
        along, depth = rays[1][0]-near, far-near
        lengths = np.array((np.linalg.norm(along), np.linalg.norm(depth)))
        if not np.isfinite(lengths).all() or np.any(lengths == 0):
            raise ValueError("The camera produces a degenerate cutting plane.")
        normal = np.cross(along/lengths[0], depth/lengths[1])
        length = np.linalg.norm(normal)
        if not np.isfinite(length) or length <= 1e-12:
            raise ValueError("The camera produces a degenerate cutting plane.")
        normal /= length
        focal = np.asarray(self._renderer.GetActiveCamera().GetFocalPoint())
        origin = focal-normal*np.dot(focal-near, normal)
        if not np.isfinite(origin).all():
            raise ValueError("The camera produces a nonfinite cutting plane.")
        return dict(origin=tuple(float(v) for v in origin),
                    normal=tuple(float(v) for v in normal), screen_points=(start, end))

    def _paint(self):
        widget = self._widget()
        if widget is not None:
            widget.update()

    def _refresh_overlay(self):
        widget = self._widget()
        if widget is None:
            return
        if self._line is None:
            self._actor.VisibilityOff()
            return
        for index, point in enumerate(self._line):
            self._points.SetPoint(index, *self._display(point, widget), 0)
        self._points.Modified()
        self._actor.GetProperty().SetLineWidth(2*self._window.GetSize()[1]/widget.height())
        self._actor.VisibilityOn()

    def _clamp(self, point, widget):
        return (float(np.clip(point.x(), 0, widget.width()-1)),
                float(np.clip(point.y(), 0, widget.height()-1)))

    def eventFilter(self, obj, event):
        # Do not inspect QWidget geometry on unrelated/destruction events.
        widget = self._widget()
        if widget is None:
            return False
        kind = event.type()
        if kind in (QtCore.QEvent.Hide, QtCore.QEvent.FocusOut, QtCore.QEvent.WindowDeactivate):
            if self._captured:
                self.clear()
            return False
        if (self._captured and kind == QtCore.QEvent.KeyPress
                and event.key() == QtCore.Qt.Key_Escape):
            self.clear()
            event.accept()
            return True
        if obj is not widget:
            return False
        if self._captured:
            if kind == QtCore.QEvent.MouseMove:
                if self._start is not None:
                    self._line = (self._start, self._clamp(event.localPos(), widget))
                    self._refresh_overlay()
                    self._paint()
            elif kind == QtCore.QEvent.MouseButtonRelease and event.button() == QtCore.Qt.LeftButton:
                start, self._start = self._start, None
                self._captured = False
                payload = None
                if start is not None:
                    try:
                        payload = self.plane_from_line(start, self._clamp(event.localPos(), widget))
                    except ValueError:
                        pass  # Invalid/short gestures do not reach scientific consumers.
                self._line = payload["screen_points"] if payload is not None else None
                self._refresh_overlay()
                self._paint()
                event.accept()
                if payload is not None:
                    self.planeDrawn.emit(payload)
                return True
            if kind in (QtCore.QEvent.MouseMove, QtCore.QEvent.MouseButtonPress,
                        QtCore.QEvent.MouseButtonRelease, QtCore.QEvent.MouseButtonDblClick,
                        QtCore.QEvent.Wheel, QtCore.QEvent.KeyPress, QtCore.QEvent.KeyRelease):
                event.accept()
                return True
        if (self._active and kind in (QtCore.QEvent.MouseButtonPress, QtCore.QEvent.MouseButtonDblClick)
                and event.button() == QtCore.Qt.LeftButton
                and event.modifiers() & QtCore.Qt.ShiftModifier):
            self._captured = True
            self._start = self._clamp(event.localPos(), widget)
            self._line = (self._start, self._start)
            view = self._view_ref()
            navigation = getattr(view, "navigation", None)
            if navigation is not None:
                navigation.stop()
            interactor = self._window.GetInteractor()
            style = interactor.GetInteractorStyle() if interactor is not None else None
            if style is not None and style.GetState():
                # A right/middle pan can predate this Shift-left chord. Its
                # release will be consumed, so end native state/focus now.
                style.StopState()
                style.ReleaseFocus()
            self._refresh_overlay()
            self._paint()
            event.accept()
            return True
        return False  # Existing ordinary navigation and selection remain owners.
