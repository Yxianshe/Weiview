"""A shared, screen-space scalar legend for VTK volume views."""

from pathlib import Path

import vtk


class VolumeLegend:
    """Own a scalar bar and independent title without owning the view's LUT.

    The view supplies renderer, window, devicePixelRatioF and request_render.
    ``visible`` is the requested state; unconfigured actors remain hidden even
    if that state is True. Call dispose before the renderer/window are torn down.
    """

    def __init__(self, view):
        self.view = view
        self._visible = False
        self._bivariate = None
        self._bivariate_active = False
        self._layout_key = None
        self._title_size = (0.0, 0.0)
        self._label_height = 0.0

        self.bar = vtk.vtkScalarBarActor()
        self.bar.SetOrientationToVertical()
        # Stable geometry before a LUT exists; layout() handles configured views.
        self.bar.SetHeight(0.55)
        self.bar.SetPosition(0.82, 0.18)
        self.bar.SetTitle("")
        self.bar.SetLabelFormat("%.3g")
        self.bar.SetMaximumNumberOfColors(256)
        self.bar.SetUnconstrainedFontSize(True)
        self.bar.SetTextPositionToSucceedScalarBar()
        self.bar.DrawAnnotationsOff()

        self.title = vtk.vtkTextActor()
        self.title.SetTextScaleModeToNone()
        self.title.GetPositionCoordinate().SetCoordinateSystemToNormalizedViewport()
        self.title.SetPosition(0.82, 0.83)
        self.title.GetTextProperty().SetJustificationToCentered()
        self.title.GetTextProperty().SetVerticalJustificationToBottom()

        # Match the application's existing CJK font choice without importing Qt
        # or matplotlib. Arial remains available on systems without this font.
        font = Path("C:/Windows/Fonts/msyh.ttc")
        for prop in (self.title.GetTextProperty(), self.bar.GetLabelTextProperty()):
            prop.SetColor(0.9, 0.93, 1.0)
            prop.SetFontFamilyToArial()
            prop.SetFontSize(11)
            prop.BoldOff()
            prop.ItalicOff()
            prop.ShadowOff()
            if font.is_file():
                prop.SetFontFamily(vtk.VTK_FONT_FILE)
                prop.SetFontFile(str(font))

        self._label_probe = vtk.vtkTextActor()
        self._label_probe.SetTextScaleModeToNone()
        self._label_probe.SetTextProperty(self.bar.GetLabelTextProperty())
        for actor in (self.bar, self.title):
            actor.PickableOff()
            actor.UseBoundsOff()
            actor.SetVisibility(False)
            view.renderer.AddViewProp(actor)
        self._observer = view.window.AddObserver("StartEvent", self.layout)

    @property
    def visible(self):
        """Whether the caller wants the configured legend shown."""
        return self._visible

    def set_lookup_table(self, lut, title):
        """Borrow a vtkScalarsToColors (CTF or LUT), retaining visibility."""
        if self.view is None:
            return
        self._bivariate_active = False
        self.bar.SetLookupTable(lut)
        self.title.SetInput(title)
        self._layout_key = None
        self._apply_visibility()
        self.layout()
        self.view.request_render()

    def set_bivariate(self, config, unit):
        from weiview.scalar.scalar_depth_legend import ScalarDepthLegend
        if self._bivariate is None:self._bivariate=ScalarDepthLegend(self.view)
        self._bivariate.configure(config,unit);self._bivariate_active=True
        self._apply_visibility();self.view.request_render()

    def set_visible(self, visible):
        """Remember the request, including before a lookup table is supplied."""
        if self.view is None:
            return
        self._visible = bool(visible)
        self._apply_visibility()
        self.view.request_render()

    def _apply_visibility(self):
        if self._bivariate is not None:self._bivariate.actor.SetVisibility(self._visible and self._bivariate_active)
        shown = self._visible and not self._bivariate_active and self.bar.GetLookupTable() is not None
        self.bar.SetVisibility(shown)
        self.title.SetVisibility(shown)

    def layout(self, *_):
        """Refresh screen geometry; also accepts a VTK observer's arguments."""
        if self.view is None:
            return
        if self._bivariate_active:
            self._bivariate.layout();return
        view = self.view
        width, height = view.window.GetSize()
        lut = self.bar.GetLookupTable()
        if width <= 0 or height <= 0 or lut is None:
            return

        dpr = view.devicePixelRatioF()
        dpi = max(1, view.window.GetDPI())
        key = (width, height, dpr, dpi, lut.GetMTime(), self.title.GetInput())
        if key != self._layout_key:
            self._layout_key = key
            font_size = max(1, round(11 * dpr * 72 / dpi))
            for prop in (self.title.GetTextProperty(), self.bar.GetLabelTextProperty()):
                prop.SetFontSize(font_size)
            logical_height = height / dpr
            labels = 5 if logical_height >= 350 else 3 if logical_height >= 210 else 2
            self.bar.SetNumberOfLabels(labels)
            pad = max(1, round(6 * dpr))
            margin = max(1, round(12 * dpr))
            self.bar.SetTextPad(pad)

            title_size = [0.0, 0.0]
            if self.title.GetInput():
                self.title.GetSize(view.renderer, title_size)
            self._title_size = tuple(title_size)
            label_width = self._measure_labels(lut, labels)

            # MaximumWidthInPixels limits the entire actor, including labels.
            # Keep that box wide, then use BarRatio for the thin colored strip.
            # VTK insets its nominal strip by 1/8 (capped by TextPad).
            strip_slot = 12 * dpr * 8 / 7
            box_width = round(max(96 * dpr, strip_slot + label_width + 3 * pad))
            right_margin = max(margin, title_size[0] / 2 + margin - box_width + strip_slot / 2)
            left = max(margin, width - right_margin - box_width)
            box_width = max(1, min(box_width, width - left - margin))
            bottom = round(height * 0.18)
            title_room = title_size[1] + self._label_height / 2 + pad + margin
            box_height = max(1, min(round(height * 0.55), height - bottom - title_room))
            self.bar.SetMaximumWidthInPixels(round(box_width))
            self.bar.SetWidth(box_width / width)
            self.bar.SetHeight(box_height / height)
            self.bar.SetPosition(left / width, bottom / height)
            self.bar.SetBarRatio(min(1.0, strip_slot / box_width))
            # During capture VTK still caches the preceding viewport's strip
            # rectangle. Position the title from the current layout instead.
            center = left + 7 * dpr
            title_bottom = bottom + box_height + self._label_height / 2 + pad
            title_bottom = min(title_bottom, height - self._title_size[1] - 4 * dpr)
            self.title.SetPosition(center / width, max(0.0, title_bottom) / height)

    def _measure_labels(self, lut, labels):
        lo, hi = lut.GetRange()
        width = height = 0.0
        label_format = self.bar.GetLabelFormat()
        for index in range(labels):
            fraction = index / (labels - 1)
            value = (1 - fraction) * lo + fraction * hi
            if lut.UsingLogScale() and lo > 0 and hi > 0:
                value = lo ** (1 - fraction) * hi ** fraction
            self._label_probe.SetInput(label_format % value)
            size = [0.0, 0.0]
            self._label_probe.GetSize(self.view.renderer, size)
            width = max(width, size[0])
            height = max(height, size[1])
        self._label_height = height
        return width

    def dispose(self):
        """Detach only our observer and props; repeated calls are harmless."""
        if self.view is None:
            return
        if self._bivariate is not None:self._bivariate.dispose()
        self.view.window.RemoveObserver(self._observer)
        self.view.renderer.RemoveViewProp(self.bar)
        self.view.renderer.RemoveViewProp(self.title)
        self.view = None
