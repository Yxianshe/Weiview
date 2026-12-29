"""Shared scientific widgets and theme-aware workbench component helpers."""
from pathlib import Path
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets, QtSvg

from weiview.app import theme
from weiview.rendering.display_composite import composite_slice
from weiview.app.theme import TOKENS, theme_events


def __getattr__(name):
    # Older entry points import STYLE from here; do not retain a stale copy.
    if name == 'STYLE':
        return theme.STYLE
    raise AttributeError(name)

_icons = {}
_theme_icons = {}


class _ThemeIcon(QtGui.QIconEngine):
    """Resolve a shared Qt icon when it is painted, including menus and item views."""

    def __init__(self, name, role):
        super().__init__()
        self.name = name
        self.role = role

    def clone(self):
        return _ThemeIcon(self.name, self.role)

    def _source(self):
        return _raster_icon(self.name, TOKENS[self.role], self.role)

    def paint(self, painter, rect, mode, state):
        self._source().paint(painter, rect, QtCore.Qt.AlignCenter, mode, state)

    def pixmap(self, size, mode, state):
        # Qt has already multiplied this size by the screen's device ratio.
        # Calling QIcon.pixmap again here would apply that scale twice.
        value = QtGui.QPixmap(size)
        if not value.isNull():
            value.fill(QtCore.Qt.transparent)
            painter = QtGui.QPainter(value)
            self.paint(painter, value.rect(), mode, state)
            painter.end()
        return value

    def availableSizes(self, mode=QtGui.QIcon.Normal, state=QtGui.QIcon.Off):
        return self._source().availableSizes(mode, state)


def _add_icon_sizes(result, svg, color, mode, *, details=False):
    # The source files are also valid standalone SVGs. Resolve the control
    # highlights here, without recoloring channel swatches or the app identity.
    svg = svg.replace('currentColor', color)
    for ink, token in (('#1678d3', 'icon_detail'), ('#00887f', 'icon_teal'), ('#7956df', 'icon_violet')):
        svg = svg.replace(ink, TOKENS[token] if details else color)
    renderer = QtSvg.QSvgRenderer(QtCore.QByteArray(svg.encode()))
    # Render at the physical pixel sizes used by the 16–24 px controls, also
    # on 125%, 150% and 200% screens. Avoid filtering thin strokes twice.
    for size in (16, 18, 20, 22, 24, 25, 28, 30, 32, 33, 36, 40, 44, 48, 64):
        pix = QtGui.QPixmap(size, size)
        pix.fill(QtCore.Qt.transparent)
        painter = QtGui.QPainter(pix)
        renderer.render(painter)
        painter.end()
        result.addPixmap(pix, mode)


def icon(name, color=None, *, role=None):
    """Keep explicit colors fixed and let shared glyphs follow the active palette."""
    if color is not None:
        return _raster_icon(name, color, None)
    key = (name, role or 'text')
    if key not in _theme_icons:
        # Resolve missing assets in the caller, outside Qt paint callbacks.
        _raster_icon(name, TOKENS[key[1]], key[1])
        _theme_icons[key] = QtGui.QIcon(_ThemeIcon(*key))
    return _theme_icons[key]


def _raster_icon(name, color, role):
    key = (name, color, role, theme.current_theme() if role else None)
    if key not in _icons:
        raw = (Path(__file__).parents[1]/'icons'/f'{name}.svg').read_text(encoding='utf-8')
        result = QtGui.QIcon()
        _add_icon_sizes(result, raw, color, QtGui.QIcon.Normal, details=role == 'text')
        if role is not None:
            _add_icon_sizes(result, raw, TOKENS['disabled'], QtGui.QIcon.Disabled)
        _icons[key] = result
    return _icons[key]


def action_button(text, symbol, *, role=None):
    """Use the matching foreground on filled actions, including after a theme change."""
    ink = 'on_accent' if role in ('primary', 'run') else 'text'
    button = QtWidgets.QPushButton(icon(symbol, role=ink), text)
    if role:
        button.setProperty('role', role)
    return button


class NoWheelEdits(QtCore.QObject):
    def eventFilter(self, obj, event):
        if event.type() != QtCore.QEvent.Wheel:
            return False
        while isinstance(obj, QtWidgets.QWidget):
            if isinstance(obj, (QtWidgets.QAbstractScrollArea, QtWidgets.QScrollBar)):
                return False
            if isinstance(obj, (QtWidgets.QAbstractSpinBox, QtWidgets.QComboBox, QtWidgets.QAbstractSlider)):
                if isinstance(obj, QtWidgets.QComboBox) and obj.view().isVisible():
                    self._scroll(obj.view(), event)
                else:
                    parent = obj.parentWidget()
                    while parent is not None:
                        if isinstance(parent, QtWidgets.QAbstractScrollArea) and self._scroll(parent, event):
                            break
                        parent = parent.parentWidget()
                event.accept()
                return True
            obj = obj.parentWidget()
        return False

    @staticmethod
    def _scroll(area, event):
        pixels = event.pixelDelta()
        if isinstance(area, QtWidgets.QScrollArea) and not pixels.isNull():
            moved = False
            for bar, delta in ((area.horizontalScrollBar(), pixels.x()), (area.verticalScrollBar(), pixels.y())):
                if delta and bar.isVisible():
                    previous = bar.value()
                    bar.setValue(previous - delta)
                    moved |= bar.value() != previous
            return moved

        viewport = area.viewport()
        position = QtCore.QPointF(viewport.mapFromGlobal(event.globalPos()))
        forwarded = QtGui.QWheelEvent(position, event.globalPosF(), pixels, event.angleDelta(),
                                      event.buttons(), event.modifiers(), event.phase(), event.inverted(),
                                      event.source())
        forwarded.ignore()
        QtWidgets.QApplication.sendEvent(viewport, forwarded)
        return forwarded.isAccepted()


class JobSignals(QtCore.QObject):
    result = QtCore.pyqtSignal(object)
    error = QtCore.pyqtSignal(str)
    finished = QtCore.pyqtSignal()


class Job(QtCore.QRunnable):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn
        self.signals = JobSignals()

    def run(self):
        import traceback
        try:
            self.signals.result.emit(self.fn())
        except Exception:
            self.signals.error.emit(traceback.format_exc())
        finally:
            self.signals.finished.emit()


class ElidedHeading(QtWidgets.QLabel):
    """One-line workspace identity; retain the complete value in its tooltip."""
    def __init__(self,text):
        super().__init__('');self.full_text='';self.compact='';self.setMinimumWidth(0)
        self.setTextFormat(QtCore.Qt.PlainText)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored,QtWidgets.QSizePolicy.Preferred);self.setText(text)
    def setText(self,text,*,compact=''):
        self.compact=compact
        self.full_text=str(text);self.setToolTip(self.full_text);self.setAccessibleName(self.full_text);self.elide()
    def elide(self):
        if hasattr(self,'full_text'):
            metrics=self.fontMetrics()
            width=max(0,self.contentsRect().width()-(24 if self.property('heading') else 4))
            text=self.full_text
            if self.compact:
                choices = (self.compact,) if isinstance(self.compact, str) else self.compact
                for alternate in choices:
                    if metrics.horizontalAdvance(text) <= width:
                        break
                    text = alternate
            QtWidgets.QLabel.setText(self,metrics.elidedText(text,QtCore.Qt.ElideMiddle,width))
    def resizeEvent(self,event):super().resizeEvent(event);self.elide()
    def changeEvent(self,event):super().changeEvent(event);self.elide()


def heading(text,*,elide=False):
    label = ElidedHeading(text) if elide else QtWidgets.QLabel(text)
    label.setProperty('heading', True)
    return label


def settings_card(title, actions=()):
    card=QtWidgets.QFrame();card.setObjectName('SettingsCard')
    layout=QtWidgets.QVBoxLayout(card);layout.setContentsMargins(11,10,11,11);layout.setSpacing(8)
    header=QtWidgets.QHBoxLayout();header.setSpacing(5)
    label=QtWidgets.QLabel(title);label.setProperty('sectionTitle',True);header.addWidget(label,1)
    for action in actions:header.addWidget(action)
    layout.addLayout(header)
    return card,layout


def note(text):
    label = QtWidgets.QLabel(text)
    label.setWordWrap(True)
    label.setProperty('muted', True)
    return label


class CompactDoubleSpinBox(QtWidgets.QDoubleSpinBox):
    """Keep edit precision while omitting insignificant displayed zeroes."""
    def textFromValue(self,value):
        text=super().textFromValue(value)
        if self.decimals() and self.locale().decimalPoint() in text:
            text=text.rstrip('0').rstrip(self.locale().decimalPoint())
        return text


class ParameterNumber(QtWidgets.QLineEdit):
    """Scientific notation and Python's round-trip precision, without clipping."""
    def __init__(self,value,*,integer=False):
        super().__init__(str(value));self.integer=integer
        self.setToolTip('整数' if integer else '数值；支持科学计数法，例如 1e-8')

    def value(self):return int(self.text()) if self.integer else float(self.text())
    def setValue(self,value):self.setText(str(value))


def add_slider_field(form, title, field, low, high):
    """Pair a slider with a spin box or a full-precision numerical editor."""
    label = QtWidgets.QLabel(title)
    row = QtWidgets.QWidget()
    row.setObjectName('ParameterSliderRow')
    layout = QtWidgets.QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
    slider.setTracking(False)
    slider.setToolTip('拖动滑块，松开后更新数值。')
    slider.setAccessibleName(title + '滑条')
    factor = 1 if high > 10 else 100
    slider.setRange(round(low * factor), round(high * factor))
    field.setFixedWidth(86)
    field.setAccessibleName(title)
    label.setBuddy(field)
    layout.addWidget(slider, 1)
    layout.addWidget(field)
    form.addRow(label, row)

    def sync():
        try:
            value = field.value()
        except ValueError:
            return  # Incomplete input while typing a number.
        if low <= value <= high:
            with QtCore.QSignalBlocker(slider):
                slider.setValue(round(value * factor))

    slider.valueChanged.connect(lambda value: field.setValue(value / factor))
    signal = field.textChanged if isinstance(field, QtWidgets.QLineEdit) else field.valueChanged
    signal.connect(sync)
    sync()
    return label, row


def spin(value, low=0, high=1e9, decimals=3):
    w = CompactDoubleSpinBox()
    w.setDecimals(decimals)
    w.setRange(low, high)
    w.setValue(value)
    w.setKeyboardTracking(False)
    return w


class Histogram(QtWidgets.QWidget):
    """Display-only levels and gamma editor on a fixed intensity axis."""
    rangeChanged = QtCore.pyqtSignal(float, float, float)
    autoRangeRequested = QtCore.pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setMinimumSize(180, 128)
        self.setMouseTracking(True)
        self.setAccessibleName('直方图：黑场、白场和 Gamma')
        self.counts = np.zeros(128)
        self.raw_counts = np.zeros(128)
        self.edges = np.linspace(0, 1, 129)
        self.color = QtGui.QColor('#8ba8b3')
        self.low, self.high, self.gamma = 0., 1., 1.
        self._has_counts = False
        self._drag = None
        self._hover = None
        self._drag_offset = 0.
        self._set_hint(None)
        theme_events().changed.connect(self.update)

    def set_counts(self, counts, color, edges=None):
        """Set sampled counts; optional N+1 edges define physical intensities.

        The legacy two-argument form uses bin coordinates 0..N. Inputs are
        copied, and refreshing counts never emits rangeChanged.
        """
        counts = np.asarray(counts, dtype=float)
        if counts.ndim != 1 or not np.all(np.isfinite(counts)) or np.any(counts < 0):
            raise ValueError('counts must be a finite, nonnegative 1-D array')
        if edges is None:
            edges = np.arange(len(counts)+1, dtype=float) if len(counts) else np.array([0., 1.])
        else:
            edges = np.array(edges, dtype=float, copy=True)
            if (edges.ndim != 1 or len(edges) != len(counts)+1 or len(edges) < 2
                    or not np.all(np.isfinite(edges)) or np.any(np.diff(edges) <= 0)):
                raise ValueError('edges must contain N+1 finite, strictly increasing values')
        color = QtGui.QColor.fromRgbF(*color)
        self.raw_counts = counts.copy()
        self.counts, self.edges, self.color = np.log1p(counts), edges, color
        if not self._has_counts:
            self.low, self.high = float(edges[0]), float(edges[-1])
        self._has_counts = True
        self.set_range(self.low, self.high, self.gamma)

    def set_range(self, low, high, gamma=1):
        """Synchronize silently; manual levels may extend beyond sampled intensities."""
        low, high, gamma = float(low), float(high), float(gamma)
        if not np.all(np.isfinite([low, high, gamma])):
            raise ValueError('display range and gamma must be finite')
        gap = self._minimum_span()
        self.low = low
        self.high = max(high,low+gap)
        self.gamma = float(np.clip(gamma, 0.1, 5.0))
        self._set_hint(self._drag or self._hover)
        self.update()

    def _minimum_span(self):
        return max(float(self.edges[-1]-self.edges[0])*1e-6,
                   float(np.spacing(max(abs(self.edges[0]), abs(self.edges[-1])))))

    def _plot_rect(self):
        return QtCore.QRectF(14, 27, max(1, self.width()-28), max(1, self.height()-68))

    def _bounds(self):
        if self._drag and hasattr(self,'_drag_bounds'):return self._drag_bounds
        return min(float(self.edges[0]),self.low),max(float(self.edges[-1]),self.high)

    def _x(self, value):
        rect = self._plot_rect()
        lower,upper=self._bounds()
        return rect.left() + (value-lower)/(upper-lower)*rect.width()

    def _value(self, x):
        rect = self._plot_rect()
        lower,upper=self._bounds()
        return float(lower + (x-rect.left())/rect.width()*(upper-lower))

    def _gamma_point(self):
        rect = self._plot_rect()
        return QtCore.QPointF(self._x(self.low+(self.high-self.low)*0.5**self.gamma),
                             rect.center().y())

    def _hit_test(self, pos):
        rect = self._plot_rect()
        if not rect.top()-6 <= pos.y() <= rect.bottom()+24:
            return None
        candidates = [(abs(pos.x()-self._x(self.low)), 'low'),
                      (abs(pos.x()-self._x(self.high)), 'high')]
        midpoint = self._gamma_point()
        candidates.append((float(np.hypot(pos.x()-midpoint.x(), pos.y()-midpoint.y())), 'gamma'))
        distance, target = min(candidates)
        return target if distance <= 9 else None

    def _set_hint(self, target):
        hints = {
            'low': f'黑场 {self.low:.6g} · 左右拖动调整最小显示值；双击自动范围',
            'high': f'白场 {self.high:.6g} · 左右拖动调整最大显示值；双击自动范围',
            'gamma': f'Gamma {self.gamma:.3g} · 左右拖动中点调整亮度（0.1–5）；双击自动范围',
        }
        self.setToolTip(hints.get(target, '拖动黑场、白场端点或 Gamma 圆点；双击自动范围'))
        self.setCursor(QtCore.Qt.SizeHorCursor if target else QtCore.Qt.ArrowCursor)

    def _drag_to(self, x):
        old = self.low, self.high, self.gamma
        value = self._value(x-self._drag_offset)
        gap = self._minimum_span()
        lower,upper=self._bounds()
        if self._drag == 'low':
            self.low = float(np.clip(value, lower, self.high-gap))
        elif self._drag == 'high':
            self.high = float(np.clip(value, self.low+gap, upper))
        elif self._drag == 'gamma':
            u = np.clip((value-self.low)/(self.high-self.low), 0.5**5, 0.5**0.1)
            self.gamma = float(np.clip(np.log(u)/np.log(0.5), 0.1, 5.0))
        if old != (self.low, self.high, self.gamma):
            self._set_hint(self._drag)
            self.update()
            self.rangeChanged.emit(self.low, self.high, self.gamma)

    def mousePressEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            self._drag_bounds=self._bounds()
            self._drag = self._hit_test(event.pos())
            if self._drag:
                x = self._gamma_point().x() if self._drag == 'gamma' else self._x(getattr(self, self._drag))
                self._drag_offset = event.pos().x()-x
                self._set_hint(self._drag)
                self.update()
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag and event.buttons() & QtCore.Qt.LeftButton:
            self._drag_to(event.pos().x())
            event.accept()
            return
        self._hover = self._hit_test(event.pos())
        self._set_hint(self._hover)
        self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton and self._drag:
            self._drag_to(event.pos().x())
            self._drag = None
            self._hover = self._hit_test(event.pos())
            self._set_hint(self._hover)
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if event.button() == QtCore.Qt.LeftButton:
            self._drag = None
            self.autoRangeRequested.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def leaveEvent(self, event):
        self._hover = None
        if not self._drag:
            self._set_hint(None)
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        panel = QtGui.QColor(TOKENS['panel'])
        muted = QtGui.QColor(TOKENS['muted'])
        border = QtGui.QColor(TOKENS['border'])
        accent = QtGui.QColor(TOKENS['science_interaction'])
        rect = self._plot_rect()
        p.fillRect(self.rect(), panel)
        p.setPen(QtGui.QPen(border, 1))
        p.setBrush(QtGui.QColor(TOKENS['shell']))
        p.drawRoundedRect(rect, 3, 3)
        p.save()
        p.setClipRect(rect)
        p.setPen(QtGui.QPen(border, 1, QtCore.Qt.DotLine))
        for u in (0.25, 0.5, 0.75):
            p.drawLine(QtCore.QPointF(rect.left(), rect.bottom()-u*rect.height()),
                       QtCore.QPointF(rect.right(), rect.bottom()-u*rect.height()))
        peak = float(np.max(self.counts, initial=0))
        if peak > 0:
            fill = QtGui.QColor(self.color)
            fill.setAlpha(135)
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(fill)
            for i, value in enumerate(self.counts):
                x1, x2 = self._x(self.edges[i]), self._x(self.edges[i+1])
                height = float(value)/peak*rect.height()
                p.drawRect(QtCore.QRectF(x1, rect.bottom()-height, x2-x1, height))
        # Shade clipped intensities without altering the histogram itself.
        shade = QtGui.QColor(TOKENS['panel'])
        shade.setAlpha(160)
        p.fillRect(QtCore.QRectF(rect.left(), rect.top(), self._x(self.low)-rect.left(), rect.height()), shade)
        p.fillRect(QtCore.QRectF(self._x(self.high), rect.top(), rect.right()-self._x(self.high), rect.height()), shade)
        path = QtGui.QPainterPath(QtCore.QPointF(rect.left(), rect.bottom()))
        path.lineTo(self._x(self.low), rect.bottom())
        for u in np.linspace(0, 1, 129)[1:]:
            path.lineTo(self._x(self.low+u*(self.high-self.low)), rect.bottom()-u**(1/self.gamma)*rect.height())
        path.lineTo(rect.right(), rect.top())
        p.setPen(QtGui.QPen(panel, 4))
        p.setBrush(QtCore.Qt.NoBrush)
        p.drawPath(path)
        p.setPen(QtGui.QPen(accent, 1.8))
        p.drawPath(path)
        p.restore()
        # The ramp uses the same clipped gamma transform as the composite.
        ramp = QtCore.QRectF(rect.left(), rect.bottom()+9, rect.width(), 10)
        gradient = QtGui.QLinearGradient(ramp.topLeft(), ramp.topRight())
        for t in np.linspace(0, 1, 129):
            lower,upper=self._bounds()
            value = lower+t*(upper-lower)
            v = float(np.clip((value-self.low)/(self.high-self.low), 0, 1))**(1/self.gamma)
            gradient.setColorAt(float(t), QtGui.QColor.fromRgbF(self.color.redF()*v, self.color.greenF()*v, self.color.blueF()*v))
        p.setPen(QtGui.QPen(border, 1))
        p.setBrush(QtGui.QBrush(gradient))
        p.drawRoundedRect(ramp, 2, 2)
        for name, fill in (('low', QtGui.QColor(TOKENS['text'])), ('high', panel)):
            x = self._x(getattr(self, name))
            active = name == (self._drag or self._hover)
            p.setPen(QtGui.QPen(accent if active else muted, 2 if active else 1))
            p.drawLine(QtCore.QPointF(x, rect.top()), QtCore.QPointF(x, ramp.bottom()))
            p.setBrush(fill)
            p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(x, rect.bottom()+3),
                                          QtCore.QPointF(x-5, rect.bottom()+10),
                                          QtCore.QPointF(x+5, rect.bottom()+10)]))
        active = (self._drag or self._hover) == 'gamma'
        p.setPen(QtGui.QPen(accent, 2))
        p.setBrush(accent if active else panel)
        p.drawEllipse(self._gamma_point(), 5.5, 5.5)
        p.setPen(muted)
        font = p.font()
        font.setPointSizeF(8)
        p.setFont(font)
        header = QtCore.QRectF(14, 2, rect.width(), 20)
        title = 'log(1 + count) · sampled' if self.width() >= 300 else 'log(1 + count)'
        p.drawText(header, QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, title)
        p.setPen(accent)
        p.drawText(header, QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, f'γ {self.gamma:.2f}')
        p.setPen(muted)
        labels = QtCore.QRectF(rect.left(), ramp.bottom()+3, rect.width(), 17)
        lower,upper=self._bounds()
        p.drawText(labels, QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, f'{lower:.4g}')
        p.drawText(labels, QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, f'{upper:.4g}')
        if not peak:
            p.drawText(rect, QtCore.Qt.AlignCenter, '暂无计数')
        p.end()


_SECTION_AXES = {'XY': (0,1,2), 'XZ': (0,2,1), 'YZ': (1,2,0)}


class SliceCanvas(QtWidgets.QGraphicsView):
    clicked = QtCore.pyqtSignal(float,float)
    measured = QtCore.pyqtSignal(float)
    measurementFinished = QtCore.pyqtSignal(object)
    viewScaleChanged = QtCore.pyqtSignal(float)
    roiDrawn = QtCore.pyqtSignal(object)

    def __init__(self, plane):
        super().__init__()
        self._last_scale=abs(self.transform().m11())
        self.plane = plane
        self.scene_ = QtWidgets.QGraphicsScene(self)
        self.setScene(self.scene_)
        self._apply_theme()
        theme_events().changed.connect(self._apply_theme)
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setDragMode(self.ScrollHandDrag)
        self.setTransformationAnchor(self.AnchorUnderMouse)
        self.setResizeAnchor(self.AnchorViewCenter)
        # Panning uses ScrollHandDrag; delayed scrollbars would resize the
        # viewport after a wheel event and move its scene-space anchor.
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        self.setMinimumSize(100,100)
        self.pixmap = None
        self.image_bounds = QtCore.QRectF()
        self.roi_drawing = False
        self._roi_start = None
        self._roi_outline = None
        self._roi_reference = None
        self.pixel_spacing = (1,1)
        self.scale_unit = ''
        self.measuring = False
        self.first_point = None
        self.measure_items = []
        self.measurement_context = None
        self.record_items = []
        self.record_ids = []
        self._record_key = None
        self.crosshair = []
        self.unit = 'px'
        self.auto_fit = True
        self._pending_viewport = None
        self._pan_start = None
        self._pending_pick = None

    def _apply_theme(self):
        self.setBackgroundBrush(QtGui.QColor(TOKENS['image_well']))
        self.viewport().update()

    def set_image(self, rgb, spacing, position, unit='px', fit=False, *, region=None):
        self._pending_pick = None
        height,width=rgb.shape[:2]
        self.image_bounds=QtCore.QRectF(0,0,width*spacing[0],height*spacing[1])
        x0,y0=0,0
        if region is not None:
            (x0,x1),(y0,y1)=region
            rgb=rgb[y0:y1+1,x0:x1+1]
        rgb = np.ascontiguousarray(rgb)
        image_format=QtGui.QImage.Format_RGBA8888 if rgb.shape[-1]==4 else QtGui.QImage.Format_RGB888
        image = QtGui.QImage(rgb.data,rgb.shape[1],rgb.shape[0],rgb.strides[0],image_format).copy()
        if self.pixmap is None:
            self.pixmap = self.scene_.addPixmap(QtGui.QPixmap.fromImage(image))
            fit = True
        else:
            self.pixmap.setPixmap(QtGui.QPixmap.fromImage(image))
        self.pixel_spacing = spacing
        self.unit = unit
        self.pixmap.setOffset(x0,y0)
        self.pixmap.setTransform(QtGui.QTransform.fromScale(*spacing))
        self.set_cursor_position(position)
        if self._pending_viewport is not None:
            self.apply_pending_viewport()
        elif fit:
            self.fit()
        elif self.auto_fit:
            self.setSceneRect(self.pixmap.sceneBoundingRect())

    def live_scale_bar(self):
        if not self.scale_unit or self.pixmap is None:
            return None
        from weiview.app.snapshot import _snapshot_scale_bar_layout
        viewport = self.viewport()
        rect = (0, 0, viewport.width(), viewport.height())
        px = abs(self.transform().m11())
        if px <= 0 or not np.isfinite(px):
            return None
        layout = _snapshot_scale_bar_layout([(rect, 1/px, 'slice', self.plane)], self.scale_unit, 0)
        return layout[0][0] if layout else None

    def paintEvent(self, event):
        super().paintEvent(event)
        bar = self.live_scale_bar()
        if bar:
            painter = QtGui.QPainter(self.viewport())
            x, y = bar['start_px']
            label = bar['label']
            metrics = painter.fontMetrics()
            width = max(metrics.horizontalAdvance(label), bar['length_px'])
            painter.fillRect(x-5, y-metrics.height()-9, width+10, metrics.height()+14, QtGui.QColor(0,0,0,150))
            painter.setPen(QtGui.QPen(QtGui.QColor('white'), 2))
            painter.drawText(x, y-6, label)
            painter.drawLine(x, y, *bar['end_px'])
            painter.end()

    def set_cursor_position(self,position):
        if self.pixmap is None:return
        bounds=self.pixmap.sceneBoundingRect()
        if not self.crosshair:
            pen=QtGui.QPen(QtGui.QColor('#8bc4d6'),0,QtCore.Qt.DashLine)
            self.crosshair=[self.scene_.addLine(0,0,0,0,pen),self.scene_.addLine(0,0,0,0,pen)]
        x,y=((value+.5)*spacing for value,spacing in zip(position,self.pixel_spacing))
        self.crosshair[0].setLine(x,bounds.top(),x,bounds.bottom())
        self.crosshair[1].setLine(bounds.left(),y,bounds.right(),y)

    def fit(self):
        self._pending_viewport=None
        self.auto_fit=True
        if self.pixmap:
            bounds=self.pixmap.sceneBoundingRect()
            self.setSceneRect(bounds)
            self.fitInView(bounds,QtCore.Qt.KeepAspectRatio)
            self._notify_scale()

    def reset_view(self):
        QtWidgets.QGraphicsView.resetTransform(self)
        self.fit()

    def viewport_state(self):
        """Store the center in scene units and scale in logical pixels per unit."""
        if self._pending_viewport is not None:return self._pending_viewport
        if self.auto_fit or self.pixmap is None:return None
        viewport=self.viewport()
        center=self.mapToScene(QtCore.QPoint(viewport.width()//2,viewport.height()//2))
        return dict(scale=self.transform().m11(),center=[center.x(),center.y()])

    def restore_viewport(self,state):
        self._pending_viewport=state
        self.auto_fit=state is None
        self.apply_pending_viewport()

    def apply_pending_viewport(self):
        state=self._pending_viewport
        if state is None or self.pixmap is None or not self.isVisible():return
        scale=state['scale']
        center=QtCore.QPointF(*state['center'])
        viewport=self.viewport()
        width,height=viewport.width()/scale,viewport.height()/scale
        visible=QtCore.QRectF(center.x()-width/2,center.y()-height/2,width,height)
        bounds=self.pixmap.sceneBoundingRect().united(visible)
        self._pending_viewport=None
        self.setSceneRect(bounds.adjusted(-width,-height,width,height))
        anchor=self.transformationAnchor()
        self.setTransformationAnchor(self.NoAnchor)
        self.setTransform(QtGui.QTransform.fromScale(scale,scale))
        self.centerOn(center)
        self.setTransformationAnchor(anchor)

    def _notify_scale(self):
        scale=abs(self.transform().m11())
        if scale!=self._last_scale:self._last_scale=scale;self.viewScaleChanged.emit(scale)

    def scale(self,sx,sy):
        super().scale(sx,sy);self._notify_scale()

    def setTransform(self,matrix,combine=False):
        super().setTransform(matrix,combine);self._notify_scale()

    def resetTransform(self):
        super().resetTransform();self._notify_scale()

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if getattr(self,'auto_fit',False):self.fit()

    def zoom_at(self,point,factor):
        if self.pixmap is None:return
        # Explicit anchoring also works for synthetic Qt events, without moving
        # the system cursor. Padding lets small images pan away from alignment.
        before=self.mapToScene(point)
        visible=self.mapToScene(self.viewport().rect()).boundingRect()
        bounds=self.pixmap.sceneBoundingRect().united(visible)
        self.setSceneRect(bounds.adjusted(-visible.width(),-visible.height(),visible.width(),visible.height()))
        anchor=self.transformationAnchor();self.setTransformationAnchor(self.NoAnchor)
        self.scale(factor,factor)
        after=self.mapToScene(point)
        delta=after-before;self.translate(delta.x(),delta.y())
        self.setTransformationAnchor(anchor)
        # translate() does not update Qt's cached resize center. Synchronize it
        # explicitly so the next AnchorViewCenter resize retains this view.
        self.centerOn(self.mapToScene(self.viewport().rect().center()))
        self.auto_fit=False

    def clear_pending_measurement(self):
        self.first_point=None
        for item in self.measure_items:self.scene_.removeItem(item)
        self.measure_items.clear()

    def set_measurement_context(self,context):
        if context!=self.measurement_context:
            self.clear_pending_measurement();self.measurement_context=context

    def set_record_overlay(self,records,key):
        if key==self._record_key:return
        self._record_key=key
        for item in self.record_items:self.scene_.removeItem(item)
        self.record_items=[];self.record_ids=[]
        axes={'XY':(0,1),'XZ':(0,2),'YZ':(1,2)}[self.plane]
        for record in records:
            a,b=record['points_xyz'];spacing=record['spacing_xyz']
            x1,y1=(a[axis]+spacing[axis]*.5 for axis in axes)
            x2,y2=(b[axis]+spacing[axis]*.5 for axis in axes)
            line=self.scene_.addLine(x1,y1,x2,y2,QtGui.QPen(QtGui.QColor('#51d5ed'),0))
            line.setZValue(5)
            label=self.scene_.addSimpleText(f'{record["name"]} · {record["distance"]:.6g} {record["unit"]}')
            label.setBrush(QtGui.QColor('white'));label.setFlag(QtWidgets.QGraphicsItem.ItemIgnoresTransformations)
            label.setPos(x2,y2);label.setZValue(6)
            self.record_items.extend((line,label));self.record_ids.append(record['id'])

    def wheelEvent(self,e):
        delta=e.angleDelta().y() or e.pixelDelta().y()
        if delta:self.zoom_at(e.pos(),1.15 if delta>0 else 1/1.15)
        e.accept()

    def set_roi_drawing(self, enabled):
        self.roi_drawing=enabled
        self._roi_start=None
        if self._roi_outline is not None:
            self.scene_.removeItem(self._roi_outline)
            self._roi_outline=None
        if not enabled:
            self.set_roi_reference(None)
        if enabled:self.viewport().setCursor(QtCore.Qt.CrossCursor)
        else:self.viewport().unsetCursor()

    def set_roi_reference(self, bounds):
        """在重画时标出原选区，以体素外缘对齐切片。"""
        if bounds is None:
            if self._roi_reference is not None:
                self.scene_.removeItem(self._roi_reference)
                self._roi_reference = None
            return
        if self._roi_reference is None:
            pen = QtGui.QPen(QtGui.QColor(245, 248, 255, 210))
            pen.setStyle(QtCore.Qt.DashLine)
            pen.setCosmetic(True)
            pen.setWidthF(1.5)
            self._roi_reference = self.scene_.addRect(QtCore.QRectF(), pen)
            self._roi_reference.setZValue(9)
        self._roi_reference.setRect(self._roi_rect(bounds))

    def _roi_rect(self, bounds):
        (x0, x1), (y0, y1) = bounds
        sx, sy = self.pixel_spacing
        return QtCore.QRectF(x0*sx, y0*sy, (x1-x0+1)*sx, (y1-y0+1)*sy)

    def _roi_pairs(self, start, end):
        pairs=[]
        for a,b,step,length in zip((start.x(),start.y()),(end.x(),end.y()),self.pixel_spacing,
                                    (self.image_bounds.width(),self.image_bounds.height())):
            last=round(length/step)-1
            pairs.append(tuple(sorted(min(last,max(0,int(np.floor(value/step)))) for value in (a,b))))
        return tuple(pairs)

    def mousePressEvent(self,e):
        self._pending_pick = None
        if self.roi_drawing and e.button()==QtCore.Qt.LeftButton:
            point=self.mapToScene(e.pos())
            if self.pixmap is not None and self.image_bounds.contains(point):
                self._roi_start=(e.pos(),point)
                pen=QtGui.QPen(QtGui.QColor(TOKENS['science_interaction']),0)
                self._roi_outline=self.scene_.addRect(QtCore.QRectF(),pen)
                self._roi_outline.setZValue(10)
            e.accept();return
        self._pan_start=e.pos() if e.button()==QtCore.Qt.LeftButton and not self.measuring else None
        if e.button()==QtCore.Qt.LeftButton and self.pixmap:
            p = self.mapToScene(e.pos())
            if self.pixmap.sceneBoundingRect().contains(p):
                if self.measuring:
                    if self.first_point is None:
                        for item in self.measure_items:
                            self.scene_.removeItem(item)
                        self.measure_items.clear()
                        self.first_point = p
                    else:
                        q = self.first_point
                        d = float(np.hypot(p.x()-q.x(),p.y()-q.y()))
                        line = self.scene_.addLine(q.x(),q.y(),p.x(),p.y(),QtGui.QPen(QtGui.QColor('#51d5ed'),0))
                        label = self.scene_.addSimpleText(f'{d:.4g} {self.unit}')
                        label.setBrush(QtGui.QColor('white'))
                        label.setFlag(QtWidgets.QGraphicsItem.ItemIgnoresTransformations)
                        label.setPos(p)
                        self.measure_items += [line,label]
                        self.first_point = None
                        sx,sy=self.pixel_spacing
                        self.measurementFinished.emit([[q.x()/sx-.5,q.y()/sy-.5],[p.x()/sx-.5,p.y()/sy-.5]])
                        self.measured.emit(d)
                    return
                # ScrollHandDrag starts with the same button as picking. Wait until
                # release so panning cannot add a point or move a linked section.
                self._pending_pick = (p.x()/self.pixel_spacing[0], p.y()/self.pixel_spacing[1])
        super().mousePressEvent(e)

    def mouseMoveEvent(self,e):
        if self._roi_start is not None:
            bounds = self._roi_pairs(self._roi_start[1], self.mapToScene(e.pos()))
            self._roi_outline.setRect(self._roi_rect(bounds))
            e.accept();return
        if self._pan_start is not None and (e.pos()-self._pan_start).manhattanLength()>=QtWidgets.QApplication.startDragDistance():
            self._pending_pick = None
            if self.auto_fit:self.zoom_at(self._pan_start,1.)
            self.auto_fit=False
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self,e):
        pick, self._pending_pick = self._pending_pick, None
        start, self._pan_start = self._pan_start, None
        if self.roi_drawing and e.button()==QtCore.Qt.LeftButton:
            start=self._roi_start
            self.set_roi_drawing(True)
            if start is not None and (e.pos()-start[0]).manhattanLength()>=QtWidgets.QApplication.startDragDistance():
                self.roiDrawn.emit(self._roi_pairs(start[1],self.mapToScene(e.pos())))
            e.accept();return
        super().mouseReleaseEvent(e)
        if (pick is not None and e.button()==QtCore.Qt.LeftButton and start is not None
                and (e.pos()-start).manhattanLength()<QtWidgets.QApplication.startDragDistance()):
            self.clicked.emit(*pick)


class Sections(QtWidgets.QWidget):
    cursorChanged = QtCore.pyqtSignal()
    sectionRefreshed = QtCore.pyqtSignal()
    measured = QtCore.pyqtSignal(float)
    measurementCreated = QtCore.pyqtSignal(object)
    roiDrawn = QtCore.pyqtSignal(object,object)
    roiDrawingChanged = QtCore.pyqtSignal(bool)

    def __init__(self):
        super().__init__()
        self.dataset = None
        self.states = []
        self.channel_ids = []
        self.t = 0
        self.indices = [0,0,0]  # XYZ
        self.section_mode=True
        self.slice_plane='XY'
        self.scalar_provider=None
        self.display_roi=None
        self.roi_drawing=False
        self.cancel_roi_shortcut=QtWidgets.QShortcut(QtGui.QKeySequence('Esc'),self)
        self.cancel_roi_shortcut.setEnabled(False)
        self.cancel_roi_shortcut.activated.connect(lambda:self.set_roi_drawing(False))
        self._image_keys={}
        from weiview.measurements.measurement_core import MeasurementIndex
        self._measurement_index=MeasurementIndex([]);self._measurement_generation=0
        self.fit_timer=QtCore.QTimer(self)
        self.fit_timer.setSingleShot(True)
        self.fit_timer.timeout.connect(self._fit_auto_visible)
        self.grid = QtWidgets.QGridLayout(self)
        self.grid.setContentsMargins(0,0,0,0)
        self.grid.setSpacing(3)
        self.panels,self.canvases,self.sliders,self.labels = {},{},{},{}
        self.reset_buttons={}
        self.layer_numbers = {}
        self.coordinates = QtWidgets.QFrame()
        self.coordinates.setObjectName('SectionCoordinates')
        form = QtWidgets.QFormLayout(self.coordinates)
        form.setFormAlignment(QtCore.Qt.AlignCenter)
        form.setVerticalSpacing(5)
        form.addRow(heading('截面位置 · 体素'))
        self.axis_fields = {}
        for axis, name in enumerate('XYZ'):
            field = QtWidgets.QSpinBox()
            field.setAccessibleName(name + ' 轴体素位置，从 1 开始')
            field.setKeyboardTracking(False)
            field.valueChanged.connect(lambda value, p=('YZ','XZ','XY')[axis]: self.set_index(p, value - 1))
            self.axis_fields[name] = field
            form.addRow(name, field)
        self.coordinates.hide()
        for i,plane in enumerate(('XY','XZ','YZ')):
            panel=QtWidgets.QWidget()
            layout=QtWidgets.QVBoxLayout(panel)
            layout.setContentsMargins(0,0,0,0)
            layout.setSpacing(1)
            label=heading(plane,elide=True)
            canvas=SliceCanvas(plane)
            header=QtWidgets.QWidget();row=QtWidgets.QHBoxLayout(header);row.setContentsMargins(0,0,3,0);row.setSpacing(3)
            reset=QtWidgets.QToolButton();reset.setText('重置缩放');reset.setIcon(icon('focus'))
            reset.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon);reset.setAccessibleName('重置 '+plane+' 缩放')
            reset.setToolTip('重置缩放 / Reset Zoom\n恢复该截面的缩放和平移并居中；切片位置、测量和数据保持不变。')
            reset.clicked.connect(canvas.reset_view)
            row.addWidget(label,1);row.addWidget(reset)
            slider=QtWidgets.QSlider(QtCore.Qt.Horizontal)
            slider.setToolTip('拖动或使用方向键切换切片')
            footer=QtWidgets.QHBoxLayout()
            footer.setContentsMargins(8,3,8,3)
            number=QtWidgets.QLabel()
            number.setProperty('small',True)
            self.layer_numbers[plane]=number
            footer.addWidget(slider,1)
            footer.addWidget(number)
            layout.addWidget(header);layout.addWidget(canvas,1);layout.addLayout(footer)
            self.grid.addWidget(panel,0,i)
            self.panels[plane],self.canvases[plane],self.sliders[plane],self.labels[plane]=panel,canvas,slider,label
            self.reset_buttons[plane]=reset
            slider.valueChanged.connect(lambda v,p=plane:self.set_index(p,v))
            canvas.clicked.connect(lambda x,y,p=plane:self.set_cursor(p,np.floor(x),np.floor(y)))
            canvas.measured.connect(self.measured)
            canvas.measurementFinished.connect(lambda points,p=plane:self._measurement_finished(p,points))
            canvas.roiDrawn.connect(lambda pairs,p=plane:self.roiDrawn.emit(_SECTION_AXES[p][:2],pairs))

    def set_dataset(self,dataset,states,t=0):
        self.set_roi_drawing(False,refresh=False)
        self.display_roi=None
        self.dataset,self.states,self.t=dataset,states,t
        self._image_keys.clear()
        self.channel_ids=[i for i,s in enumerate(states) if s.get('visible',True)][:4] or [0]
        for canvas in self.canvases.values():
            canvas.clear_pending_measurement();canvas.measuring=False
            canvas.restore_viewport(None)
        self.set_measurement_records([],refresh=False)
        if dataset is None:
            self.channel_ids=[]
            for plane,canvas in self.canvases.items():
                canvas.scene_.clear()
                canvas.pixmap=None;canvas.crosshair=[]
                canvas.record_items=[];canvas.record_ids=[];canvas._record_key=None
                canvas.set_measurement_context(None)
                self.labels[plane].setText(plane)
            return
        shape=dataset.data.shape[-3:][::-1]
        self.indices=[int(n//2) for n in shape]
        for p,axis in [('XY',2),('XZ',1),('YZ',0)]:
            s=self.sliders[p]
            s.blockSignals(True);s.setRange(0,shape[axis]-1);s.setValue(self.indices[axis]);s.blockSignals(False)
        self.refresh(fit=True,force=False)

    def set_measuring(self,enabled):
        if enabled:self.set_roi_drawing(False)
        for canvas in self.canvases.values():
            canvas.clear_pending_measurement();canvas.measuring=bool(enabled)

    def set_roi_drawing(self,enabled,*,refresh=True):
        enabled=bool(enabled and self.dataset is not None)
        if self.roi_drawing==enabled:return
        self.roi_drawing=enabled
        self.cancel_roi_shortcut.setEnabled(enabled)
        if enabled:self.set_measuring(False)
        for canvas in self.canvases.values():canvas.set_roi_drawing(enabled)
        if self.display_roi is not None and refresh:self.refresh(force=False)
        self.roiDrawingChanged.emit(enabled)

    def set_display_roi(self,bounds,*,refresh=True,position=None):
        if self.dataset is None:return
        if bounds==self.display_roi:
            if position is not None:self.set_position(position,refresh=refresh)
            return
        self.display_roi=bounds
        limits=self._axis_limits()
        requested=self.indices if position is None else position
        position=[min(hi,max(lo,value)) for value,(lo,hi) in zip(requested,limits)]
        for plane,(_,_,axis) in _SECTION_AXES.items():
            slider=self.sliders[plane]
            with QtCore.QSignalBlocker(slider):
                slider.setRange(*limits[axis]);slider.setValue(position[axis])
        changed=position!=self.indices
        self.indices=position
        if refresh:self.refresh(force=False)
        if changed:self.cursorChanged.emit()

    def _axis_limits(self):
        return self.display_roi or tuple((0,n-1) for n in self.dataset.shape[-3:][::-1])

    def set_measurement_records(self,records,*,refresh=True):
        from weiview.measurements.measurement_core import MeasurementIndex
        self._measurement_index=MeasurementIndex(records);self._measurement_generation+=1
        if refresh:self._refresh_measurements()

    def _refresh_measurements(self):
        if self.dataset is None:return
        for plane,axis in (('XY',2),('XZ',1),('YZ',0)):
            index=self.indices[axis];key=(self._measurement_generation,self.t,plane,index,tuple(self.dataset.spacing))
            self.canvases[plane].set_record_overlay(self._measurement_index.visible(self.t,plane,index),key)

    def _measurement_finished(self,plane,points):
        canvas=self.canvases[plane];payload=canvas.measurement_binding
        ds=self.dataset;ids=self.channel_ids or [0]
        if (payload['dataset'] is not ds or payload['data'] is not ds.data or payload['frame']!=self.t
                or payload['spacing']!=tuple(ds.spacing) or payload['unit']!=ds.unit or payload['channels']!=list(ids)):
            canvas.clear_pending_measurement();return
        self.measurementCreated.emit(dict(payload,points_uv=points))

    def set_index(self,plane,value):
        indices=list(self.indices);indices[{'XY':2,'XZ':1,'YZ':0}[plane]]=value
        self.set_position(indices)

    def set_cursor(self,plane,a,b):
        if not self.dataset:return
        axes={'XY':(0,1),'XZ':(0,2),'YZ':(1,2)}[plane]
        indices=list(self.indices)
        for axis,value in zip(axes,(a,b)):indices[axis]=value
        self.set_position(indices)

    def set_position(self,indices,*,refresh=True):
        """Set one complete XYZ location, synchronizing sliders with one refresh."""
        if self.dataset is None:return
        position=[min(hi,max(lo,int(round(value)))) for (lo,hi),value in zip(self._axis_limits(),indices)]
        if position==self.indices:return
        self.indices=position
        for p,axis in [('XY',2),('XZ',1),('YZ',0)]:
            self.sliders[p].blockSignals(True);self.sliders[p].setValue(self.indices[axis]);self.sliders[p].blockSignals(False)
        if refresh:self.refresh(force=False)
        self.cursorChanged.emit()

    def refresh(self,fit=False,*,force=True):
        if self.dataset is None:return
        if force:self._image_keys.clear()
        x,y,z=self.indices
        sx,sy,sz=self.dataset.spacing
        ids=self.channel_ids or [0]
        states=[self.states[c] for c in ids]
        display=tuple((s.get('low',0),s.get('high',1),s.get('gamma',1),s.get('opacity',1),tuple(s.get('color',(1,1,1))),s.get('visible',True)) for s in states)
        planes={'XY':((sx,sy),(x,y),z),'XZ':((sx,sz),(x,z),y),'YZ':((sy,sz),(y,z),x)}
        vols=None
        scalar_key=self.scalar_provider.slice_key() if self.scalar_provider is not None else None
        from weiview.data_io.data import calibration_metadata
        calibrated_axes=calibration_metadata(self.dataset)['calibrated_axes']
        from weiview.measurements.calibration_core import can_convert_units
        calibrated = can_convert_units(self.dataset.unit, 'm') or self.dataset.unit == 'pm'
        for p,(spacing,position,index) in planes.items():
            axes=_SECTION_AXES[p][:2]
            roi_plane = tuple(self.display_roi[axis] for axis in axes) if self.display_roi else None
            region = None if self.roi_drawing else roi_plane
            context=(id(self.dataset),id(self.dataset.data),tuple(self.dataset.shape),tuple(self.dataset.spacing),self.dataset.unit,self.t,p,index,tuple(ids))
            canvas=self.canvases[p]
            canvas.scale_unit = self.dataset.unit if calibrated and p[0] in calibrated_axes else ''
            canvas.set_measurement_context(context)
            canvas.measurement_binding=dict(dataset=self.dataset,data=self.dataset.data,shape=tuple(self.dataset.shape),spacing=tuple(self.dataset.spacing),unit=self.dataset.unit,frame=self.t,plane=p,slice_index=index,channels=list(ids))
            key=(context,display,region,scalar_key)
            if p in self.visible_planes():
                if self._image_keys.get(p)!=key:
                    if scalar_key is not None:
                        image=self.scalar_provider.slice_image(p,index)
                    else:
                        if vols is None:vols=[self.dataset.volume(self.t,c) for c in ids]
                        arrays=([v[z,:,:] for v in vols] if p=='XY' else [v[:,y,:] for v in vols] if p=='XZ' else [v[:,:,x] for v in vols])
                        image=composite_slice(arrays,states)
                    canvas.set_image(image,spacing,position,self.dataset.unit,fit or canvas.auto_fit,region=region)
                    self._image_keys[p]=key
                else:
                    canvas.set_cursor_position(position)
                    if fit:canvas.fit()
                canvas.set_roi_reference(roi_plane if self.roi_drawing else None)
            axis=_SECTION_AXES[p][2]
            axis_name='XYZ'[axis]
            title=f'{p} · FLIM模式' if scalar_key is not None else p
            tooltip=f'{title}\n原始切片索引（从 0 开始）：{index}'
            if axis_name in calibrated_axes and self.dataset.unit!='px':
                physical=index*self.dataset.spacing[axis]
                position_text=f'{axis_name}={physical:.4g} {self.dataset.unit}'
                tooltip+=f'\n物理位置：{physical:g} {self.dataset.unit}'
            else:position_text=f'{axis_name} 第 {index+1} 层'
            compact = f'{p} FLIM · {position_text}' if scalar_key is not None else f'{p} {position_text}'
            self.labels[p].setText(f'{title} · {position_text}', compact=compact)
            self.layer_numbers[p].setText(f'{index + 1} / {self.dataset.shape[-1-axis]}')
            field = self.axis_fields[axis_name]
            low, high = self._axis_limits()[axis]
            with QtCore.QSignalBlocker(field):
                field.setRange(low+1, high+1)
                field.setValue(index+1)
            self.labels[p].setToolTip(tooltip)
        self._refresh_measurements()
        self.sectionRefreshed.emit()

    def grab_for_export(self):
        # Snapshot rendering adds its own scale at output resolution.
        saved = [canvas.scale_unit for canvas in self.canvases.values()]
        try:
            for canvas in self.canvases.values():
                canvas.scale_unit = ''
            return self.grab()
        finally:
            for canvas, unit in zip(self.canvases.values(), saved):
                canvas.scale_unit = unit
                canvas.viewport().update()

    def visible_planes(self):
        return ('XY','XZ','YZ') if self.section_mode else (self.slice_plane,)

    def viewport_states(self):
        return {plane:state for plane,canvas in self.canvases.items()
                if (state:=canvas.viewport_state()) is not None}

    def restore_viewports(self,states):
        for plane,state in states.items():
            self.canvases[plane].restore_viewport(state)

    def set_slice_plane(self,plane):
        if plane not in ('XY','XZ','YZ'):raise ValueError('切片方向必须为 XY、XZ 或 YZ')
        self.slice_plane=plane
        if not self.section_mode:self.set_mode(False)

    def set_mode(self,section):
        self.set_roi_drawing(False,refresh=False)
        self.section_mode=bool(section)
        style=QtCore.Qt.ToolButtonIconOnly if self.section_mode else QtCore.Qt.ToolButtonTextBesideIcon
        for p,panel in self.panels.items():
            visible=p in self.visible_planes()
            if not visible:self.canvases[p].clear_pending_measurement()
            panel.setVisible(visible)
            self.reset_buttons[p].setToolButtonStyle(style)
        self.arrange_views()
        self.refresh(force=False)
        self.fit_timer.start(10)

    def arrange_views(self):
        mode='single' if not getattr(self,'section_mode',True) else 'compact' if self.width()<720 else 'wide'
        key=(mode,self.slice_plane if mode=='single' else None)
        if key==getattr(self,'_layout_key',None):return
        self._layout_key=key
        self.layout_mode=mode
        for panel in self.panels.values():self.grid.removeWidget(panel)
        self.grid.removeWidget(self.coordinates)
        self.coordinates.setVisible(mode=='wide')
        for i in range(3):self.grid.setColumnStretch(i,0)
        for i in range(2):self.grid.setRowStretch(i,0)
        if mode=='compact':
            self.grid.addWidget(self.panels['XY'],0,0,1,2);self.grid.addWidget(self.panels['XZ'],1,0);self.grid.addWidget(self.panels['YZ'],1,1)
            self.grid.setColumnStretch(0,1);self.grid.setColumnStretch(1,1);self.grid.setRowStretch(0,1);self.grid.setRowStretch(1,1)
        elif mode=='single':
            self.grid.addWidget(self.panels[self.slice_plane],0,0);self.grid.setColumnStretch(0,1);self.grid.setRowStretch(0,1)
        else:
            self.grid.addWidget(self.panels['XY'],0,0)
            self.grid.addWidget(self.panels['YZ'],0,1)
            self.grid.addWidget(self.panels['XZ'],1,0)
            self.grid.addWidget(self.coordinates,1,1)
            self.grid.setColumnStretch(0, 3)
            self.grid.setColumnStretch(1, 1)
            self.grid.setRowStretch(0, 3)
            self.grid.setRowStretch(1, 1)

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if hasattr(self,'panels') and len(self.panels)==3:self.arrange_views();self.fit_timer.start(10)

    def showEvent(self,event):
        super().showEvent(event)
        self.fit_timer.start(0)

    def fit_canvases(self):
        for canvas in self.canvases.values():canvas.reset_view()

    def fit_visible(self):
        for p in self.visible_planes():self.canvases[p].fit()

    def _fit_auto_visible(self):
        for p in self.visible_planes():
            canvas=self.canvases[p]
            if canvas.auto_fit:canvas.fit()
            elif p in self._image_keys:canvas.apply_pending_viewport()
