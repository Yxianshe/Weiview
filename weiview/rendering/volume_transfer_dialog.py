"""Detached volume-opacity drafts and a Qt-painted display-level curve."""
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from weiview.preprocessing.image_processing_ui import ImageProcessWindow, _label
from weiview.app.theme import TOKENS, theme_events
from weiview.rendering.volume_transfer import default_profile, normalize_profile
from weiview.app.widgets import ParameterNumber


class _TransferCurve(QtWidgets.QWidget):
    """Transient display-level viewport; handle geometry stays in logical pixels."""

    draftChanged = QtCore.pyqtSignal(object)

    def __init__(self, mode, profile, color, parent=None, *, histogram=None):
        counts = None if histogram is None else np.array(histogram, dtype=float, copy=True)
        if counts is not None:
            if counts.ndim != 1 or not np.all(np.isfinite(counts) & (counts >= 0.)):
                raise ValueError('直方图须为一维、有限且非负的计数。')
            counts.setflags(write=False)
        super().__init__(parent)
        self._mode = mode
        self._profile = dict(profile)
        self._color = QtGui.QColor.fromRgbF(*color)
        self._view_range = (0., 255.)
        self._histogram_counts = counts
        # Cache data coordinates once. Painting only transforms this path;
        # opacity edits, viewport changes, resizing and themes never rebin it.
        self._histogram_path = QtGui.QPainterPath()
        if counts is not None and counts.size:
            heights = np.log1p(counts)
            maximum = float(heights.max())
            if maximum > 0.:
                heights /= maximum
            self._histogram_path.moveTo(0., 0.)
            width = 255. / counts.size
            for index, height in enumerate(heights):
                self._histogram_path.lineTo(index * width, float(height))
                self._histogram_path.lineTo((index + 1) * width, float(height))
            self._histogram_path.lineTo(255., 0.)
            self._histogram_path.closeSubpath()
        self._drag = None
        self.setMinimumSize(0, 146)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setMouseTracking(True)
        self.setAccessibleName('体不透明度曲线：显示级别 0–255，不透明度 0–1')
        self.setToolTip(
            '左右拖动端点；Step 上限或 Peak 峰点也可上下拖动调整不透明度。\n'
            '图内滚轮以指针为中心水平缩放；右键双击复位视区，仅在曲线启用且有效时可用。\n'
            '背景直方图（若有）为采样／箱中点近似，按 log(1+计数) 归一化高度；'
            '不代表不透明度或全体素精确计数。')
        self.set_profile(profile)
        theme_events().changed.connect(self.update)

    def sizeHint(self):
        return QtCore.QSize(380, 174)

    @property
    def view_range(self):
        """Current display-level interval, independent of profile metadata."""
        return self._view_range

    @property
    def histogram_counts(self):
        """Detached source counts, or None when no histogram was supplied."""
        return None if self._histogram_counts is None else self._histogram_counts.copy()

    def set_profile(self, profile):
        self._profile = dict(profile)
        self.setAccessibleDescription(
            f"{profile['shape']}；下限 {profile['low']}；上限 {profile['high']}；"
            f"峰位 {profile['peak']}；不透明度 {profile['opacity']}")
        self.update()

    def _plot_rect(self):
        return QtCore.QRectF(44., 22., max(1., self.width() - 58.),
                             max(1., self.height() - 56.))

    def _point(self, level, opacity):
        rect = self._plot_rect()
        low, high = self._view_range
        return QtCore.QPointF(rect.left() + (level - low) / (high - low) * rect.width(),
                              rect.bottom() - opacity * rect.height())

    def _handles(self):
        profile = self._profile
        peak = profile['shape'] == 'peak'
        handles = {'low': self._point(profile['low'], 0.),
                   'high': self._point(profile['high'], 0. if peak else profile['opacity'])}
        if peak:
            handles['peak'] = self._point(profile['peak'], profile['opacity'])
        return handles

    def _hit_test(self, position):
        rect = self._plot_rect()
        candidates = [((position.x() - point.x()) ** 2 +
                       (position.y() - point.y()) ** 2, name)
                      for name, point in self._handles().items() if rect.contains(point)]
        if not candidates:
            return None
        distance, name = min(candidates)
        return name if distance <= 9. ** 2 else None

    def mousePressEvent(self, event):
        if self.isEnabled() and event.button() == QtCore.Qt.LeftButton:
            target = self._hit_test(event.localPos())
            if target:
                self._drag = target
                self._press_point = event.localPos()
                self._press_profile = dict(self._profile)
                self._press_offset = event.localPos() - self._handles()[target]
                event.accept()
                return
        super().mousePressEvent(event)

    def _drag_to(self, position):
        profile = dict(self._press_profile)
        rect = self._plot_rect()
        point = position - self._press_offset
        # Unmoved axes retain the original float exactly, including click-only
        # gestures; mapping a handle to pixels and back can otherwise round it.
        if position.x() != self._press_point.x():
            low, high = self._view_range
            profile[self._drag] = max(0., min(255.,
                low + (point.x() - rect.left()) / rect.width() * (high - low)))
        if (self._drag == 'peak' or self._drag == 'high' and profile['shape'] == 'step'):
            if position.y() != self._press_point.y():
                profile['opacity'] = max(0., min(1.,
                    (rect.bottom() - point.y()) / rect.height()))
        try:
            value = normalize_profile(profile, self._mode)
        except ValueError:
            return  # Keep the last valid draft when a handle crosses a neighbour.
        if value != self._profile:
            self.set_profile(value)
            self.draftChanged.emit(dict(value))

    def mouseMoveEvent(self, event):
        if self.isEnabled() and self._drag and event.buttons() & QtCore.Qt.LeftButton:
            self._drag_to(event.localPos())
            event.accept()
            return
        target = self._hit_test(event.localPos()) if self.isEnabled() else None
        self.setCursor(QtCore.Qt.SizeAllCursor if target in ('peak', 'high')
                       else QtCore.Qt.SizeHorCursor if target else QtCore.Qt.ArrowCursor)
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.isEnabled() and event.button() == QtCore.Qt.LeftButton and self._drag:
            self._drag_to(event.localPos())
            self._drag = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def changeEvent(self, event):
        if event.type() == QtCore.QEvent.EnabledChange and not self.isEnabled():
            self._drag = None
            self.unsetCursor()
        super().changeEvent(event)

    def wheelEvent(self, event):
        rect = self._plot_rect()
        position = event.posF()
        delta = event.angleDelta().y()
        if (not self.isEnabled() or self._drag or not rect.contains(position) or not delta):
            event.ignore()
            return
        low, high = self._view_range
        span = max(1., min(255., (high - low) * .8 ** (delta / 120.)))
        fraction = (position.x() - rect.left()) / rect.width()
        anchor = low + fraction * (high - low)
        left = max(0., min(255. - span, anchor - fraction * span))
        view_range = (left, left + span)
        if view_range != self._view_range:
            self._view_range = view_range
            self.update()
        event.accept()

    def mouseDoubleClickEvent(self, event):
        if (self.isEnabled() and not self._drag and event.button() == QtCore.Qt.RightButton
                and self._plot_rect().contains(event.localPos())):
            if self._view_range != (0., 255.):
                self._view_range = (0., 255.)
                self.update()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, event):
        painter = QtGui.QPainter(self)
        painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.fillRect(self.rect(), QtGui.QColor(TOKENS['canvas']))
        rect = self._plot_rect()
        painter.setPen(QtGui.QPen(QtGui.QColor(TOKENS['border']), 1.))
        painter.drawRect(rect)
        painter.setPen(QtGui.QPen(QtGui.QColor(TOKENS['border']), 1., QtCore.Qt.DotLine))
        for fraction in (.25, .5, .75):
            x = rect.left() + fraction * rect.width()
            y = rect.bottom() - fraction * rect.height()
            painter.drawLine(QtCore.QPointF(x, rect.top()), QtCore.QPointF(x, rect.bottom()))
            painter.drawLine(QtCore.QPointF(rect.left(), y), QtCore.QPointF(rect.right(), y))

        painter.save()
        painter.setClipRect(rect)
        painter.save()
        low, high = self._view_range
        painter.translate(rect.left(), rect.bottom())
        painter.scale(rect.width() / (high - low), -rect.height())
        painter.translate(-low, 0.)
        histogram_color = QtGui.QColor(TOKENS['muted'])
        histogram_color.setAlphaF(.30 if self.isEnabled() else .18)
        painter.fillPath(self._histogram_path, histogram_color)
        painter.restore()

        handles = self._handles()
        points = [self._point(0., 0.), handles['low']]
        if 'peak' in handles:
            points.append(handles['peak'])
        points.extend((handles['high'], self._point(255.,
                      self._profile['opacity'] if self._profile['shape'] == 'step' else 0.)))
        path = QtGui.QPainterPath(points[0])
        for point in points[1:]:
            path.lineTo(point)
        area = QtGui.QPainterPath(path)
        area.lineTo(self._point(255., 0.))
        area.closeSubpath()
        fill = QtGui.QColor(self._color)
        fill.setAlphaF(.14 if self.isEnabled() else .06)
        painter.fillPath(area, fill)
        series = self._color if self.isEnabled() else QtGui.QColor(TOKENS['muted'])
        painter.setPen(QtGui.QPen(series, 2.))
        painter.drawPath(path)
        painter.setPen(QtGui.QPen(QtGui.QColor(
            TOKENS['science_interaction'] if self.isEnabled() else TOKENS['muted']), 1.5))
        painter.setBrush(QtGui.QColor(TOKENS['field']))
        for point in handles.values():
            painter.drawEllipse(point, 4., 4.)
        painter.restore()

        painter.setPen(QtGui.QColor(TOKENS['muted']))
        painter.drawText(QtCore.QRectF(0., 0., self.width(), 18.),
                         QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, '不透明度（0–1）')
        for text, y in (('1', rect.top() - 8.), ('0', rect.bottom() - 8.)):
            painter.drawText(QtCore.QRectF(2., y, 34., 16.),
                             QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, text)
        painter.drawText(QtCore.QRectF(rect.left(), rect.bottom() + 3., rect.width() / 2., 16.),
                         QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter, f'{low:.4g}')
        painter.drawText(QtCore.QRectF(rect.center().x(), rect.bottom() + 3., rect.width() / 2., 16.),
                         QtCore.Qt.AlignRight | QtCore.Qt.AlignVCenter, f'{high:.4g}')
        painter.drawText(QtCore.QRectF(rect.left(), rect.bottom() + 18., rect.width(), 16.),
                         QtCore.Qt.AlignCenter, '显示级别（0–255）')


class VolumeTransferDialog(ImageProcessWindow):
    """Edit display metadata; applying and restoring previews belong to the host."""

    previewChanged = QtCore.pyqtSignal(object)

    def __init__(self, mode, profile=None, *, opacity=.65, color=(.3, .8, .6),
                 histogram=None, parent=None):
        initial = normalize_profile(profile, mode)
        baseline = default_profile(opacity)
        draft = baseline if initial is None else initial
        super().__init__(parent)
        self._mode = mode
        self._baseline_opacity = baseline['opacity']
        self._last_valid_peak = draft['peak']
        self._loading = True
        self._last_preview = None if initial is None else dict(initial)
        self.setModal(True)
        self._shell('体不透明度曲线', (460, 600))
        self.content.setSpacing(8)
        intro = _label('Gamma 后显示级别 0–255；原始像素不变。')
        intro.setToolTip(
            '横轴为颜色窗口与 Gamma 后的 0–255 显示级别，非原始强度；仅调整显示。')
        self.content.addWidget(intro)
        self.enabled_check = QtWidgets.QCheckBox('启用当前模式的曲线')
        self.enabled_check.setToolTip('关闭时沿用原有不透明度；保留本次曲线草稿。')
        self.enabled_check.setChecked(initial is not None)
        self.content.addWidget(self.enabled_check)
        self.curve = _TransferCurve(mode, draft, color, histogram=histogram)
        self.content.addWidget(self.curve)
        if histogram is not None:
            histogram_note = _label('灰色：采样分布 · log(1+计数)')
            histogram_note.setToolTip(
                '背景：采样分布／箱中点近似；log(1+计数) 高度归一化，不表示不透明度。')
            self.content.addWidget(histogram_note)

        self._editor = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(self._editor)
        form.setContentsMargins(0, 0, 0, 0)
        form.setRowWrapPolicy(form.DontWrapRows)
        form.setFieldGrowthPolicy(form.AllNonFixedFieldsGrow)
        form.setLabelAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(6)
        self.shape_combo = QtWidgets.QComboBox()
        self.shape_combo.addItem('Step · 阶梯', 'step')
        if mode == 'blend':
            self.shape_combo.addItem('Peak · 峰形', 'peak')
        self.shape_combo.setAccessibleName('曲线形状')
        self.shape_combo.setToolTip('Step 从下限渐升至上限；Peak 仅适用于 Blend。')
        self.shape_combo.setSizeAdjustPolicy(self.shape_combo.AdjustToMinimumContentsLengthWithIcon)
        self.shape_combo.setMinimumContentsLength(4)
        self.shape_combo.setCurrentIndex(self.shape_combo.findData(draft['shape']))
        form.addRow('曲线', self.shape_combo)
        for key, title, tooltip in (
                ('low', '下限（0–255）', '显示级别；下限须小于上限。'),
                ('high', '上限（0–255）', '显示级别；上限须大于下限。'),
                ('peak', '峰位（0–255）', '仅 Peak 使用；须严格位于上下限之间。'),
                ('opacity', '不透明度（0–1）', '曲线最大不透明度；0 为完全透明。')):
            field = ParameterNumber(draft[key])
            field.setAccessibleName(title)
            field.setToolTip(tooltip + ' 支持科学计数法。')
            setattr(self, key, field)
            form.addRow(title, field)
        for field in (self.shape_combo, self.low, self.high, self.peak, self.opacity):
            field.setMinimumWidth(0)
            field.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)
        self.content.addWidget(self._editor)
        self.error = _label('')
        self.content.addWidget(self.error)
        self.content.addStretch()

        self.reset_button = QtWidgets.QPushButton('重置')
        self.reset_button.setToolTip('启用默认 Step 草稿；恢复打开对话框时的不透明度基线。')
        self.cancel_button = QtWidgets.QPushButton('取消')
        self.apply_button = QtWidgets.QPushButton('应用')
        self.apply_button.setProperty('role', 'primary')
        self.footer.addWidget(self.reset_button)
        self.footer.addStretch()
        self.footer.addWidget(self.cancel_button)
        self.footer.addWidget(self.apply_button)
        self.reset_button.clicked.connect(self._reset)
        self.cancel_button.clicked.connect(self.reject)
        self.apply_button.clicked.connect(self._apply)
        self.enabled_check.toggled.connect(self._changed)
        self.shape_combo.currentIndexChanged.connect(self._changed)
        for field in (self.low, self.high, self.peak, self.opacity):
            field.textChanged.connect(self._changed)
        self.curve.draftChanged.connect(self._curve_changed)
        self._loading = False
        self._validate()
        # Materialize the popup before installing the shared guard on descendants.
        self.shape_combo.view()
        self._finish()
        for control in self.findChildren(QtWidgets.QWidget):
            control.installEventFilter(self._wheel_guard)

    def parameters(self):
        """Return fresh canonical metadata, None when off, or raise ValueError."""
        if not self.enabled_check.isChecked():
            return None
        draft = {'shape': self.shape_combo.currentData()}
        for key, title in (('low', '下限'), ('high', '上限'),
                           ('peak', '峰位'), ('opacity', '不透明度')):
            try:
                draft[key] = getattr(self, key).value()
                if key == 'peak' and draft['shape'] == 'step':
                    draft[key] = normalize_profile({'peak': draft[key]}, self._mode)['peak']
            except (ValueError, TypeError, OverflowError):
                if key == 'peak' and draft['shape'] == 'step':
                    draft[key] = self._last_valid_peak
                else:
                    raise ValueError(f'{title}须为有效数值。') from None
        value = normalize_profile(draft, self._mode)
        self._last_valid_peak = value['peak']
        return value

    def _validate(self):
        enabled = self.enabled_check.isChecked()
        self._editor.setEnabled(enabled)
        self.peak.setEnabled(enabled and self.shape_combo.currentData() == 'peak')
        try:
            value = self.parameters()
        except ValueError as exc:
            self.error.setText(str(exc))
            self.apply_button.setEnabled(False)
            self.curve.setEnabled(False)
            return False, None
        self.error.clear()
        self.apply_button.setEnabled(True)
        self.curve.setEnabled(value is not None)
        if value is not None:
            self.curve.set_profile(value)
        return True, value

    def _changed(self, *_):
        if self._loading:
            return
        valid, value = self._validate()
        if valid and value != self._last_preview:
            self._last_preview = None if value is None else dict(value)
            self.previewChanged.emit(None if value is None else dict(value))

    def _curve_changed(self, profile):
        self._loading = True
        for key in ('low', 'high', 'peak', 'opacity'):
            if key == 'peak' and profile['shape'] == 'step':
                continue  # Preserve inactive text, including an invalid Peak draft.
            field = getattr(self, key)
            if field.value() != profile[key]:
                field.setValue(profile[key])
        self._loading = False
        self._changed()

    def _reset(self):
        draft = default_profile(self._baseline_opacity)
        self._loading = True
        self.enabled_check.setChecked(True)
        self.shape_combo.setCurrentIndex(self.shape_combo.findData(draft['shape']))
        for key in ('low', 'high', 'peak', 'opacity'):
            getattr(self, key).setValue(draft[key])
        self._loading = False
        self._changed()

    def _apply(self):
        valid, _ = self._validate()
        if valid:
            self.accept()
