"""Visual display controls for the scalar window; no data processing or IO."""
import math
from functools import lru_cache
import numpy as np
from matplotlib import colormaps
from PyQt5 import QtCore,QtGui,QtWidgets
from weiview.app.theme import TOKENS, theme_events
from weiview.app.widgets import Histogram
from weiview.app.color_palettes import SCALAR_PALETTES


@lru_cache(maxsize=2 * len(SCALAR_PALETTES))
def _ramp(key, reverse):
    """One shared lookup table for the picker and histogram handles."""
    colors = colormaps[key + ('_r' if reverse else '')](np.linspace(0, 1, 256))
    rgb = np.rint(colors[:, :3] * 255).astype(np.uint8)
    return QtGui.QImage(rgb.data, 256, 1, 768, QtGui.QImage.Format_RGB888).copy()


class IntensityHistogram(Histogram):
    """Shared transfer editor with lossless synchronization of valid settings."""
    def set_range(self,low,high,gamma=1):
        low,high,gamma=float(low),float(high),float(gamma)
        if not all(math.isfinite(value) for value in (low,high,gamma)) or low>=high or gamma<=0:
            raise ValueError('强度范围需要有限递增端点，Gamma需要为有限正数。')
        self.low,self.high,self.gamma=low,high,gamma
        self.setAccessibleDescription(f'黑场 {low!r}，白场 {high!r}，Gamma {gamma!r}')
        self._set_hint(self._drag or self._hover);self.update()

    def wheelEvent(self,event):event.ignore()


class _PaletteDelegate(QtWidgets.QStyledItemDelegate):
    def paint(self,painter,option,index):
        opt=QtWidgets.QStyleOptionViewItem(option);self.initStyleOption(opt,index)
        text=opt.text;opt.text=''
        style=opt.widget.style() if opt.widget else QtWidgets.QApplication.style()
        style.drawControl(QtWidgets.QStyle.CE_ItemViewItem,opt,painter,opt.widget)
        self.parent().draw_palette(painter,opt.rect.adjusted(10,3,-10,-3),text,index.data(QtCore.Qt.UserRole))

    def sizeHint(self,option,index):
        return QtCore.QSize(240,max(32,option.fontMetrics.height()+12))


class PaletteCombo(QtWidgets.QComboBox):
    """Closed and open states share the exact Matplotlib RGB lookup table."""
    def __init__(self,parent=None):
        super().__init__(parent);self._reverse=False
        for key in SCALAR_PALETTES:self.addItem(key.title(),key)
        self.setItemDelegate(_PaletteDelegate(self))
        self.setAccessibleName('伪彩名称与渐变色带')
        self.setMinimumWidth(0)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding,QtWidgets.QSizePolicy.Fixed)
        self.setToolTip('色带左端为低值、右端为高值；菜单与画面使用相同伪彩。')

    def sizeHint(self):
        size=super().sizeHint();size.setWidth(max(210,size.width()));return size

    def set_reverse(self,reverse):
        self._reverse=bool(reverse);self.update();self.view().viewport().update()

    def ramp_image(self,key,reverse=None):
        return _ramp(key, self._reverse if reverse is None else reverse)

    def _label_rect(self):
        opt=QtWidgets.QStyleOptionComboBox();self.initStyleOption(opt)
        return self.style().subControlRect(QtWidgets.QStyle.CC_ComboBox,opt,QtWidgets.QStyle.SC_ComboBoxEditField,self).adjusted(5,0,-5,0)

    def _name_width(self):
        return max((self.fontMetrics().horizontalAdvance(self.itemText(i)) for i in range(self.count())),default=0)

    def ramp_rect(self, rect=None):
        rect = self._label_rect() if rect is None else rect
        return QtCore.QRect(rect.left(), rect.center().y() - 6,
                            max(1, rect.width() - self._name_width() - 10), 12)

    def draw_palette(self,painter,rect,text,key):
        painter.save();painter.setPen(QtGui.QColor(TOKENS['text']))
        ramp = self.ramp_rect(rect)
        text_rect = QtCore.QRect(rect)
        text_rect.setLeft(ramp.right() + 10)
        painter.drawText(text_rect,QtCore.Qt.AlignVCenter|QtCore.Qt.AlignLeft,text)
        painter.drawImage(ramp,self.ramp_image(key))
        painter.setPen(QtGui.QColor(TOKENS['editor_border']));painter.setBrush(QtCore.Qt.NoBrush)
        painter.drawRect(ramp);painter.restore()

    def paintEvent(self,event):
        painter=QtWidgets.QStylePainter(self)
        opt=QtWidgets.QStyleOptionComboBox();self.initStyleOption(opt);opt.currentText=''
        painter.drawComplexControl(QtWidgets.QStyle.CC_ComboBox,opt)
        self.draw_palette(painter,self._label_rect(),self.currentText(),self.currentData())


class RangeBar(QtWidgets.QWidget):
    """Two exact numeric endpoints; only explicit drag/keys emit changes."""
    valuesChanged=QtCore.pyqtSignal(float,float)
    autoRequested=QtCore.pyqtSignal()

    def __init__(self,parent=None):
        super().__init__(parent)
        self._domain=(0.,1.);self._values=(0.,1.);self._active=0;self._dragging=False
        self._palette=None;self._reverse=False
        self.setFixedHeight(44);self.setMinimumWidth(0)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored,QtWidgets.QSizePolicy.Fixed)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setStyleSheet('background:transparent;')
        self.setToolTip('拖动两端调整范围，端点不可交叉；左右键微调，空格切换端点。双击恢复自动范围。滚轮仅滚动面板。')
        theme_events().changed.connect(self.update)

    def set_domain(self,low,high):
        low,high=float(low),float(high)
        if not math.isfinite(low) or not math.isfinite(high) or low>=high:raise ValueError('拖动轴需要有效递增范围。')
        self._domain=(low,high);self.update()

    def set_values(self,low,high):
        low,high=float(low),float(high)
        if not math.isfinite(low) or not math.isfinite(high) or low>=high:raise ValueError('范围需要有效递增端点。')
        self._values=(low,high)
        self._domain=(min(low,self._domain[0]),max(high,self._domain[1]))
        self.setAccessibleDescription(f'下限 {low!r}，上限 {high!r}');self.update()

    def values(self):return self._values

    def set_palette(self,name,reverse=False):
        self._palette=name;self._reverse=reverse;self.update()

    def _track(self):return QtCore.QRectF(10,8,max(1,self.width()-20),16)

    def handle_positions(self):
        rect=self._track();low,high=self._domain
        return tuple(QtCore.QPoint(round(rect.left()+(value-low)/(high-low)*rect.width()),round(rect.center().y())) for value in self._values)

    def paintEvent(self,event):
        painter=QtGui.QPainter(self);painter.setRenderHint(QtGui.QPainter.Antialiasing)
        track=self._track();left,right=self.handle_positions()
        painter.setPen(QtCore.Qt.NoPen);painter.setBrush(QtGui.QColor(TOKENS['field']));painter.drawRoundedRect(track,4,4)
        selected=QtCore.QRectF(left.x(),track.top(),max(1,right.x()-left.x()),track.height())
        if self._palette:
            painter.drawImage(selected, _ramp(self._palette, self._reverse))
        else:painter.fillRect(selected,QtGui.QColor(TOKENS['accent_soft']))
        painter.setPen(QtGui.QPen(QtGui.QColor(TOKENS['editor_border']),1));painter.setBrush(QtCore.Qt.NoBrush);painter.drawRoundedRect(track,4,4)
        for index,point in enumerate((left,right)):
            painter.setPen(QtGui.QPen(QtGui.QColor(TOKENS['science_interaction']),1.5))
            painter.setBrush(QtGui.QColor(TOKENS['science_interaction'] if index==self._active else TOKENS['field']))
            painter.drawEllipse(QtCore.QPointF(point),4.,4.)
        painter.setPen(QtGui.QColor(TOKENS['muted']))
        y = track.bottom() + 3
        painter.drawText(QtCore.QRectF(10,y,max(1,self.width()/2-10),16),QtCore.Qt.AlignLeft,f'{self._domain[0]:.3g}')
        painter.drawText(QtCore.QRectF(self.width()/2,y,max(1,self.width()/2-10),16),QtCore.Qt.AlignRight,f'{self._domain[1]:.3g}')
        if self.hasFocus():
            painter.setPen(QtGui.QPen(QtGui.QColor(TOKENS['accent']),1.5));painter.setBrush(QtCore.Qt.NoBrush)
            painter.drawEllipse(QtCore.QPointF((left,right)[self._active]),7.,7.)

    def _edit(self,value):
        low,high=self._values;start,end=self._domain
        gap=max((end-start)/10000,np.spacing(max(abs(low),abs(high),1.)))
        if self._active==0:low=max(start,min(value,high-gap))
        else:high=min(end,max(value,low+gap))
        if (low,high)!=self._values:
            self.set_values(low,high);self.valuesChanged.emit(low,high)

    def _from_x(self,x):
        rect=self._track();fraction=np.clip((x-rect.left())/rect.width(),0,1)
        low,high=self._domain;return (1-fraction)*low+fraction*high

    def mousePressEvent(self,event):
        if event.button()==QtCore.Qt.LeftButton:
            points=self.handle_positions();self._active=int(abs(event.x()-points[1].x())<abs(event.x()-points[0].x()))
            self._dragging=True
            if abs(event.x()-points[self._active].x())>10:self._edit(self._from_x(event.x()))
            self._drag_origin=(event.x(),self._values[self._active]);self.update();event.accept()

    def _drag_to(self,x):
        start,value=self._drag_origin
        if x!=start or self._values[self._active]!=value:
            self._edit(value+(x-start)/self._track().width()*(self._domain[1]-self._domain[0]))

    def mouseMoveEvent(self,event):
        if self._dragging:self._drag_to(event.x());event.accept()

    def mouseReleaseEvent(self,event):
        if event.button()==QtCore.Qt.LeftButton and self._dragging:
            self._drag_to(event.x());self._dragging=False;event.accept()

    def mouseDoubleClickEvent(self,event):
        if event.button()==QtCore.Qt.LeftButton:self._dragging=False;self.autoRequested.emit();event.accept()

    def keyPressEvent(self,event):
        if event.key()==QtCore.Qt.Key_Space:self._active=1-self._active;self.update();event.accept()
        elif event.key() in (QtCore.Qt.Key_Left,QtCore.Qt.Key_Right):
            step=(self._domain[1]-self._domain[0])/1000
            self._edit(self._values[self._active]+step*(1 if event.key()==QtCore.Qt.Key_Right else -1));event.accept()
        else:super().keyPressEvent(event)

    def wheelEvent(self,event):event.ignore()


class ScalarHistogram(RangeBar):
    """Lifetime histogram and the existing two-handle palette range on one axis."""

    def __init__(self):
        super().__init__()
        self.setFixedHeight(111)
        self.setAccessibleName('寿命直方图及色阶范围')
        self.setToolTip('按已应用的强度阈值、Z 范围、区域遮罩与显示 ROI 抽样。拖动色带两端调范围。')
        self.counts = np.zeros(1)
        self.edges = np.array([0., 1.])
        self.unit = ''

    def set_histogram(self, counts, edges):
        self.counts = np.log1p(counts)
        self.edges = edges
        self.set_domain(min(self._values[0], edges[0]), max(self._values[1], edges[-1]))

    def _track(self):
        return super()._track().translated(0, 65)

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QtGui.QPainter(self)
        track = self._track()
        plot = QtCore.QRectF(track.left(), 22, track.width(), 46)
        painter.fillRect(plot, QtGui.QColor(TOKENS['field']))
        painter.setPen(QtGui.QColor(TOKENS['muted']))
        title = '有效体素 · log(1 + 频数)' if self.counts.any() else '没有有效体素'
        painter.drawText(QtCore.QRectF(plot.left(), 3, plot.width(), 17), QtCore.Qt.AlignLeft, title)
        width = max(0, int(plot.width()) - painter.fontMetrics().horizontalAdvance(title) - 8)
        unit = painter.fontMetrics().elidedText(self.unit, QtCore.Qt.ElideRight, width)
        painter.drawText(QtCore.QRectF(plot.right() - width, 3, width, 17), QtCore.Qt.AlignRight, unit)
        low, high = self._domain
        x = plot.left() + (self.edges - low) / (high - low) * plot.width()
        scale = plot.height() / max(1., self.counts.max())
        painter.setClipRect(plot)
        color = QtGui.QColor(TOKENS['science_interaction'])
        color.setAlpha(165)
        for left, right, count in zip(x, x[1:], self.counts):
            height = count * scale
            painter.fillRect(QtCore.QRectF(left, plot.bottom() - height,
                                         max(1., right - left - 0.5), height), color)
        painter.setPen(QtGui.QPen(QtGui.QColor(TOKENS['text']), 1, QtCore.Qt.DashLine))
        for point in self.handle_positions():
            painter.drawLine(point.x(), int(plot.top()), point.x(), int(plot.bottom()))
