"""Fixed-pixel snapshots of the existing VTK scene and portable image output."""
import json
from math import isfinite
from operator import index
from pathlib import Path

import numpy as np
from PIL import Image
from PyQt5 import QtCore, QtGui, QtWidgets


def _pixel_size(value, name):
    try:
        result = index(value)
    except TypeError:
        raise ValueError(f'{name} must be a positive integer pixel count') from None
    if isinstance(value, (bool, np.bool_)) or result < 1:
        raise ValueError(f'{name} must be a positive integer pixel count')
    return result


class SnapshotDialog(QtWidgets.QDialog):
    """Window/custom pixel options; file choices are committed by the host."""
    def __init__(self, parent, width, height):
        super().__init__(parent)
        width = _pixel_size(width, 'width')
        height = _pixel_size(height, 'height')
        self._window_size=(width,height);self._fixed_size=(1920,1080)
        self._loading=False;self._transparency_available=True;self._clipboard=False
        self._preview_renderer = None
        self.setWindowTitle('快照导出 · Snapshot')
        self.resize(520,760);self.setMinimumSize(360,260)
        from weiview.app.widgets import note as hint, NoWheelEdits, action_button, icon
        layout = QtWidgets.QVBoxLayout(self)
        header = QtWidgets.QFrame()
        header.setObjectName('DialogHeader')
        title = QtWidgets.QLabel('快照导出')
        title.setProperty('dialogTitle', True)
        QtWidgets.QHBoxLayout(header).addWidget(title)
        layout.addWidget(header)
        body=QtWidgets.QWidget();body_layout=QtWidgets.QVBoxLayout(body)
        output = QtWidgets.QGroupBox('尺寸与格式')
        body_layout.addWidget(output)
        form = QtWidgets.QFormLayout(output)
        self.form = form
        form.setRowWrapPolicy(form.WrapLongRows);form.setVerticalSpacing(8)
        self.size_mode=QtWidgets.QComboBox()
        self.size_mode.addItem('当前窗口像素','window');self.size_mode.addItem('自定义像素','fixed')
        mode = QtWidgets.QHBoxLayout()
        mode.setSpacing(6)
        mode.addWidget(self.size_mode, 1)
        self.presets = action_button('常用尺寸…', 'scaling')
        self.presets.setToolTip('选择常用像素尺寸后，仍可单独修改宽、高。')
        menu = QtWidgets.QMenu(self.presets)
        for size in ((1280, 720), (1920, 1080), (3840, 2160), (2048, 2048)):
            action = menu.addAction(f'{size[0]} × {size[1]} px')
            action.triggered.connect(lambda _, dimensions=size: self._set_size(dimensions))
        self.presets.setMenu(menu)
        self.presets.setStyleSheet('QPushButton::menu-indicator {width: 0px; height: 0px;}')
        mode.addWidget(self.presets)
        form.addRow('输出尺寸', mode)
        self.width_px = QtWidgets.QSpinBox()
        self.height_px = QtWidgets.QSpinBox()
        for field, value in ((self.width_px, width), (self.height_px, height)):
            field.setRange(1, max(100000, value))
            field.setValue(value)
            field.setSuffix(' px')
        self.dpi = QtWidgets.QSpinBox()
        self.dpi.setRange(1, 9600)
        self.dpi.setValue(300)
        self.scale_bar = QtWidgets.QCheckBox('绘制比例尺')
        self.scale_length = QtWidgets.QLineEdit()
        self.scale_length.setPlaceholderText('留空自动')
        self.scale_label = QtWidgets.QLabel('比例尺长度')
        self.scale_length.setAccessibleName('比例尺长度')
        self._scale_unit = ''
        self._scale_regions = None
        self.scale_preview = []
        self.transparent = QtWidgets.QCheckBox('透明背景（PNG / TIFF）')
        self.auto_open=QtWidgets.QCheckBox('仅本次导出后使用系统查看器打开')
        self.remember_directory=QtWidgets.QCheckBox('使用默认输出文件夹')
        self.directory=QtWidgets.QLineEdit();self.directory.setMinimumWidth(0)
        self.directory.setPlaceholderText('选择绝对文件夹路径')
        directory_row=QtWidgets.QWidget();row=QtWidgets.QHBoxLayout(directory_row);row.setContentsMargins(0,0,0,0)
        row.addWidget(self.directory,1);self.browse=action_button('浏览…', 'folder-open');row.addWidget(self.browse)
        dimensions = QtWidgets.QHBoxLayout()
        dimensions.setSpacing(6)
        for title, field in (('宽度', self.width_px), ('高度', self.height_px)):
            field.setAccessibleName(title)
            if dimensions.count():
                dimensions.addWidget(QtWidgets.QLabel('×'))
            dimensions.addWidget(field, 1)
        form.addRow('宽 × 高', dimensions)
        self.dpi.setSuffix(' DPI')
        self.dpi.setToolTip('仅记录打印分辨率，不改变图像的像素尺寸。')
        form.addRow('打印分辨率', self.dpi)
        self.format=QtWidgets.QComboBox()
        for title,key in (('TIFF · TIF','tiff'),('PNG','png'),('JPEG','jpeg')):self.format.addItem(title,key)
        form.addRow('图像格式',self.format)
        self.pixel_info = hint('')
        form.addRow(self.pixel_info)
        scene = QtWidgets.QGroupBox('画面与比例尺')
        body_layout.addWidget(scene)
        form = QtWidgets.QFormLayout(scene)
        form.setRowWrapPolicy(form.WrapLongRows)
        form.addRow(self.transparent)
        form.addRow(self.scale_bar)
        form.addRow(self.scale_label,self.scale_length)
        self.scale_summary = hint('')
        self.scale_summary.setTextFormat(QtCore.Qt.PlainText)
        form.addRow(self.scale_summary)
        self.context_hint = hint('')
        self.context_hint.setWordWrap(True)
        form.addRow(self.context_hint)
        self.destination = QtWidgets.QGroupBox('保存位置')
        destination_layout = QtWidgets.QVBoxLayout(self.destination)
        destination_layout.addWidget(self.remember_directory)
        self.directory_row = directory_row
        destination_layout.addWidget(directory_row)
        destination_layout.addWidget(self.auto_open)
        body_layout.addWidget(self.destination)
        self.error_label=hint('');self.error_label.setWordWrap(True);self.error_label.setTextFormat(QtCore.Qt.PlainText)
        body_layout.addStretch()
        scroll=QtWidgets.QScrollArea();scroll.setWidgetResizable(True);scroll.setWidget(body);layout.addWidget(scroll,1)
        self.error_label.setVisible(False)
        layout.addWidget(self.error_label)
        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        self.buttons.button(QtWidgets.QDialogButtonBox.Ok).setText('导出')
        self.buttons.button(QtWidgets.QDialogButtonBox.Ok).setIcon(icon('file-down', role='on_accent'))
        self.buttons.button(QtWidgets.QDialogButtonBox.Ok).setProperty('role', 'primary')
        self.buttons.button(QtWidgets.QDialogButtonBox.Cancel).setText('取消')
        self.preview_button = self.buttons.addButton('预览画面', QtWidgets.QDialogButtonBox.ActionRole)
        self.preview_button.setIcon(icon('eye'))
        self.preview_button.clicked.connect(self._preview_output)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        self.wheel_guard=NoWheelEdits(self)
        for field in (self.width_px,self.height_px,self.dpi,self.size_mode,self.format):
            field.installEventFilter(self.wheel_guard)
            if isinstance(field,QtWidgets.QAbstractSpinBox):field.lineEdit().installEventFilter(self.wheel_guard)
        for field in (self.width_px,self.height_px,self.dpi):field.valueChanged.connect(self._dimensions_changed)
        self.format.currentIndexChanged.connect(self._update_status)
        self.transparent.toggled.connect(self._update_status)
        self.scale_bar.toggled.connect(self.scale_length.setEnabled)
        self.scale_bar.toggled.connect(self._update_scale_preview)
        self.scale_bar.toggled.connect(self.scale_label.setVisible)
        self.scale_bar.toggled.connect(self.scale_length.setVisible)
        self.scale_length.textChanged.connect(self._update_scale_preview)
        self.remember_directory.toggled.connect(self._update_status)
        self.size_mode.currentIndexChanged.connect(self._mode_changed)
        self.browse.clicked.connect(self._choose_directory)
        for child in self.findChildren(QtWidgets.QWidget):child.installEventFilter(self)
        self._no_defaults();self.set_preferences({});self.set_scale_bar_context('', '')
        from weiview.app.screen_layout import fit_dialog_size
        fit_dialog_size(self)

    def settings(self):
        self.preferences() # report invalid active directory before accepting
        return dict(width=self.width_px.value(), height=self.height_px.value(),
                    dpi=self.dpi.value(), transparent=self.transparent.isChecked() and self._transparency_available)

    def set_preview_renderer(self, renderer):
        self._preview_renderer = renderer
        self._update_scale_preview()

    def _preview_output(self):
        try:
            settings = self.settings()
            captured = self._preview_renderer(settings, self.requested_scale_bar())
            if captured is None:
                self._show_error('视图已改变，请重新打开快照导出。')
                return
            pixels, _ = captured
            size = settings['width'], settings['height']
            jpeg = not self._clipboard and self.format.currentData() == 'jpeg'
            image = snapshot_preview_image(pixels, jpeg=jpeg)
        except (OSError, RuntimeError, ValueError) as error:
            self._show_error(str(error))
            return
        self._show_error('')
        show_snapshot_preview(self, image, size)

    def _show_error(self, message):
        self.error_label.setText(message)
        self.error_label.setVisible(bool(message))

    def set_scale_bar_context(self, unit, hint, regions_for_size=None):
        self._scale_unit = unit
        self._scale_regions = regions_for_size
        self.scale_bar.setEnabled(bool(unit));self.scale_bar.setChecked(bool(unit))
        self.scale_length.setEnabled(bool(unit))
        self.scale_label.setVisible(bool(unit))
        self.scale_length.setVisible(bool(unit))
        self.scale_label.setText(f'比例尺长度 ({unit})' if unit else '比例尺长度')
        self.scale_bar.setToolTip(hint)
        self.scale_hint=hint
        self._update_status()

    def _update_scale_preview(self, *_):
        self.scale_preview = []
        error = ''
        summary = ''
        try:
            length = self.requested_scale_bar()
            if length is not None and self._scale_regions is not None:
                size = self.width_px.value(), self.height_px.value()
                layout = _snapshot_scale_bar_layout(self._scale_regions(*size), self._scale_unit, length)
                self.scale_preview = [bar for bar, _, _ in layout]
                summary = '\n'.join(
                    f"{bar['plane'] + ' · ' if bar['plane'] else ''}{bar['label']} · {bar['length_px']} px"
                    for bar in self.scale_preview
                ) or '输出区域太小，将省略自动比例尺。'
        except ValueError as exc:
            error = str(exc)
        self.scale_summary.setText(error or summary)
        self.scale_summary.setVisible(bool(error or summary))
        self.buttons.button(QtWidgets.QDialogButtonBox.Ok).setEnabled(not error)
        self.preview_button.setEnabled(not error and self._preview_renderer is not None)

    def requested_scale_bar(self):
        if not self.scale_bar.isChecked():
            return None
        raw=self.scale_length.text().strip()
        if not raw:return 0.
        try:length=float(raw)
        except ValueError:length=0.
        if not isfinite(length) or length<=0:
            raise ValueError('比例尺长度必须为有限正数，留空则自动选择。')
        return length

    def set_preferences(self,profile):
        from weiview.app.snapshot_preferences import normalize_preferences
        p=normalize_preferences(profile) # validate before mutating any editor
        if max(p['width'],p['height'],*self._window_size)>(1<<31)-1:
            raise ValueError('快照尺寸超出 Qt 整数控件可表示范围。')
        fields=(self.size_mode,self.width_px,self.height_px,self.dpi,self.format,self.transparent,self.auto_open,self.remember_directory,self.directory)
        blockers=[QtCore.QSignalBlocker(w) for w in fields];self._loading=True
        try:
            self._fixed_size=(p['width'],p['height'])
            self.size_mode.setCurrentIndex(self.size_mode.findData(p['size_mode']))
            self.format.setCurrentIndex(self.format.findData(p['format']))
            for field,value in ((self.width_px,p['width']),(self.height_px,p['height'])):field.setMaximum(max(100000,value,*self._window_size))
            self.dpi.setValue(p['dpi']);self.transparent.setChecked(p['transparent']);self.auto_open.setChecked(False)
            self.remember_directory.setChecked(p['remember_directory']);self.directory.setText(p['directory'])
            self._mode_changed()
        finally:self._loading=False;del blockers
        self._update_status()

    def preferences(self):
        from weiview.app.snapshot_preferences import normalize_preferences
        return normalize_preferences(dict(size_mode=self.size_mode.currentData(),width=self._fixed_size[0],height=self._fixed_size[1],
            format=self.format.currentData(),
            dpi=self.dpi.value(),transparent=self.transparent.isChecked(),auto_open=self.auto_open.isChecked(),
            remember_directory=self.remember_directory.isChecked(),directory=self.directory.text()))

    def _set_size(self, dimensions):
        self._fixed_size = dimensions
        if self.size_mode.currentData() == 'fixed':
            self._mode_changed()
        else:
            self.size_mode.setCurrentIndex(self.size_mode.findData('fixed'))

    def _mode_changed(self,*_):
        from weiview.app.snapshot_preferences import resolve_size
        fixed=self.size_mode.currentData()=='fixed'
        dimensions=resolve_size(dict(size_mode=self.size_mode.currentData(),width=self._fixed_size[0],height=self._fixed_size[1]),self._window_size)
        blockers=[QtCore.QSignalBlocker(w) for w in (self.width_px,self.height_px)]
        for field,value in zip((self.width_px,self.height_px),dimensions):field.setValue(value);field.setEnabled(fixed)
        del blockers;self._update_status()

    def _dimensions_changed(self,*_):
        if not self._loading and self.size_mode.currentData()=='fixed':self._fixed_size=(self.width_px.value(),self.height_px.value())
        self._update_status()

    def _update_status(self,*_):
        active=self.remember_directory.isChecked() and not self._clipboard
        self.destination.setVisible(not self._clipboard)
        self.directory_row.setVisible(active)
        self.directory.setEnabled(active);self.browse.setEnabled(active)
        alpha=self.transparent.isChecked() and self._transparency_available
        mib=self.width_px.value()*self.height_px.value()*(4 if alpha else 3)/1024**2
        print_width = 25.4 * self.width_px.value() / self.dpi.value()
        print_height = 25.4 * self.height_px.value() / self.dpi.value()
        self.pixel_info.setText(f'打印 {print_width:.1f} × {print_height:.1f} mm · 像素缓冲约 {mib:,.1f} MiB')
        self.pixel_info.setToolTip('DPI 不改变像素尺寸。缓冲大小不包含渲染开销和压缩文件。')
        notes=[]
        if alpha and not self._clipboard and self.format.currentData() == 'jpeg':
            notes.append('JPEG 将透明区域合成到白底。')
        if not self._transparency_available:notes.append('切片面板快照包含界面背景，不使用透明设置。')
        if self._clipboard:notes.append('剪贴板不使用文件夹和系统查看器。')
        if getattr(self,'scale_hint',''):notes.append(self.scale_hint)
        self.context_hint.setText('\n'.join(notes))
        self.context_hint.setVisible(bool(notes))
        self._update_scale_preview()

    def set_transparency_available(self,available):
        self._transparency_available=bool(available);self.transparent.setEnabled(available);self._update_status()

    def set_clipboard_mode(self,enabled):
        self._clipboard=bool(enabled);self.auto_open.setEnabled(not enabled);self.remember_directory.setEnabled(not enabled)
        self.format.setEnabled(not enabled)
        from weiview.app.widgets import icon
        button = self.buttons.button(QtWidgets.QDialogButtonBox.Ok)
        button.setText('复制到剪贴板' if enabled else '导出')
        button.setIcon(icon('copy' if enabled else 'file-down', role='on_accent'))
        self._update_status()

    def _choose_directory(self):
        path=QtWidgets.QFileDialog.getExistingDirectory(self,'选择默认输出文件夹',self.directory.text())
        if path:self.directory.setText(path)

    def accept(self):
        try:self.preferences();self.requested_scale_bar()
        except ValueError as exc:self._show_error(str(exc));return
        self._update_scale_preview()
        if self.buttons.button(QtWidgets.QDialogButtonBox.Ok).isEnabled():
            super().accept()

    def _no_defaults(self):
        for button in self.findChildren(QtWidgets.QPushButton):button.setAutoDefault(False);button.setDefault(False)

    def showEvent(self,event):
        super().showEvent(event);self._no_defaults()

    def eventFilter(self,obj,event):
        if event.type()==QtCore.QEvent.KeyPress and event.key() in (QtCore.Qt.Key_Return,QtCore.Qt.Key_Enter):
            event.accept();return True
        return super().eventFilter(obj,event)

    def keyPressEvent(self,event):
        if event.key() in (QtCore.Qt.Key_Return,QtCore.Qt.Key_Enter):event.accept();return
        super().keyPressEvent(event)


def snapshot_preview_image(pixels, *, jpeg=False):
    """将导出的 RGB/RGBA 像素转换为屏幕预览，JPEG 透明区在白底合成。"""
    pixels = np.ascontiguousarray(pixels)
    height, width, channels = pixels.shape
    fmt = QtGui.QImage.Format_RGBA8888 if channels == 4 else QtGui.QImage.Format_RGB888
    source = QtGui.QImage(pixels.data, width, height, pixels.strides[0], fmt)
    scale = min(1., 690 / width, 450 / height)
    if scale < 1:
        size = QtCore.QSize(max(1, round(width * scale)), max(1, round(height * scale)))
        source = source.scaled(size, QtCore.Qt.IgnoreAspectRatio, QtCore.Qt.SmoothTransformation)
    if not jpeg or channels != 4:
        return source.copy()
    image = QtGui.QImage(source.size(), QtGui.QImage.Format_RGB888)
    image.fill(QtCore.Qt.white)
    painter = QtGui.QPainter(image)
    painter.drawImage(0, 0, source)
    painter.end()
    return image


def show_snapshot_preview(parent, image, dimensions):
    from weiview.app.widgets import note

    dialog = QtWidgets.QDialog(parent)
    dialog.setWindowTitle('快照画面预览')
    body = QtWidgets.QVBoxLayout(dialog)
    width, height = dimensions
    caption = f'输出尺寸 {width} × {height} px'
    screen = QtWidgets.QLabel()
    if image.hasAlphaChannel():
        caption += ' · 方格表示透明区域'
        tile = QtGui.QPixmap(16, 16)
        tile.fill(QtGui.QColor('#30343e'))
        painter = QtGui.QPainter(tile)
        painter.fillRect(0, 0, 8, 8, QtGui.QColor('#424752'))
        painter.fillRect(8, 8, 8, 8, QtGui.QColor('#424752'))
        painter.end()
        pixels = QtGui.QPixmap(image.size())
        painter = QtGui.QPainter(pixels)
        painter.fillRect(pixels.rect(), QtGui.QBrush(tile))
        painter.drawImage(0, 0, image)
        painter.end()
    else:
        pixels = QtGui.QPixmap.fromImage(image)
    screen.setPixmap(pixels)
    body.addWidget(note(caption))
    body.addWidget(screen, 0, QtCore.Qt.AlignHCenter)
    buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
    buttons.button(QtWidgets.QDialogButtonBox.Close).setText('关闭预览')
    buttons.rejected.connect(dialog.reject)
    body.addWidget(buttons)
    try:
        dialog.exec_()
    finally:
        dialog.deleteLater()


def capture_view(view, width, height, transparent=False):
    """Shared still/movie capture excludes transient editing handles."""
    from contextlib import nullcontext
    from weiview.rendering.canvas_overlay import hidden_for_capture
    width=_pixel_size(width,'width');height=_pixel_size(height,'height')
    roi=getattr(view,'roi',None)
    with hidden_for_capture(view), (roi.hidden_for_capture() if roi is not None else nullcontext()):
        return _capture_view(view,width,height,transparent)


def captured_spatial_metadata(dataset, roi, *, handles_visible):
    from weiview.data_io.data import calibration_metadata, roi_metadata

    spatial = calibration_metadata(dataset)
    region = dict(roi_metadata(dataset, roi.bounds), handles_visible=handles_visible, display_crop=roi.clipped)
    metadata = dict(calibration_before=dataset.spatial_provenance.get('calibration_before', spatial),
                    calibration_after=spatial, dataset_shape_tczyx=dataset.shape, roi=region)
    if 'resampling' in dataset.spatial_provenance:
        metadata['resampling'] = dataset.spatial_provenance['resampling']
    return metadata


def snapshot_scale_context(host, section):
    from weiview.measurements.calibration_core import can_convert_units
    ds=host.dataset
    axes=set(ds.spatial_provenance.get('calibrated_axes','XYZ'))
    planes=[p for p in host.sections.visible_planes() if p[0] in axes] if section else []
    if not (can_convert_units(ds.unit,'m') or ds.unit=='pm') or not (planes if section else axes>=set('XYZ')):
        return '',[], '缺少当前视图的物理标定。可在「数据 → 体素尺寸与单位」中校准。'
    if section:
        hint='各切片按实际缩放绘制比例尺。' if len(planes)==len(host.sections.visible_planes()) else '仅在水平轴有物理标定的切片绘制比例尺。'
    else:
        hint='透视图的比例尺对应相机焦平面。' if not host.view.camera_state()['parallel'] else '按正交相机的物理尺寸绘制比例尺。'
    return ds.unit,planes,hint


def snapshot_scale_regions(host, width, height, planes, section_size):
    """Return pixel rectangles and physical units per horizontal output pixel."""
    if section_size is not None:
        target=host.sections
        pw,ph=section_size
        if min(pw, ph, target.width(), target.height()) <= 0:
            return []
        left,top=(width-pw)//2,(height-ph)//2
        sx,sy=pw/target.width(),ph/target.height()
        regions=[]
        for plane in planes:
            canvas=target.canvases[plane]
            viewport=canvas.viewport()
            offset=viewport.mapTo(target,QtCore.QPoint(0,0))
            bounds=(left+round(offset.x()*sx),top+round(offset.y()*sy),
                    round(viewport.width()*sx),round(viewport.height()*sy))
            regions.append((bounds, 1/(abs(canvas.transform().m11())*sx), 'slice', plane))
        return regions
    from math import dist,radians,tan
    camera=host.view.renderer.GetActiveCamera()
    if camera.GetParallelProjection():
        return [((0,0,width,height),2*camera.GetParallelScale()/height,'parallel_projection',None)]
    span=2*dist(camera.GetPosition(),camera.GetFocalPoint())*tan(radians(camera.GetViewAngle()/2))
    return [((0,0,width,height),span/(width if camera.GetUseHorizontalViewAngle() else height),'focal_plane',None)]


def _snapshot_scale_bar_layout(regions, unit, requested):
    """Plan the same pixels for the size preview and the final image."""
    from math import floor,log10
    layout = []
    for (left,top,width,height),units_per_px,reference,plane in regions:
        pad=min(18,max(6,width//32))
        if width<64 or height<42:
            if requested:raise ValueError('输出区域太小，无法绘制比例尺。')
            continue
        length=requested
        if not length:
            target=width*.24*units_per_px
            decade=10.**floor(log10(target))
            length=max(n*decade for n in (1,2,5) if n*decade<=target)
        span=length/units_per_px
        if not 2<=span<=width-2*pad:
            raise ValueError('比例尺超出输出画面的有效宽度。请调整长度或使用自动值。')
        label=f'{length:.9g} {unit}'+(' · focal plane' if reference=='focal_plane' else '')
        x,y=left+pad,top+height-pad-2
        bar = dict(value=length, unit=unit, label=label, length_px=round(span),
                   units_per_output_pixel=units_per_px, reference=reference, plane=plane,
                   start_px=[x,y], end_px=[x+round(span),y])
        layout.append((bar, width, pad))
    if requested and not layout:
        raise ValueError('输出区域太小，无法绘制比例尺。')
    return layout


def paint_snapshot_scale_bars(pixels, regions, unit, requested):
    """Draw scale bars in output pixels and return the realized lengths and references."""
    from PIL import ImageDraw,ImageFont
    layout = _snapshot_scale_bar_layout(regions, unit, requested)
    image = Image.fromarray(pixels)
    draw = ImageDraw.Draw(image)
    for bar, width, pad in layout:
        label = bar['label']
        x, y = bar['start_px']
        font = ImageFont.truetype('arial.ttf',max(12,min(26,width//24)))
        if draw.textlength(label,font=font)>width-2*pad:
            font=ImageFont.truetype('arial.ttf',11)
        start, end = tuple(bar['start_px']), tuple(bar['end_px'])
        draw.line((start, end),fill='black',width=6)
        draw.line((start, end),fill='white',width=3)
        draw.text((x,y-6),label,font=font,fill='white',anchor='ls',stroke_width=2,stroke_fill='black')
    return np.array(image), [bar for bar, _, _ in layout]


def _capture_view(view, width, height, transparent=False):
    """Return top-down uint8 RGB / straight-alpha RGBA at exact pixel dimensions.

    Call on the GUI thread with an initialized VolumeView. Reuse its context,
    mapper and retained image; do not reinitialize, refit or upload source data.
    The caller owns playback/navigation suspension and the next normal repaint.
    """
    width = _pixel_size(width, 'width')
    height = _pixel_size(height, 'height')
    from vtkmodules.vtkCommonCore import vtkUnsignedCharArray
    from vtkmodules.util.numpy_support import vtk_to_numpy

    window = view.window
    window_fields = ('Size', 'AlphaBitPlanes', 'MultiSamples', 'SwapBuffers')
    window_state = {name: getattr(window, 'Get' + name)() for name in window_fields}
    renderer_fields = ('Background', 'Background2', 'BackgroundAlpha',
                       'GradientBackground', 'TexturedBackground', 'UseFXAA')
    renderer_states = []
    for renderer in window.GetRenderers():
        values = {name: getattr(renderer, 'Get' + name)() for name in renderer_fields}
        camera = renderer.GetActiveCamera()
        saved_camera = camera.NewInstance()
        saved_camera.DeepCopy(camera)
        renderer_states.append((renderer, values, camera, saved_camera))

    try:
        # Keep the temporary frame out of the visible front buffer. Neither the
        # Qt widget's size nor the context/offscreen mode is changed.
        window.SetSwapBuffers(0)
        window.SetSize(width, height)
        if transparent:
            window.SetAlphaBitPlanes(1)
            window.SetMultiSamples(0)
            for renderer, _, _, _ in renderer_states:
                renderer.SetBackground(0, 0, 0)
                renderer.SetBackgroundAlpha(0)
                renderer.SetGradientBackground(False)
                renderer.SetTexturedBackground(False)
                # FXAA's RGB pass can replace the framebuffer alpha channel.
                renderer.SetUseFXAA(False)
        window.Render()
        if tuple(window.GetSize()) != (width, height):
            raise RuntimeError('VTK could not provide the requested pixel dimensions')
        scalars = vtkUnsignedCharArray()
        front = 0 if window.GetDoubleBuffer() else 1
        if not window.GetRGBACharPixelData(0, 0, width - 1, height - 1, front, scalars, 0):
            raise RuntimeError('VTK framebuffer readback failed')
        if scalars.GetNumberOfValues() != width * height * 4:
            raise RuntimeError('VTK framebuffer readback returned an unexpected pixel count')
        pixels = np.flipud(vtk_to_numpy(scalars).reshape(height, width, 4)).copy()
        if not transparent:
            return pixels[:, :, :3].copy()
        # GPU volume and surface blending leave premultiplied RGB in the GL
        # framebuffer. PNG/TIFF and the clipboard require straight-alpha RGB.
        alpha = pixels[:, :, 3:4].astype(np.uint16)
        rgb = (pixels[:, :, :3].astype(np.uint16) * 255 + alpha // 2) // np.maximum(alpha, 1)
        pixels[:, :, :3] = np.minimum(rgb, 255).astype(np.uint8)
        pixels[pixels[:, :, 3] == 0, :3] = 0
        return pixels
    finally:
        for name, value in window_state.items():
            getattr(window, 'Set' + name)(value)
        for renderer, values, camera, saved_camera in renderer_states:
            for name, value in values.items():
                getattr(renderer, 'Set' + name)(value)
            camera.DeepCopy(saved_camera)
            renderer.SetActiveCamera(camera)


def save_snapshot(path, pixels, dpi=300):
    """Save uint8 RGB/RGBA as PNG, TIFF or JPEG, with DPI metadata."""
    formats = {'.png': 'PNG', '.tif': 'TIFF', '.tiff': 'TIFF', '.jpg': 'JPEG', '.jpeg': 'JPEG'}
    path = Path(path)
    format_name = formats.get(path.suffix.lower())
    if format_name is None:
        raise ValueError('Snapshot format must be PNG, TIFF or JPEG')
    pixels = np.asarray(pixels)
    if (pixels.dtype != np.uint8 or pixels.ndim != 3 or pixels.shape[2] not in (3, 4)
            or pixels.shape[0] == 0 or pixels.shape[1] == 0):
        raise ValueError('pixels must be a nonempty uint8 RGB or RGBA image')
    dpi = float(dpi)
    if not isfinite(dpi) or dpi <= 0:
        raise ValueError('DPI must be finite and positive')
    image = Image.fromarray(pixels)
    if format_name == 'JPEG' and image.mode == 'RGBA':
        background = Image.new('RGB', image.size, 'white')
        background.paste(image, mask=image.getchannel('A'))
        image = background
    options = dict(dpi=(dpi, dpi))
    if format_name == 'JPEG':
        options.update(quality=95, subsampling=0)
    image.save(path, format=format_name, **options)


def save_snapshot_bundle(path, pixels, dpi, metadata):
    from weiview.data_io.project_io import check_output_sidecar, staged_file_bundle

    target = Path(path)
    sidecar = target.with_suffix(target.suffix + '.json')
    with staged_file_bundle((target, sidecar), prefix='snapshot-save-') as pending:
        save_snapshot(pending / target.name, pixels, dpi)
        check_output_sidecar(sidecar, 'kind', metadata['kind'])
        (pending / sidecar.name).write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
