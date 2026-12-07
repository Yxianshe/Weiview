"""Output-sized animation-frame comparison, with encoding off the GUI thread."""
from PyQt5 import QtCore, QtGui, QtWidgets

from weiview.animation.animation_core import encoded_frame_sample
from weiview.app.widgets import Job, note


class AnimationExportSample(QtWidgets.QDialog):
    def __init__(self, parent, frame, pixels, suffix, fps, high_fidelity_color):
        super().__init__(parent)
        self.setWindowTitle(f'导出小样 · 第 {frame} 帧')
        self.setWindowModality(QtCore.Qt.WindowModal)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        height, width = pixels.shape[:2]
        format_label = suffix[1:].upper()
        if suffix == '.mp4':
            format_label += ' · 4:4:4' if high_fidelity_color else ' · 4:2:0'
        body = QtWidgets.QVBoxLayout(self)
        body.addWidget(note(f'{width} × {height} 像素 · {format_label} · 单帧编码'))
        panels = QtWidgets.QGridLayout()
        panels.setRowStretch(1, 1)
        body.addLayout(panels, 1)
        self.images = []
        for index, title in enumerate(('编码前', '解码后')):
            panels.addWidget(QtWidgets.QLabel(title), 0, index)
            image = QtWidgets.QLabel()
            image.setAlignment(QtCore.Qt.AlignCenter)
            image.setMinimumSize(0, 0)
            image.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
            image.setStyleSheet('background: palette(base);')
            panels.addWidget(image, 1, index)
            self.images.append(image)
        self.images[1].setText('正在编码…')
        self.status = note('连续视频的帧间压缩可能带来额外差异。' if suffix in ('.mp4', '.avi') else '')
        self.status.setWordWrap(True)
        body.addWidget(self.status)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        buttons.button(QtWidgets.QDialogButtonBox.Close).setText('关闭')
        buttons.rejected.connect(self.close)
        body.addWidget(buttons)
        self._pixmaps = [None, None]
        self._set_image(0, pixels)
        self.resize(1000, 490)
        from weiview.app.screen_layout import fit_dialog_size
        fit_dialog_size(self)
        self._job = Job(lambda: encoded_frame_sample(pixels, suffix, fps, high_fidelity_color=high_fidelity_color))
        self._job.signals.result.connect(self._show_encoded)
        self._job.signals.error.connect(self._show_error)
        QtCore.QThreadPool.globalInstance().start(self._job)

    def _set_image(self, index, pixels):
        height, width, channels = pixels.shape
        fmt = QtGui.QImage.Format_RGBA8888 if channels == 4 else QtGui.QImage.Format_RGB888
        image = QtGui.QImage(pixels.tobytes(), width, height, width * channels, fmt)
        self._pixmaps[index] = QtGui.QPixmap.fromImage(image)
        self._fit_images()

    def _fit_images(self):
        for label, pixmap in zip(self.images, self._pixmaps):
            if pixmap is not None:
                label.setPixmap(pixmap.scaled(label.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit_images()

    @QtCore.pyqtSlot(object)
    def _show_encoded(self, pixels):
        self._set_image(1, pixels)

    @QtCore.pyqtSlot(str)
    def _show_error(self, message):
        self.images[1].setText('编码失败')
        self.status.setText(message.strip().splitlines()[-1])
