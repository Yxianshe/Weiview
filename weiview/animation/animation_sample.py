"""Output-sized animation-frame comparison, with encoding off the GUI thread."""
from pathlib import Path

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from weiview.animation.animation_core import encoded_frame_sample, read_exported_frame
from weiview.app.widgets import Job, icon, note


def frame_difference(reference, decoded):
    """Compare full output pixels, independent of panel size and display DPI."""
    if reference.shape != decoded.shape:
        raise ValueError('视频帧和预览的像素尺寸或通道数不同。')
    total = maximum = 0
    for y in range(0, len(reference), 128):
        delta = np.subtract(reference[y:y + 128], decoded[y:y + 128], dtype=np.int16)
        np.abs(delta, out=delta)
        total += int(delta.sum())
        maximum = max(maximum, int(delta.max()))
    return total / reference.size, maximum


class AnimationExportSample(QtWidgets.QDialog):
    def __init__(self, parent, frame, pixels, suffix, fps, high_fidelity_color, lossless_rgb=False):
        super().__init__(parent)
        self.setWindowTitle(f'导出小样 · 第 {frame} 帧')
        self.setWindowModality(QtCore.Qt.WindowModal)
        self.setAttribute(QtCore.Qt.WA_DeleteOnClose)
        height, width = pixels.shape[:2]
        self.frame = frame
        self._reference = pixels
        self.output_size = width, height
        format_label = suffix[1:].upper()
        if suffix == '.mp4':
            format_label += ' · RGB 无损' if lossless_rgb else (' · 4:4:4' if high_fidelity_color else ' · 4:2:0')
        body = QtWidgets.QVBoxLayout(self)
        self.summary = note(f'{width} × {height} 像素 · {format_label} · 单帧编码')
        self.difference = QtWidgets.QLabel()
        self.difference.setToolTip('逐像素、逐通道比较输出原尺寸下的 8 位数值。只比较当前帧。')
        self.difference.setWordWrap(True)
        header = QtWidgets.QHBoxLayout()
        header.addWidget(self.summary, 1)
        header.addWidget(self.difference)
        body.addLayout(header)
        panels = QtWidgets.QGridLayout()
        panels.setRowStretch(1, 1)
        body.addLayout(panels, 1)
        self.images = []
        self.encoded_title = QtWidgets.QLabel('单帧编码后')
        for index, title in enumerate((QtWidgets.QLabel('预览 · 编码前'), self.encoded_title)):
            panels.addWidget(title, 0, index)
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
        self.open_video = buttons.addButton('对比已导出视频…', QtWidgets.QDialogButtonBox.ActionRole)
        self.open_video.setIcon(icon('video'))
        self.open_video.clicked.connect(self._open_exported_video)
        self.open_video.setVisible(suffix in ('.mp4', '.avi', '.gif'))
        buttons.button(QtWidgets.QDialogButtonBox.Close).setText('关闭')
        buttons.rejected.connect(self.close)
        body.addWidget(buttons)
        self._pixmaps = [None, None]
        self._set_image(0, pixels)
        self.resize(1000, 490)
        from weiview.app.screen_layout import fit_dialog_size
        fit_dialog_size(self)
        self._start_read(lambda: encoded_frame_sample(pixels, suffix, fps,
                                                      high_fidelity_color=high_fidelity_color,
                                                      lossless_rgb=lossless_rgb))

    def _start_read(self, operation):
        self.open_video.setEnabled(False)
        self.difference.clear()
        reference = self._reference

        def compare():
            decoded = operation()
            return decoded, frame_difference(reference, decoded)

        self._job = Job(compare)
        self._job.signals.result.connect(self._show_encoded)
        self._job.signals.error.connect(self._show_error)
        QtCore.QThreadPool.globalInstance().start(self._job)

    def _open_exported_video(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, '对比已导出视频', '',
                                                       '动画视频 (*.mp4 *.avi *.gif)')
        if not path:
            return
        width, height = self.output_size
        self.summary.setText(f'{width} × {height} 像素 · 对比第 {self.frame} 帧')
        self.encoded_title.setText('已导出视频')
        self._pixmaps[1] = None
        self.images[1].setText('正在读取视频…')
        self.status.setText(f'{Path(path).name} · 第 {self.frame} 帧')
        self._start_read(lambda: read_exported_frame(path, self.frame, self.output_size))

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
    def _show_encoded(self, result):
        pixels, (mean, peak) = result
        self._set_image(1, pixels)
        self.difference.setText('逐像素一致' if peak == 0 else
                                f'平均绝对差 {mean:.3g} · 最大差 {peak} / 255')
        self.open_video.setEnabled(True)

    @QtCore.pyqtSlot(str)
    def _show_error(self, message):
        self.images[1].setText('无法显示对比')
        self.status.setText(message.strip().splitlines()[-1])
        self.open_video.setEnabled(True)
