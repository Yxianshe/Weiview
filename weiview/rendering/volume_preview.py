"""Compare real VTK frames and commit the selected ordinary-volume appearance."""
from copy import deepcopy

from PyQt5 import QtCore, QtGui, QtWidgets

from weiview.app.screen_layout import fit_dialog_size
from weiview.app.snapshot import capture_view
from weiview.app.widgets import icon, note
from weiview.rendering.volume_lighting import VOLUME_PRESETS
from weiview.rendering.volume_lighting_dialog import VolumeLightingDialog


class VolumeComparisonDialog(QtWidgets.QDialog):
    """Clickable thumbnails of the same scene, never a second data or VTK session."""

    def __init__(self, frames, parent):
        super().__init__(parent)
        self.setWindowTitle('四图对比 · 三维渲染')
        self.resize(1090, 832)
        self.setMinimumSize(490, 410)
        self.choice = None
        body = QtWidgets.QVBoxLayout(self)
        body.setSpacing(8)
        title = QtWidgets.QLabel('同一视角 · 四种渲染预设')
        title.setProperty('heading', True)
        body.addWidget(title)
        grid = QtWidgets.QGridLayout()
        grid.setSpacing(8)
        body.addLayout(grid, 1)
        self.tiles = {}
        for i, (key, pixels) in enumerate(frames.items()):
            h, w = pixels.shape[:2]
            image = QtGui.QImage(pixels.data, w, h, pixels.strides[0], QtGui.QImage.Format_RGB888)
            tile = QtWidgets.QToolButton()
            tile.setObjectName('VolumeTile')
            tile.setText(VOLUME_PRESETS[key][0])
            tile.setAccessibleName(tile.text())
            tile.setToolTip('选择此预设，返回参数面板微调。')
            tile.setToolButtonStyle(QtCore.Qt.ToolButtonTextUnderIcon)
            tile.setIcon(QtGui.QIcon(QtGui.QPixmap.fromImage(image)))
            tile.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
            tile.clicked.connect(lambda checked, item=key: self.choose(item))
            grid.addWidget(tile, i // 2, i % 2)
            self.tiles[key] = tile
        self.image_size = image.size()
        footer = QtWidgets.QHBoxLayout()
        footer.addWidget(note('点击画面选用预设。返回后可微调，点击「应用」才会保存到场景。'), 1)
        back = QtWidgets.QPushButton('返回')
        back.clicked.connect(self.reject)
        footer.addWidget(back)
        body.addLayout(footer)
        fit_dialog_size(self)

    def choose(self, key):
        self.choice = key
        self.accept()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        for tile in self.tiles.values():
            area = tile.size() - QtCore.QSize(16, self.fontMetrics().height() + 24)
            tile.setIconSize(self.image_size.scaled(area, QtCore.Qt.KeepAspectRatio))


def _comparison_frames(view, dialog, show):
    # Match the current canvas aspect ratio. Capturing via the movie/snapshot
    # code preserves camera, ROI clipping, physical spacing and the front buffer.
    w, h = view.window.GetSize()
    factor = min(880 / max(1, w), 600 / max(1, h))
    size = max(1, round(w * factor)), max(1, round(h * factor))
    frames = {}
    for key in VOLUME_PRESETS:
        if not show(dialog.parameters(key)):
            return {}
        frames[key] = capture_view(view, *size)
    return frames


def edit_volume_preset(host):
    from weiview.animation.animation import flush_display

    flush_display(host)
    host.play_timer.stop()
    host.play.setIcon(icon('play'))
    view = host.view
    view.navigation.stop()
    source, image, frame = host.dataset, view.image, host.current_frame
    ids = host.render_ids()
    channels = [host.channels[i] for i in ids]
    before = view.mode, deepcopy(view.scene_appearance), None
    displayed = before
    committed = False
    dialog = VolumeLightingDialog(*before[:2], parent=host)

    def same_display():
        return (not host._window_closed and host.dataset is source and view.image is image
                and host.current_frame == frame and view.scalar_result is None
                and host.render_ids() == ids and (view.mode, view.scene_appearance) == displayed[:2])

    def show_draft(params):
        nonlocal displayed
        if not host._volume_preset_available() or not same_display():
            dialog.reject()
            return False
        mode, state, palette = params
        draft = channels if palette is None else [
            dict(channel, color=list(color)) for channel, color in zip(channels, palette)]
        view.set_scene_appearance(state, mode=mode)
        if view.channels != draft:
            view.update_transfer(draft)
        displayed = mode, view.scene_appearance, palette
        return True

    def compare():
        previous = displayed
        try:
            try:
                frames = _comparison_frames(view, dialog, show_draft)
            finally:
                if same_display():
                    show_draft(previous)
            if frames:
                choices = VolumeComparisonDialog(frames, dialog)
                if choices.exec_() == QtWidgets.QDialog.Accepted:
                    dialog.choose_preset(choices.choice)
                choices.deleteLater()
        except (ValueError, RuntimeError, MemoryError) as error:
            host.error(f'无法完成四图对比。{error}')

    dialog.previewRequested.connect(show_draft)
    dialog.compareRequested.connect(compare)
    try:
        if dialog.exec_() != QtWidgets.QDialog.Accepted or not show_draft(dialog.parameters()):
            return
        mode, state, palette = displayed
        if palette is not None:
            for channel, color in zip(channels, palette):
                channel['color'] = list(color)
            view.update_transfer(channels)
            host.sections.refresh()
            host.channel_selected(host.channel_combo.currentIndex(), reset_thresholds=False, refresh_histogram=False)
        host.apply_scene_appearance(state)
        host.set_render_mode(mode)
        if (palette is not None or state.get('lights') != before[1].get('lights')
                or state['frame_visible'] != before[1]['frame_visible']):
            host.rebuild_tree()
        committed = True
    finally:
        if not committed and displayed != before and same_display():
            view.set_scene_appearance(before[1], mode=before[0])
            view.update_transfer(channels)
        dialog.deleteLater()
