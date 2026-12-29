"""统计图快照与矢量导出 / Vantage and histogram export."""
import json
from pathlib import Path

from PyQt5 import QtCore, QtWidgets

from weiview.app import save_paths, snapshot
from weiview.data_io.project_io import staged_file_bundle


_RASTER = {
    'png': ('PNG (*.png)', '.png', ('.png',)),
    'tiff': ('TIFF (*.tif *.tiff)', '.tif', ('.tif', '.tiff')),
    'jpeg': ('JPEG (*.jpg *.jpeg)', '.jpg', ('.jpg', '.jpeg')),
}
_SVG = ('SVG (*.svg)', '.svg', ('.svg',))
_PDF = ('PDF (*.pdf)', '.pdf', ('.pdf',))


def chart_menu(button, export):
    """在现有导出入口中区分快照、矢量图与原屏幕配色。"""
    menu = QtWidgets.QMenu(button)
    menu.addAction('快照…  PNG / TIFF / JPEG', lambda: export('snapshot'))
    vector = menu.addAction('白底矢量图…  SVG / PDF', lambda: export('paper'))
    menu.addAction('保留屏幕配色…', lambda: export('screen'))
    button.setMenu(menu)
    button.setStyleSheet('QPushButton::menu-indicator { image: none; width: 0px; }')
    return vector


class ChartExport:
    """每次操作绑定一份统计结果，路径选择、预览和保存共用同一来源。"""

    def __init__(self, dialog, source, *, objects=False, is_current=None, name='Vantage'):
        self.dialog = dialog
        self.source = source
        self.objects = objects
        self.is_current = is_current
        self.name = name
        self.settings = getattr(dialog.parent(), 'settings', None) or QtCore.QSettings('Weiview', 'Weiview')

    def current(self):
        if self.is_current and not self.is_current():
            return False
        if not self.source.displayed_count:
            self.dialog.message('当前没有可绘制的数据，请调整统计量或来源。')
            return False
        return True

    def destination(self, name):
        parent = self.dialog.parent()
        return parent.save_destination(name) if hasattr(parent, 'save_destination') else Path.cwd() / name

    def run(self, mode):
        try:
            if self.current():
                if mode == 'snapshot':
                    self.save_snapshot()
                else:
                    self.save_chart(paper=mode == 'paper')
        except (ValueError, OSError, RuntimeError) as exc:
            self.dialog.message(str(exc))

    def pixels(self, width, height, transparent=False):
        """返回 H×W×3/4 图像，三维相机保持当前朝向。"""
        if self.objects:
            view = self.source.view
            view.navigation.stop()
            view._settled()
            try:
                return snapshot.capture_view(view, width, height, transparent)
            finally:
                view.request_render()
        return self.source.paper_pixels(width, height, transparent)

    def save_chart(self, *, paper=False):
        """常规图表保留原屏幕配色，矢量图使用独立白底版面。"""
        formats = [_RASTER['png']] if self.objects else [_SVG, _PDF] if paper else [_RASTER['png'], _SVG]
        name = self.name + formats[0][1]
        path = save_paths.choose_export_path(self.dialog, '导出当前图表',
                                              self.destination(name), formats)
        if not path or not self.current():
            return
        with staged_file_bundle((path,), prefix='vantage-') as stage:
            if self.objects:
                snapshot.save_snapshot(stage / path.name, self.source.view.capture())
            else:
                self.source.save_to(stage / path.name, paper=paper)
        self.dialog.message(f'图表已保存到 {path}')

    def save_snapshot(self):
        """复用主窗口尺寸、DPI 和透明度设置，预览与保存走同一条绘制路径。"""
        size = self.source.view.window.GetSize() if self.objects else self.source.canvas.get_width_height(physical=True)
        editor = snapshot.SnapshotDialog(self.dialog, *size)
        try:
            self._snapshot_options(editor)
            if editor.exec_() != QtWidgets.QDialog.Accepted or not self.current():
                return
            profile = editor.preferences()
            settings = editor.settings()
            fmt = _RASTER[profile['format']]
            directory = Path(profile['directory'])
            name = self.name + fmt[1]
            suggested = (directory / name if profile['remember_directory'] and directory.is_dir()
                         else self.destination(name))
            path = save_paths.choose_save_path(self.dialog, '保存图表快照', suggested, *fmt)
            if not path or not self.current():
                return
            pixels = self.pixels(settings['width'], settings['height'], settings['transparent'])
            if not self.current():
                return
            with staged_file_bundle((path,), prefix='vantage-') as stage:
                snapshot.save_snapshot(stage / path.name, pixels, settings['dpi'])
            self.settings.setValue('charts/snapshot', json.dumps(profile, ensure_ascii=False))
            self.dialog.message(f"已保存 {settings['width']} × {settings['height']} px 快照。")
        finally:
            editor.deleteLater()

    def _snapshot_options(self, editor):
        raw = self.settings.value('charts/snapshot', self.settings.value('snapshot/preferences', '{}'))
        try:
            editor.set_preferences(json.loads(raw))
        except (TypeError, ValueError):
            editor.set_preferences({})
        editor.setWindowTitle('统计图快照')
        for widget in (editor.scale_bar, editor.scale_label, editor.scale_length, editor.auto_open):
            widget.hide()
        hint = '保留当前对象视角。' if self.objects else '统计图使用白底和深色文字，数据色阶保持不变。'
        editor.set_scale_bar_context('', hint)

        def capture(settings, _scale):
            if not self.current():
                return None
            return self.pixels(settings['width'], settings['height'], settings['transparent']), []

        editor.set_preview_renderer(capture)
