"""快捷工具 / Keyboard navigation and main-window action search."""
import numpy as np
import pytest
from PyQt5 import QtCore, QtGui, QtTest, QtWidgets

from weiview.app.debug_windows import enable_background_debug
from weiview.app.shortcuts import ShortcutDialog, menu_commands, shortcuts
from weiview.app.window import MainWindow
from weiview.data_io.data import VolumeDataset


@pytest.fixture(scope='module')
def app():
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    enable_background_debug(application)
    return application


@pytest.fixture
def host(app):
    window = MainWindow()
    window.resource_monitor.stop()
    yield window
    window.close()
    window.deleteLater()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def test_menu_bindings_are_unique_and_toolbar_follows_actions(host):
    actions = [action for _, action in menu_commands(host)] + [host.shortcuts_action]
    bound = [key.toString() for action in actions for key in action.shortcuts()]
    expected = [key for keys in shortcuts.values() for key in ([keys] if isinstance(keys, str) else keys)]
    assert len(bound) == len(set(bound))
    assert sorted(bound) == sorted(expected)
    assert host.stats_action.shortcut().toString() == 'Ctrl+4'
    assert host.arena_action.shortcut().toString() == 'Ctrl+5'
    assert host.gallery_action.shortcut().toString() == 'Ctrl+Shift+G'
    for action in (host.snapshot_action, host.image_process_action, host.animation_action, host.redo_action):
        assert not action.isEnabled()
        assert all(key.toString() in action.toolTip() for key in action.shortcuts())
    assert 'Ctrl+Shift+R' in host.slice_roi_button.toolTip()


def test_slice_plane_tools_preserve_camera_roi_and_calibration(host):
    dataset = VolumeDataset(np.ones((6, 21, 26)), spacing=(0.3, 0.4, 0.8), unit='µm')
    host.set_dataset(dataset)
    host.show_slice_plane('XY')
    host._apply_slice_roi((0, 1), ((3, 17), (4, 18)))
    roi = host.roi_state()
    camera = host.view.camera_state()
    for plane in ('XZ', 'YZ', 'XY'):
        host.plane_tools[plane].click()
        assert host.sections.visible_planes() == (plane,)
        assert host.view.camera_state() == camera
        assert host.roi_state() == roi
        assert tuple(dataset.spacing) == (0.3, 0.4, 0.8)
        assert host.quality.isHidden() and host.parallel.isHidden()
    host.set_view('3d')
    assert not host.quality.isHidden() and not host.parallel.isHidden()


def test_guide_and_gallery_only_open_links_on_request(host, monkeypatch):
    from weiview.app.guide import GuideDialog
    from weiview.figures.gallery_dialog import GalleryDialog
    from weiview.figures.gallery import gallery_links

    opened = []
    monkeypatch.setattr(QtGui.QDesktopServices, 'openUrl', lambda url: opened.append(url) or True)
    host.empty.help_button.click()
    host.show_help()
    guides = host.findChildren(GuideDialog)
    assert len(guides) == 1 and guides[0].tabs.count() == 3
    guides[0].close()
    host.empty.gallery_button.click()
    gallery = host.findChild(GalleryDialog)
    buttons = [button for button in gallery.findChildren(QtWidgets.QPushButton)
               if button.property('galleryLink')]
    assert len(buttons) == len(gallery_links()) and not opened
    buttons[0].click()
    assert opened == [QtCore.QUrl(gallery_links()[0].url)]
    gallery.close()


def test_shortcut_finder_uses_live_actions_and_defers_to_disabled_menus(host):
    dialog = ShortcutDialog(host)
    dialog.search.setText('Ctrl+Shift+Z')
    assert dialog.results.currentItem().text(0).startswith('重做')
    assert not dialog.run.isEnabled()
    dialog.search.setText('Blender')
    assert dialog.results.topLevelItemCount() == 1 and not dialog.run.isEnabled()
    dialog.search.setText('F5')
    assert not dialog.run.isEnabled()
    dialog.search.setText('Ctrl+999')
    assert not dialog.results.topLevelItemCount() and not dialog.run.isEnabled()
    dialog.search.setText('FLIM')
    assert dialog.selected_action() is host.flim_action
    QtTest.QTest.keyClick(dialog.search, QtCore.Qt.Key_Down)
    assert dialog.selected_action() is host.flim_time_action
    host.menuBar().setEnabled(False)
    assert dialog.selected_action() is None
    dialog.accept()
    assert dialog.result() != QtWidgets.QDialog.Accepted
    host.menuBar().setEnabled(True)
    QtTest.QTest.keyClick(dialog.search, QtCore.Qt.Key_Escape)
    assert dialog.result() == QtWidgets.QDialog.Rejected


def test_viewport_keys_are_explained_without_global_rebinding(host):
    dialog = ShortcutDialog(host)
    dialog.search.setText('三维视口 圆选')
    assert dialog.results.currentItem().text(1) == '2'
    assert '三维视口' in dialog.hint.text() and not dialog.run.isEnabled()
    dialog.search.setText('重命名')
    assert dialog.results.currentItem().text(1) == 'F2'
    assert not dialog.run.isEnabled()
    host.set_dataset(VolumeDataset(np.ones((3, 8, 10), dtype=np.uint16)))
    for key, expected in ((QtCore.Qt.Key_2, 'circle'), (QtCore.Qt.Key_1, 'point'),
                          (QtCore.Qt.Key_2, 'circle'), (QtCore.Qt.Key_Escape, 'point')):
        QtTest.QTest.keyClick(host.view.vtk_widget, key)
        assert host.view.selection.mode == expected


def test_shortcuts_keep_results_and_footer_visible_in_a_small_window(host, app):
    dialog = ShortcutDialog(host)
    dialog.search.setText('圆选')
    dialog.resize(370, 280)
    dialog.show()
    app.processEvents()
    assert dialog.results.isColumnHidden(2)
    assert dialog.results.visualItemRect(dialog.results.currentItem()).height() > 0
    assert dialog.scroll.verticalScrollBar().maximum() == 0
    assert dialog.run.isVisible() and not dialog.run.isEnabled()
    dialog.reject()


def test_picker_runs_selected_slice_action_and_keeps_roi_history(host, app):
    host.set_dataset(VolumeDataset(np.arange(360, dtype=np.uint16).reshape(3, 10, 12)))
    host.show_home()

    def choose_slice():
        dialog = host.findChild(ShortcutDialog)
        dialog.search.setText('Ctrl+Shift+3')
        QtTest.QTest.keyClick(dialog.search, QtCore.Qt.Key_Return)
        if dialog.isVisible():
            dialog.reject()

    QtCore.QTimer.singleShot(0, choose_slice)
    host.shortcuts_action.trigger()
    assert host.pages.currentWidget() is host.sections
    assert host.sections.visible_planes() == ('YZ',)
    host.home_action.trigger()
    app.sendEvent(host.slice_roi_action, QtGui.QShortcutEvent(QtGui.QKeySequence('Ctrl+Shift+R'), 0))
    assert host.sections.visible_planes() == ('YZ',) and host.sections.roi_drawing
    host._apply_slice_roi((1, 2), ((2, 7), (0, 1)))
    previous = host.sections.display_roi
    assert previous is not None
    host.home_action.trigger()
    host.clear_roi_action.trigger()
    assert host.sections.display_roi is None
    host.undo_action.trigger()
    assert host.sections.display_roi == previous
    host.view_actions['section'].trigger()
    host.stats_action.trigger()
    host.slice_roi_action.trigger()
    assert host.sections.section_mode and host.sections.roi_drawing
    host.slice_roi_action.trigger()
    assert not host.sections.roi_drawing and host.sections.display_roi == previous


@pytest.mark.parametrize('editor', [QtWidgets.QLineEdit, QtWidgets.QPlainTextEdit])
def test_editor_keeps_text_and_undo_shortcuts(host, app, editor):
    field = editor(host)
    for key, modifiers in [(QtCore.Qt.Key_F, QtCore.Qt.NoModifier),
                           (QtCore.Qt.Key_R, QtCore.Qt.NoModifier),
                           (QtCore.Qt.Key_Z, QtCore.Qt.ControlModifier),
                           (QtCore.Qt.Key_Z, QtCore.Qt.ControlModifier | QtCore.Qt.ShiftModifier),
                           (QtCore.Qt.Key_Y, QtCore.Qt.ControlModifier)]:
        event = QtGui.QKeyEvent(QtCore.QEvent.ShortcutOverride, key, modifiers)
        app.sendEvent(field, event)
        assert event.isAccepted()
