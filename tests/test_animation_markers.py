"""关键帧间距 / Timeline, numeric controls and animation round trips."""
import json
import numpy as np
from PyQt5 import QtCore, QtGui, QtTest

from test_multiple_flim_ui import app, host, volumes, wait
from weiview.app import save_paths


def editor_with_keys(host, app):
    host.set_dataset(volumes()[0])
    host.animation_action.trigger()
    editor = host.animation_editor
    assert editor.markers.isHidden()
    for gamma in (1., 3., 2.):
        host.gamma.setValue(gamma)
        host.apply_display()
        editor.edit_buttons[0].click()
    editor.mode.setCurrentIndex(editor.mode.findData('keyframes'))
    app.processEvents()
    assert editor.markers.isVisible()
    return editor


def drag(markers, start, end):
    def point(percent):
        return QtCore.QPoint(markers.marker_x(percent), markers.height() // 2)

    QtTest.QTest.mousePress(markers, QtCore.Qt.LeftButton, pos=point(start))
    QtTest.QTest.mouseRelease(markers, QtCore.Qt.LeftButton, pos=point(end))


def test_markers_sync_table_keys_and_neighbor_limits(host, app):
    editor = editor_with_keys(host, app)
    track = editor.markers
    drag(track, 50, 25)
    spin = editor.table.cellWidget(1, 0)
    assert spin.value() == 25
    assert host.keyframes[1]['at'] == spin.value() / 100
    assert editor.table.currentRow() == 1
    spin.setValue(36.5)
    assert '36.5' in editor.marker_position.text()
    QtTest.QTest.keyClick(track, QtCore.Qt.Key_Left)
    assert spin.value() == 35.5
    QtTest.QTest.keyClick(track, QtCore.Qt.Key_Right, QtCore.Qt.ShiftModifier)
    assert spin.value() == 35.6
    drag(track, 0, 48)
    assert editor.table.currentRow() == 0
    assert 0 < host.keyframes[0]['at'] < host.keyframes[1]['at']
    QtTest.QTest.keyClick(track, QtCore.Qt.Key_Home)
    assert host.keyframes[0]['at'] == 0
    drag(track, 100, 76)
    assert 0.75 < host.keyframes[2]['at'] < 0.77
    QtTest.QTest.keyClick(track, QtCore.Qt.Key_End)
    assert host.keyframes[2]['at'] == 1
    editor.delete_button.click()
    assert len(host.keyframes) == 2 and editor.undo_delete_button.isEnabled()
    editor.undo_delete_button.click()
    assert len(host.keyframes) == 3 and editor.table.currentRow() == 2
    editor.clear_button.click()
    assert track.isHidden()
    editor.undo_delete_button.click()
    assert track.isVisible() and len(host.keyframes) == 3
    assert not host.errors


def test_marker_drag_can_be_cancelled_without_closing_editor(host, app):
    editor = editor_with_keys(host, app)
    track = editor.markers
    editor.resize(540, 440)
    app.processEvents()
    assert track.isVisible() and editor.export_button.isVisible()
    start = QtCore.QPoint(track.marker_x(50), track.height() // 2)
    end = QtCore.QPoint(track.marker_x(70), track.height() // 2)
    QtTest.QTest.mousePress(track, QtCore.Qt.LeftButton, pos=start)
    app.sendEvent(track, QtGui.QMouseEvent(QtCore.QEvent.MouseMove, QtCore.QPointF(end),
                                           QtCore.Qt.NoButton, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier))
    assert host.keyframes[1]['at'] == .7
    QtTest.QTest.keyClick(track, QtCore.Qt.Key_Escape)
    QtTest.QTest.mouseRelease(track, QtCore.Qt.LeftButton, pos=end)
    assert editor.isVisible() and host.keyframes[1]['at'] == .5
    editor.mode.setCurrentIndex(editor.mode.findData('rotate'))
    assert '旋转' in editor.guidance.text() and editor.guidance.isVisible()


def test_marker_timing_reaches_preview_export_and_saved_project(host, app, tmp_path, monkeypatch):
    editor = editor_with_keys(host, app)
    editor.table.cellWidget(1, 0).setValue(26)
    QtTest.QTest.keyClick(editor.markers, QtCore.Qt.Key_Left)
    assert [key['at'] for key in host.keyframes] == [0., .25, 1.]
    editor.count.setValue(5)
    editor.width_px.setValue(160)
    editor.height_px.setValue(120)
    editor.format.setCurrentIndex(editor.format.findData('.tif'))
    editor.preview_slider.setValue(1)
    assert editor.preview_session.state == 'paused'
    assert not editor.markers.isEnabled()
    assert host.channels[0]['gamma'] == 2.
    editor.preview_slider.setValue(2)
    assert np.isclose(host.channels[0]['gamma'], 2 + 1 / 3)
    editor.preview_stop.click()
    assert editor.markers.isEnabled()
    movie = tmp_path / 'timing.tif'
    monkeypatch.setattr(save_paths, 'choose_save_path', lambda *args: movie)
    editor.export_button.click()
    wait(app, lambda: not host.busy and host.animation_export is None)
    assert not host.errors and movie.is_file()
    metadata = json.loads(movie.with_suffix('.tif.json').read_text(encoding='utf-8'))
    assert [key['at'] for key in metadata['keyframes']] == [0., .25, 1.]
    project = tmp_path / 'timing.weiview'
    monkeypatch.setattr(save_paths, 'choose_save_path', lambda *args: project)
    host.save_project_action.trigger()
    wait(app, lambda: not host.busy)
    host.keyframes.clear()
    host.load_session(str(project))
    wait(app, lambda: not host.busy)
    host.animation_action.trigger()
    assert [key['at'] for key in host.keyframes] == [0., .25, 1.]
    assert host.animation_editor.table.cellWidget(1, 0).value() == 25
    assert not host.errors
