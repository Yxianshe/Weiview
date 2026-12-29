"""UI workflow checks for exact frame navigation, export options and paired sections."""
import numpy as np
from PyQt5 import QtCore, QtTest

from test_multiple_flim_ui import app, host, volumes
from weiview.app.snapshot import SnapshotDialog
from weiview.data_io.data import VolumeDataset
from weiview.preprocessing.image_process_dialog import ImageProcessDialog
from weiview.preprocessing.image_processing_ui import ImageComparisonDialog


def test_animation_jump_step_and_restore(host, app):
    host.set_dataset(volumes()[0])
    host.animation_action.trigger()
    editor = host.animation_editor
    assert [button.accessibleName() for button in editor.frame_buttons] == ['首帧', '上一帧', '下一帧', '末帧']
    assert len({button.icon().cacheKey() for button in editor.frame_buttons}) == 4
    editor.count.setValue(180)
    number = editor.preview_position
    number.selectAll()
    QtTest.QTest.keyClicks(number, '109')
    assert editor.preview_session is None
    QtTest.QTest.keyClick(number, QtCore.Qt.Key_Return)
    assert editor.preview_session.state == 'paused'
    assert number.value() == 109 and editor.preview_slider.value() == 108
    for button, expected in ((2, 110), (3, 180), (2, 180), (1, 179), (0, 1), (1, 1)):
        editor.frame_buttons[button].click()
        assert number.value() == expected
        assert editor.preview_session.index == expected - 1
    editor.preview_slider.setValue(108)
    assert number.value() == 109
    editor.preview_play.click()
    assert editor.preview_session.state == 'playing'
    number.selectAll()
    QtTest.QTest.keyClicks(number, '78')
    assert editor.preview_session.state == 'paused'
    QtTest.QTest.keyClick(number, QtCore.Qt.Key_Return)
    assert editor.preview_session.index == 77
    editor.preview_stop.click()
    assert editor.preview_session is None and not host.busy
    editor.count.setValue(1)
    assert number.maximum() == number.value() == 1
    QtTest.QTest.keyClick(number, QtCore.Qt.Key_Return)
    assert editor.preview_session.index == 0
    editor.preview_stop.click()
    editor.close()


def test_snapshot_presets_keep_window_dimensions_and_scale(host):
    dialog = SnapshotDialog(host, 800, 600)
    dialog.show()
    dialog.set_scale_bar_context('µm', '切面')
    dialog.scale_length.setText('15')
    dialog.presets.menu().actions()[2].trigger()
    dialog.dpi.setValue(100)
    assert dialog.preferences()['size_mode'] == 'fixed'
    assert dialog.settings()['width'] == 3840 and dialog.settings()['height'] == 2160
    assert '975.4' in dialog.pixel_info.text()
    dialog.size_mode.setCurrentIndex(0)
    assert dialog.settings()['width'] == 800
    dialog.size_mode.setCurrentIndex(1)
    assert dialog.settings()['height'] == 2160
    dialog.transparent.setChecked(True)
    dialog.format.setCurrentIndex(dialog.format.findData('jpeg'))
    assert 'JPEG' in dialog.context_hint.text()
    dialog.scale_bar.click()
    assert dialog.scale_length.isHidden() and dialog.requested_scale_bar() is None
    dialog.scale_bar.click()
    assert dialog.requested_scale_bar() == 15
    dialog.set_clipboard_mode(True)
    assert dialog.destination.isHidden() and not dialog.auto_open.isChecked()
    dialog.set_clipboard_mode(False)
    dialog.remember_directory.setChecked(True)
    assert not dialog.directory_row.isHidden()
    dialog.directory.setText('relative')
    dialog.accept()
    assert dialog.isVisible() and dialog.error_label.text()
    dialog.close()


def test_processing_parameters_keep_hidden_axis_values(host):
    form = ImageProcessDialog(volumes()[0], 0, 0, parent=host)
    form.show()
    assert form.details.isHidden()
    form.details_toggle.click()
    assert form.details.isVisible()
    assert all(not form.methodCombo.itemIcon(i).isNull() for i in range(form.methodCombo.count()))
    form.sigma_fields[0].setValue(2.5)
    form.methodCombo.setCurrentIndex(form.methodCombo.findData('normalize'))
    assert form.sigma_row.isHidden() and form.iterationsSpin.isHidden()
    assert form.parameters()['sigma_xyz'][0] == 2.5
    form.methodCombo.setCurrentIndex(form.methodCombo.findData('deconvolution'))
    assert form.sigma_row.isVisible() and form.iterationsSpin.isVisible()
    assert form.parameters()['sigma_xyz'][0] == 2.5
    form.reject()


def test_result_profile_follows_channel_time_cursor_and_plane(host, app):
    data = np.arange(2 * 2 * 4 * 7 * 8, dtype=np.float32).reshape(2, 2, 4, 7, 8)
    source = VolumeDataset(data, spacing=(.5, .6, 2.))
    derived = VolumeDataset(data * 2, spacing=source.spacing)
    dialog = ImageComparisonDialog(source, derived, {}, 1, 0, parent=host)
    dialog.show()
    dialog.profile_toggle.click()
    dialog.time_spin.setValue(2)
    dialog.after.set_position([3, 4, 2])
    dialog.plane.setCurrentText('YZ')
    assert dialog.before.visible_planes() == dialog.after.visible_planes() == ('YZ',)
    assert dialog.before.indices == [3, 4, 2]
    assert all('XYZ  4, 5, 3' in label.text() and '[2, 4, 3]' in label.toolTip() for label in dialog.readouts)
    shared = dialog.range_label.text()
    dialog.individual_levels.click()
    assert dialog.before.states[1]['high'] < dialog.after.states[1]['high']
    assert dialog.before.indices == dialog.after.indices
    dialog.individual_levels.click()
    assert dialog.before.states[1]['high'] == dialog.after.states[1]['high']
    assert dialog.range_label.text() == shared
    for i, (positions, values, sampled) in enumerate(dialog.profile._lines()):
        assert not sampled
        np.testing.assert_allclose(positions, .6 * np.arange(7))
        np.testing.assert_array_equal(values, data[1, 1, 2, :, 3] * (i + 1))
        assert f'{values[4]:.6g}' in dialog.readouts[i].text()
    dialog.xyz.click()
    assert not dialog.plane.isEnabled()
    np.testing.assert_array_equal(next(dialog.profile._lines())[1], data[1, 1, 2, 4])
    dialog.resize(540, 440)
    app.processEvents()
    assert dialog.comparison.orientation() == QtCore.Qt.Vertical
    dialog.details_toggle.click()
    assert dialog.range_label.isVisible()
    dialog.close()
