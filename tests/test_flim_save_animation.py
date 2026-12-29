import math

import numpy as np
import pytest
import tifffile
from PyQt5 import QtCore, QtGui, QtTest, QtWidgets

from test_multiple_flim_ui import app, host, volumes, wait
from weiview.data_io.data import save_dataset
from weiview.data_io.multiple_data import source_entry
from weiview.scalar import scalar_save
from weiview.scalar.lifetime_data import load_reference


def merge_pair(host, app, tmp_path):
    intensity, lifetime = volumes()
    intensity.data = intensity.data.astype(np.uint16)
    for ds in (intensity, lifetime):
        path = tmp_path / (ds.name + '.npy')
        save_dataset(path, ds)
        ds.source = str(path)
    host.set_dataset(intensity)
    host._volume_sources = [source_entry(intensity), source_entry(lifetime)]
    host.open_lifetime()
    pane = host.scalar_workspace
    pane.controller.value_name.setText('Lifetime')
    pane.controller.value_unit.setText('ns')
    pane.sources_panel.merge.click()
    wait(app, lambda: not host.busy and pane.controller.result is not None and not pane.controller.running)
    return pane, intensity, lifetime


@pytest.mark.parametrize('entry_point', ('project', 'config', 'time_config', 'library'))
def test_reopening_saved_flim_preserves_scene_if_first_display_fails(host, app, tmp_path, monkeypatch, entry_point):
    from weiview.scalar.lifetime_data import save_reference
    from weiview.scalar.lifetime_dialog import LifetimeDialog
    from weiview.scalar.scalar_time_import import install_time_pair, load_time_folders

    if entry_point == 'time_config':
        folders = [tmp_path / name for name in ('Intensity', 'Lifetime')]
        for folder, volume in zip(folders, volumes()):
            folder.mkdir()
            for frame in range(2):
                tifffile.imwrite(folder / f'T{frame:04}.tif', volume.volume()[frame])
        install_time_pair(host, *load_time_folders(*folders))
        wait(app, lambda: host.scalar_workspace.matches() and not host.lifetime_dialog.running)
        pane = host.scalar_workspace
    else:
        pane, _, _ = merge_pair(host, app, tmp_path)
    controller = pane.controller
    controller.palette.setCurrentIndex(controller.palette.findData('viridis'))
    controller.apply_display()
    wait(app, lambda: not controller.running and controller.result['config']['palette'] == 'viridis')
    saved_lifetime = controller.data['lifetime'].copy()

    if entry_point == 'project':
        target = tmp_path / 'pair.weiview'
        host.save_to(target)
        open_saved = lambda: host.load_session(str(target))
    elif entry_point == 'library':
        host.arena_session.save_preview()
        entry = next(row for row in host.arena_browser._history.entries
                     if row['path'] == controller.data['intensity_source'] and row['series_key'] == 'FLIM模式')
        metadata = dict(entry['display_metadata'], series_key=entry['series_key'], kind=entry['kind'])
        open_saved = lambda: host.open_recent_source(entry['path'], metadata)
    else:
        target = save_reference(tmp_path / 'pair.json', controller.data, controller.result['config'])
        open_saved = lambda: host.load_scalar_session(str(target))

    original, _ = volumes()
    host.set_dataset(original)
    host.show_slice_plane('XZ')
    host._apply_slice_roi((0, 2), ((2, 9), (1, 3)))
    roi = host.roi_state()
    catalog = tuple(host._volume_sources)

    def fail(data, config, **kwargs):
        raise RuntimeError('Saved FLIM first display failed')

    with monkeypatch.context() as failure:
        failure.setattr(LifetimeDialog, 'calculate', staticmethod(fail))
        open_saved()
        wait(app, lambda: not host.busy and not (host.lifetime_dialog and host.lifetime_dialog.running))
    assert host.dataset is original and host.scalar_workspace is None
    assert tuple(host._volume_sources) == catalog and host.roi_state() == roi
    assert host.sections.visible_planes() == ('XZ',) and 'Saved FLIM first display failed' in host.errors.pop()

    open_saved()
    wait(app, lambda: not host.busy and host.scalar_workspace is not None and host.scalar_workspace.matches())
    assert host.lifetime_dialog.result['config']['palette'] == 'viridis' and not host.errors
    np.testing.assert_array_equal(host.lifetime_dialog.data['lifetime'], saved_lifetime)


def test_flim_region_mask_is_slice_bounded_and_saved(host, app, tmp_path):
    from weiview.scalar.scalar_mask_dialog import ScalarMaskDialog

    host.resize(1080, 720)
    host.show()
    pane, intensity, lifetime = merge_pair(host, app, tmp_path)
    original_rgba = pane.controller.result['rgba'].copy()
    errors = []

    def draw_mask():
        dialog = host.findChild(ScalarMaskDialog)
        try:
            canvas = dialog.canvas
            points = [(5, 4), (10, 4), (10, 9), (5, 9)]
            mouse_positions = [canvas.mapFromScene(QtCore.QPointF(x + .5, y + .5)) for x, y in points]
            for position in mouse_positions[:-1]:
                QtTest.QTest.mouseClick(canvas.viewport(), QtCore.Qt.LeftButton, pos=position)
            QtTest.QTest.mouseDClick(canvas.viewport(), QtCore.Qt.LeftButton, pos=mouse_positions[-1])
            assert dialog.add_button.isEnabled()
            dialog.first.setValue(4)
            dialog.last.setValue(5)
            dialog.apply_button.click()
        except Exception as error:
            errors.append(error)
            dialog.reject()

    assert pane.mask_button.isEnabled()
    QtCore.QTimer.singleShot(25, draw_mask)
    pane.mask_button.click()
    assert not errors, errors
    wait(app, lambda: not pane.controller.running)
    result = pane.controller.result
    np.testing.assert_array_equal(result['rgba'][:3], original_rgba[:3])
    assert np.all(result['rgba'][3:5, 7, 7] == 0)
    assert result['rgba'][4, 7, 12, 3] > 0
    assert result['projection']['source_z'][7, 7] == 2
    assert pane.slice_image('XY', 2)[7, 7, 3] > 0
    assert not pane.slice_image('XZ', 7)[3, 7].any()
    assert not pane.slice_image('YZ', 7)[4, 7].any()
    np.testing.assert_array_equal(pane.controller.data['intensity'], intensity.volume())
    np.testing.assert_array_equal(pane.controller.data['lifetime'], lifetime.volume())

    project = tmp_path / '区域遮罩.weiview'
    host.save_to(project)
    wait(app, lambda: not host.busy)
    host.load_session(str(project))
    wait(app, lambda: not host.busy and host.scalar_workspace is not pane and
         host.lifetime_dialog.result is not None and not host.lifetime_dialog.running)
    restored = host.lifetime_dialog.result
    assert restored['config']['excluded_regions'] == result['config']['excluded_regions']
    np.testing.assert_array_equal(restored['rgba'], result['rgba'])

    host.show_home()
    assert host.clear_flim_mask_action.isEnabled()
    host.clear_flim_mask_action.trigger()
    wait(app, lambda: not host.lifetime_dialog.running)
    assert host.pages.currentWidget() is host.empty
    np.testing.assert_array_equal(host.lifetime_dialog.result['rgba'], original_rgba)
    host.undo_action.trigger()
    wait(app, lambda: not host.lifetime_dialog.running)
    np.testing.assert_array_equal(host.lifetime_dialog.result['rgba'], restored['rgba'])
    host.redo_action.trigger()
    wait(app, lambda: not host.lifetime_dialog.running)
    np.testing.assert_array_equal(host.lifetime_dialog.result['rgba'], original_rgba)
    host.undo_action.trigger()
    wait(app, lambda: not host.lifetime_dialog.running)

    def clear_frame():
        dialog = host.findChild(ScalarMaskDialog)
        dialog.clear_button.click()
        dialog.apply_button.click()

    QtCore.QTimer.singleShot(25, clear_frame)
    host.scalar_workspace.mask_button.click()
    wait(app, lambda: not host.lifetime_dialog.running)
    np.testing.assert_array_equal(host.lifetime_dialog.result['rgba'], original_rgba)
    assert not host.errors


def test_slice_roi_drag_linked_axes_and_clear_from_home(host, app):
    intensity, _ = volumes()
    host.set_dataset(intensity)
    host.resize(1100, 720)
    host.show()
    host.set_view('section')
    app.processEvents()

    def drag(plane, start, end):
        canvas = host.sections.canvases[plane]
        assert host.slice_roi_button.isVisible()
        host.slice_roi_button.click()
        points = [canvas.mapFromScene(QtCore.QPointF((u+.5)*canvas.pixel_spacing[0],
                  (v+.5)*canvas.pixel_spacing[1])) for u,v in (start,end)]
        QtTest.QTest.mousePress(canvas.viewport(), QtCore.Qt.LeftButton, pos=points[0])
        QtTest.QTest.mouseRelease(canvas.viewport(), QtCore.Qt.LeftButton, pos=points[1])
        assert not host.slice_roi_button.isChecked()

    drag('XY', (3,4), (9,11))
    drag('XZ', (3,1), (9,3))
    expected = ((3,9),(4,11),(1,3))
    assert tuple(host.roi_bounds()) == host.sections.display_roi == expected
    assert host.view.mapper.GetCropping()
    assert host.sections.sliders['XY'].minimum() == 1 and host.sections.sliders['XY'].maximum() == 3
    assert host.sections.canvases['XY'].pixmap.pixmap().size() == QtCore.QSize(7,8)
    assert host.sections.canvases['XY'].pixmap.offset() == QtCore.QPointF(3,4)

    host.slice_roi_button.click()
    assert host.sections.roi_drawing
    for plane, rect in {'XY': (3, 4, 7, 8), 'XZ': (3, 1, 7, 3), 'YZ': (4, 1, 8, 3)}.items():
        canvas = host.sections.canvases[plane]
        sx, sy = canvas.pixel_spacing
        x, y, width, height = rect
        assert canvas._roi_reference.rect() == QtCore.QRectF(x*sx, y*sy, width*sx, height*sy)
        assert canvas.pixmap.offset() == QtCore.QPointF()
    host.sections.cancel_roi_shortcut.activated.emit()
    assert not host.sections.roi_drawing
    assert all(canvas._roi_reference is None for canvas in host.sections.canvases.values())
    assert host.sections.display_roi == expected

    host.brand_header.click()
    assert host.pages.currentWidget() is host.empty and host.clear_roi_action.isEnabled()
    shortcuts = {action.text(): [key.toString() for key in action.shortcuts()]
                 for action in (host.clear_roi_action,host.undo_action,host.redo_action)}
    assert shortcuts == {'清除 ROI':['Ctrl+Alt+R'],'撤销':['Ctrl+Z'],'重做':['Ctrl+Y','Ctrl+Shift+Z']}
    host.clear_roi_action.trigger()
    assert not host.view.mapper.GetCropping() and host.sections.display_roi is None
    assert host.pages.currentWidget() is host.empty and host.dataset is intensity
    host.undo_action.trigger()
    assert host.sections.display_roi == expected and host.pages.currentWidget() is host.empty
    host.redo_action.trigger()
    assert host.sections.display_roi is None and not host.clear_roi_action.isEnabled()
    assert not host.errors


def test_roi_history_restores_clamped_slice_positions_and_keeps_later_navigation(host, app):
    intensity, _ = volumes()
    host.set_dataset(intensity)
    host.set_view('section')
    host.sections.set_position((15, 12, 4))
    host._apply_slice_roi((0, 2), ((3, 8), (0, 2)))
    assert host.sections.indices == [8, 12, 2]

    host.sections.sliders['XZ'].setValue(9)
    host.undo_action.trigger()
    assert host.sections.indices == [15, 9, 4]
    assert host.sections.display_roi is None
    assert [host.sections.sliders[plane].value() for plane in ('YZ', 'XZ', 'XY')] == [15, 9, 4]

    host.redo_action.trigger()
    assert host.sections.indices == [8, 9, 2]
    assert host.sections.display_roi == ((3, 8), (0, 15), (0, 2))
    host.sections.sliders['YZ'].setValue(6)
    host.undo_action.trigger()
    assert host.sections.indices == [6, 9, 4] and host.sections.display_roi is None
    host.redo_action.trigger()
    assert host.sections.indices == [6, 9, 2] and not host.errors

    host.roi_fields[2][1].setValue(1)
    app.processEvents()
    assert host.sections.indices == [6, 9, 1]
    host.undo_action.trigger()
    assert host.sections.indices == [6, 9, 2]


def test_3d_roi_drag_back_does_not_shift_the_slice_cursor(host, app):
    from weiview.scene.roi_box_core import world_edges

    dataset, _ = volumes()
    host.set_dataset(dataset)
    host.show()
    original = ((1, 16), (1, 14), (0, 4))
    narrowed = ((1, 7), (1, 14), (0, 2))
    host._apply_slice_roi((0, 1), original[:2])
    host.sections.set_position((11, 10, 4))
    host.set_roi_visible(True)
    box = host.view.roi
    wait(app, lambda: box.widget.GetEnabled())
    steps = len(host.edit_history.undo)

    def move(bounds):
        box.representation.PlaceWidget(world_edges(bounds, dataset.shape[-3:], dataset.spacing))
        box.widget.InvokeEvent('InteractionEvent')
        box.flush()

    box.widget.InvokeEvent('StartInteractionEvent')
    move(narrowed)
    assert host.sections.indices == [7, 10, 2]
    move(original)
    box.widget.InvokeEvent('EndInteractionEvent')
    assert host.sections.indices == [11, 10, 4] and len(host.edit_history.undo) == steps

    box.widget.InvokeEvent('StartInteractionEvent')
    move(narrowed)
    box.widget.InvokeEvent('EndInteractionEvent')
    host.undo_action.trigger()
    assert host.sections.indices == [11, 10, 4] and host.sections.display_roi == original
    host.redo_action.trigger()
    assert host.sections.indices == [7, 10, 2] and host.sections.display_roi == narrowed


def test_main_history_interleaves_roi_and_image_edits(host, app):
    intensity, _ = volumes()
    host.set_dataset(intensity)
    first = ((2,9),(3,10),(0,4))
    host._apply_slice_roi((0,1), first[:2])
    host.accept_processed(intensity.volume()+10, intensity, 0, 0, (slice(None),)*3, 'Test')
    derived = host.dataset
    assert derived is not intensity and host.sections.display_roi == first
    host._apply_slice_roi((0,1), ((4,8),(5,9)))
    host.undo_action.trigger()
    assert host.dataset is derived and host.sections.display_roi == first
    host.undo_action.trigger()
    assert host.dataset is intensity and host.sections.display_roi == first
    host.undo_action.trigger()
    assert host.sections.display_roi is None
    host.redo_action.trigger()
    assert host.sections.display_roi == first
    host.redo_action.trigger()
    assert host.dataset is derived and host.sections.display_roi == first
    host._apply_slice_roi((0,1), ((1,7),(1,7)))
    assert not host.redo_action.isEnabled()
    assert not host.errors


def test_flim_save_choices_and_project_reopen_with_moved_sources(host, app, tmp_path, monkeypatch):
    pane, intensity, lifetime = merge_pair(host, app, tmp_path)
    host.set_render_mode('blend')
    bounds=((2,9),(3,10),(0,4))
    host._apply_slice_roi((0,1),bounds[:2])
    project = tmp_path / '完整项目.json'
    choice = scalar_save.FlimSaveDialog(pane)
    assert choice.selection() == 'project'
    choice.deleteLater()

    monkeypatch.setattr(scalar_save.FlimSaveDialog, 'exec_', lambda self: QtWidgets.QDialog.Accepted)
    from weiview.app import save_paths
    monkeypatch.setattr(save_paths, 'choose_save_path', lambda *args: project)
    pane.save_button.click()
    wait(app, lambda: not host.busy)
    assert project.is_file() and not host.errors

    # A source can be moved after saving; the paired project pixels still reopen.
    for ds in (intensity, lifetime):
        source = tmp_path / (ds.name + '.npy')
        source.rename(source.with_suffix('.moved'))
    from weiview.data_io.multiple_open import open_paths
    open_paths(host,[str(project),str(intensity.source)])
    assert not host.busy and '请单独打开' in host.statusBar().currentMessage()
    open_paths(host,[str(project)])
    wait(app, lambda: not host.busy and host.scalar_workspace is not pane and host.scalar_workspace is not None
         and host.scalar_workspace.controller.result is not None and not host.scalar_workspace.controller.running)
    restored = host.scalar_workspace.controller
    np.testing.assert_array_equal(restored.data['intensity'], intensity.volume())
    np.testing.assert_array_equal(restored.data['lifetime'], lifetime.volume())
    assert restored.result['config']['value_unit'] == 'ns' and not host.errors
    assert restored.volume_mode.currentData() == 'composite'
    assert host.view.mode == host.render_combo.currentData() == 'blend'
    assert host.sections.display_roi == bounds and host.view.mapper.GetCropping()


def test_flim_volume_and_json_save_roundtrip(host, app, tmp_path, monkeypatch):
    pane, intensity, lifetime = merge_pair(host, app, tmp_path)
    output = tmp_path/'pair.ome.tif'
    monkeypatch.setattr(scalar_save, 'choose_save_path', lambda *args: output)
    def accept_volume(dialog):
        dialog.options.button(2).setChecked(True)
        return QtWidgets.QDialog.Accepted
    monkeypatch.setattr(scalar_save.FlimSaveDialog, 'exec_', accept_volume)
    pane.save_button.click()
    wait(app, lambda: not host.busy)
    with tifffile.TiffFile(output) as tiff:
        assert len(tiff.series) == 2
        assert tiff.series[0].dtype == np.uint16 and tiff.series[1].dtype == np.float32
        np.testing.assert_array_equal(tiff.series[0].asarray(), intensity.volume())
        np.testing.assert_array_equal(tiff.series[1].asarray(), lifetime.volume())
        assert 'Lifetime (ns)' in tiff.ome_metadata
    from weiview.app import save_paths
    config = tmp_path/'FLIM.json'
    config.write_text('{}', encoding='utf-8')
    monkeypatch.setattr(save_paths, 'choose_save_path', lambda *args: config)
    pane.controller.save_session(suggested=config)
    wait(app, lambda: not pane.controller.running)
    _, settings = load_reference(config)
    assert settings['value_unit'] == 'ns' and not host.errors
    host.load_path(str(config))
    wait(app, lambda: not host.busy and host.scalar_workspace is not pane
         and host.scalar_workspace.controller.result is not None and not host.scalar_workspace.controller.running)
    restored=host.scalar_workspace.controller
    assert restored.result['config']['value_unit']=='ns' and not host.errors
    np.testing.assert_array_equal(restored.data['lifetime'],lifetime.volume())


def test_flim_time_config_reopens_saved_frame_and_preserves_its_own_history(host, app, tmp_path, monkeypatch):
    import json
    from weiview.app import save_paths
    from weiview.library.arena_history import ArenaHistory, arena_preview_image
    from weiview.scalar.scalar_time_import import install_time_pair, load_time_folders

    folders = [tmp_path / name for name in ('Intensity', 'Lifetime')]
    for folder, volume in zip(folders, volumes()):
        folder.mkdir()
        for frame in range(3):
            tifffile.imwrite(folder / f'T{frame:04}.tif', volume.volume() + frame,
                             photometric='minisblack', metadata={'axes': 'ZYX'})
    install_time_pair(host, *load_time_folders(*folders))
    wait(app, lambda: host.scalar_workspace.matches() and not host.lifetime_dialog.running)
    host.set_frame(2)
    pane = host.scalar_workspace
    region = (2, 0, 5, ((3., 3.), (9., 3.), (9., 9.), (3., 9.)))
    assert pane.apply_mask_regions((region,))
    wait(app, lambda: not host.lifetime_dialog.running and pane.matches())
    saved_rgba = host.lifetime_dialog.result['rgba'].copy()
    assert not saved_rgba[:, 5, 5, 3].any()
    pane.enabled.setChecked(False)

    config = tmp_path / 'last-frame.json'
    monkeypatch.setattr(save_paths, 'choose_save_path', lambda *args: config)

    def save_config(dialog):
        dialog.options.button(3).setChecked(True)
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(scalar_save.FlimSaveDialog, 'exec_', save_config)
    pane.save_button.click()
    wait(app, lambda: config.exists() and not host.lifetime_dialog.running)

    host.set_dataset(None)
    host.load_path(str(config))
    wait(app, lambda: not host.busy and host.scalar_workspace is not None and host.lifetime_dialog.result is not None)
    pane = host.scalar_workspace
    assert host.current_frame == pane.frame == 2
    assert not pane.enabled.isChecked() and host.view.scalar_result is None
    assert host.lifetime_dialog.result['config']['excluded_regions'] == (region,)
    np.testing.assert_array_equal(host.lifetime_dialog.result['rgba'], saved_rgba)

    pane.enabled.setChecked(True)
    host.set_frame(1)
    host.arena_session.save_preview()
    entry = next(row for row in ArenaHistory(host.settings).entries if row['path'] == str(config))
    assert entry['display_metadata']['scalar_session'] and not arena_preview_image(entry['preview_png']).isNull()
    host.set_dataset(None)
    host.open_recent_source(entry['path'], dict(entry['display_metadata'], kind=entry['kind']))
    wait(app, lambda: not host.busy and host.scalar_workspace is not None and host.scalar_workspace.matches())
    assert host.current_frame == 1 and host.lifetime_dialog.result['rgba'][1, 5, 5, 3] > 0

    record = json.loads(config.read_text(encoding='utf-8'))
    legacy = tmp_path / 'legacy.json'
    legacy.write_text(json.dumps({key: value for key, value in record.items() if key not in ('frame', 'enabled')}),
                      encoding='utf-8')
    old = host.scalar_workspace
    host.load_path(str(legacy))
    wait(app, lambda: not host.busy and host.scalar_workspace is not old and host.scalar_workspace.matches())
    assert host.current_frame == 0 and not host.errors


@pytest.mark.parametrize('time_series', (False, True))
def test_flim_calibration_reopens_from_project_and_display_config(host, app, tmp_path, monkeypatch, time_series):
    from weiview.app import save_paths
    from weiview.data_io.multiple_open import open_scene_volume
    from weiview.measurements.calibration import CalibrationDialog
    from weiview.scalar.scalar_time_import import install_time_pair, load_time_folders

    if time_series:
        folders = [tmp_path / name for name in ('Intensity', 'Lifetime')]
        for folder, volume in zip(folders, volumes()):
            folder.mkdir()
            for frame in range(2):
                tifffile.imwrite(folder / f'T{frame:04}.tif', volume.volume() + frame,
                                 photometric='minisblack', metadata={'axes': 'ZYX'})
        host.set_dataset(volumes()[0])
        other_id = host._volume_sources[0]['id']
        install_time_pair(host, *load_time_folders(*folders))
        wait(app, lambda: host.scalar_workspace.matches() and not host.lifetime_dialog.running)
    else:
        merge_pair(host, app, tmp_path)
        other_id = host._volume_sources[1]['id']

    def calibrate(dialog):
        for field, spacing in zip(dialog.fields, (.3, .5, 1.5)):
            field.setText(str(spacing))
        dialog.unit.setCurrentText('µm')
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(CalibrationDialog, 'exec_', calibrate)
    host.calibrate()
    wait(app, lambda: not host.busy and host.dataset.spacing == (.3, .5, 1.5) and host.scalar_workspace.matches())
    pane = host.scalar_workspace
    depth = pane.controller.result['config']['depth_range']
    expected = pane.controller.data['lifetime'].copy()
    active_id = next(entry['id'] for entry in host._volume_sources if entry['dataset'] is host.dataset)

    def verify():
        assert host.dataset.spacing == (.3, .5, 1.5) and host.dataset.unit == 'µm'
        assert host.dataset.spatial_provenance['calibration_before']['unit'] == 'px'
        assert host.lifetime_dialog.result['config']['depth_range'] == pytest.approx(depth)
        np.testing.assert_array_equal(host.lifetime_dialog.data['lifetime'], expected)
        if time_series:
            assert host.dataset.n_frames == 2
            np.testing.assert_array_equal(host.lifetime_dialog.data['time_series']['values'][1], expected + 1)
        assert not host.errors

    project = tmp_path / 'calibrated.weiview'
    host.save_to(project)
    wait(app, lambda: not host.busy and project.exists())
    open_scene_volume(host, other_id)
    wait(app, lambda: not host.busy and host.scalar_workspace is None)
    open_scene_volume(host, active_id)
    wait(app, lambda: not host.busy and host.scalar_workspace is not None and host.scalar_workspace.matches())
    verify()
    host.load_session(str(project))
    wait(app, lambda: not host.busy and host.scalar_workspace.matches())
    verify()

    config = tmp_path / 'calibrated.json'
    monkeypatch.setattr(save_paths, 'choose_save_path', lambda *args: config)
    def save_config(dialog):
        dialog.options.button(3).setChecked(True)
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(scalar_save.FlimSaveDialog, 'exec_', save_config)
    controller = host.lifetime_dialog
    host.scalar_workspace.save_button.click()
    wait(app, lambda: not controller.running and config.exists())
    host.load_path(str(config))
    wait(app, lambda: not host.busy and host.lifetime_dialog is not controller and host.scalar_workspace.matches())
    verify()


def test_converter_reopens_its_queue_and_completed_result(host, app, tmp_path):
    source, _ = volumes()
    path = tmp_path / 'input.npy'
    save_dataset(path, source)
    output = tmp_path / 'converted'
    host.open_converter()
    dialog = host.converter_dialog
    dialog.cache_parent = tmp_path / 'cache'
    dialog.add_paths([path])
    dialog.entries[0]['series'].setText('1')
    dialog.output.setText(str(output))
    dialog.format.setCurrentIndex(dialog.format.findData('npz'))

    assert dialog.close()
    host.open_converter()
    assert host.converter_dialog is dialog and dialog.isVisible()
    assert dialog.entries[0]['path'] == str(path)
    assert dialog.entries[0]['series'].text() == '1'
    assert dialog.output.text() == str(output) and dialog.format.currentData() == 'npz'
    dialog.run_button.click()
    wait(app, lambda: not host.busy and not dialog.running)
    assert len(dialog.records) == 1 and dialog.records[0]['status'] == 'ok'
    dialog.results.selectRow(0)
    dialog.reject()
    host.open_converter()
    assert host.converter_dialog is dialog and dialog.open_result_button.isEnabled()
    dialog.open_result_button.click()
    wait(app, lambda: not host.busy and host.dataset is not None)
    np.testing.assert_array_equal(host.dataset.data, source.data)
    assert not host.errors


def test_converter_waits_stops_and_continues_after_a_failed_input(host,app,tmp_path):
    from types import SimpleNamespace
    from weiview.data_io.format_dialog import ConverterDialog
    from weiview.data_io.data import VolumeDataset, load_dataset

    ds=VolumeDataset(np.arange(2*2*4*6*9,dtype=np.uint16).reshape(2,2,4,6,9),
                     spacing=(.3,.4,1.5),unit='µm',channel_names=['I','V'])
    good=tmp_path/'valid.npz';save_dataset(good,ds)
    bad=tmp_path/'damaged.npz';bad.write_bytes(b'invalid archive')
    dialog=ConverterDialog(host,cache_parent=tmp_path/'cache')
    host.converter_dialog=dialog
    try:
        assert not dialog.run_button.isEnabled() and not dialog.retry_button.isEnabled()
        dialog.add_paths([bad,good]);dialog.output.setText(str(tmp_path/'output'))
        dialog.format.setCurrentIndex(dialog.format.findData('npz'))
        host.lifetime_dialog=SimpleNamespace(running=True)
        dialog.run_button.click()
        assert dialog.running and dialog.entries[0]['status']=='pending' and dialog._active is None
        dialog.cancel_button.click()
        wait(app,lambda:not dialog.running)
        assert dialog.run_button.isEnabled() and all(e['status']=='pending' for e in dialog.entries)
        dialog.run_button.click()
        assert dialog.running and not host.busy
        host.lifetime_dialog=None
        wait(app,lambda:not dialog.running and not host.busy)
        assert [entry['status'] for entry in dialog.entries]==['failed','ok']
        assert dialog.tabs.currentWidget() is dialog.results_scroll
        assert dialog.retry_button.isEnabled() and not dialog.open_result_button.isEnabled()
        dialog.results.selectRow(1)
        assert dialog.open_result_button.isEnabled()
        restored=load_dataset(dialog.records[1]['output_path'])
        np.testing.assert_array_equal(restored.data,ds.data)
        assert restored.spacing==ds.spacing and restored.unit==ds.unit and restored.data.dtype==np.uint16
        assert not host.errors
    finally:
        host.lifetime_dialog=None
        if dialog.running:dialog.cancel_job();wait(app,lambda:not dialog.running)
        host.converter_dialog=None
        dialog.close();dialog.deleteLater()


def test_converter_keeps_published_result_when_stopped_before_next_input(host,app,tmp_path,monkeypatch):
    from pathlib import Path
    from threading import Event
    from weiview.data_io import format_conversion
    from weiview.data_io.format_dialog import ConverterDialog

    source,_=volumes()
    inputs=[tmp_path/'first.npz',tmp_path/'second.npz']
    for path in inputs:save_dataset(path,source)
    dialog=ConverterDialog(host,cache_parent=tmp_path/'cache')
    host.converter_dialog=dialog
    published,release=Event(),Event()
    convert=format_conversion.convert_file

    def hold_after_conversion(*args,**kwargs):
        record=convert(*args,**kwargs)
        if record['status']=='ok':
            published.set()
            if not release.wait(10):raise RuntimeError('Conversion was not released')
        return record

    monkeypatch.setattr(format_conversion,'convert_file',hold_after_conversion)
    try:
        dialog.add_paths(inputs)
        dialog.format.setCurrentIndex(dialog.format.findData('npy'))
        dialog.openRequested.connect(host.load_path)
        dialog.run_button.click()
        wait(app,published.is_set)
        dialog.cancel_button.click()
        release.set()
        wait(app,lambda:not dialog.running and not host.busy)
        assert [entry['status'] for entry in dialog.entries]==['ok','pending']
        assert dialog.open_result_button.isEnabled() and dialog.run_button.isEnabled()
        path=Path(dialog.records[0]['output_path'])
        assert path==tmp_path/'first.npy' and path.with_suffix('.npy.json').is_file()
        dialog.open_result_button.click();wait(app,lambda:not host.busy and host.dataset is not None)
        np.testing.assert_array_equal(host.dataset.data,source.data)
        assert not host.errors
    finally:
        release.set()
        if dialog.running:dialog.cancel_job();wait(app,lambda:not dialog.running)
        host.converter_dialog=None
        dialog.close();dialog.deleteLater()


def test_conversion_keeps_existing_names_and_roundtrips_calibration(tmp_path):
    from pathlib import Path
    from weiview.data_io.data import VolumeDataset, load_dataset
    from weiview.data_io.format_conversion import convert_file

    provenance={'calibration_before':{'spacing_xyz':[1,1,1],'unit':'px'},'calibrated_axes':['X','Y','Z']}
    source=VolumeDataset(np.arange(48,dtype=np.uint16).reshape(2,1,2,3,4),
                         spacing=(.5,.6,1.2),unit='µm',channel_names=['信号'],
                         frame_times=(0,2.5),spatial_provenance=provenance)
    input_path=tmp_path/'same.npz';save_dataset(input_path,source)
    existing=tmp_path/'same.npy';existing.write_bytes(b'previous data')
    orphan=tmp_path/'same-converted.npy.json';orphan.write_text('previous metadata',encoding='utf-8')
    result=convert_file(input_path,0,tmp_path,tmp_path/'work',output_layout='flat',output_format='npy')
    assert result['status']=='ok'
    output=Path(result['output_path']);assert output.name=='same-converted-2.npy'
    restored=load_dataset(output)
    np.testing.assert_array_equal(restored.data,source.data)
    assert restored.spacing==source.spacing and restored.frame_times==(0,2.5)
    assert restored.spatial_provenance==provenance and result['dataset_meta']['spatial_provenance']==provenance
    assert existing.read_bytes()==b'previous data' and orphan.read_text(encoding='utf-8')=='previous metadata'


@pytest.mark.parametrize('outcome',['failed','cancelled','collision'])
def test_conversion_does_not_publish_partial_or_conflicting_output(tmp_path,monkeypatch,outcome):
    from pathlib import Path
    from threading import Event
    from weiview.data_io import data
    from weiview.data_io.format_conversion import convert_file

    source,_=volumes()
    input_path=tmp_path/'source.npz';save_dataset(input_path,source)
    original=input_path.read_bytes()
    final=tmp_path/'source.npy'
    stopped=Event()

    def write_output(path,dataset):
        if outcome=='collision':final.write_bytes(b'other writer')
        save_dataset(path,dataset)
        if outcome=='failed':raise OSError('write interrupted')
        if outcome=='cancelled':stopped.set()

    monkeypatch.setattr(data,'save_dataset',write_output)
    record=convert_file(input_path,0,tmp_path,tmp_path/'work',output_layout='flat',output_format='npy',cancel=stopped.is_set)
    assert record['status']==('failed' if outcome=='collision' else outcome) and not record['output_path']
    assert Path(record['manifest_path']).is_file()
    assert not final.with_suffix('.npy.json').exists()
    if outcome=='collision':assert final.read_bytes()==b'other writer'
    else:assert not final.exists()
    assert input_path.read_bytes()==original


def test_complete_export_uses_active_filter_and_keeps_calibration(host,app,tmp_path,monkeypatch):
    from weiview.data_io.data import VolumeDataset, load_dataset

    ds=VolumeDataset(volumes()[0].data.astype(np.uint16),spacing=(.3,.4,1.5),unit='µm')
    host.set_dataset(ds)
    def choose_npy(dialog):
        selected=next(name for name in dialog.nameFilters() if '*.npy' in name)
        dialog.selectNameFilter(selected);dialog.filterSelected.emit(selected)
        dialog.selectFile(str(tmp_path/'完整体'))
        return QtWidgets.QDialog.Accepted
    monkeypatch.setattr(QtWidgets.QFileDialog,'exec_',choose_npy)
    host.export_data()
    wait(app,lambda:not host.busy)
    path=tmp_path/'完整体.npy'
    restored=load_dataset(path)
    assert path.with_suffix('.npy.json').is_file()
    np.testing.assert_array_equal(restored.data,ds.data)
    assert restored.spacing==ds.spacing and restored.unit==ds.unit and restored.data.dtype==np.uint16
    assert host.settings.value('last_save_directory')==str(tmp_path)
    assert str(path) in host.statusBar().currentMessage() and not host.errors


def test_animation_collapses_empty_keyframe_table_and_reopens_it_on_undo(host, app):
    host.set_dataset(volumes()[0])
    host.show()
    host.animation_dialog()
    editor = host.animation_editor
    editor.resize(650, 550)
    app.processEvents()
    assert editor.table.isHidden()
    empty_viewport_height = editor.options_scroll.viewport().height()

    editor.edit_buttons[0].click()
    app.processEvents()
    assert editor.table.isVisible() and editor.table.rowCount() == 1
    assert editor.options_scroll.viewport().height() < empty_viewport_height
    assert editor.delete_button.isEnabled()
    editor.delete_button.click()
    app.processEvents()
    assert editor.table.isHidden() and editor.table.rowCount() == 0
    assert editor.options_scroll.viewport().height() == empty_viewport_height

    editor.undo_delete_button.click()
    app.processEvents()
    assert editor.table.isVisible() and editor.table.rowCount() == 1
    editor.close()


def test_preview_canvas_drag_pauses_and_keeps_adjusted_camera(host, app):
    host.resize(1200, 900)
    host.show()
    host.set_dataset(volumes()[0])
    host.set_view('3d')
    app.processEvents()
    host.animation_dialog()
    editor = host.animation_editor
    editor.toggle_preview()
    preview = editor.preview_session
    widget = host.view.vtk_widget
    start = QtCore.QPointF(widget.width()/2, widget.height()/2)
    end = start + QtCore.QPointF(80, 38)
    button = QtCore.Qt.LeftButton
    QtWidgets.QApplication.sendEvent(widget, QtGui.QMouseEvent(QtCore.QEvent.MouseButtonPress, start, button, button, QtCore.Qt.NoModifier))
    assert preview.state == 'paused' and host.view.interactor.GetEnabled()
    before = host.view.camera_state()['position']
    QtWidgets.QApplication.sendEvent(widget, QtGui.QMouseEvent(QtCore.QEvent.MouseMove, end, QtCore.Qt.NoButton, button, QtCore.Qt.NoModifier))
    QtWidgets.QApplication.sendEvent(widget, QtGui.QMouseEvent(QtCore.QEvent.MouseButtonRelease, end, button, QtCore.Qt.NoButton, QtCore.Qt.NoModifier))
    after = host.view.camera_state()['position']
    assert after != before
    editor.preview_keep.click()
    assert editor.preview_session is None and not host.busy
    assert host.view.camera_state()['position'] == after
    editor.record()
    assert host.keyframes[0]['position'] == after


def test_read_exported_animation_frame_selects_109_and_checks_size(tmp_path):
    import shutil
    if shutil.which('ffmpeg') is None:
        pytest.skip('FFmpeg is required for MP4 encoding')
    from weiview.animation.animation_core import FrameWriter, read_exported_frame

    writer = FrameWriter(tmp_path / 'test.mp4', 24, 16, 110, 24, high_fidelity_color=True)
    try:
        for frame in range(1, 111):
            color = (205, 29, 55) if frame == 109 else (22, 55, 208)
            writer.write(np.broadcast_to(np.uint8(color), (16, 24, 3)))
        writer.finish()
        result = read_exported_frame(writer.stage, 109, (24, 16))
        np.testing.assert_allclose(result.mean(axis=(0, 1)), (205, 29, 55), atol=3)
        with pytest.raises(ValueError, match='没有第 111 帧'):
            read_exported_frame(writer.stage, 111, (24, 16))
        with pytest.raises(ValueError, match='视频尺寸'):
            read_exported_frame(writer.stage, 109, (16, 24))
    finally:
        writer.abort()


def test_rgb_lossless_preserves_rendered_pixels_in_sample_and_movie(tmp_path):
    import json
    import shutil
    import subprocess
    from weiview.animation.animation_core import FrameWriter, encoded_frame_sample, read_exported_frame
    from weiview.animation.animation_sample import frame_difference

    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg or b'libx264rgb' not in subprocess.check_output(
            [ffmpeg, '-hide_banner', '-encoders'], creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)):
        pytest.skip('FFmpeg with libx264rgb is required for lossless RGB')
    rgb = np.random.default_rng(109).integers(0, 256, size=(136, 178, 3), dtype=np.uint8)
    rgb[0, 0] = (255, 0, 3)
    sample = encoded_frame_sample(rgb, '.mp4', 24, lossless_rgb=True)
    assert frame_difference(rgb, sample) == (0., 0)
    path = tmp_path / 'rgb.mp4'
    writer = FrameWriter(path, 178, 136, 3, 24, lossless_rgb=True)
    try:
        writer.write(np.zeros_like(rgb))
        writer.write(rgb)
        writer.write(255 - rgb)
        writer.finish()
        writer.commit({})
    finally:
        writer.abort()
    np.testing.assert_array_equal(read_exported_frame(path, 2, (178, 136)), rgb)
    assert json.loads(path.with_suffix('.mp4.json').read_text(encoding='utf-8'))['video_pixel_format'] == 'gbrp'
    changed = rgb.copy()
    changed[0, 0, 0] = 0
    assert frame_difference(rgb, changed) == (255 / rgb.size, 255)


def test_video_color_options_stay_with_mp4(host, app):
    host.set_dataset(volumes()[0])
    host.show()
    host.animation_dialog()
    editor = host.animation_editor
    editor.format.setCurrentIndex(editor.format.findData('.mp4'))
    assert editor.video_color.isVisible() and editor.video_color.currentData() == 'compatible'
    for name in ('fidelity', 'rgb', 'compatible'):
        editor.video_color.setCurrentIndex(editor.video_color.findData(name))
        assert editor.settings()['lossless_rgb'] == (name == 'rgb')
        assert editor.settings()['high_fidelity_color'] == (name == 'fidelity')
    editor.video_color.setCurrentIndex(editor.video_color.findData('rgb'))
    editor.format.setCurrentIndex(editor.format.findData('.png'))
    assert not editor.video_color.isVisible() and not editor.color_label.isVisible()
    assert not editor.settings()['lossless_rgb'] and not editor.settings()['high_fidelity_color']
    editor.close()


def test_paused_animation_exports_the_sampled_frame_and_keeps_the_preview_on_cancel(host, app, tmp_path, monkeypatch):
    from PIL import Image
    from weiview.animation import animation, animation_sample
    from weiview.app import save_paths

    host.set_dataset(volumes()[0])
    host.resize(1100, 780)
    host.show()
    host.show_slice_plane('XZ')
    app.processEvents()
    original_camera = host.view.camera_state()
    host.animation_dialog()
    editor = host.animation_editor
    editor.count.setValue(110)
    editor.width_px.setValue(96)
    editor.height_px.setValue(72)
    editor.format.setCurrentIndex(editor.format.findData('.gif'))
    editor.seek_preview(108)
    session = editor.preview_session
    try:
        assert session.state == 'paused' and editor.export_button.isEnabled()

        camera = host.view.camera_state()
        camera['position'] = [camera['position'][0] + 2, *camera['position'][1:]]
        host.view.restore_camera(camera)
        adjusted = host.view.camera_state()
        cameras = []
        samples = []

        def capture(view, width, height, transparent):
            cameras.append(view.camera_state())
            return np.full((height, width, 3), len(cameras), dtype=np.uint8)

        class Sample:
            def __init__(self, parent, frame, *_):
                samples.append(frame)

            def open(self):
                pass

        monkeypatch.setattr(animation, 'capture_view', capture)
        monkeypatch.setattr(animation_sample, 'AnimationExportSample', Sample)
        editor.sample_button.click()
        assert samples == [109] and host.view.camera_state() == adjusted
        assert cameras[0]['position'] != adjusted['position']

        chosen = []

        def cancel(*_):
            chosen.append(session.index)
            assert editor.preview_session is session and host.view.camera_state() == adjusted
            return None

        monkeypatch.setattr(save_paths, 'choose_save_path', cancel)
        editor.export_button.click()
        assert chosen == [108] and editor.preview_session is session and session.state == 'paused'
        assert host.view.camera_state() == adjusted and editor.export_button.isEnabled()

        stale = tmp_path / 'changed.gif'

        def change_colorbar(*_):
            host.colorbar_toggle.setChecked(not host.colorbar_toggle.isChecked())
            return stale

        monkeypatch.setattr(save_paths, 'choose_save_path', change_colorbar)
        editor.export_button.click()
        assert not stale.exists() and editor.preview_session is session and host.animation_export is None
        assert '请重新导出' in editor.preview_status.text()
        assert not host.errors
        host.colorbar_toggle.setChecked(not host.colorbar_toggle.isChecked())

        output = tmp_path / 'from-preview.gif'
        monkeypatch.setattr(save_paths, 'choose_save_path', lambda *_: output)
        editor.export_button.click()
        wait(app, lambda: not host.busy and host.animation_export is None)
        with Image.open(output) as movie:
            assert movie.n_frames == 110 and movie.size == (96, 72)
        assert cameras[0] == cameras[109]
        assert host.pages.currentWidget() is host.sections and host.sections.visible_planes() == ('XZ',)
        assert host.view.camera_state() == original_camera and not host.errors
    finally:
        if editor.preview_session is session:
            editor.stop_preview()


def test_flim_animation_keeps_keyframe_display_and_restores_slice_workspace(host, app, tmp_path):
    from weiview.scalar.scalar_time_import import install_time_pair, load_time_folders

    intensity,lifetime=volumes()
    folders=[tmp_path/name for name in ('Intensity','Lifetime')]
    for folder,dataset in zip(folders,(intensity,lifetime)):
        folder.mkdir()
        for frame in range(2):
            tifffile.imwrite(folder/f'T{frame:04d}.tiff',dataset.volume()[frame])
    install_time_pair(host,*load_time_folders(*folders))
    wait(app,lambda:host.scalar_workspace.matches() and not host.lifetime_dialog.running)
    base_opacity=host.channels[0]['opacity']
    host.set_render_mode('blend')
    host.apply_volume_transfer(0,'blend',dict(shape='peak',low=0,high=255,peak=128,opacity=.4))
    host.show_slice_plane('XZ')
    host.sections.set_position((7,8,0))
    host.animation_dialog()
    editor=host.animation_editor
    editor.record()
    host.set_frame(1)
    assert host.channels[0]['opacity']==base_opacity
    assert host.lifetime_dialog.result['config']['opacity']==.4
    host.gamma.setValue(2)
    host.apply_display()
    editor.record()
    assert len(host.keyframes)==2 and host.keyframes[1]['channels'][0]['gamma']==2

    host.set_frame(0)
    host.gamma.setValue(1)
    host.apply_display()
    host.slice_roi_button.setChecked(True)
    assert host.sections.roi_drawing
    camera=host.view.camera_state()
    editor.mode.setCurrentIndex(editor.mode.findData('keyframes'))
    try:
        editor.seek_preview(editor.count.value()-1)
        assert host.current_frame==1 and host.lifetime_dialog.result['config']['gamma']==2
        assert host.lifetime_dialog.parameters()['gamma']==2
    finally:editor.stop_preview()
    assert host.current_frame==0 and host.lifetime_dialog.result['config']['gamma']==1
    assert host.view.camera_state()==camera and host.sections.roi_drawing
    assert host.sections.indices==[7,8,0]

    host.stats_button.click()
    host.surpass_button.click()
    assert host.pages.currentWidget() is host.sections and host.sections.visible_planes()==('XZ',)
    assert not host.errors


def test_channel_edits_remap_flim_and_undo_a_removed_pair(host, app, monkeypatch):
    from weiview.channels.channel_dialog import DeleteChannelsDialog
    from weiview.data_io.data import VolumeDataset

    intensity,lifetime=volumes()
    dataset=VolumeDataset(np.concatenate((intensity.data+10,intensity.data,intensity.data-10),axis=1),
                          channel_names=['Before','Signal','After'])
    host.set_dataset(dataset,initial_channel=1)
    host.open_lifetime()
    pane=host.scalar_workspace
    pane.controller.set_pair(dict(intensity=dataset.volume(0,1),lifetime=lifetime.volume(),
        spacing=dataset.spacing,unit=dataset.unit,intensity_source='Intensity',lifetime_source='Lifetime'))
    pane.controller.apply_display()
    wait(app,lambda:pane.matches() and not pane.controller.running)
    host.show_slice_plane('XZ')
    removed=0

    def accept(dialog):
        dialog.channels.item(removed).setCheckState(QtCore.Qt.Checked)
        assert dialog.flim_notice.isHidden() is (removed!=1)
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(DeleteChannelsDialog,'exec_',accept)
    host.delete_channels_action.trigger()
    wait(app,lambda:not host.busy and host.dataset.n_channels==2)
    assert not host.errors
    assert pane.matches() and pane.channel==pane.controller.reference_channel==0
    assert pane.controller.reference is host.dataset and 'C 1' in pane.scope.text()
    np.testing.assert_array_equal(pane.controller.data['intensity'],dataset.volume(0,1))
    host.undo_action.trigger()
    assert host.dataset is dataset and pane.matches() and pane.channel==1

    region=(0,0,1,((2.,2.),(6.,2.),(6.,6.),(2.,6.)))
    assert pane.apply_mask_regions((region,))
    wait(app,lambda:not pane.controller.running)
    removed=1
    host.delete_channels_action.trigger()
    wait(app,lambda:not host.busy and host.dataset.n_channels==2)
    assert pane.binding_record() is None and not pane.matches()
    assert host.view.scalar_result is None and '解除 FLIM 配对' in host.statusBar().currentMessage()
    host.undo_action.trigger()
    assert host.dataset is dataset and pane.matches() and pane.channel==1
    assert pane.controller.result['config']['excluded_regions']==(region,)
    np.testing.assert_array_equal(pane.controller.data['lifetime'],lifetime.volume())
    assert host.pages.currentWidget() is host.sections and host.sections.visible_planes()==('XZ',)
    host.redo_action.trigger()
    assert host.dataset.channel_names==['Before','After'] and pane.binding_record() is None
    host.undo_action.trigger()
    host.undo_action.trigger()
    wait(app,lambda:not pane.controller.running)
    assert pane.controller.excluded_regions==()
    assert not host.errors


def test_save_displayed_flim_section_as_tiff(host, app, tmp_path, monkeypatch):
    import json

    pane, _, _ = merge_pair(host, app, tmp_path)
    host.resize(1200, 900)
    host.show()
    host.set_view('slice')
    app.processEvents()
    from weiview.app import save_paths
    from weiview.app.snapshot import SnapshotDialog
    path = tmp_path / 'FLIM slice.tif'
    monkeypatch.setattr(save_paths, 'choose_save_path', lambda *args: path)
    external=[]
    monkeypatch.setattr(QtGui.QDesktopServices,'openUrl',lambda url:external.append(url) or True)
    host.settings.setValue('snapshot/preferences',json.dumps({'auto_open':True}))

    def accept_snapshot(dialog):
        assert dialog.format.currentData() == 'tiff' and not dialog.format.isEnabled()
        assert not dialog.auto_open.isChecked()
        dialog.auto_open.setChecked(True)
        return QtWidgets.QDialog.Accepted

    def accept_image(dialog):
        dialog.options.button(1).setChecked(True)
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(SnapshotDialog, 'exec_', accept_snapshot)
    monkeypatch.setattr(scalar_save.FlimSaveDialog, 'exec_', accept_image)
    pane.save_button.click()
    pixels = tifffile.imread(path)
    assert pixels.dtype == np.uint8 and pixels.shape[2] == 3
    metadata = json.loads(path.with_suffix('.tif.json').read_text(encoding='utf-8'))
    assert metadata['export']['format'] == 'tiff' and not metadata['colorbar_visible']
    assert metadata['flim']['xy_step'] == 1
    assert metadata['flim']['settings']['palette'] == pane.controller.result['config']['palette']
    assert metadata['flim']['value_source'] == pane.controller.data['lifetime_source']
    assert not external and not host.errors
    assert not json.loads(host.settings.value('snapshot/preferences'))['auto_open']


def test_locating_measurement_respects_roi_and_pauses_at_recorded_frame(host):
    from weiview.app.edit_history import RoiState
    from weiview.data_io.data import VolumeDataset
    from weiview.measurements.measurement_core import make_measurement

    source,_=volumes()
    ds=VolumeDataset(np.repeat(source.data,3,axis=0),spacing=(0.3,0.8,2),unit='µm')
    host.set_dataset(ds)
    host.measurement_records=[make_measurement(id=1,plane='XZ',frame=2,channels=[0],slice_index=6,
        points_uv=[(2,1),(8,3)],shape=ds.shape,spacing=ds.spacing,unit=ds.unit)]
    host.refresh_measurements()
    state=RoiState(((0,5),(0,3),(0,4)),True,False,False,False)
    host.restore_roi(state)
    host.set_frame(1)

    host.locate_measurement(1)
    assert host.current_frame==1 and host.roi_state()==state
    assert 'ROI' in host.statusBar().currentMessage()

    host.clear_roi()
    host.play.click()
    assert host.play_timer.isActive()
    host.locate_measurement(1)
    assert not host.play_timer.isActive()
    assert host.current_frame==host.time_slider.value()==host.sections.t==2
    assert host.sections.indices==[5,6,2] and host.sections.visible_planes()==('XY','XZ','YZ')


def test_measurement_sort_keeps_the_draft_and_exports_only_selected_rows(host, app, tmp_path, monkeypatch):
    import csv
    from weiview.app import save_paths
    from weiview.measurements.measurement_core import make_measurement

    dataset, _ = volumes()
    host.set_dataset(dataset)
    host.measurement_records = [
        make_measurement(id=i, plane='XY', frame=0, channels=[0], slice_index=1,
                         points_uv=[(0, 1), (i, 1)], shape=dataset.shape,
                         spacing=dataset.spacing, unit=dataset.unit)
        for i in (1, 2, 3)
    ]
    host.open_measurements()
    dialog = host.measurement_dialog
    dialog.table.selectRow(1)
    dialog.nameEdit.setText('未提交名称')
    dialog.proxy.sort(5, QtCore.Qt.DescendingOrder)
    assert dialog.selected_ids() == [2]
    assert dialog.nameEdit.text() == '未提交名称'

    selection = dialog.table.selectionModel()
    selection.select(dialog.proxy.index(2, 0),
                     QtCore.QItemSelectionModel.Select | QtCore.QItemSelectionModel.Rows)
    output = tmp_path / '测量.csv'
    monkeypatch.setattr(save_paths, 'choose_save_path', lambda *args: output)
    dialog.export_selected_button.click()
    wait(app, lambda: not host.busy and output.exists())
    with output.open(encoding='utf-8-sig', newline='') as stream:
        exported = list(csv.DictReader(stream))
    assert [row['id'] for row in exported] == ['2', '1']
    assert exported[0]['name'] == '距离 2'
    previous = output.read_bytes()

    def choose_after_records_changed(*args):
        host.rename_measurement(2, '新名称')
        return output
    monkeypatch.setattr(save_paths, 'choose_save_path', choose_after_records_changed)
    dialog.export_selected_button.click()
    assert not host.busy and output.read_bytes() == previous
    assert '已改变' in host.statusBar().currentMessage()


def test_calibration_keeps_the_previous_flim_view_on_failure_and_rescales_it_on_success(host, app, monkeypatch):
    from weiview.app.snapshot import captured_spatial_metadata, snapshot_scale_context, snapshot_scale_regions
    from weiview.measurements.calibration import CalibrationDialog
    from weiview.scalar.lifetime_dialog import LifetimeDialog

    intensity, lifetime = volumes()
    for ds in (intensity, lifetime):
        ds.spacing, ds.unit = (.4, .6, 1.2), 'µm'
        ds.spatial_provenance = {'calibrated_axes': ['X', 'Y']}
    host.set_dataset(intensity)
    host._volume_sources = [source_entry(intensity), source_entry(lifetime)]
    ids = [entry['id'] for entry in host._volume_sources]
    host.open_lifetime()
    pane = host.scalar_workspace
    pane.sources_panel.merge.click()
    wait(app, lambda: not host.busy and pane.matches())
    host.show_slice_plane('XY')
    host._apply_slice_roi((0, 1), ((2, 12), (3, 10)))
    host.sections.set_position((6, 7, 2))
    host.resize(1080, 720)
    host.show()
    QtTest.QTest.qWait(35)
    canvas = host.sections.canvases['XY']
    canvas.zoom_at(canvas.viewport().rect().center() + QtCore.QPoint(18, 10), 1.6)
    view, roi, previous = canvas.viewport_state(), host.roi_state(), pane.controller.result

    def configure(dialog):
        dialog.unit.setCurrentText('nm')
        dialog.convert()
        dialog.accept()
        return dialog.result()

    def fail(data, config, **kwargs):
        raise RuntimeError('Calibration FLIM display failed')

    monkeypatch.setattr(CalibrationDialog, 'exec_', configure)
    with monkeypatch.context() as failure:
        failure.setattr(LifetimeDialog, 'calculate', staticmethod(fail))
        host.calibrate()
        wait(app, lambda: not host.busy and not (host.lifetime_dialog and host.lifetime_dialog.running))
    assert host.dataset is intensity and host.scalar_workspace is pane and pane.controller.result is previous
    assert canvas.viewport_state() == view and host.roi_state() == roi
    assert host.sections.indices == [6, 7, 2] and 'Calibration FLIM display failed' in host.errors.pop()

    host.calibrate()
    wait(app, lambda: not host.busy and host.dataset is not intensity and host.scalar_workspace.matches())
    QtTest.QTest.qWait(35)
    calibrated = host.dataset
    assert calibrated.data is intensity.data and calibrated.spacing == (400., 600., 1200.) and calibrated.unit == 'nm'
    assert calibrated.spatial_provenance['calibrated_axes'] == ['X', 'Y']
    assert host.sections.visible_planes() == ('XY',) and host.sections.indices == [6, 7, 2]
    assert host.roi_state() == roi and [entry['id'] for entry in host._volume_sources] == ids
    assert host._volume_sources[0]['dataset'] is calibrated and host._volume_sources[1]['dataset'] is lifetime
    assert canvas.viewport_state()['scale'] == pytest.approx(view['scale'] / 1000)
    # Qt rounds scroll positions both when centering and when the viewport resizes.
    assert canvas.viewport_state()['center'] == pytest.approx([x * 1000 for x in view['center']], abs=2100/view['scale'])
    assert 'Z 第 3 层' in host.sections.labels['XY'].text()
    unit, planes, _ = snapshot_scale_context(host, True)
    size = host.sections.width(), host.sections.height()
    (_, units_per_pixel, _, _), = snapshot_scale_regions(host, *size, planes, size)
    assert unit == 'nm' and units_per_pixel == pytest.approx(1000 / view['scale'])
    metadata = captured_spatial_metadata(calibrated, roi, handles_visible=False)
    assert metadata['calibration_before']['spacing_xyz'] == [.4, .6, 1.2]
    assert metadata['calibration_after']['spacing_xyz'] == [400., 600., 1200.]
    np.testing.assert_array_equal(host.lifetime_dialog.data['lifetime'], lifetime.volume())
    assert not host.errors


def test_roi_exports_keep_calibration_and_scale_bar(host, app, tmp_path, monkeypatch):
    import json
    from weiview.app import save_paths
    from weiview.app.snapshot import SnapshotDialog
    from weiview.data_io.data import load_dataset
    from weiview.measurements.calibration import CalibrationDialog

    _, intensity, lifetime = merge_pair(host, app, tmp_path)
    host.resize(1200,900)
    host.show()
    host.view_roi_button.click()
    assert host.view.roi.requested_visible and host.roi_action.isChecked()
    bounds=((2,12),(3,10),(1,3))
    host._roi_from_box(bounds)
    host._roi_edits_changed()

    def calibrate(dialog):
        dialog.values=(.3,.5,1.5)
        dialog.unit.setCurrentText('µm')
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(CalibrationDialog,'exec_',calibrate)
    host.calibrate()
    wait(app,lambda:not host.busy and host.dataset.spacing==(.3,.5,1.5) and host.scalar_workspace.matches())
    assert tuple(host.roi_bounds())==bounds and host.view_roi_button.isChecked()
    np.testing.assert_array_equal(host.scalar_workspace.controller.data['lifetime'],lifetime.volume())
    host.view_roi_button.click()

    output=tmp_path/'ROI.ome.tif'
    monkeypatch.setattr(save_paths,'choose_save_path',lambda *args:output)
    host.export_data(roi_only=True)
    wait(app,lambda:not host.busy)
    restored=load_dataset(output)
    assert restored.spacing==(.3,.5,1.5) and restored.unit=='µm'
    assert restored.spatial_provenance['calibration_before']['unit']=='px'
    assert restored.spatial_provenance['roi']['bounds_xyz_inclusive']==[list(pair) for pair in bounds]
    np.testing.assert_array_equal(restored.volume(),intensity.volume()[1:4,3:11,2:13])

    output=tmp_path/'scaled-slice.tif'
    host.set_view('slice')
    host._apply_slice_roi((0,1),bounds[:2])
    app.processEvents()

    def accept_snapshot(dialog):
        assert dialog.scale_bar.isChecked()
        confirm = dialog.buttons.button(QtWidgets.QDialogButtonBox.Ok)
        dialog.size_mode.setCurrentIndex(dialog.size_mode.findData('fixed'))
        dialog.width_px.setValue(1)
        dialog.height_px.setValue(1)
        assert confirm.isEnabled() and not dialog.scale_preview
        dialog.scale_length.setText('2')
        assert not confirm.isEnabled() and '太小' in dialog.scale_summary.text()
        dialog.size_mode.setCurrentIndex(dialog.size_mode.findData('window'))
        dialog.scale_length.setText('10000')
        assert not confirm.isEnabled() and '超出' in dialog.scale_summary.text()
        dialog.scale_length.setText('2')
        assert confirm.isEnabled() and '2 µm' in dialog.scale_summary.text()
        expected_span.append(dialog.scale_preview[0]['length_px'])
        dialog.auto_open.setChecked(False)
        return QtWidgets.QDialog.Accepted

    expected_span = []
    monkeypatch.setattr(SnapshotDialog,'exec_',accept_snapshot)
    host.export_snapshot(tiff_only=True)
    metadata=json.loads(output.with_suffix('.tif.json').read_text(encoding='utf-8'))
    assert metadata['calibration_before']['spacing_xyz']==[1,1,1]
    assert metadata['calibration_after']['spacing_xyz']==[.3,.5,1.5]
    assert metadata['roi']['display_crop']
    bar,=metadata['scale_bars']
    assert (bar['value'],bar['unit'],bar['reference'])==(2.,'µm','slice')
    assert bar['length_px'] == expected_span[0]
    pixel_size = bar['units_per_output_pixel']
    assert abs(bar['length_px'] * pixel_size - bar['value']) <= pixel_size / 2 + math.ulp(bar['value'])
    assert not host.errors


def test_roi_volume_export_checks_selected_bounds_after_file_picker(host, app, tmp_path, monkeypatch):
    from weiview.app import save_paths
    from weiview.data_io.data import load_dataset

    original, _ = volumes()
    host.set_dataset(original)
    host.show_slice_plane('XY')
    host.resize(1000, 700)
    host.show()
    app.processEvents()
    host._apply_slice_roi((0, 1), ((2, 14), (3, 12)))
    output = tmp_path / 'selected.ome.tif'
    selection = ((3, 13), (4, 11))

    def change_selection(*args):
        host._apply_slice_roi((0, 1), selection)
        return output

    monkeypatch.setattr(save_paths, 'choose_save_path', change_selection)
    host.export_data(roi_only=True)
    wait(app, lambda: not host.busy)
    assert not output.exists()
    status = host.statusBar()
    message = status.currentMessage()
    assert 'ROI 选区已改变' in message
    assert host.render_label.geometry().left() > status.fontMetrics().horizontalAdvance(message)
    readings = host.memory_label
    assert readings.width() >= readings.fontMetrics().horizontalAdvance(readings.text())
    assert not host.errors

    monkeypatch.setattr(save_paths, 'choose_save_path', lambda *args: output)
    host.export_data(roi_only=True)
    wait(app, lambda: not host.busy)
    restored = load_dataset(output)
    assert restored.spatial_provenance['roi']['bounds_xyz_inclusive'] == [[3, 13], [4, 11], [0, 4]]
    np.testing.assert_array_equal(restored.volume(), original.volume()[:, 4:12, 3:14])


def test_flim_volume_export_rechecks_roi_and_active_pair_after_file_picker(host, app, tmp_path, monkeypatch):
    pane, intensity, lifetime = merge_pair(host, app, tmp_path)
    host._apply_slice_roi((0, 1), ((2, 14), (3, 12)))
    output = tmp_path / 'flim-selected.ome.tif'

    def accept(dialog):
        dialog.options.button(2).setChecked(True)
        dialog.roi_only.setChecked(True)
        return QtWidgets.QDialog.Accepted

    def change_selection(*args):
        host._apply_slice_roi((0, 1), ((3, 13), (4, 11)))
        return output

    monkeypatch.setattr(scalar_save.FlimSaveDialog, 'exec_', accept)
    monkeypatch.setattr(scalar_save, 'choose_save_path', change_selection)
    pane.save_button.click()
    wait(app, lambda: not host.busy)
    assert not output.exists()
    assert 'ROI 选区已改变' in host.statusBar().currentMessage()

    monkeypatch.setattr(scalar_save, 'choose_save_path', lambda *args: output)
    pane.save_button.click()
    wait(app, lambda: not host.busy)
    with tifffile.TiffFile(output) as tiff:
        assert len(tiff.series) == 2
        np.testing.assert_array_equal(tiff.series[0].asarray(), intensity.volume()[:, 4:12, 3:14])
        np.testing.assert_array_equal(tiff.series[1].asarray(), lifetime.volume()[:, 4:12, 3:14])
    before = output.read_bytes()

    def switch_volume(*args):
        host.set_dataset(volumes()[0])
        return output

    monkeypatch.setattr(scalar_save, 'choose_save_path', switch_volume)
    pane.save_button.click()
    wait(app, lambda: not host.busy)
    assert output.read_bytes() == before
    assert 'FLIM 数据已改变' in host.statusBar().currentMessage()
    assert not host.errors


def test_npy_volume_export_preserves_previous_files_if_calibration_write_fails(host, app, tmp_path, monkeypatch):
    from pathlib import Path
    from weiview.app import save_paths
    from weiview.data_io.data import load_dataset

    original, replacement = volumes()
    previous = tmp_path / 'volume.npy'
    fresh = tmp_path / 'new-volume.npy'
    save_dataset(previous, original)
    previous_sidecar = previous.with_suffix('.npy.json')
    saved_calibration = previous_sidecar.read_bytes()
    host.set_dataset(replacement)

    write_text = Path.write_text

    def fail_calibration(path, *args, **kwargs):
        if path.name.endswith('.npy.json'):
            raise PermissionError('calibration write failed')
        return write_text(path, *args, **kwargs)

    with monkeypatch.context() as failure:
        failure.setattr(Path, 'write_text', fail_calibration)
        for destination in (previous, fresh):
            failure.setattr(save_paths, 'choose_export_path', lambda *args: destination)
            host.export_data()
            wait(app, lambda: not host.busy)

    assert len(host.errors) == 2 and all('calibration write failed' in error for error in host.errors)
    assert previous_sidecar.read_bytes() == saved_calibration
    np.testing.assert_array_equal(load_dataset(previous).volume(), original.volume())
    assert not fresh.exists() and not fresh.with_suffix('.npy.json').exists()

    monkeypatch.setattr(save_paths, 'choose_export_path', lambda *args: previous)
    host.export_data()
    wait(app, lambda: not host.busy)
    reopened = load_dataset(previous)
    assert reopened.name == replacement.name
    np.testing.assert_array_equal(reopened.volume(), replacement.volume())
    assert not list((tmp_path / 'temp').iterdir())


def test_snapshot_aborts_if_roi_or_slice_zoom_changes_during_save(host, app, tmp_path, monkeypatch):
    from weiview.app import save_paths
    from weiview.app.snapshot import SnapshotDialog
    from weiview.data_io.data import VolumeDataset

    dataset = VolumeDataset(volumes()[0].volume(), spacing=(0.3, 0.5, 1.5), unit='µm')
    host.set_dataset(dataset)
    host.resize(1200, 900)
    host.show()
    host.show_slice_plane('XY')
    host._apply_slice_roi((0, 1), ((2, 14), (3, 12)))
    app.processEvents()
    before = tuple(host.sections.indices)

    def accept(dialog):
        dialog.scale_bar.setChecked(True)
        dialog.scale_length.setText('2')
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(SnapshotDialog, 'exec_', accept)

    def change_roi():
        host._apply_slice_roi((0, 1), ((3, 13), (4, 11)))
        assert tuple(host.sections.indices) == before

    def change_zoom():
        canvas = host.sections.canvases['XY']
        transform = canvas.viewportTransform()
        canvas.zoom_at(canvas.viewport().rect().center(), 1.25)
        assert canvas.viewportTransform() != transform

    for name, mutate in (('roi-changed', change_roi), ('zoom-changed', change_zoom)):
        destination = tmp_path / f'{name}.tif'

        def choose(*args):
            mutate()
            return destination

        monkeypatch.setattr(save_paths, 'choose_save_path', choose)
        host.export_snapshot(tiff_only=True)
        assert not destination.exists() and not destination.with_suffix('.tif.json').exists()
        assert '请重新导出快照' in host.statusBar().currentMessage()
    assert not host.errors


def test_snapshot_rejects_a_changed_flim_view_and_records_the_actual_jpeg(host, app, tmp_path, monkeypatch):
    import json
    from PIL import Image
    from weiview.app import save_paths, snapshot

    pane, _, _ = merge_pair(host, app, tmp_path)
    host.resize(1100, 760)
    host.show()
    host.set_view('slice')
    app.processEvents()
    monkeypatch.setattr(snapshot.SnapshotDialog, 'exec_', lambda dialog: QtWidgets.QDialog.Accepted)
    stale = tmp_path / 'stale.tif'

    def change_display(*_):
        pane.enabled.setChecked(False)
        return stale

    monkeypatch.setattr(save_paths, 'choose_save_path', change_display)
    host.export_snapshot(tiff_only=True)
    assert not stale.exists() and '请重新导出快照' in host.statusBar().currentMessage()

    host.set_view('3d')
    app.processEvents()
    stale_bar = tmp_path / 'stale-colorbar.png'

    def change_colorbar(*_):
        host.colorbar_toggle.setChecked(not host.colorbar_toggle.isChecked())
        return stale_bar

    monkeypatch.setattr(save_paths, 'choose_export_path', change_colorbar)
    host.export_snapshot()
    assert not stale_bar.exists() and '请重新导出快照' in host.statusBar().currentMessage()
    jpg = tmp_path / 'capture.jpg'
    previews = []

    def preview(dialog, image, dimensions):
        previews.append((image.copy(), dimensions))
        assert not jpg.exists()

    monkeypatch.setattr(snapshot, 'show_snapshot_preview', preview)

    def configure(dialog):
        dialog.transparent.setChecked(True)
        dialog.size_mode.setCurrentIndex(dialog.size_mode.findData('fixed'))
        dialog.width_px.setValue(96)
        dialog.height_px.setValue(64)
        dialog.format.setCurrentIndex(dialog.format.findData('jpeg'))
        dialog.preview_button.click()
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(snapshot.SnapshotDialog, 'exec_', configure)
    monkeypatch.setattr(save_paths, 'choose_export_path', lambda *_: jpg)
    def capture(view, width, height, transparent):
        assert transparent
        return np.zeros((height, width, 4), dtype=np.uint8)

    monkeypatch.setattr(snapshot, 'capture_view', capture)
    host.export_snapshot()
    with Image.open(jpg) as image:
        assert image.mode == 'RGB' and image.size == (96, 64)
        assert image.getpixel((0, 0)) == (255, 255, 255)
    assert len(previews) == 1 and previews[0][1] == (96, 64)
    assert previews[0][0].pixelColor(0, 0).getRgb() == (255, 255, 255, 255)
    metadata = json.loads(jpg.with_suffix('.jpg.json').read_text(encoding='utf-8'))
    assert 'flim' not in metadata
    assert metadata['export']['format'] == 'jpeg'
    assert metadata['export']['transparent'] is False
    assert metadata['export']['background'] == 'white'
    assert not host.errors


def test_snapshot_save_restores_previous_files_when_sidecar_publish_fails(host, app, tmp_path, monkeypatch):
    import os
    from pathlib import Path
    from weiview.app import save_paths
    from weiview.app.snapshot import SnapshotDialog

    host.set_dataset(volumes()[0])
    host.resize(1200, 900)
    host.show()
    host.show_slice_plane('XY')
    app.processEvents()
    monkeypatch.setattr(SnapshotDialog, 'exec_', lambda dialog: QtWidgets.QDialog.Accepted)

    previous = tmp_path / 'previous.tif'
    previous_json = previous.with_suffix('.tif.json')
    monkeypatch.setattr(save_paths, 'choose_save_path', lambda *args: previous)
    host.export_snapshot(tiff_only=True)
    assert not host.errors
    initial = previous.read_bytes(), previous_json.read_bytes()
    host._apply_slice_roi((0, 1), ((3, 13), (4, 11)))

    replace = os.replace
    replacements = []
    fresh = tmp_path / 'first-export.tif'

    def fail_sidecar(source, destination):
        src, dst = Path(source), Path(destination)
        if src.parent.name == 'new' and dst in (previous_json, fresh.with_suffix('.tif.json')):
            replacements.append(dst)
            raise PermissionError('sidecar is temporarily unavailable')
        return replace(source, destination)

    monkeypatch.setattr(os, 'replace', fail_sidecar)
    host.export_snapshot(tiff_only=True)
    assert (previous.read_bytes(), previous_json.read_bytes()) == initial
    monkeypatch.setattr(save_paths, 'choose_save_path', lambda *args: fresh)
    host.export_snapshot(tiff_only=True)
    fresh_json = fresh.with_suffix('.tif.json')
    assert not fresh.exists() and not fresh_json.exists()
    assert replacements == [previous_json, fresh_json]
    assert len(host.errors) == 2 and all('sidecar is temporarily unavailable' in error for error in host.errors)
    assert not list((tmp_path / 'temp').iterdir())


def test_lifetime_histogram_samples_only_the_displayed_voxels():
    from weiview.scalar.lifetime_dialog import sampled_lifetime

    lifetime = np.arange(36, dtype=float).reshape((3, 3, 4))
    intensity = np.full_like(lifetime, 7.)
    intensity[1, 1, 2] = 6.
    lifetime[1, 2, 1] = np.nan
    lifetime[2, 2, 1] = -33.
    data = dict(intensity=intensity, lifetime=lifetime, mask_frame=1)
    regions = ((1, 1, 2, ((.9, .9), (1.1, .9), (1.1, 1.1), (.9, 1.1))),)
    values = sampled_lifetime(data, 6., True, regions=regions,
                              bounds=((1, 2), (1, 2), (0, 2)), z_range=(1, 3))
    np.testing.assert_array_equal(values, [22., 29., 30., 34.])


def test_flim_preset_keeps_calibrated_ranges_and_applies_editable_values(host, app):
    from weiview.data_io.data import VolumeDataset
    from weiview.scalar.lifetime_dialog import display_config, LifetimeDialog

    z, y, x = np.indices((6, 12, 16))
    intensity = (12 + z + 2*x + y).astype(np.float32)
    lifetime = (2.4 + z*.13 + x*.01).astype(np.float32)
    ds = VolumeDataset(intensity, unit='µm')
    host.set_dataset(ds)
    host.open_lifetime()
    controller = host.lifetime_dialog
    pair = dict(intensity=intensity, lifetime=lifetime, spacing=ds.spacing, unit=ds.unit,
                scalar_name='Lifetime', scalar_unit='ns', intensity_source='Intensity', lifetime_source='Lifetime')
    config = display_config(pair, dict(intensity_range=(12., 60.), lifetime_range=(2.4, 3.2),
                          threshold=8., palette='viridis', opacity=.25, volume_mode='brightest'))
    controller.set_pair(pair, prepared_result=LifetimeDialog.calculate(pair, config))
    controller.live_preview.setChecked(False)
    for preset, mode, gamma in (('blend', 'composite', 1.), ('faint', 'brightest', 1.6), ('detail', 'brightest', 1.)):
        index = controller.render_preset.findData(preset)
        controller.render_preset.setCurrentIndex(index)
        controller.render_preset.activated.emit(index)
        assert not controller.running and not controller._live_timer.isActive()
        draft = controller.parameters()
        assert draft['volume_mode'] == mode
        assert draft['gamma'] == gamma
        assert draft['opacity'] == 1.0
        for key in ('intensity_range', 'lifetime_range', 'threshold', 'palette', 'z_range'):
            assert draft[key] == config[key]
        controller.apply_display()
        wait(app, lambda: not controller.running and controller.result['config']['volume_mode'] == mode)
        assert controller.result['config']['opacity'] == 1.0
        assert controller.result['config']['gamma'] == gamma
    controller.intensity_high.setText('54')
    controller.lifetime_low.setText('2.48')
    controller.opacity.setText('0.72')
    controller.apply_display()
    wait(app, lambda: not controller.running and controller.result['config']['opacity'] == .72)
    assert controller.result['config']['intensity_range'] == (12., 54.)
    assert controller.result['config']['lifetime_range'] == (2.48, 3.2)
    assert controller.render_preset.currentData() is None
    assert host.view.mode == 'mip' and not host.errors

    manual = controller.parameters()
    camera = host.view.camera_state()
    controller.render_preset.activated.emit(controller.render_preset.findData('blend'))
    controller.intensity_high.setText('56')
    controller.lifetime_low.setText('2.52')
    preset = controller.parameters()
    controller.apply_display()
    wait(app, lambda: not controller.running and controller.result['config'] == preset)
    assert controller.compare_preset.isEnabled()
    controller.compare_preset.click()
    wait(app, lambda: not controller.running and controller.result['config'] == manual)
    assert host.view.camera_state() == camera
    controller.compare_preset.click()
    wait(app, lambda: not controller.running and controller.result['config'] == preset)
    assert host.view.camera_state() == camera


@pytest.mark.parametrize('dtype,scene_rendering', (
    (np.float32, 'standard'), (np.float64, 'standard'), (np.float32, 'structure'),
))
def test_mip_preview_and_animation_use_gpu_and_keep_paired_lifetime_color(host, app, tmp_path, dtype, scene_rendering, monkeypatch):
    import vtk
    from PIL import Image
    from weiview.app.snapshot import capture_view
    from weiview.data_io.data import VolumeDataset
    from weiview.scalar import lifetime_dialog
    from weiview.scalar.lifetime_display import map_rgba

    intensity = np.zeros((18, 36, 48), dtype=dtype)
    lifetime = np.ones_like(intensity)
    intensity[2:7] = .6
    intensity[10:15], lifetime[10:15] = .85, 4.5
    # Put the stronger sample behind the weaker one in both Alpha ties.
    intensity[2:7, :, 25], intensity[10:15, :, 23:27] = np.nextafter(dtype(.8), dtype(1)), .8
    intensity[2:7, :, 28:33], intensity[10:15, :, 28:33] = 1.8, 1.1
    intensity[:, :, 15:22] = .25  # below the threshold in this stripe
    intensity[16], lifetime[16] = .99, 2.0  # outside the selected Z slab
    dataset = VolumeDataset(intensity, channel_names=['Intensity'])
    host.resize(1090, 740)
    host.show()
    host.set_dataset(dataset)
    host.set_render_mode('mip')
    host.apply_scene_appearance(dict(host.view.scene_appearance, frame_visible=False, scene_rendering=scene_rendering))
    host.colorbar_toggle.setChecked(False)
    view = host.view
    view.renderer.GradientBackgroundOff()
    view.renderer.SetBackground(0, 0, 0)
    mapper = view.volume.GetMapper()
    assert isinstance(mapper, vtk.vtkGPUVolumeRayCastMapper)
    assert mapper.GetBlendMode() == mapper.MAXIMUM_INTENSITY_BLEND
    scalars = mapper.GetInput().GetPointData().GetScalars()
    assert scalars.GetNumberOfComponents() == 1 and scalars.GetDataType() == vtk.VTK_FLOAT
    assert view.prop.GetIndependentComponents()

    host.open_lifetime()
    pair = dict(intensity=intensity, lifetime=lifetime, spacing=dataset.spacing, unit='px',
                scalar_name='Lifetime', scalar_unit='ns', intensity_source='Intensity', lifetime_source='Lifetime')
    region = (0, 10, 15, ((4., 5.), (13., 5.), (13., 30.), (4., 30.)))
    config = lifetime_dialog.display_config(pair, dict(lifetime_range=(0., 6.), intensity_range=(0., 1.), threshold=.5,
                            gamma=2., opacity=.65, brightness_rgb=False, volume_mode='brightest',
                            z_range=(1, 16), excluded_regions=(region,), show_colorbar=False))
    monkeypatch.setattr(lifetime_dialog, 'SCALAR_PREVIEW_MAX_VOXELS', intensity.size // 3)
    result = lifetime_dialog.LifetimeDialog.calculate(pair, config)
    host.lifetime_dialog.set_pair(pair, prepared_result=result)
    host._apply_slice_roi((0, 1), ((4, 35), (5, 30)))
    host.set_view('3d')
    view.restore_camera(dict(position=(23.5, 17.5, 90.), focal=(23.5, 17.5, 8.), up=(0., 1., 0.),
                             parallel=True, scale=18., rotation_center=(23.5, 17.5, 8.)))
    view._settled()
    assert view.volume.GetMapper() == mapper and mapper.GetCropping()
    assert mapper.GetBlendMode() == mapper.MAXIMUM_INTENSITY_BLEND and not view.prop.GetIndependentComponents()
    assert mapper.GetInput().GetDimensions() == (48, 36, 15)
    assert mapper.GetInput().GetSpacing() == dataset.spacing
    scalars = mapper.GetInput().GetPointData().GetScalars()
    assert scalars.GetNumberOfComponents() == 4 and scalars.GetDataType() == vtk.VTK_UNSIGNED_SHORT

    def pixel_at(pixels, x):
        height, width = pixels.shape[:2]
        return pixels[height // 2, round(width / 2 + (x - 23.5) * height / 36)]

    colors = map_rgba(intensity, lifetime, **{key: config[key] for key in (
        'lifetime_range', 'intensity_range', 'threshold', 'gamma', 'opacity', 'brightness_rgb')})
    front = colors[10, 17, 34]
    rear = colors[2, 17, 9]
    quantized = colors[2, 17, 25]
    saturated = colors[2, 17, 30]
    assert quantized[3] == colors[10, 17, 25, 3]
    assert saturated[3] == colors[10, 17, 30, 3]
    assert front[3] == round(255 * .65 * math.sqrt(.85))
    assert rear[3] == round(255 * .65 * math.sqrt(.6))
    live = view.capture()
    for x, color in ((34, front), (9, rear), (25, quantized), (30, saturated)):
        np.testing.assert_allclose(pixel_at(live, x), color[:3] * (int(color[3]) / 255), atol=3)
    assert not pixel_at(live, 18).any() and not pixel_at(live, 41).any()

    preview = capture_view(view, 320, 240, transparent=True)
    output = tmp_path / 'mip.png'
    host.export_animation(output, count=1, width=320, height=240, transparent=True)
    wait(app, lambda: not host.busy and host.animation_export is None)
    import json
    metadata = json.loads((tmp_path / 'mip_frames' / 'animation.json').read_text(encoding='utf-8'))
    assert metadata['flim']['settings']['lifetime_range'] == [0., 6.]
    assert metadata['flim']['settings']['threshold'] == .5
    assert metadata['flim']['xy_step'] == 1
    with Image.open(tmp_path / 'mip_frames' / 'frame_000001.png') as image:
        exported = np.asarray(image)
        for pixels in (preview, exported):
            # The brightest surviving sample supplies both its color and its display alpha.
            for x, color in ((34, front), (9, rear), (25, quantized), (30, saturated)):
                np.testing.assert_allclose(pixel_at(pixels, x), color, atol=3)
            assert pixel_at(pixels, 18)[3] == 0  # threshold
            assert pixel_at(pixels, 41)[3] == 0  # ROI crop
    assert view.volume.GetMapper() == mapper and mapper.GetCropping() and not host.errors
    host.set_render_mode('blend')
    assert mapper.GetInput().GetPointData().GetScalars().GetDataType() == vtk.VTK_UNSIGNED_CHAR
    assert mapper.GetInput().GetDimensions() == (24, 18, 15)
    host.set_render_mode('mip')
    assert mapper.GetInput().GetPointData().GetScalars().GetDataType() == vtk.VTK_UNSIGNED_SHORT
    np.testing.assert_array_equal(pixel_at(capture_view(view, 320, 240, True), 25), pixel_at(preview, 25))


def test_close_flim_mip_softens_opacity_without_interpolating_lifetime(host, app):
    from weiview.app.snapshot import capture_view
    from weiview.data_io.data import VolumeDataset
    from weiview.scalar.lifetime_dialog import LifetimeDialog, display_config
    from weiview.scalar.lifetime_display import map_rgba

    intensity = np.zeros((7, 9, 11), dtype=np.float32)
    lifetime = np.full_like(intensity, 5)
    intensity[2:6, :, 4:6] = 2
    intensity[1, :, 4:6] = 3  # Both candidates saturate display alpha.
    lifetime[1, :, 4:6] = 1
    intensity[1:6, :, 6:8] = 3
    dataset = VolumeDataset(intensity)
    host.resize(940, 650)
    host.set_dataset(dataset)
    host.show()
    host.open_lifetime()
    view = host.view
    pair = dict(intensity=intensity, lifetime=lifetime, spacing=(1, 1, 1), unit='px',
                scalar_name='Lifetime', scalar_unit='ns', intensity_source='I', lifetime_source='Tau')
    settings = dict(lifetime_range=(0., 6.), intensity_range=(0., 1.), opacity=1.,
                    brightness_rgb=False, volume_mode='brightest', show_colorbar=False)
    config = display_config(pair, settings)
    host.lifetime_dialog.set_pair(pair, prepared_result=LifetimeDialog.calculate(pair, config))
    host.apply_scene_appearance(dict(view.scene_appearance, frame_visible=False))
    host.set_view('3d')
    view.restore_camera(dict(position=(5., 4., 30.), focal=(5., 4., 3.), up=(0., 1., 0.),
                             parallel=True, scale=4.5, rotation_center=(5., 4., 3.)))
    view._settled()
    pixels = capture_view(view, 360, 270, transparent=True)
    row = pixels[135, 130:195]
    # Start within the winning stripe and cross its boundary with the empty grid.
    winner = map_rgba(intensity, lifetime, **{k: settings[k] for k in (
        'lifetime_range', 'intensity_range', 'opacity', 'brightness_rgb')})[1, 4, 4]
    inner = row[(row[:, 3] > 155) & (row[:, 3] < 245)]
    assert len(np.unique(inner[:, 3])) >= 4
    np.testing.assert_allclose(inner[:, :3], np.broadcast_to(winner[:3], inner[:, :3].shape), atol=3)
    np.testing.assert_allclose(pixels[135, 150], winner, atol=3)
    assert pixels[135, 110, 3] == 0 and not host.errors


def test_animation_exports_gif_via_save_action(host, app, tmp_path, monkeypatch):
    import json
    from PIL import Image
    from weiview.app import save_paths
    from weiview.data_io.data import VolumeDataset
    host.resize(1200, 900)
    host.show()
    source = volumes()[0]
    original_grid = dict(spacing_xyz=[1, 1, 1], unit='px', calibrated_axes=[])
    dataset = VolumeDataset(np.repeat(source.data, 2, axis=0), spacing=(.3, .5, 1.5), unit='µm',
                            spatial_provenance={'calibration_before': original_grid})
    host.set_dataset(dataset, initial_frame=1)
    host.show_slice_plane('XZ')
    host._apply_slice_roi((0, 2), ((2, 15), (1, 4)))
    host.slice_roi_button.setChecked(True)
    camera=host.view.camera_state()
    app.processEvents()
    host.animation_dialog()
    editor = host.animation_editor
    editor.count.setValue(4)
    editor.width_px.setValue(320)
    editor.height_px.setValue(240)
    editor.format.setCurrentIndex(editor.format.findData('.gif'))
    output = tmp_path/'电影.gif'
    monkeypatch.setattr(save_paths, 'choose_save_path', lambda *args: output)
    editor.export_button.click()
    wait(app, lambda: not host.busy and host.animation_export is None)
    with Image.open(output) as gif:
        assert gif.n_frames == 4 and gif.size == (320, 240)
    metadata = json.loads(output.with_suffix('.gif.json').read_text(encoding='utf-8'))
    assert metadata['initial_scene']['source_frame'] == 1
    assert metadata['dataset_shape_tczyx'] == list(dataset.shape)
    assert metadata['calibration_before'] == original_grid
    assert metadata['calibration_after']['spacing_xyz'] == [.3, .5, 1.5]
    assert metadata['roi']['bounds_xyz_inclusive'] == [[2, 15], [0, 15], [1, 4]]
    assert metadata['roi']['display_crop']
    assert host.view.camera_state()==camera and host.sections.roi_drawing
    assert host.pages.currentWidget() is host.sections and host.sections.visible_planes()==('XZ',)

    cancelled=tmp_path/'已取消.gif'
    runner=host.export_animation(cancelled,count=40,width=320,height=240)
    wait(app,lambda:runner.index>=1)
    runner.cancel()
    assert '正在取消动画' in host.statusBar().currentMessage()
    wait(app,lambda:not host.busy and host.animation_export is None)
    assert not cancelled.exists() and not (tmp_path/'已取消.gif.json').exists()
    assert host.sections.roi_drawing and host.view.camera_state()==camera
    assert not host.errors

    host.animation_dialog()
    changed = tmp_path / 'changed.gif'

    def choose_after_roi_change(*args):
        host._apply_slice_roi((0, 2), ((3, 14), (1, 3)))
        return changed

    monkeypatch.setattr(save_paths, 'choose_save_path', choose_after_roi_change)
    editor = host.animation_editor
    editor.format.setCurrentIndex(editor.format.findData('.gif'))
    editor.export_button.click()
    assert host.animation_export is None and not changed.exists()
    assert len(host.errors) == 1 and '请重新导出' in host.errors[0]
    editor.close()


def test_animation_restores_existing_gif_and_state_when_sidecar_publish_fails(host, app, tmp_path, monkeypatch):
    import os
    from pathlib import Path

    host.set_dataset(volumes()[0])
    host.resize(1200, 900)
    host.show()
    host.show_slice_plane('XZ')
    host.slice_roi_button.setChecked(True)
    app.processEvents()
    output = tmp_path / 'animation.gif'
    sidecar = output.with_suffix('.gif.json')
    host.export_animation(output, count=3, width=320, height=240)
    wait(app, lambda: not host.busy and host.animation_export is None)
    previous = output.read_bytes(), sidecar.read_bytes()
    camera = host.view.camera_state()
    replace = os.replace
    failures = []

    def fail_sidecar(source, destination):
        src, dst = Path(source), Path(destination)
        if dst == sidecar and src.parent.name != dst.parent.name and not src.name.startswith('previous-'):
            failures.append(dst)
            raise PermissionError('animation metadata temporarily unavailable')
        return replace(source, destination)

    monkeypatch.setattr(os, 'replace', fail_sidecar)
    host.export_animation(output, count=5, width=320, height=240)
    wait(app, lambda: not host.busy and host.animation_export is None)
    assert failures == [sidecar]
    assert (output.read_bytes(), sidecar.read_bytes()) == previous
    assert host.pages.currentWidget() is host.sections and host.sections.visible_planes() == ('XZ',)
    assert host.sections.roi_drawing and host.view.camera_state() == camera
    assert len(host.errors) == 1 and 'animation metadata temporarily unavailable' in host.errors[0]
