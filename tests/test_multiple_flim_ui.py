import numpy as np
import pytest
from PyQt5 import QtCore, QtGui, QtWidgets, QtTest
from weiview.app.window import MainWindow
from weiview.data_io.data import VolumeDataset, save_dataset
from weiview.data_io.multiple_data import source_entry
from weiview.data_io import multiple_open


@pytest.fixture(scope='module')
def app():
    app=QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from weiview.app.debug_windows import enable_background_debug
    enable_background_debug(app)
    return app


@pytest.fixture
def host(app):
    w=MainWindow();w.resource_monitor.stop();w.errors=[];w.error=w.errors.append
    yield w
    assert not w.busy
    w.close();w.deleteLater();app.sendPostedEvents(None,QtCore.QEvent.DeferredDelete)


def wait(app,predicate):
    import time
    end=time.monotonic()+30
    while not predicate() and time.monotonic()<end:
        app.processEvents();QtTest.QTest.qWait(10)
    assert predicate(),'Asynchronous operation did not complete'


def volumes():
    z,y,x=np.indices((5,16,18))
    return (VolumeDataset((20+x+y+z).astype(np.float32),name='Intensity'),
            VolumeDataset((2+x/30+y/30+z/20).astype(np.float32),name='Lifetime'))


def test_form_wheel_scrolls_nested_panels_and_keeps_editors_fixed(app):
    from weiview.app.widgets import NoWheelEdits

    def wheel(widget, pixels, angle=(0, 0), modifiers=QtCore.Qt.NoModifier):
        center = widget.rect().center()
        event = QtGui.QWheelEvent(QtCore.QPointF(center), QtCore.QPointF(widget.mapToGlobal(center)),
                                 QtCore.QPoint(*pixels), QtCore.QPoint(*angle), QtCore.Qt.NoButton,
                                 modifiers, QtCore.Qt.NoScrollPhase, False)
        app.sendEvent(widget, event)

    window = QtWidgets.QDialog()
    layout = QtWidgets.QVBoxLayout(window)
    outer = QtWidgets.QScrollArea()
    outer_contents = QtWidgets.QWidget()
    outer_contents.setMinimumHeight(650)
    outer.setWidgetResizable(True)
    outer.setWidget(outer_contents)
    outer_layout = QtWidgets.QVBoxLayout(outer_contents)
    outer_layout.setAlignment(QtCore.Qt.AlignTop)
    inner = QtWidgets.QScrollArea()
    inner.setFixedHeight(190)
    contents = QtWidgets.QWidget()
    contents.setMinimumSize(560, 440)
    inner.setWidgetResizable(True)
    inner.setWidget(contents)
    form = QtWidgets.QFormLayout(contents)
    spin = QtWidgets.QSpinBox()
    spin.setValue(18)
    combo = QtWidgets.QComboBox()
    combo.addItems([str(i) for i in range(60)])
    slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
    slider.setValue(40)
    form.addRow('Z', spin)
    form.addRow('模式', combo)
    form.addRow('时间', slider)
    outer_layout.addWidget(inner)
    layout.addWidget(outer)
    guard = NoWheelEdits(app)
    app.installEventFilter(guard)
    try:
        window.resize(400, 290)
        window.show()
        app.processEvents()
        vertical = inner.verticalScrollBar()
        horizontal = inner.horizontalScrollBar()
        wheel(spin.lineEdit(), (0, -23), modifiers=QtCore.Qt.ControlModifier)
        assert spin.value() == 18 and vertical.value() == 23
        wheel(slider, (-21, 0))
        assert slider.value() == 40 and horizontal.value() == 21

        vertical.setValue(vertical.maximum())
        wheel(combo, (0, -19), modifiers=QtCore.Qt.ShiftModifier)
        assert combo.currentIndex() == 0 and outer.verticalScrollBar().value() == 19

        vertical.setValue(0)
        wheel(combo, (0, 0), (0, -120))
        assert vertical.value() > 0 and combo.currentIndex() == 0
        QtTest.QTest.keyClick(spin, QtCore.Qt.Key_Up)
        assert spin.value() == 19

        vertical.setValue(0)
        combo.showPopup()
        app.processEvents()
        popup = combo.view()
        wheel(popup.viewport(), (0, 0), (0, -120))
        assert popup.verticalScrollBar().value() > 0
        assert vertical.value() == 0 and combo.currentIndex() == 0
        combo.hidePopup()
    finally:
        app.removeEventFilter(guard)
        window.close()
        window.deleteLater()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def test_workspace_returns_to_same_plane_and_keeps_navigation_selected(host):
    intensity,_=volumes()
    host.set_dataset(intensity)
    host.show_slice_plane('XZ')
    host.sections.set_position((4,6,2))
    host.brand_header.click()
    host.surpass_button.click()
    assert host.pages.currentWidget() is host.sections
    assert host.sections.visible_planes()==('XZ',) and host.sections.indices==[4,6,2]

    host.set_view('section')
    host.stats_button.click()
    host.stats_button.click()
    assert host.stats_button.isChecked()
    host.arena_button.click()
    host.surpass_button.click()
    assert host.sections.visible_planes()==('XY','XZ','YZ') and host.surpass_button.isChecked()


def test_hiding_time_controls_stops_playback_and_discards_pending_scrub(host, app):
    intensity,_=volumes()
    host.set_dataset(VolumeDataset(np.repeat(intensity.data,3,axis=0),frame_times=(0,2,5)))
    host.show_slice_plane('XZ')
    host.play.click()
    assert host.play_timer.isActive()
    host.time_slider.setSliderDown(True)
    host.time_slider.setValue(2)
    assert host.current_frame==0

    host.stats_button.click()
    assert host.time_controls.isHidden() and not host.play_timer.isActive()
    assert not host.time_slider.isSliderDown()
    QtTest.QTest.qWait(25)
    assert host.current_frame==host.time_slider.value()==0
    host.toggle_play()
    assert not host.play_timer.isActive()
    host.surpass_button.click()
    host.play.click()
    wait(app,lambda:host.current_frame==1)
    assert host.sections.t==1 and host.sections.visible_planes()==('XZ',)
    assert '2 s' in host.time_label.text()
    host.play.click()


def test_flim_slider_previews_in_background_and_keeps_the_latest_request(host, app, tmp_path, monkeypatch):
    import threading
    import tifffile
    from weiview.scalar.lifetime_dialog import LifetimeDialog
    from weiview.scalar.scalar_time_import import install_time_pair, load_time_folders

    folders = [tmp_path / role for role in ('Intensity', 'Lifetime')]
    for folder, dataset in zip(folders, volumes()):
        folder.mkdir()
        for frame in range(4):
            tifffile.imwrite(folder / f'T{frame:04}.tif', dataset.volume()[0] + frame)
    install_time_pair(host, *load_time_folders(*folders))
    pane = host.scalar_workspace
    wait(app, lambda: pane.matches() and not pane.controller.running)
    calculate = LifetimeDialog.calculate
    started, release = threading.Event(), threading.Event()
    main = threading.get_ident()
    calls = []

    def held_preview(data, config, **kwargs):
        frame, thread = data['mask_frame'], threading.get_ident()
        calls.append((frame, thread))
        if frame == 1:
            started.set()
            if thread != main and not release.wait(8):
                raise RuntimeError('Test did not release the first frame preview')
        return calculate(data, config, **kwargs)

    monkeypatch.setattr(LifetimeDialog, 'calculate', staticmethod(held_preview))
    slider = host.time_slider
    slider.setSliderDown(True)
    try:
        slider.setValue(1)
        wait(app, started.is_set)
        assert calls[0][0] == 1 and calls[0][1] != main
        slider.setValue(2)
        wait(app, lambda: host.current_frame == 2)
        slider.setValue(3)
        slider.setSliderDown(False)
        assert host.current_frame == 3 and not pane.matches()
        assert host.view.scalar_result is None and not pane.ready_for_capture()
        assert [frame for frame, _ in calls] == [1]
    finally:
        slider.setSliderDown(False)
        release.set()
        wait(app, lambda: not pane.controller.running)

    assert [frame for frame, _ in calls] == [1, 3]
    assert pane.matches() and host.current_frame == pane.frame == 3
    assert pane.ready_for_capture()
    np.testing.assert_array_equal(pane.controller.data['lifetime'], volumes()[1].volume()[:1] + 3)
    host.set_frame(0)
    assert pane.matches() and calls[-1] == (0, main)

    started.clear()
    release.clear()
    host.play.click()
    try:
        wait(app, started.is_set)
        QtTest.QTest.qWait(250)
        assert host.current_frame == 1 and not pane.matches()
    finally:
        host.stop_time_playback()
        release.set()
        wait(app, lambda: not pane.controller.running)
    assert pane.matches() and calls[-1][0] == 1 and calls[-1][1] != main


def test_channel_delete_and_undo_keep_current_frame_and_slice_roi(host, app, monkeypatch):
    from weiview.app.edit_history import RoiState
    from weiview.channels.channel_dialog import DeleteChannelsDialog

    a,b=volumes()
    data=np.repeat(np.concatenate((a.data,b.data),axis=1),2,axis=0)
    dataset=VolumeDataset(data,channel_names=['A','B'])
    host.set_dataset(dataset,initial_frame=1,initial_channel=1)
    host.show_slice_plane('YZ')
    roi=RoiState(((1,16),(2,13),(0,4)),True,False,False,False)
    host.restore_roi(roi)
    host.gamma.setValue(1.7)
    host.apply_display()

    def accept(dialog):
        dialog.channels.item(0).setCheckState(QtCore.Qt.Checked)
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(DeleteChannelsDialog,'exec_',accept)
    host.delete_channels_action.trigger()
    wait(app,lambda:not host.busy and host.dataset.n_channels==1)
    assert host.dataset.channel_names==['B'] and host.channels[0]['gamma']==1.7
    assert host.current_frame==1 and host.sections.visible_planes()==('YZ',) and host.roi_state()==roi
    host.undo_action.trigger()
    assert host.dataset is dataset and host.channel_combo.currentIndex()==1
    assert host.channels[1]['gamma']==1.7 and host.roi_state()==roi and not host.errors


def test_reader_cache_when_install_folder_is_read_only(tmp_path, monkeypatch):
    import tempfile
    from pathlib import Path
    from weiview.data_io.format_dialog import reader_cache

    locked_dir = tmp_path / 'app' / 'temp'
    mkdir = Path.mkdir

    def create(path, *args, **kwargs):
        if path == locked_dir:
            raise PermissionError('read-only install')
        return mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'mkdir', create)
    monkeypatch.setattr(tempfile, 'tempdir', str(tmp_path))
    with reader_cache(locked_dir, 'import-live-') as folder:
        assert Path(folder).parent == tmp_path
        assert Path(folder).is_dir()
    assert not Path(folder).exists()


def test_home_can_resume_a_recent_volume_outside_library_search(host, app, tmp_path):
    path = tmp_path / 'cells.npy'
    save_dataset(path, volumes()[0])
    library = host.arena_browser
    library.set_history_store(QtCore.QSettings(str(tmp_path / 'history.ini'), QtCore.QSettings.IniFormat))
    home = host.empty
    assert home.recent_panel.isHidden()
    library.remember_opened(path, rgb=np.full((16, 18, 3), 155, dtype=np.uint8))
    library.search_edit.setText('unrelated')
    host.show_home()
    host.show()
    app.processEvents()
    assert library.recent_list.item(0).isHidden()
    assert home.recent_panel.isVisible()
    index = home.recents.model().index(0, 0)
    assert not index.data(QtCore.Qt.DecorationRole).isNull()
    home.recents.setCurrentIndex(index)
    QtTest.QTest.keyClick(home.recents, QtCore.Qt.Key_Return)
    wait(app, lambda: host.errors or (not host.busy and host.dataset is not None))
    assert not host.errors
    np.testing.assert_array_equal(host.dataset.data, volumes()[0].data)


def test_saved_roi_list_is_per_volume_undoable_and_portable(host, app, tmp_path):
    from weiview.scene.roi_list import RegionDialog

    first, second = volumes()
    host.set_dataset(first)
    host.show_slice_plane('XY')
    for name, pairs in [('膜', ((1, 7), (2, 8))), ('核', ((6, 14), (6, 12)))]:
        host._apply_slice_roi((0, 1), pairs)
        host.regions_button.click()
        dialog = host.findChild(RegionDialog)
        dialog.name.setText(name)
        dialog.add.click()
        dialog.name.setText(name)
        dialog.add.click()
        assert '不重复' in dialog.status.text()
        dialog.close()
        app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
        host.clear_roi()
    saved = host.saved_regions
    assert len(saved) == 2
    host.open_regions()
    dialog = host.findChild(RegionDialog)
    assert dialog.remove.isVisible() and dialog.use.isVisible()
    dialog.table.setCurrentItem(dialog.table.topLevelItem(0))
    dialog.use.click()
    assert host.crop_scope.isChecked() and host.sections.display_roi == saved[0][1]
    assert not host.creation_full_image_final.isChecked()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    host.open_regions()
    dialog = host.findChild(RegionDialog)
    dialog.table.setCurrentItem(dialog.table.topLevelItem(1))
    dialog.remove.click()
    dialog.close()
    assert host.saved_regions == saved[:1]
    host.undo_action.trigger()
    assert host.saved_regions == saved
    host.redo_action.trigger()
    assert host.saved_regions == saved[:1]
    host.undo_action.trigger()
    path = tmp_path / 'regions.weiview'
    host.save_to(path)
    host.set_dataset(second)
    assert not host.saved_regions
    host.load_session(str(path))
    wait(app, lambda: not host.busy)
    assert not host.errors and host.saved_regions == saved
    assert host.roi_state().bounds == saved[0][1] and host.crop_scope.isChecked()


def test_filament_loop_option_preserves_nodes_and_recomputes_lengths(host):
    from weiview.analysis.analysis_dispatch import analyze
    from weiview.analysis.presets import validate_preset

    volume = np.zeros((3, 12, 18), dtype=np.uint8)
    volume[1, 2:9, 2:9] = 100
    volume[1, 3:8, 3:8] = 0
    volume[1, 2:10, 15] = 100
    dataset = VolumeDataset(volume, spacing=(0.5, 0.7, 2))
    host.set_dataset(dataset)
    host.choose_analysis('filaments')
    host.threshold.setValue(50)
    host.min_voxels.setValue(2)
    assert host.allow_loops.isChecked()
    loops = analyze('filaments', volume, host.current_params(), dataset.spacing)
    host.allow_loops.setChecked(False)
    preset = host.capture_parameter_preset()
    assert not preset['params']['allow_loops']
    tree = analyze('filaments', volume, preset['params'], dataset.spacing)
    np.testing.assert_array_equal(loops['points'], tree['points'])
    assert len(loops['edges']) > len(tree['edges']) == len(tree['points']) - 2
    lengths = np.linalg.norm(np.diff(tree['points'][tree['edges']], axis=1), axis=2)
    assert sum(row['length'] for row in tree['rows']) == pytest.approx(lengths.sum())
    assert sum(row['edge_count'] for row in tree['rows']) == len(tree['edges'])
    del preset['params']['allow_loops']
    assert validate_preset(preset)['params']['allow_loops']
    host.apply_parameter_preset(preset)
    assert host.allow_loops.isChecked()


def test_toolbar_shares_menu_commands_and_data_availability(host):
    buttons={b.text():b for b in host.findChildren(QtWidgets.QToolButton,'CommandButton')}
    names=('保存','切片','正交截面','图像处理','共定位','动画','快照','Vantage')
    assert buttons['打开'].defaultAction().shortcut().toString()=='Ctrl+O'
    assert all(buttons[name].defaultAction() is not None and not buttons[name].isEnabled() for name in names)
    intensity,_=volumes()
    host.set_dataset(intensity)
    assert all(buttons[name].isEnabled() for name in names)
    buttons['正交截面'].click()
    assert host.pages.currentWidget() is host.sections and host.sections.section_mode
    host.set_dataset(None)
    assert all(not buttons[name].isEnabled() for name in names)


def test_scene_button_manual_pair_and_retained_source_list(host,app):
    a,b=volumes()
    host.set_render_mode('blend')
    host.set_dataset(a);host._volume_sources=[source_entry(a),source_entry(b)]
    assert host.view.mode==host.render_combo.currentData()=='mip'
    assert host.scene_flim_button.text()=='FLIM模式'
    host.scene_flim_button.click();p=host.scalar_workspace
    assert host.editor_tabs.tabText(host.editor_tabs.indexOf(p))=='FLIM模式'
    assert p.sources_panel.intensity.count()==2
    p.controller.value_name.setText('Lifetime');p.controller.value_unit.setText('ns')
    p.sources_panel.intensity.setCurrentIndex(0);p.sources_panel.value.setCurrentIndex(1)
    p.sources_panel.merge.click()
    wait(app,lambda:not host.busy and p.controller.result is not None and not p.controller.running)
    assert not host.errors
    np.testing.assert_array_equal(p.controller.data['lifetime'],b.volume())
    assert host.view.scalar_result is p.controller.result
    assert p.controller.volume_mode.currentData()=='brightest'
    assert host.view.mode==host.render_combo.currentData()=='mip'
    assert len(host._volume_sources)==2


def test_drag_keeps_all_local_files(host,monkeypatch):
    received=[];monkeypatch.setattr(multiple_open,'open_paths',lambda w,paths:received.extend(paths))
    mime=QtCore.QMimeData();mime.setUrls([QtCore.QUrl.fromLocalFile('E:/one.tif'),QtCore.QUrl.fromLocalFile('E:/two.tif')])
    from PyQt5 import QtGui
    event=QtGui.QDropEvent(QtCore.QPointF(10,10),QtCore.Qt.CopyAction,mime,QtCore.Qt.LeftButton,QtCore.Qt.NoModifier)
    host.dropEvent(event)
    assert received==['E:/one.tif','E:/two.tif'] and event.isAccepted()


def test_tiff_sequence_order_and_type_validation(host,app,tmp_path):
    import tifffile
    from weiview.data_io.multiple_data import inspect_scene_sources

    paths=[str(tmp_path/f'plane{i}.tif') for i in range(2)]
    for i,path in enumerate(paths):
        tifffile.imwrite(path,np.full((6,9),i+1,np.uint16))
    volume=str(tmp_path/'channels.ome.tif')
    tifffile.imwrite(volume,np.zeros((2,6,9),np.uint16),ome=True,metadata={'axes':'CYX'})
    notes,_,_=inspect_scene_sources([*paths,volume])
    mixed=multiple_open.MultipleOpenDialog([paths[0],volume],host,descriptions=notes)
    assert mixed.mode.findData('sequence')==-1
    invalid=multiple_open.MultipleOpenDialog([paths[0],volume],host,descriptions=notes,sequence_only=True)
    assert not invalid.open_button.isEnabled() and 'channels.ome.tif' in invalid.hint.text()
    sequence=multiple_open.MultipleOpenDialog(paths,host,descriptions=notes,sequence_only=True)
    sequence.move_down.click()
    assert sequence.selection()==('sequence',paths[::-1])
    multiple_open.import_scene(host,[sequence.selection()[1]],show_flim=False)
    wait(app,lambda:not host.busy)
    assert host.dataset.volume()[:,0,0].tolist()==[2,1]
    for dialog in (mixed,invalid,sequence):dialog.deleteLater()


def test_mismatched_tiff_slices_can_open_separately_but_cannot_stack(host, app, tmp_path, monkeypatch):
    import tifffile

    paths = [tmp_path / name for name in ('slice1.tif', 'slice2.tif')]
    tifffile.imwrite(paths[0], np.ones((6, 9), np.uint16))
    tifffile.imwrite(paths[1], np.ones((6, 9), np.uint8))
    observed = []

    def inspect_dialog(dialog):
        if dialog.mode.findData('volumes') >= 0:
            assert dialog.mode.currentData() == 'volumes' and dialog.open_button.isEnabled()
            dialog.mode.setCurrentIndex(dialog.mode.findData('sequence'))
        assert not dialog.open_button.isEnabled()
        assert 'slice2.tif' in dialog.hint.text() and '数据类型' in dialog.hint.text()
        dialog.accept()
        assert dialog.result() != dialog.Accepted
        observed.append(dialog.mode.currentData())
        return dialog.Rejected

    monkeypatch.setattr(multiple_open.MultipleOpenDialog, 'exec_', inspect_dialog)
    multiple_open.open_paths(host, [str(path) for path in paths])
    wait(app, lambda: not host.busy)
    multiple_open.open_tiff_sequence(host, [str(path) for path in paths])
    wait(app, lambda: not host.busy)
    assert observed == ['sequence', 'sequence'] and host.dataset is None and not host.errors


def test_cancel_open_stays_visible_until_reader_finishes(host,app):
    from threading import Event

    previous,_=volumes();host.set_dataset(previous)
    release=Event();started=Event();seen=[]
    def read(cancel,progress):
        started.set()
        release.wait(8)
        return 'staged result'
    host.run_open_job('打开测试数据','test.tif',read,seen.append)
    operation=host.open_operation
    try:
        wait(app,started.is_set)
        operation.dialog.cancel_button.click()
        assert operation.cancelled() and operation.dialog.isVisible()
        assert not operation.dialog.cancel_button.isEnabled() and host.busy
        assert '正在结束当前操作' in operation.dialog.detail.text()
    finally:
        release.set()
        wait(app,lambda:not host.busy)
    assert not seen and host.dataset is previous
    assert '当前数据和场景保留' in host.statusBar().currentMessage()


def test_single_layer_drop_and_flim_pair_show_xy(host,app,tmp_path,monkeypatch):
    import tifffile
    from PyQt5 import QtGui
    intensity,lifetime=volumes()
    paths=[tmp_path/folder/'T0000.tiff' for folder in ('FluoResFM_DCV','PhyFLIM_mono')]
    for dataset,path in zip((intensity,lifetime),paths):
        path.parent.mkdir()
        tifffile.imwrite(path,dataset.volume()[0])
    monkeypatch.setattr(multiple_open.MultipleOpenDialog,'exec_',lambda self:self.Accepted)
    mime=QtCore.QMimeData()
    mime.setUrls([QtCore.QUrl.fromLocalFile(str(path)) for path in paths])
    event=QtGui.QDropEvent(QtCore.QPointF(10,10),QtCore.Qt.CopyAction,mime,QtCore.Qt.LeftButton,QtCore.Qt.NoModifier)
    host.dropEvent(event)
    wait(app,lambda:not host.busy and host.dataset is not None)
    assert event.isAccepted() and host.dataset.shape[-3]==1
    assert host.pages.currentWidget() is host.sections and host.sections.visible_planes()==('XY',)
    assert host.sections.canvases['XY'].pixmap is not None

    host.scene_flim_button.click()
    pane=host.scalar_workspace
    pane.sources_panel.merge.click()
    wait(app,lambda:not host.busy and pane.controller.result is not None and not pane.controller.running)
    host.surpass_button.click()
    assert host.pages.currentWidget() is host.sections and host.sections.visible_planes()==('XY',)
    assert host.sections._image_keys['XY'][-1]==pane.slice_key()
    assert pane.slice_image('XY',0)[...,3].max()>0
    assert not host.errors


def test_library_multiselect_opens_numbered_z_folders_and_tiff_volumes(host,app,tmp_path,monkeypatch):
    import tifffile

    folders=[tmp_path/name for name in ('Intensity','Lifetime')]
    a,b=volumes()
    for folder,ds in zip(folders,(a,b)):
        folder.mkdir()
        for i in range(3):
            tifffile.imwrite(folder/f'Z{i+1:03}.tif',ds.volume()[i])
    selection=[str(folder/'Z001.tif') for folder in folders]
    batches=[]
    def accept(dialog):
        batches.append(dialog.selection()[0])
        if dialog.mode.currentData() == 'folders':
            assert '3 层' in dialog.files.item(0).text()
            dialog.mode.setCurrentIndex(dialog.mode.findData('volumes'))
            assert '单层 TIFF' in dialog.files.item(0).text() and '3 层' not in dialog.files.item(0).text()
            dialog.mode.setCurrentIndex(dialog.mode.findData('folders'))
        return dialog.Accepted
    monkeypatch.setattr(multiple_open.MultipleOpenDialog,'exec_',accept)
    monkeypatch.setattr(host.arena_browser,'selected_paths',lambda:selection)
    monkeypatch.setattr(host.arena_browser,'_preflight',lambda paths:paths==selection)
    host.arena_browser._open_selected()
    wait(app,lambda:not host.busy and len(host._volume_sources)==2)
    assert batches==['folders']
    np.testing.assert_array_equal(host._volume_sources[0]['dataset'].volume(),a.volume()[:3])
    np.testing.assert_array_equal(host._volume_sources[1]['dataset'].volume(),b.volume()[:3])

    tiff_folder=tmp_path/'volumes'
    tiff_folder.mkdir()
    save_dataset(tiff_folder/'intensity.ome.tif',a)
    save_dataset(tiff_folder/'lifetime.ome.tif',b)
    host.load_path(str(tiff_folder))
    wait(app,lambda:not host.busy and len(host._volume_sources)==4)
    assert batches==['folders','volumes']
    assert all(entry['dataset'].shape[-3]==5 for entry in host._volume_sources[2:])

    opened = []
    monkeypatch.setattr(multiple_open, 'open_windows', lambda _, paths: opened.extend(paths))

    def choose_windows(dialog):
        dialog.mode.setCurrentIndex(dialog.mode.findData('windows'))
        assert '2 份输入' in dialog.hint.text()
        return dialog.Accepted

    monkeypatch.setattr(multiple_open.MultipleOpenDialog, 'exec_', choose_windows)
    explicit = tiff_folder / 'intensity.ome.tif'
    multiple_open.open_paths(host, [str(tiff_folder), str(explicit)])
    wait(app, lambda: not host.busy)
    assert opened == [str(explicit), str(tiff_folder / 'lifetime.ome.tif')]
    assert not host.errors


def test_import_sources_then_pair_different_intensity(host,app,tmp_path):
    a,b=volumes();host.set_dataset(VolumeDataset(np.ones((5,16,18),dtype=np.float32),name='old'))
    paths=[]
    for i,ds in enumerate((a,b)):
        path=tmp_path/f'input{i}.npy';save_dataset(path,ds);paths.append(str(path))
    multiple_open.import_scene(host,[[p] for p in paths])
    wait(app,lambda:not host.busy)
    assert not host.errors and len(host._volume_sources)==3
    host.open_lifetime();p=host.scalar_workspace
    p.sources_panel.intensity.setCurrentIndex(1);p.sources_panel.value.setCurrentIndex(2)
    p.sources_panel.merge.click()
    wait(app,lambda:not host.busy and host.scalar_workspace.controller.result is not None and not host.scalar_workspace.controller.running)
    assert not host.errors and len(host._volume_sources)==3
    np.testing.assert_array_equal(host.dataset.volume(),a.volume())
    assert host.scalar_workspace.sources_panel.intensity.currentIndex()==1
    assert host.scalar_workspace.sources_panel.value.currentIndex()==2


def test_import_flim_folder_keeps_existing_source(host,app,tmp_path,monkeypatch):
    import tifffile
    from weiview.data_io.folder_import import FolderImportDialog

    intensity,lifetime=volumes()
    folders=[tmp_path/name for name in ('Intensity','Lifetime')]
    for folder,dataset in zip(folders,(intensity,lifetime)):
        folder.mkdir()
        for z in range(3):
            tifffile.imwrite(folder/f'Z{z:03}.tiff',dataset.volume()[z])
    buttons=[]
    def accept(dialog):
        buttons.append(dialog.import_button.text())
        return dialog.Accepted
    monkeypatch.setattr(FolderImportDialog,'exec_',accept)
    host.load_path(str(folders[0]))
    wait(app,lambda:not host.busy and host.dataset is not None)
    original=host.dataset
    host.open_lifetime()
    pane=host.scalar_workspace
    assert pane.sources_panel.intensity.count()==1 and not pane.sources_panel.merge.isEnabled()

    monkeypatch.setattr(QtWidgets.QFileDialog,'getExistingDirectory',lambda *args:str(folders[1]))
    pane.sources_panel.folder_action.trigger()
    wait(app,lambda:not host.busy and len(host._volume_sources)==2)
    assert host.dataset is original and host.scalar_workspace is pane
    assert buttons==['导入图像序列','加入体积列表']
    assert pane.sources_panel.intensity.count()==pane.sources_panel.value.count()==2
    assert pane.sources_panel.merge.isEnabled()
    pane.sources_panel.merge.click()
    wait(app,lambda:not host.busy and pane.controller.result is not None and not pane.controller.running)
    np.testing.assert_array_equal(pane.controller.data['lifetime'],lifetime.volume()[:3])
    assert not host.errors


def test_time_folder_chooser_previews_matches_and_requires_confirmation(app, tmp_path, monkeypatch):
    from weiview.scalar.scalar_time_import import choose_time_folders

    intensity, lifetime = (tmp_path / role for role in ('intensity', 'lifetime'))
    for folder, names in ((intensity, ('T0000.tif', 'T0002.tif')),
                          (lifetime, ('T0000.tiff', 'T0003.tiff'))):
        folder.mkdir()
        for name in names:
            (folder / name).touch()

    def run_preview(dialog):
        app._weiview_background_windows.prepare(dialog)
        fields = dialog.findChildren(QtWidgets.QLineEdit)
        form_buttons = dialog.findChild(QtWidgets.QDialogButtonBox)
        action = form_buttons.button(QtWidgets.QDialogButtonBox.Open)
        assert not action.isEnabled()
        for field, directory in zip(fields, (intensity, lifetime)):
            field.setText(str(directory))
        assert action.text() == '预览配对'
        duplicate = intensity / 'T0000.tiff'
        duplicate.touch()
        action.click()
        assert action.text() == '预览配对'
        assert any('强度文件夹有重名' in label.text() for label in dialog.findChildren(QtWidgets.QLabel))
        duplicate.unlink()

        action.click()
        assert action.text() == '导入 1 帧'
        rows = dialog.findChild(QtWidgets.QListWidget)
        assert rows.count() == 3
        assert 'T0002' in rows.item(1).text() and '缺寿命' in rows.item(1).text()
        assert 'T0003' in rows.item(2).text() and '缺强度' in rows.item(2).text()
        fields[1].clear()
        assert not action.isEnabled() and not rows.count()
        fields[1].setText(str(lifetime))
        action.click()

        # Only the approved paths should enter the import job.
        (intensity / 'T0003.tif').touch()
        action.click()
        return dialog.result()

    monkeypatch.setattr(QtWidgets.QDialog, 'exec_', run_preview)
    intensity_paths, value_paths, metadata = choose_time_folders(None)
    assert [path.name for path in intensity_paths] == ['T0000.tif']
    assert [path.name for path in value_paths] == ['T0000.tiff']
    assert metadata['names'] == ['T0000']


def test_flim_time_folders_match_names_skip_gaps_and_reopen(host,app,tmp_path,monkeypatch):
    import tifffile
    from weiview.scalar import scalar_time_import
    from weiview.scalar.lifetime_data import load_reference, save_reference
    from weiview.scalar.scalar_save import write_flim_tiff
    from weiview.time import time_host
    from weiview.time.time_dialog import TimeSelectionDialog
    from weiview.time.time_edit import append_time

    intensity,lifetime=volumes()
    folders=[tmp_path/name for name in ('Intensity','Lifetime')]
    for folder,dataset,missing in zip(folders,(intensity,lifetime),('T0010','T0012')):
        folder.mkdir()
        for name,index in [('T0095',2),('T0001',1),('T0000',0),(missing,3)]:
            tifffile.imwrite(folder/f'{name}.tiff',dataset.volume()[index])
    host.set_dataset(intensity)
    host.open_lifetime()
    monkeypatch.setattr(scalar_time_import, 'choose_time_folders',
                        lambda parent: scalar_time_import.scan_time_folders(*folders))
    host.scalar_workspace.sources_panel.time_action.trigger()
    wait(app,lambda:not host.busy and host.dataset.n_frames==3 and not host.lifetime_dialog.running)
    pane=host.scalar_workspace
    series=pane.controller.data['time_series']
    assert host.dataset.shape==(3,1,1,16,18)
    assert host.dataset.frame_times is None
    assert series['names']==['T0000','T0001','T0095']
    assert series['missing_intensity']==['T0012.tiff'] and series['missing_lifetime']==['T0010.tiff']
    assert 'T0012.tiff' in pane.sources_panel.time_notice.text()
    assert host.pages.currentWidget() is host.sections
    host.time_slider.setValue(2)
    wait(app,lambda:host.current_frame==pane.frame==2)
    assert 'T0095' in host.time_label.text() and pane.matches()
    np.testing.assert_array_equal(pane.controller.data['lifetime'][0],lifetime.volume()[2])
    np.testing.assert_array_equal(pane.controller.data['intensity'][0],intensity.volume()[2])

    config=tmp_path/'time.json'
    save_reference(config,pane.controller.data,pane.controller.result['config'])
    loaded,_=load_reference(config)
    assert loaded['time_dataset'].shape==host.dataset.shape
    np.testing.assert_array_equal(loaded['time_series']['values'],series['values'])
    tiff=tmp_path/'time.ome.tif'
    write_flim_tiff(tiff,pane.controller.data,'Lifetime','ns',intensity_series=host.dataset.data)
    with tifffile.TiffFile(tiff) as reopened:
        assert [s.axes for s in reopened.series]==['TYX','TYX']
        np.testing.assert_array_equal(reopened.series[1].asarray(),lifetime.volume()[:3])

    project=tmp_path/'time.weiview'
    host.save_to(project)
    host.arena_session.remember(project, update_open_directory=False)
    recent = next(entry for entry in host.arena_browser._history.entries if entry['path'] == str(project))
    assert recent['kind'] == 'project' and 'scalar_display' not in recent['display_metadata']
    legacy = dict(recent['display_metadata'], kind='project', scalar_display=pane.binding_record())
    host.open_recent_source(str(project), legacy)
    wait(app,lambda:not host.busy and host.scalar_workspace is not pane and
         host.lifetime_dialog.result is not None and not host.lifetime_dialog.running)
    assert host.project_path == project and host.current_frame==2 and host.scalar_workspace.matches()
    host.time_slider.setValue(0)
    wait(app,lambda:host.current_frame==host.scalar_workspace.frame==0)
    np.testing.assert_array_equal(host.lifetime_dialog.data['lifetime'][0],lifetime.volume()[0])

    pane=host.scalar_workspace
    region=(2,0,1,((2.,2.),(6.,2.),(6.,6.),(2.,6.)))
    assert pane.apply_mask_regions((region,))
    wait(app,lambda:not pane.controller.running)
    monkeypatch.setattr(TimeSelectionDialog,'exec_',lambda dialog:QtWidgets.QDialog.Accepted)
    host.delete_time_action.trigger()
    wait(app,lambda:not host.busy and host.dataset.n_frames==2)
    assert pane.matches() and pane.controller.data['time_series']['names']==['T0001','T0095']
    assert pane.controller.excluded_regions==((1,*region[1:]),)
    np.testing.assert_array_equal(pane.controller.data['lifetime'][0],lifetime.volume()[1])
    host.undo_action.trigger()
    assert pane.controller.excluded_regions==(region,) and host.dataset.n_frames==3

    source=VolumeDataset(host.dataset.volume(0),spacing=host.dataset.spacing,unit=host.dataset.unit,
                         channel_names=host.dataset.channel_names)
    existing=host.dataset
    time_host._start(host,lambda cancel:append_time(existing,source,cancel=cancel))
    wait(app,lambda:not host.busy and host.dataset.n_frames==4)
    host.set_frame(3)
    assert not pane.matches() and host.view.scalar_result is None
    assert '未配对寿命' in pane.controller.status.text()
    mixed_project=tmp_path/'mixed time.weiview'
    host.save_to(mixed_project)
    host.load_session(str(mixed_project))
    wait(app,lambda:not host.busy and host.scalar_workspace is not pane and
         host.lifetime_dialog.result is not None and not host.lifetime_dialog.running)
    assert host.current_frame==3 and not host.scalar_workspace.matches()
    host.set_frame(2)
    assert host.scalar_workspace.matches()
    np.testing.assert_array_equal(host.lifetime_dialog.data['lifetime'][0],lifetime.volume()[2])
    assert not host.errors


def test_time_folder_first_render_failure_keeps_the_applied_pair(host, app, tmp_path, monkeypatch):
    import tifffile
    from weiview.scalar import scalar_time_import
    from weiview.scalar.lifetime_dialog import LifetimeDialog

    intensity, lifetime = volumes()
    host.set_dataset(intensity)
    host._volume_sources = [source_entry(ds) for ds in (intensity, lifetime)]
    host.open_lifetime()
    pane = host.scalar_workspace
    pane.sources_panel.merge.click()
    wait(app, lambda: not host.busy and pane.matches() and not pane.controller.running)
    previous = pane.controller.result
    folders = [tmp_path / name for name in ('强度', '寿命')]
    for folder, dataset in zip(folders, (intensity, lifetime)):
        folder.mkdir()
        for frame in range(2):
            tifffile.imwrite(folder / f'T{frame:04}.tiff', dataset.volume()[frame])
    monkeypatch.setattr(scalar_time_import, 'choose_time_folders',
                        lambda parent: scalar_time_import.scan_time_folders(*folders))

    def failed_render(data, config, **kwargs):
        raise RuntimeError('Time pair display failed')

    with monkeypatch.context() as failure:
        failure.setattr(LifetimeDialog, 'calculate', staticmethod(failed_render))
        pane.sources_panel.time_action.trigger()
        wait(app, lambda: not host.busy and not host.lifetime_dialog.running)
    assert host.dataset is intensity and host.scalar_workspace is pane
    assert pane.controller.result is previous and len(host._volume_sources) == 2
    assert 'Time pair display failed' in host.errors.pop()

    pane.sources_panel.time_action.trigger()
    wait(app, lambda: not host.busy and host.scalar_workspace.matches() and not host.lifetime_dialog.running)
    assert host.dataset.n_frames == 2 and not host.errors
    host.set_frame(1)
    wait(app, lambda: not host.lifetime_dialog.running and host.scalar_workspace.matches())
    np.testing.assert_array_equal(host.lifetime_dialog.data['lifetime'][0], lifetime.volume()[1])


def test_flim_time_import_explains_numbered_z_slices_and_keeps_scene(host, app, tmp_path, monkeypatch):
    import tifffile
    from weiview.scalar import scalar_time_import

    intensity, lifetime = volumes()
    folders = [tmp_path / 'Intensity', tmp_path / 'Lifetime']
    for folder, dataset in zip(folders, (intensity, lifetime)):
        folder.mkdir()
        for index in range(2):
            tifffile.imwrite(folder / f'Z{index + 1:03}.tiff', dataset.volume()[index])
    host.set_dataset(intensity)
    host.scene_flim_button.click()
    pane = host.scalar_workspace
    monkeypatch.setattr(scalar_time_import, 'choose_time_folders',
                        lambda parent: scalar_time_import.scan_time_folders(*folders))
    pane.sources_panel.time_action.trigger()
    wait(app, lambda: not host.busy)
    assert host.dataset is intensity and host.scalar_workspace is pane
    assert len(host._volume_sources) == 1 and pane.controller.data is None
    assert len(host.errors) == 1 and 'Z 堆叠' in host.errors[0]


def test_flim_time_import_and_ome_export_keep_acquisition_seconds(host, app, tmp_path, monkeypatch):
    from weiview.data_io.data import load_dataset
    from weiview.scalar import scalar_save, scalar_time_import

    intensity, lifetime = volumes()
    times = (2.0, 7.5)
    origin = '2026-11-18T12:00:00'
    folders = [tmp_path / 'Intensity', tmp_path / 'Lifetime']
    for folder, dataset in zip(folders, (intensity, lifetime)):
        folder.mkdir()
        suffix = '.ome.tiff' if folder.name == 'Intensity' else '.tif'
        for index, elapsed in enumerate(times):
            unit, spacing = ('µm', (.25, .5, 1.)) if index == 0 else ('nm', (250, 500, 1000.))
            if folder.name == 'Lifetime':
                unit, spacing = 'nm', (250, 500, 2000.)
            axes = ['X', 'Y'] if folder.name == 'Intensity' else ['X', 'Y', 'Z']
            frame = VolumeDataset(dataset.volume()[index:index+1], frame_times=(elapsed,), time_origin=origin,
                                  unit=unit, spacing=spacing, spatial_provenance={'calibrated_axes': axes})
            save_dataset(folder / f'T{index:04}{suffix}', frame)
    host.set_dataset(intensity)
    host.scene_flim_button.click()
    monkeypatch.setattr(scalar_time_import, 'choose_time_folders',
                        lambda parent: scalar_time_import.scan_time_folders(*folders))
    host.scalar_workspace.sources_panel.time_action.trigger()
    wait(app, lambda: not host.busy)
    assert not host.errors
    assert host.dataset.shape == (2, 1, 1, 16, 18)
    assert host.dataset.frame_times == times and host.dataset.time_origin == origin
    assert host.dataset.unit == 'µm' and host.dataset.spacing == (.25, .5, 1.)
    assert host.dataset.spatial_provenance['calibrated_axes'] == ['X', 'Y']
    pane = host.scalar_workspace
    wait(app, lambda: pane.controller.result is not None and not pane.controller.running)
    assert pane.controller.data['time_series']['names'] == ['T0000', 'T0001']
    host.time_slider.setValue(1)
    wait(app, lambda: host.current_frame == pane.frame == 1 and not pane.controller.running)
    assert '7.5 s' in host.time_label.text()

    result = tmp_path / 'paired.ome.tiff'

    def select_volumes(dialog):
        dialog.options.button(2).setChecked(True)
        return dialog.Accepted

    monkeypatch.setattr(scalar_save.FlimSaveDialog, 'exec_', select_volumes)
    monkeypatch.setattr(scalar_save, 'choose_save_path', lambda *args: result)
    pane.save_button.click()
    wait(app, lambda: not host.busy)
    assert not host.errors
    for index, original in enumerate((intensity, lifetime)):
        reopened = load_dataset(result, series_index=index)
        assert reopened.frame_times == times and reopened.time_origin == origin
        assert reopened.spacing == (.25, .5, 1.) and reopened.unit == 'µm'
        assert reopened.spatial_provenance['calibrated_axes'] == ['X', 'Y']
        np.testing.assert_array_equal(reopened.data[:, 0, 0], original.volume()[:2])

    for folder, original, filename in zip(folders, (intensity, lifetime), ('T0001.ome.tiff', 'T0001.tif')):
        incompatible = VolumeDataset(original.volume()[1:2], spacing=(300, 500, 1000), unit='nm',
                                     spatial_provenance={'calibrated_axes': ['X', 'Y']},
                                     frame_times=(times[1],), time_origin=origin)
        save_dataset(folder / filename, incompatible)
    with pytest.raises(ValueError, match='T0001.*空间标定间距'):
        scalar_time_import.load_time_folders(*folders)


def test_same_scene_overlay_keeps_mismatched_input_as_separate_volume(host,app,tmp_path):
    a,b=volumes();host.set_dataset(a)
    path=tmp_path/'added.npy';save_dataset(path,b)
    shifted = tmp_path / 'shifted.npy'
    save_dataset(shifted, VolumeDataset(b.data, spacing=(2, 1, 1)))
    multiple_open.import_scene(host, [[str(path)], [str(shifted)]], overlay=True)
    wait(app,lambda:not host.busy)
    # The first read completion starts the existing channel-edit job.
    wait(app,lambda:not host.busy and host.dataset.n_channels==2)
    assert not host.errors and len(host._volume_sources) == 3
    np.testing.assert_array_equal(host.dataset.volume(c=1),b.volume())
    shifted_id = host._volume_sources[-1]['id']
    shifted_item = next(item for item in tree_items(host)
                        if item.data(0, QtCore.Qt.UserRole) == ('source', shifted_id))
    assert '未叠加' in shifted_item.text(0)
    assert '间距' in shifted_item.toolTip(0) and 'shifted.npy' in shifted_item.toolTip(0)
    assert '按体素索引对齐' not in shifted_item.toolTip(0)
    assert '已叠加 1 份' in host.statusBar().currentMessage()
    before=host.dataset;count=len(host._volume_sources)
    bad=tmp_path/'bad.npy';save_dataset(bad,VolumeDataset(np.ones((2,3,4),dtype=np.float32)))
    multiple_open.import_scene(host,[[str(bad)]],overlay=True)
    wait(app,lambda:not host.busy)
    assert host.dataset is before and len(host._volume_sources)==count+1
    assert not host.errors
    item=next(item for item in tree_items(host) if item.data(0,QtCore.Qt.UserRole)==('source',host._volume_sources[-1]['id']))
    assert '未叠加' in item.text(0) and 'XYZ 尺寸须一致' in item.toolTip(0)
    host.tree.itemActivated.emit(item,0)
    wait(app,lambda:not host.busy and host.dataset.shape[-3:]==(2,3,4))
    original=next(entry for entry in host._volume_sources if entry['dataset'] is before)
    multiple_open.open_scene_volume(host,original['id'])
    wait(app,lambda:not host.busy and host.dataset is before)
    assert not host.errors


def tree_items(host):
    iterator=QtWidgets.QTreeWidgetItemIterator(host.tree)
    while iterator.value() is not None:
        yield iterator.value()
        iterator+=1


def test_same_named_volumes_identify_their_sources_and_keep_keyboard_selection(host, app, tmp_path):
    datasets = volumes()
    paths = [tmp_path / session / 'result' / 'intensity.npy' for session in ('session-a', 'session-b')]
    for path, dataset in zip(paths, datasets):
        path.parent.mkdir(parents=True)
        save_dataset(path, dataset)
    host.set_dataset(datasets[0])
    host._volume_sources = [source_entry(ds, [path]) for ds, path in zip(datasets, paths)]
    for entry in host._volume_sources:
        entry['name'] = 'intensity'
    host.rebuild_tree()
    key_a, key_b = [('source', entry['id']) for entry in host._volume_sources]
    item_a, item_b = [host._scene_item_for_key(key) for key in (key_a, key_b)]
    assert 'session-a' in item_a.text(0) and 'session-b' in item_b.text(0)

    host.tree.setCurrentItem(item_b)
    QtTest.QTest.keyClick(host.tree, QtCore.Qt.Key_Return)
    wait(app, lambda: not host.busy and host.dataset is datasets[1])
    host.scene_delete.click()
    wait(app, lambda: not host.busy and host.dataset is datasets[0])
    assert host.tree.currentItem().data(0, QtCore.Qt.UserRole) == key_a
    assert host.tree.currentItem().isSelected()
    assert all(path.exists() for path in paths)


def test_remove_flim_source_and_active_volume_from_workspace(host,app,tmp_path):
    a,b=volumes()
    paths=[tmp_path/'intensity.tiff',tmp_path/'lifetime.tiff']
    for ds,path in zip((a,b),paths):
        save_dataset(path,ds)
    multiple_open.import_scene(host,[[str(path)] for path in paths])
    wait(app,lambda:not host.busy)
    pane=host.scalar_workspace
    pane.sources_panel.merge.click()
    wait(app,lambda:not host.busy and pane.controller.result is not None and not pane.controller.running)
    intensity=host.dataset
    value=host._volume_sources[1]
    item=host._scene_item_for_key(('source',value['id']))
    host.tree.setCurrentItem(item)
    assert host.scene_delete.isEnabled() and host.scene_delete.text()=='移除'
    host.scene_delete.click()
    assert host.dataset is intensity and host.scalar_workspace is None
    assert host.view.scalar_result is None and len(host._volume_sources)==1
    item=host._scene_item_for_key(('scene','volume'))
    menu=host.scene_context_menu(item)
    next(action for action in menu.actions() if action.text()=='从工作区移除').trigger()
    menu.deleteLater()
    assert host.dataset is None and host.view.image is None and host.sections.dataset is None
    assert not host._volume_sources and host.pages.currentWidget() is host.empty
    assert all(path.exists() for path in paths) and not host.errors


def test_remove_multiple_volumes_activates_remaining_scene(host,app,tmp_path):
    a,b=volumes()
    host.set_dataset(a)
    paths=[tmp_path/'other.npy',tmp_path/'last.npy']
    save_dataset(paths[0],b)
    save_dataset(paths[1],VolumeDataset(np.ones((3,8,8)),name='last'))
    multiple_open.import_scene(host,[[str(path)] for path in paths])
    wait(app,lambda:not host.busy)
    remaining=host._volume_sources[-1]
    host._scene_item_for_key(('scene','volume')).setSelected(True)
    host._scene_item_for_key(('source',host._volume_sources[1]['id'])).setSelected(True)
    host.scene_delete.click()
    assert host.dataset is remaining['dataset'] and host._volume_sources==[remaining]
    assert all(path.exists() for path in paths) and not host.errors


def test_removal_confirms_keyframes_in_active_retained_and_archived_volumes(host, app, tmp_path, monkeypatch):
    from weiview.animation.animation import AnimationDialog

    paths = [tmp_path / name for name in ('animated.npz', 'other.npz')]
    for path, dataset in zip(paths, volumes()):
        save_dataset(path, dataset)
    multiple_open.import_scene(host, [[str(path)] for path in paths], show_flim=False)
    wait(app, lambda: not host.busy)
    first, second = [entry['id'] for entry in host._volume_sources]
    dialog = AnimationDialog(host)
    dialog.record()
    dialog.deleteLater()
    assert len(host.keyframes) == 1 and not host.objects and not host.measurement_records

    calls = []
    answer = QtWidgets.QMessageBox.No

    def confirm(parent, title, message, buttons, default):
        assert default == QtWidgets.QMessageBox.No
        calls.append(message)
        return answer

    monkeypatch.setattr(QtWidgets.QMessageBox, 'question', confirm)

    def remove_animated():
        host.tree.setCurrentItem(host._scene_item_for_key(('source', first)))
        host.scene_delete.click()
        wait(app, lambda: not host.busy)

    remove_animated()
    assert len(calls) == 1 and len(host.keyframes) == 1
    assert [entry['id'] for entry in host._volume_sources] == [first, second]

    multiple_open.open_scene_volume(host, second)
    wait(app, lambda: not host.busy)
    remove_animated()
    assert len(calls) == 2 and host._volume_sources[0]['scene'][0]['keyframes']

    project = tmp_path / 'volumes.weiview'
    host.save_to(project)
    host.load_session(str(project))
    wait(app, lambda: not host.busy)
    assert host._volume_sources[0]['dataset'] is None
    remove_animated()
    assert len(calls) == 3 and 'project_snapshot' in host._volume_sources[0]

    answer = QtWidgets.QMessageBox.Yes
    remove_animated()
    assert len(calls) == 4 and [entry['id'] for entry in host._volume_sources] == [second]
    assert all(path.is_file() for path in paths) and project.is_file() and not host.errors


def test_switch_project_can_save_discard_or_keep_committed_roi(host, app, tmp_path, monkeypatch):
    first, second = volumes()
    path_a, path_b = (tmp_path / name for name in ('first.weiview', 'second.weiview'))
    host.set_dataset(first)
    host.save_to(path_a)
    host.set_dataset(second)
    host.save_to(path_b)
    host.load_session(path_a)
    wait(app, lambda: not host.busy and host.project_path == path_a)

    decisions = iter((QtWidgets.QMessageBox.Cancel, QtWidgets.QMessageBox.Save,
                      QtWidgets.QMessageBox.Save, QtWidgets.QMessageBox.Discard))
    prompts = []

    def decide(dialog):
        prompts.append(dialog.windowTitle())
        return next(decisions)

    monkeypatch.setattr(QtWidgets.QMessageBox, 'exec_', decide)
    host.load_path(path_b)
    wait(app, lambda: not host.busy and host.project_path == path_b)
    assert not prompts
    host.load_path(path_a)
    wait(app, lambda: not host.busy and host.project_path == path_a)

    host._apply_slice_roi((0, 1), ((2, 8), (3, 9)))
    saved_roi = host.roi_bounds()
    host.load_path(path_b)
    assert len(prompts) == 1 and not host.busy and host.project_path == path_a
    assert host.roi_bounds() == saved_roi

    def cannot_save(*args, **kwargs):
        raise OSError('cannot write project')

    with monkeypatch.context() as failed_save:
        failed_save.setattr(host, 'save_to', cannot_save)
        host.load_path(path_b)
        wait(app, lambda: not host.busy)
    assert len(prompts) == 2 and host.project_path == path_a and host.roi_bounds() == saved_roi
    assert 'cannot write project' in host.errors.pop()

    host.load_path(path_b)
    wait(app, lambda: not host.busy and host.project_path == path_b)
    assert len(prompts) == 3
    host.load_path(path_a)
    wait(app, lambda: not host.busy and host.project_path == path_a)
    assert host.roi_bounds() == saved_roi

    host.clear_roi()
    host.load_path(path_b)
    wait(app, lambda: not host.busy and host.project_path == path_b)
    assert len(prompts) == 4
    host.load_path(path_a)
    wait(app, lambda: not host.busy and host.project_path == path_a)
    assert host.roi_bounds() == saved_roi and not host.errors


def test_project_keeps_current_snapshot_and_opens_lazy_replacement(host,app,tmp_path,monkeypatch):
    intensity,_=volumes()
    paths=[tmp_path/'当前.npz',tmp_path/'另一体积.tiff']
    other=VolumeDataset(np.full((3,7,9),42,dtype=np.uint16),name='另一体积')
    for path,ds in zip(paths,(intensity,other)):
        save_dataset(path,ds)
    multiple_open.import_scene(host,[[str(path)] for path in paths],show_flim=False)
    wait(app,lambda:not host.busy)
    first,second=[entry['id'] for entry in host._volume_sources]
    host.channels[0]['opacity']=.41
    project=tmp_path/'多体积.weiview';host.save_to(project)
    save_dataset(paths[0],VolumeDataset(intensity.volume()+1000))

    host.load_session(str(project));wait(app,lambda:not host.busy)
    saved=host.dataset
    item=host._scene_item_for_key(('source',first))
    assert item.text(0).endswith(' · 当前') and host._volume_sources[0]['dataset'] is saved
    host.tree.itemActivated.emit(item,0)
    assert not host.busy and host.dataset is saved and host.channels[0]['opacity']==.41
    np.testing.assert_array_equal(saved.volume(),intensity.volume())
    assert host._volume_sources[1]['dataset'] is None

    paths[1].unlink()
    host.tree.setCurrentItem(item);host.scene_delete.click()
    wait(app,lambda:not host.busy)
    assert host.dataset is saved and [entry['id'] for entry in host._volume_sources]==[first,second]
    assert host.errors and paths[1].name in host.errors[-1]
    host.errors.clear()

    save_dataset(paths[1],other)
    from threading import Event
    reading=Event()
    def cancellable_read(paths,*,cancel):
        reading.set()
        deadline=QtCore.QDeadlineTimer(6000)
        from time import sleep
        while not cancel() and not deadline.hasExpired():sleep(.005)
        if not cancel():raise RuntimeError('Cancellation was not requested')
        raise InterruptedError()
    with monkeypatch.context() as patch:
        from weiview.data_io import multiple_data
        patch.setattr(multiple_data,'read_source',cancellable_read)
        host.scene_delete.click();wait(app,reading.is_set)
        assert host.busy and host.dataset is saved and len(host._volume_sources)==2
        host.open_operation.dialog.cancel_button.click();wait(app,lambda:not host.busy)
    assert host.dataset is saved and [entry['id'] for entry in host._volume_sources]==[first,second]

    host.scene_delete.click()
    wait(app,lambda:not host.busy)
    assert [entry['id'] for entry in host._volume_sources]==[second]
    assert host._scene_item_for_key(('source',second)).text(0).endswith(' · 当前')
    np.testing.assert_array_equal(host.dataset.volume(),other.volume())
    assert all(path.exists() for path in paths) and not host.errors


@pytest.mark.parametrize('archived', (False, True))
def test_remove_active_volume_keeps_it_if_replacement_flim_fails(host, app, tmp_path, monkeypatch, archived):
    from weiview.scalar.lifetime_dialog import LifetimeDialog

    candidate, lifetime = volumes()
    original = VolumeDataset(candidate.volume() + 50, name='待移除体积')
    datasets = (original, candidate, lifetime)
    paths = [tmp_path / name for name in ('original.npz', 'candidate.npz', 'lifetime.npz')]
    for ds, path in zip(datasets, paths):
        save_dataset(path, ds)
        ds.source = str(path)
    host.set_dataset(candidate)
    host._volume_sources = [source_entry(ds) for ds in datasets]
    original_id, candidate_id, lifetime_id = [entry['id'] for entry in host._volume_sources]
    host.open_lifetime()
    pane = host.scalar_workspace
    panel = pane.sources_panel
    panel.intensity.setCurrentIndex(1)
    panel.value.setCurrentIndex(2)
    panel.merge.click()
    wait(app, lambda: not host.busy and pane.matches() and not pane.controller.running)
    host.show_slice_plane('XY')
    host._apply_slice_roi((0, 1), ((2, 8), (3, 9)))
    candidate_roi = host.roi_state()
    multiple_open.open_scene_volume(host, original_id)
    wait(app, lambda: not host.busy and host.dataset is original)
    host.show_slice_plane('XZ')
    host._apply_slice_roi((0, 2), ((4, 12), (1, 3)))
    original_roi = host.roi_state()
    if archived:
        project = tmp_path / 'replacement.weiview'
        host.save_to(project)
        host.load_session(str(project))
        wait(app, lambda: not host.busy)
    original = host.dataset
    entry = host._volume_sources[1]
    saved_key = 'project_snapshot' if archived else 'scene'
    saved = entry[saved_key]
    host.tree.setCurrentItem(host._scene_item_for_key(('scene', 'volume')))

    def fail(data, config, **kwargs):
        raise RuntimeError('Replacement FLIM display failed')

    with monkeypatch.context() as failure:
        failure.setattr(LifetimeDialog, 'calculate', staticmethod(fail))
        host.scene_delete.click()
        wait(app, lambda: not host.busy and not (host.lifetime_dialog and host.lifetime_dialog.running))
    assert host.dataset is original and host.roi_state() == original_roi
    assert host.sections.visible_planes() == ('XZ',) and entry[saved_key] is saved
    assert [item['id'] for item in host._volume_sources] == [original_id, candidate_id, lifetime_id]
    assert 'Replacement FLIM display failed' in host.errors.pop()

    host.scene_delete.click()
    wait(app, lambda: not host.busy and host.scalar_workspace is not None and host.scalar_workspace.matches())
    assert [item['id'] for item in host._volume_sources] == [candidate_id, lifetime_id]
    assert host.roi_state() == candidate_roi and host.sections.visible_planes() == ('XY',)
    np.testing.assert_array_equal(host.lifetime_dialog.data['lifetime'], lifetime.volume())
    assert all(path.is_file() for path in paths) and not host.errors


def test_removal_does_not_read_the_lifetime_binding_it_will_discard(host, app, tmp_path, monkeypatch):
    from weiview.scalar import lifetime_data

    intensity, value = volumes()
    host.set_dataset(intensity)
    host._volume_sources = [source_entry(intensity), source_entry(value)]
    intensity_id, value_id = [entry['id'] for entry in host._volume_sources]
    host.open_lifetime()
    host.scalar_workspace.sources_panel.merge.click()
    wait(app, lambda: not host.busy and host.scalar_workspace.matches())
    multiple_open.open_scene_volume(host, value_id)
    wait(app, lambda: not host.busy and host.dataset is value)
    project = tmp_path / 'paired.weiview'
    host.save_to(project)
    host.load_session(str(project))
    wait(app, lambda: not host.busy)
    saved = host._volume_sources[0]['project_snapshot'][2]['state']['scalar_display']
    assert saved['value_entry_id'] == value_id

    def unavailable(*args, **kwargs):
        raise OSError('The removed lifetime source must not be read')

    monkeypatch.setattr(lifetime_data, 'load_project_scalar', unavailable)
    host.tree.setCurrentItem(host._scene_item_for_key(('scene', 'volume')))
    host.scene_delete.click()
    wait(app, lambda: not host.busy)
    assert [item['id'] for item in host._volume_sources] == [intensity_id]
    assert host.scalar_workspace is None and not host.errors
    np.testing.assert_array_equal(host.dataset.volume(), intensity.volume())


def test_flim_pairs_on_different_grids_keep_independent_scenes(host,app,tmp_path):
    a,b=volumes()
    host.set_dataset(a)
    host._volume_sources=[source_entry(a),source_entry(b)]
    host.open_lifetime();pane=host.scalar_workspace
    pane.controller.opacity.setText('0.42')
    pane.sources_panel.merge.click()
    wait(app,lambda:pane.controller.result is not None and not pane.controller.running and not host.busy)
    config=pane.controller.result['config'].copy()
    paths=[]
    for label,values in [('intensity',a.volume()[:-1]+11),('lifetime',b.volume()[:-1]+.1)]:
        path=tmp_path/f'{label}.tiff'
        save_dataset(path,VolumeDataset(values,name=label))
        paths.append([str(path)])
    multiple_open.import_scene(host,paths,overlay=True)
    wait(app,lambda:not host.busy)
    assert host.dataset is a and len(host._volume_sources)==4
    pane.sources_panel.intensity.setCurrentIndex(2)
    pane.sources_panel.value.setCurrentIndex(3)
    pane.sources_panel.merge.click()
    wait(app,lambda:not host.busy and host.dataset.shape[-3:]==(4,16,18)
         and host.scalar_workspace.controller.result is not None and not host.scalar_workspace.controller.running)
    np.testing.assert_array_equal(host.scalar_workspace.controller.data['lifetime'],b.volume()[:-1]+.1)
    multiple_open.open_scene_volume(host,host._volume_sources[0]['id'])
    wait(app,lambda:not host.busy and host.dataset is a and host.scalar_workspace.controller.result is not None
         and not host.scalar_workspace.controller.running)
    assert host.scalar_workspace.controller.result['config']==config
    np.testing.assert_array_equal(host.scalar_workspace.controller.data['lifetime'],b.volume())
    assert not host.errors


def test_independent_windows_keep_parent_scene(host,app,tmp_path):
    a,b=volumes();host.set_dataset(a);before=host.dataset
    paths=[]
    for i,ds in enumerate((a,b)):
        p=tmp_path/f'window{i}.npy';save_dataset(p,ds);paths.append(str(p))
    multiple_open.open_windows(host,paths)
    windows=list(app._weiview_data_windows)
    for w in windows:w.errors=[];w.error=w.errors.append;w.resource_monitor.stop()
    wait(app,lambda:all(not w.busy and w.dataset is not None for w in windows))
    assert host.dataset is before and len(windows)==2 and all(not w.errors for w in windows)
    assert windows[0].dataset is not windows[1].dataset
    for w in windows:w.close()
    app.sendPostedEvents(None,QtCore.QEvent.DeferredDelete)


def test_project_reopens_source_catalog_and_applied_pair(host,app,tmp_path):
    a,b=volumes();paths=[]
    for i,ds in enumerate((a,b)):
        p=tmp_path/f'pair{i}.npy';save_dataset(p,ds);paths.append(str(p))
    multiple_open.import_scene(host,[[p] for p in paths])
    wait(app,lambda:not host.busy)
    pane=host.scalar_workspace;pane.sources_panel.merge.click()
    wait(app,lambda:not host.busy and pane.controller.result is not None and not pane.controller.running)
    project=tmp_path/'flim.weiview';host.save_to(project)
    host.load_session(str(project))
    wait(app,lambda:not host.busy and host.scalar_workspace is not None and host.scalar_workspace.controller.result is not None and not host.scalar_workspace.controller.running)
    assert not host.errors and len(host._volume_sources)==2
    assert host._volume_sources[0]['dataset'] is host.dataset and host._volume_sources[1]['dataset'] is None
    np.testing.assert_array_equal(host.scalar_workspace.controller.data['lifetime'],b.volume())
    host.scalar_workspace.sources_panel.merge.click()
    wait(app,lambda:not host.busy and host.scalar_workspace.controller.result is not None and not host.scalar_workspace.controller.running)
    assert not host.errors


def test_project_restores_an_inactive_flim_scene_after_sources_move(host,app,tmp_path):
    from weiview.spots.spot_edit import edit_spot

    intensity,lifetime=volumes()
    paths=[tmp_path/name for name in ('强度.npz','寿命.npz','另一体积.npz')]
    other=VolumeDataset(np.full((3,8,9),42,dtype=np.uint16),name='另一体积')
    for path,dataset in zip(paths,(intensity,lifetime,other)):
        save_dataset(path,dataset)
    multiple_open.import_scene(host,[[str(path)] for path in paths]);wait(app,lambda:not host.busy)
    active_id,_,other_id=[entry['id'] for entry in host._volume_sources]
    pane=host.scalar_workspace
    pane.sources_panel.merge.click()
    wait(app,lambda:not host.busy and pane.controller.result is not None and not pane.controller.running)
    pane.controller.opacity.setText('0.42')
    pane.controller.apply_display()
    wait(app,lambda:not host.busy and not pane.controller.running)
    opacity=pane.controller.result['config']['opacity']
    assert opacity==.42
    empty=dict(rows=[],points=np.empty((0,3)),radii=np.empty(0))
    result=edit_spot(empty,host.dataset.volume(),host.dataset.spacing,None,point=(3,4,2),radius=1.)
    spot=host.accept_result('spots',result,0,0,{},name='第一个体积的斑点')
    multiple_open.open_scene_volume(host,other_id);wait(app,lambda:not host.busy)
    assert host.dataset.shape[-3:]==(3,8,9) and not host.objects
    project=tmp_path/'多体积.weiview';host.save_to(project)
    paths[0].rename(tmp_path/'移动后的强度.npz')
    paths[1].rename(tmp_path/'移动后的寿命.npz')
    host.load_session(str(project));wait(app,lambda:not host.busy)
    assert host._volume_sources[0]['dataset'] is None and not host.errors

    copy=tmp_path/'另存为.weiview';host._save_project_to(copy);wait(app,lambda:not host.busy)
    assert host.project_path==copy and host._volume_sources[0]['dataset'] is None
    archive=project.with_suffix('.objects.npz')
    archive.rename(tmp_path/'移动后的对象包.npz')
    host.tree.itemActivated.emit(host._scene_item_for_key(('source',active_id)),0)
    wait(app,lambda:not host.busy and (bool(host.errors) or host.scalar_workspace is not None
         and host.scalar_workspace.controller.result is not None and not host.scalar_workspace.controller.running))
    assert not host.errors
    np.testing.assert_array_equal(host.dataset.volume(),intensity.volume())
    np.testing.assert_array_equal(host.scalar_workspace.controller.data['lifetime'],lifetime.volume())
    assert host.scalar_workspace.controller.result['config']['opacity']==opacity and len(host.objects)==1
    assert host.objects[0]['scene_uid']==spot['scene_uid']
    np.testing.assert_array_equal(host.objects[0]['result']['points'],result['points'])
    host.load_session(str(copy));wait(app,lambda:not host.busy)
    item=host._scene_item_for_key(('source',active_id))
    assert '工程快照' in item.toolTip(0)
    host.tree.itemActivated.emit(item,0)
    wait(app,lambda:not host.busy and host.scalar_workspace is not None
         and host.scalar_workspace.controller.result is not None and not host.scalar_workspace.controller.running)
    assert host.project_path==copy and host.objects[0]['scene_uid']==spot['scene_uid'] and not host.errors


def test_volume_switch_resets_the_inspector_and_restores_its_own_object(host, app):
    from weiview.spots.spot_edit import edit_spot

    first, other = volumes()
    host.set_dataset(first)
    host._volume_sources = [source_entry(first), source_entry(other)]
    first_id, other_id = (entry['id'] for entry in host._volume_sources)
    empty = dict(rows=[], points=np.empty((0, 3)), radii=np.empty(0))
    result = edit_spot(empty, first.volume(), first.spacing, None, point=(3, 4, 2), radius=1.)
    selected = host.accept_result('spots', result, 0, 0, {}, name='起始斑点')
    another = edit_spot(empty, first.volume(), first.spacing, None, point=(9, 8, 2), radius=1.)
    host.accept_result('spots', another, 0, 0, {}, name='最后创建的斑点')
    host.tree.setCurrentItem(host._scene_item_for_key(('object', selected['id'])))
    host.view.selection.set_selection({selected['id']: [1]}, emit=True)
    host.scene_scope.setCurrentIndex(1)
    host.show_statistics()
    host.stats_filter.setText('起始筛选')
    host.colorbar_toggle.setChecked(True)
    host.view.scene_text.configure(dict(enabled=True, mode='id', scope='all'))

    other_item = host._scene_item_for_key(('source', other_id))
    host.tree.setCurrentItem(other_item)
    host.tree.itemActivated.emit(other_item, 0)
    wait(app, lambda: not host.busy and host.dataset is other)
    assert not host.stats_filter.text() and not host.stats_model.rowCount()
    assert '选择场景' in host.object_info.text() and not host.instance_edit_button.isEnabled()
    assert not host.object_opacity.isEnabled()
    assert host.editor_tabs.currentIndex() == 0 and not host.scene_scope.currentData()
    assert not host.colorbar_toggle.isChecked()
    assert not host.view.scene_text.parameters()['enabled']

    host.tree.itemActivated.emit(host._scene_item_for_key(('source', first_id)), 0)
    wait(app, lambda: not host.busy and host.dataset is first)
    restored = host.selected_object()
    assert restored['scene_uid'] == selected['scene_uid']
    assert '起始斑点' in host.object_info.text() and host.object_opacity.isEnabled()
    assert host.editor_tabs.currentIndex() == 2 and host.scene_scope.currentData()
    assert host.view.selection.selection() == {restored['id']: (1,)}
    assert host.colorbar_toggle.isChecked() and host.view.scene_text.parameters()['enabled']
    host.show_statistics()
    assert host.stats_model.source_rows() is restored['result']['rows']
    assert not host.errors


def test_project_reopen_respects_explicitly_cleared_object_selection(host, app, tmp_path):
    from weiview.spots.spot_edit import edit_spot

    first, _ = volumes()
    host.set_dataset(first)
    empty = dict(rows=[], points=np.empty((0, 3)), radii=np.empty(0))
    result = edit_spot(empty, first.volume(), first.spacing, None, point=(3, 4, 2), radius=1.)
    host.accept_result('spots', result, 0, 0, {}, name='工程中的斑点')
    host.tree.clearSelection()
    host.tree.setCurrentItem(None)
    assert host.selected_object() is None
    project = tmp_path / '无选中对象.weiview'
    host.save_to(project)

    host.load_session(str(project))
    wait(app, lambda: not host.busy and host.project_path == project)
    assert len(host.objects) == 1 and host.selected_object() is None
    assert '选择场景' in host.object_info.text() and not host.object_opacity.isEnabled()
    assert not host.scene_edit_button.isEnabled() and not host.errors
    host.tree.setCurrentItem(host._scene_item_for_key(('object', host.objects[0]['id'])))
    assert '工程中的斑点' in host.object_info.text() and host.object_opacity.isEnabled()


def test_invalid_roi_draft_keeps_the_visible_selection_on_save_and_volume_switch(host, app, tmp_path, monkeypatch):
    from weiview.app import save_paths
    from weiview.data_io.data import load_project

    first, second = volumes()
    first_path, second_path = (tmp_path / name for name in ('first.npz', 'second.npz'))
    save_dataset(first_path, first)
    save_dataset(second_path, second)
    multiple_open.import_scene(host, [[str(first_path)], [str(second_path)]], show_flim=False)
    wait(app, lambda: not host.busy)
    original_id, other_id = [entry['id'] for entry in host._volume_sources]
    host.show_slice_plane('XY')
    host._apply_slice_roi((0, 1), ((2, 8), (3, 9)))
    expected = ((2, 8), (3, 9), (0, 4))

    host.roi_fields[0][0].setValue(11)
    app.processEvents()
    assert host.sections.display_roi == expected
    assert not host.roi_draft_warning.isHidden()
    project = tmp_path / 'draft.weiview'
    host._save_project_to(project)
    wait(app, lambda: not host.busy)
    _, state = load_project(project)
    assert state['roi'] == [[2, 8], [3, 9], [0, 4]]
    assert state['clip_enabled'] and host.roi_fields[0][0].value() == 11

    monkeypatch.setattr(save_paths, 'choose_save_path', lambda *args: pytest.fail('invalid ROI accepted'))
    host.export_data(roi_only=True)
    assert len(host.errors) == 1 and 'ROI' in host.errors.pop()

    host.tree.itemActivated.emit(host._scene_item_for_key(('source', other_id)), 0)
    wait(app, lambda: not host.busy)
    np.testing.assert_array_equal(host.dataset.volume(), second.volume())
    assert host.sections.display_roi is None and host.roi_draft_warning.isHidden()
    host.tree.itemActivated.emit(host._scene_item_for_key(('source', original_id)), 0)
    wait(app, lambda: not host.busy)
    assert host.sections.display_roi == expected and tuple(host.roi_bounds()) == expected
    assert host.sections.visible_planes() == ('XY',) and not host.errors


def test_project_and_volume_switch_keep_independent_slice_viewports(host, app, tmp_path):
    from weiview.app.snapshot import snapshot_scale_context, snapshot_scale_regions

    intensity, other = volumes()
    intensity.spacing, intensity.unit = (.23, .37, 1.2), 'µm'
    host.set_dataset(intensity)
    host._volume_sources = [source_entry(intensity), source_entry(other)]
    first, second = [entry['id'] for entry in host._volume_sources]
    host.resize(1080, 760)
    host.show()
    roi = ((2, 15), (2, 13), (0, 4))
    host._apply_slice_roi((0, 1), roi[:2])
    canvases = host.sections.canvases

    def viewport_center(canvas):
        viewport = canvas.viewport()
        return canvas.mapToScene(QtCore.QPoint(viewport.width() // 2, viewport.height() // 2))

    saved = {}
    for plane, factor in (('XZ', 2.1), ('XY', 1.8)):
        host.show_slice_plane(plane)
        QtTest.QTest.qWait(35)
        canvas = canvases[plane]
        anchor = canvas.viewport().rect().center() + QtCore.QPoint(30, 22)
        canvas.zoom_at(anchor, factor)
        canvas.centerOn(viewport_center(canvas) + QtCore.QPointF(.4, .3))
        saved[plane] = canvas.transform().m11(), viewport_center(canvas)

    def assert_view(plane):
        assert host.sections.visible_planes() == (plane,) and host.sections.display_roi == roi
        canvas = canvases[plane]
        scale, center = saved[plane]
        assert not canvas.auto_fit and canvas.transform().m11() == pytest.approx(scale)
        restored = viewport_center(canvas)
        assert (restored - center).manhattanLength() < 2.1 / scale
        unit, planes, _ = snapshot_scale_context(host, True)
        size = host.sections.width(), host.sections.height()
        (_, units_per_pixel, reference, section), = snapshot_scale_regions(host, *size, planes, size)
        assert (unit, reference, section) == ('µm', 'slice', plane)
        assert units_per_pixel == pytest.approx(1 / scale)

    project = tmp_path / 'slice-viewports.weiview'
    host.save_to(project)
    multiple_open.open_scene_volume(host, second)
    wait(app, lambda: not host.busy and host.dataset is other)
    multiple_open.open_scene_volume(host, first)
    wait(app, lambda: not host.busy and host.dataset is intensity)
    QtTest.QTest.qWait(35)
    assert_view('XY')

    host.resize(960, 620)
    host.load_session(str(project))
    wait(app, lambda: not host.busy and host.project_path == project)
    QtTest.QTest.qWait(35)
    assert_view('XY')
    host.show_slice_plane('XZ')
    QtTest.QTest.qWait(35)
    assert_view('XZ')
    host.sections.reset_buttons['XZ'].click()
    assert canvases['XZ'].auto_fit and host.sections.display_roi == roi and not host.errors


def test_save_shortcut_stays_with_the_workspace_after_switch_and_save_as(host,app,tmp_path,monkeypatch):
    import json
    from weiview.app import save_paths

    intensity,_=volumes()
    other=VolumeDataset(np.full((3,7,9),42,dtype=np.uint16),name='第二体积')
    paths=[tmp_path/'first.npz',tmp_path/'second.npz']
    for path,dataset in zip(paths,(intensity,other)):
        save_dataset(path,dataset)
    multiple_open.import_scene(host,[[str(path)] for path in paths],show_flim=False)
    wait(app,lambda:not host.busy)
    first,second=[entry['id'] for entry in host._volume_sources]
    original=tmp_path/'工程.weiview'
    host.show_slice_plane('XZ')
    host.sections.set_position((4,6,1))
    host._save_project_to(original);wait(app,lambda:not host.busy)
    host.load_session(str(original));wait(app,lambda:not host.busy)
    assert host.pages.currentWidget() is host.sections
    assert host.sections.visible_planes()==('XZ',) and host.sections.indices==[4,6,1]
    assert host.sections.reset_buttons['XZ'].toolButtonStyle()==QtCore.Qt.ToolButtonTextBesideIcon

    def history_shape(path):
        return next(row['display_metadata']['shape'] for row in host.arena_browser._history.entries
                    if row['path']==str(path))

    def switch_to(identity):
        host.tree.itemActivated.emit(host._scene_item_for_key(('source',identity)),0)
        wait(app,lambda:not host.busy)

    archive=host._project_objects_file
    assert history_shape(original)==list(intensity.shape)
    assert host._volume_sources[1]['dataset'] is None
    switch_to(second)
    assert host.project_path==original and host._project_objects_file==archive
    assert host.dataset.shape==other.shape and history_shape(original)==list(intensity.shape)
    host.set_view('section')
    host.sections.set_position((2,4,1))

    unexpected_save_as=[]
    with monkeypatch.context() as patch:
        patch.setattr(host,'save_project_as',lambda:unexpected_save_as.append(True))
        host.save_project_action.trigger();wait(app,lambda:not host.busy)
    old_content=original.read_bytes()
    old_state=json.loads(old_content)['state']
    assert not unexpected_save_as and old_state['active_volume_id']==second
    assert old_state['objects_file']==archive and history_shape(original)==list(other.shape)

    copied=tmp_path/'副本.weiview'
    monkeypatch.setattr(save_paths,'choose_save_path',lambda *args:copied)
    host.save_project_as();wait(app,lambda:not host.busy)
    copy_archive=host._project_objects_file
    switch_to(first)
    assert host.project_path==copied and host._project_objects_file==copy_archive
    assert history_shape(copied)==list(other.shape)
    assert host.sections.visible_planes()==('XZ',) and host.sections.indices==[4,6,1]
    host.gamma.setValue(1.7);host.apply_display()
    host.save_project_action.trigger();wait(app,lambda:not host.busy)
    new_state=json.loads(copied.read_bytes())['state']
    assert new_state['active_volume_id']==first and new_state['objects_file']==copy_archive
    assert original.read_bytes()==old_content and history_shape(copied)==list(intensity.shape)
    host.load_session(str(copied));wait(app,lambda:not host.busy)
    np.testing.assert_array_equal(host.dataset.volume(),intensity.volume())
    assert host.channels[0]['gamma']==1.7 and not host.errors
    assert host.sections.visible_planes()==('XZ',) and host.sections.indices==[4,6,1]
    switch_to(second)
    assert host.pages.currentWidget() is host.sections
    assert host.sections.visible_planes()==('XY','XZ','YZ') and host.sections.indices==[2,4,1]
    assert all(button.toolButtonStyle()==QtCore.Qt.ToolButtonIconOnly for button in host.sections.reset_buttons.values())


def test_flim_blocks_known_grid_conflicts_without_discarding_current_pair(host, app):
    intensity, lifetime = volumes()
    wrong_shape = VolumeDataset(np.ones((2, 3, 4), dtype=np.float32), name='different grid')
    wrong_spacing = VolumeDataset(lifetime.volume(), spacing=(2, 1, 1), unit=intensity.unit, name='different calibration')
    alternate = VolumeDataset(lifetime.volume() + 0.4, name='alternate lifetime')
    host.set_dataset(intensity)
    sources = (intensity, lifetime, wrong_shape, wrong_spacing, alternate)
    host._volume_sources = [source_entry(ds) for ds in sources]
    host.open_lifetime()
    pane = host.scalar_workspace
    panel = pane.sources_panel
    panel.merge.click()
    wait(app, lambda: not host.busy and pane.controller.result is not None and not pane.controller.running)
    applied = pane.controller.result
    assert panel.pair_label.text() == '已配对 · Intensity + Lifetime'

    panel.value.setCurrentIndex(2)
    assert not panel.merge.isEnabled()
    assert '18 × 16 × 5' in panel.hint.text() and '4 × 3 × 2' in panel.hint.text()
    panel.value.setCurrentIndex(3)
    assert not panel.merge.isEnabled() and '标定' in panel.hint.text()
    panel.merge.click()
    assert pane.controller.result is applied and host.dataset is intensity and not host.errors
    assert len(host._volume_sources) == len(sources)
    assert panel.pair_label.text() == '已配对 · Intensity + Lifetime'
    panel.value.setCurrentIndex(4)
    assert panel.merge.isEnabled() and not panel.hint.text()
    panel.merge.click()
    wait(app, lambda: not host.busy and pane.controller.result is not None and not pane.controller.running)
    assert panel.pair_label.text() == '已配对 · Intensity + alternate lifetime'
    np.testing.assert_array_equal(pane.controller.data['lifetime'], alternate.volume())


def test_failed_merge_keeps_applied_result(host,app,tmp_path):
    a,b=volumes();host.set_dataset(a);host._volume_sources=[source_entry(a),source_entry(b)]
    host.open_lifetime();p=host.scalar_workspace;p.sources_panel.merge.click()
    wait(app,lambda:not host.busy and p.controller.result is not None and not p.controller.running)
    old=p.controller.result
    bad=VolumeDataset(np.ones((2,3,4),dtype=np.float32),name='bad')
    path = tmp_path / 'bad.tiff'
    save_dataset(path, bad)
    entry = source_entry(bad, [path])
    entry['dataset'] = None
    host._volume_sources.append(entry);p.sources_panel.refresh();p.sources_panel.value.setCurrentIndex(2)
    assert p.sources_panel.merge.isEnabled()
    p.sources_panel.merge.click();wait(app,lambda:not host.busy)
    assert p.controller.result is old and host.dataset is a and host.errors
    host.errors.clear()


@pytest.mark.parametrize('switch_intensity', (False, True))
def test_failed_first_flim_render_keeps_the_previous_pair(host, app, monkeypatch, switch_intensity):
    from weiview.scalar.lifetime_dialog import LifetimeDialog

    original, lifetime = volumes()
    next_intensity = VolumeDataset(original.volume() + 10, name='alternate intensity')
    next_lifetime = VolumeDataset(lifetime.volume() + 1, name='alternate lifetime')
    host.set_dataset(original)
    host._volume_sources = [source_entry(ds) for ds in (original, lifetime, next_intensity, next_lifetime)]
    host.open_lifetime()
    pane = host.scalar_workspace
    panel = pane.sources_panel
    panel.merge.click()
    wait(app, lambda: not host.busy and pane.matches() and not pane.controller.running)
    host.show_slice_plane('XY')
    host._apply_slice_roi((0, 1), ((2, 8), (3, 9)))
    roi = host.roi_state()
    pair, display = pane.controller.data, pane.controller.result
    rows = tuple(host._volume_sources)
    panel.intensity.setCurrentIndex(2 if switch_intensity else 0)
    panel.value.setCurrentIndex(3)

    def failed_render(data, config, **kwargs):
        raise RuntimeError('First FLIM render failed')

    with monkeypatch.context() as failure:
        failure.setattr(LifetimeDialog, 'calculate', staticmethod(failed_render))
        panel.merge.click()
        wait(app, lambda: not host.busy and not host.lifetime_dialog.running)

    assert host.dataset is original and host.scalar_workspace is pane
    assert pane.controller.data is pair and pane.controller.result is display
    assert pane.matches() and host.roi_state() == roi and host.sections.visible_planes() == ('XY',)
    assert tuple(host._volume_sources) == rows and 'First FLIM render failed' in host.errors.pop()

    panel.merge.click()
    wait(app, lambda: not host.busy and host.scalar_workspace.matches() and not host.lifetime_dialog.running)
    assert host.dataset is (next_intensity if switch_intensity else original)
    np.testing.assert_array_equal(host.lifetime_dialog.data['lifetime'], next_lifetime.volume())
    assert not host.errors


def test_cancel_during_first_flim_render_discards_completed_candidate(host, app, monkeypatch):
    from threading import Event
    from weiview.scalar.lifetime_dialog import LifetimeDialog

    intensity, lifetime = volumes()
    alternative = VolumeDataset(lifetime.volume() + 1, name='alternate lifetime')
    host.set_dataset(intensity)
    host._volume_sources = [source_entry(ds) for ds in (intensity, lifetime, alternative)]
    host.open_lifetime()
    pane = host.scalar_workspace
    panel = pane.sources_panel
    panel.merge.click()
    wait(app, lambda: not host.busy and pane.matches() and not pane.controller.running)
    previous = pane.controller.result

    started, release = Event(), Event()
    calculate = LifetimeDialog.calculate

    def delayed(data, config, **kwargs):
        started.set()
        if not release.wait(5):
            raise RuntimeError('No cancellation received')
        return calculate(data, config, **kwargs)

    monkeypatch.setattr(LifetimeDialog, 'calculate', staticmethod(delayed))
    panel.value.setCurrentIndex(2)
    try:
        panel.merge.click()
        wait(app, lambda: started.is_set() and host.open_operation is not None
             and '首张伪彩图' in host.open_operation.dialog.detail.text())
        host.open_operation.dialog.cancel_button.click()
        assert host.busy and pane.controller.result is previous and pane.matches()
    finally:
        release.set()
        wait(app, lambda: not host.busy and not pane.controller.running)
    assert host.dataset is intensity and pane.controller.result is previous and pane.matches()
    assert '已取消' in host.statusBar().currentMessage() and not host.errors


def test_flim_slices_update_live_and_restore_intensity_when_disabled(host,app):
    a,b=volumes();host.set_dataset(a);host._volume_sources=[source_entry(a),source_entry(b)]
    host.open_lifetime();p=host.scalar_workspace;p.sources_panel.merge.click()
    wait(app,lambda:not host.busy and p.controller.result is not None and not p.controller.running)
    host.set_view('section');sections=host.sections
    assert all('FLIM模式' in label.text() for label in sections.labels.values())
    old_key=sections._image_keys['XY']
    palette=p.controller.palette
    palette.setCurrentIndex(palette.findData('viridis'))
    wait(app,lambda:not p.controller.running and p.controller.result['config']['palette']=='viridis')
    assert sections._image_keys['XY']!=old_key
    assert all(sections._image_keys[plane][-1]==p.slice_key() for plane in ('XY','XZ','YZ'))
    p.enabled.setChecked(False)
    assert all('FLIM模式' not in label.text() for label in sections.labels.values())
    np.testing.assert_array_equal(host.dataset.volume(),a.volume())
