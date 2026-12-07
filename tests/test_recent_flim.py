from pathlib import Path

import numpy as np
import pytest
from PyQt5 import QtCore,QtTest,QtWidgets
from test_multiple_flim_ui import app,host,wait,volumes
from weiview.data_io.data import save_dataset
from weiview.data_io.multiple_open import import_scene
from weiview.library.arena_history import arena_preview_image,ArenaHistory


@pytest.mark.parametrize('source', ('pair', 'time', 'config'))
def test_recent_flim_reopens_last_calibrated_preview(host, app, tmp_path, monkeypatch, source):
    import tifffile
    from weiview.measurements.calibration import CalibrationDialog
    from weiview.scalar.lifetime_data import save_reference
    from weiview.scalar.scalar_time_import import install_time_pair, load_time_folders

    if source == 'time':
        folders = [tmp_path / role for role in ('Intensity', 'Lifetime')]
        for folder, volume in zip(folders, volumes()):
            folder.mkdir()
            for frame in range(2):
                tifffile.imwrite(folder / f'T{frame:04}.tif', volume.volume() + frame,
                                 photometric='minisblack', metadata={'axes': 'ZYX'})
        install_time_pair(host, *load_time_folders(*folders))
        wait(app, lambda: host.scalar_workspace.matches() and not host.lifetime_dialog.running)
    else:
        paths = []
        for dataset in volumes():
            path = tmp_path / f'{dataset.name}.npy'
            save_dataset(path, dataset)
            paths.append(str(path))
        import_scene(host, [[path] for path in paths])
        wait(app, lambda: not host.busy)
        panel = host.scalar_workspace.sources_panel
        panel.intensity.setCurrentIndex(0)
        panel.value.setCurrentIndex(1)
        panel.merge.click()
        wait(app, lambda: not host.busy and host.scalar_workspace.matches())
        if source == 'config':
            controller = host.lifetime_dialog
            config = save_reference(tmp_path / 'pair.json', controller.data, controller.result['config'])
            host.load_scalar_session(str(config))
            wait(app, lambda: not host.busy and host.lifetime_dialog is not controller and host.scalar_workspace.matches())

    key = host.arena_session.key
    frame = int(source == 'time')
    host.set_frame(frame)
    wait(app, lambda: host.scalar_workspace.matches() and not host.lifetime_dialog.running)
    lifetime = host.lifetime_dialog.data['lifetime'].copy()

    def calibrate(dialog):
        for field, spacing in zip(dialog.fields, (.3, .5, 1.5)):
            field.setText(str(spacing))
        dialog.unit.setCurrentText('µm')
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(CalibrationDialog, 'exec_', calibrate)
    host.calibrate()
    wait(app, lambda: not host.busy and host.dataset.spacing == (.3, .5, 1.5) and host.scalar_workspace.matches())
    depth = host.lifetime_dialog.result['config']['depth_range']
    entry = next(row for row in ArenaHistory(host.settings).entries if (row['path'], row['series_key']) == key)
    assert entry['display_metadata']['spacing'] == [.3, .5, 1.5]
    assert entry['display_metadata']['scalar_display']['frame'] == frame
    assert not arena_preview_image(entry['preview_png']).isNull()

    host.set_dataset(None)
    host.open_recent_source(entry['path'], dict(entry['display_metadata'], kind=entry['kind'], series_key=entry['series_key']))
    wait(app, lambda: not host.busy and host.scalar_workspace is not None and host.scalar_workspace.matches())
    assert host.current_frame == frame and host.dataset.spacing == (.3, .5, 1.5) and host.dataset.unit == 'µm'
    assert host.dataset.spatial_provenance['calibration_before']['unit'] == 'px'
    assert host.lifetime_dialog.result['config']['depth_range'] == pytest.approx(depth)
    np.testing.assert_array_equal(host.lifetime_dialog.data['lifetime'], lifetime)
    assert not host.errors


def test_import_and_merge_record_previews_and_reopen_pair(host,app,tmp_path):
    a,b=volumes();paths=[]
    for name,ds in [('intensity',a),('lifetime',b)]:
        path=tmp_path/(name+'.npy');save_dataset(path,ds);paths.append(str(path))
    import_scene(host,[[p] for p in paths])
    wait(app,lambda:not host.busy)
    history=host.arena_browser._history
    for path in paths:
        matches=[row for row in history.entries if row['path']==str(QtCore.QDir.toNativeSeparators(path))]
        # History canonical paths use platform separators.
        assert matches and not arena_preview_image(matches[0]['preview_png']).isNull()
    panel=host.scalar_workspace.sources_panel
    panel.intensity.setCurrentIndex(1);panel.value.setCurrentIndex(0);panel.merge.click()
    wait(app,lambda:not host.busy and host.scalar_workspace.controller.result is not None and not host.scalar_workspace.controller.running)
    host.arena_session.save_preview()
    entry=next(row for row in history.entries if row['series_key']=='FLIM模式')
    assert 'scalar_display' in entry['display_metadata']
    assert not arena_preview_image(entry['preview_png']).isNull()
    from weiview.library.arena_display import display_thumbnail
    expected=display_thumbnail(host.dataset,host.channels,host.current_frame,scalar_rgba=host.scalar_workspace.controller.result['projection_rgba'])
    image=arena_preview_image(entry['preview_png'])
    assert image.pixelColor(5,5).getRgb()[:3]==tuple(expected[5,5])
    restored=ArenaHistory(host.settings)
    assert any(row['series_key']=='FLIM模式' and row['preview_png'] for row in restored.entries)
    metadata=dict(entry['display_metadata'],series_key=entry['series_key'],kind=entry['kind'])
    host.open_recent_source(entry['path'],metadata)
    wait(app,lambda:not host.busy and host.scalar_workspace is not None and host.scalar_workspace.controller.result is not None and not host.scalar_workspace.controller.running)
    assert not host.errors and len(host._volume_sources)==2
    active=host._volume_sources[1]
    assert active['dataset'] is host.dataset
    assert host._scene_item_for_key(('source',active['id'])).text(0).endswith(' · 当前')
    np.testing.assert_array_equal(host.scalar_workspace.controller.data['lifetime'],a.volume())
    assert host.scalar_workspace.sources_panel.intensity.currentIndex()==1
    assert host.scalar_workspace.sources_panel.value.currentIndex()==0


def test_overlay_recent_restores_every_source(host,app,tmp_path):
    a,b=volumes();groups=[]
    for i,ds in enumerate((a,b)):
        path=tmp_path/f'overlay{i}.npy';save_dataset(path,ds);groups.append([str(path)])
    import_scene(host,groups,overlay=True);wait(app,lambda:not host.busy)
    entry=next(row for row in host.arena_browser._history.entries if row['series_key']=='场景叠加' and row['path']==str(tmp_path/'overlay0.npy'))
    assert len(entry['display_metadata']['open_sources'])==2 and entry['preview_png']
    host.open_recent_source(entry['path'],dict(entry['display_metadata'],series_key=entry['series_key']))
    wait(app,lambda:not host.busy)
    assert not host.errors and host.dataset.n_channels==2
    np.testing.assert_array_equal(host.dataset.volume(c=0),a.volume())
    np.testing.assert_array_equal(host.dataset.volume(c=1),b.volume())


def test_sequence_history_reopens_confirmed_z_order(host,app,tmp_path):
    import tifffile
    paths=[]
    for i in (2,0,1):
        path=tmp_path/f'Z{i}.tif';tifffile.imwrite(path,np.full((8,10),40+i,dtype=np.float32));paths.append(str(path))
    import_scene(host,[paths]);wait(app,lambda:not host.busy)
    entry=next(row for row in host.arena_browser._history.entries if row['series_key']=='TIFF 序列' and row['path']==str(tmp_path/'Z2.tif'))
    host.open_recent_source(entry['path'],dict(entry['display_metadata'],series_key=entry['series_key']))
    wait(app,lambda:not host.busy)
    assert not host.errors
    assert host.dataset.volume()[:,0,0].tolist()==[42,40,41]


def test_recent_sequence_added_to_existing_scene_keeps_all_source_paths(host,app,tmp_path):
    import tifffile
    intensity,_=volumes();host.set_dataset(intensity)
    paths=[]
    for i in (2,0,1):
        path=tmp_path/f'Z{i}.tif';tifffile.imwrite(path,np.full((8,10),40+i,dtype=np.uint16));paths.append(str(path))
    import_scene(host,[paths],show_flim=False);wait(app,lambda:not host.busy)
    assert host.dataset is intensity
    entry=next(row for row in host.arena_browser._history.entries if row['path']==paths[0] and row['series_key']=='TIFF 序列')
    host.open_recent_source(entry['path'],dict(entry['display_metadata'],series_key=entry['series_key']))
    wait(app,lambda:not host.busy)
    assert host.dataset.volume()[:,0,0].tolist()==[42,40,41]
    assert len(host._volume_sources)==1 and host._volume_sources[0]['paths']==tuple(paths)
    assert host._volume_sources[0]['dataset'] is host.dataset and not host.errors


def test_recent_flim_time_folders_keep_preview_and_reopen_full_sequence(host, app, tmp_path, monkeypatch):
    import tifffile
    from weiview.scalar import scalar_time_import

    folders = [tmp_path / 'long experiment path' / role / 'reconstructed frames' for role in ('Intensity', 'Lifetime')]
    for role, folder in enumerate(folders):
        folder.mkdir(parents=True)
        for frame in range(315):
            pixels = (np.arange(64, dtype=np.float32).reshape(8, 8) + frame + role + 1)
            tifffile.imwrite(folder / f'T{frame:04}.tiff', pixels)
    host.set_dataset(volumes()[0])
    host.scene_flim_button.click()
    monkeypatch.setattr(scalar_time_import, 'choose_time_folders',
                        lambda parent: scalar_time_import.scan_time_folders(*folders))
    host.scalar_workspace.sources_panel.time_action.trigger()
    wait(app, lambda: not host.busy and host.dataset.n_frames == 315 and
         host.scalar_workspace.matches() and not host.scalar_workspace.controller.running)
    host.time_slider.setValue(314)
    wait(app, lambda: host.current_frame == 314 and host.scalar_workspace.matches())
    host.arena_session.save_preview()

    rows = [entry for entry in ArenaHistory(host.settings).entries
            if entry['series_key'] == 'FLIM 时间文件夹' and entry['path'] == str(folders[0])]
    assert len(rows) == 1
    entry = rows[0]
    assert not arena_preview_image(entry['preview_png']).isNull()
    binding = entry['display_metadata']['scalar_display']
    assert binding['frame'] == 314
    assert binding['time_series']['names'] == [f'T{frame:04}' for frame in range(315)]
    assert binding['intensity_paths'][314] == binding['value_paths'][314] == 'T0314.tiff'

    old_dataset = host.dataset
    catalog_ids = [volume['id'] for volume in host._volume_sources]
    metadata = dict(entry['display_metadata'], kind=entry['kind'])
    from weiview.data_io.multiple_open import open_scene_volume

    def unexpected_read(*args, **kwargs):
        raise AssertionError('Opening a loaded time sequence should reuse its arrays')

    with monkeypatch.context() as patch:
        patch.setattr(scalar_time_import, 'load_time_pairs', unexpected_read)
        host.show_arena()
        host.open_recent_source(entry['path'], metadata)
        wait(app, lambda: not host.busy)
        assert host.dataset is old_dataset and not host.errors
        assert host.pages.currentWidget() is host.sections and host.current_frame == 314

        open_scene_volume(host, catalog_ids[0])
        wait(app, lambda: not host.busy and host.dataset is not old_dataset)
        host.show_arena()
        host.open_recent_source(entry['path'], metadata)
        wait(app, lambda: not host.busy and host.scalar_workspace is not None and not host.scalar_workspace.controller.running)
        assert host.dataset is old_dataset and not host.errors
        assert host.current_frame == 314 and host.scalar_workspace.matches()
        assert [volume['id'] for volume in host._volume_sources] == catalog_ids
        host.time_slider.setValue(157)
        wait(app, lambda: host.current_frame == 157 and host.scalar_workspace.matches())
        host.arena_session.save_preview()
        refreshed = next(row for row in ArenaHistory(host.settings).entries
                         if row['series_key'] == 'FLIM 时间文件夹' and row['path'] == str(folders[0]))
        assert refreshed['display_metadata']['scalar_display']['frame'] == 157

    host.set_dataset(None)
    host.open_recent_source(entry['path'], dict(refreshed['display_metadata'], kind=entry['kind']))
    wait(app, lambda: not host.busy and host.dataset is not old_dataset and
         host.scalar_workspace.matches() and not host.scalar_workspace.controller.running)
    assert host.dataset.shape == (315, 1, 1, 8, 8)
    assert host.current_frame == 157
    assert host.scalar_workspace.controller.data['lifetime'][0,0,0] == 159
    assert not host.errors


def test_recent_time_pair_uses_inactive_project_snapshot_without_source_tiffs(host, app, tmp_path, monkeypatch):
    import tifffile
    from weiview.data_io.multiple_open import open_scene_volume
    from weiview.scalar.lifetime_dialog import LifetimeDialog
    from weiview.scalar.scalar_time_import import install_time_pair, load_time_folders

    folders = [tmp_path / role for role in ('强度', '寿命')]
    initial, _ = volumes()
    host.set_dataset(initial)
    for role, folder in enumerate(folders):
        folder.mkdir()
        for frame in range(3):
            tifffile.imwrite(folder / f'T{frame:04}.tiff', np.full((8, 9), 10 + 20*role + frame, dtype=np.float32))
    install_time_pair(host, *load_time_folders(*folders))
    wait(app, lambda: host.scalar_workspace.matches() and not host.lifetime_dialog.running)
    recent = next(row for row in ArenaHistory(host.settings).entries if row['path'] == str(folders[0]))
    assert recent['display_metadata']['scalar_display']['frame'] == 0

    host.set_frame(2)
    host.show_slice_plane('XY')
    roi = ((1, 5), (2, 6), (0, 0))
    host._apply_slice_roi((0, 1), roi[:2])
    controller = host.lifetime_dialog
    controller.palette.setCurrentIndex(controller.palette.findData('viridis'))
    controller.apply_display()
    wait(app, lambda: not controller.running and controller.result['config']['palette'] == 'viridis')
    ids = [entry['id'] for entry in host._volume_sources]
    initial_id = next(entry['id'] for entry in host._volume_sources if entry['dataset'] is initial)
    open_scene_volume(host, initial_id)
    wait(app, lambda: not host.busy and host.dataset is initial)
    project = tmp_path / 'archive.weiview'
    host.save_to(project)
    host.load_session(str(project))
    wait(app, lambda: not host.busy)
    stored = next(entry for entry in host._volume_sources if 'project_snapshot' in entry)
    assert stored['dataset'] is None
    for folder in folders:
        folder.rename(tmp_path / (folder.name + '-moved'))

    host.show_arena()
    browser = host.arena_browser
    browser.search_edit.setText(recent['path'])
    items = [browser.recent_list.item(i) for i in range(browser.recent_list.count())]
    item, = [item for item in items if not item.isHidden()]
    previous = host.dataset

    def fail(data, config, **kwargs):
        raise RuntimeError('Project FLIM display failed')

    with monkeypatch.context() as failure:
        failure.setattr(LifetimeDialog, 'calculate', staticmethod(fail))
        browser.recent_list.itemDoubleClicked.emit(item)
        wait(app, lambda: not host.busy and not (host.lifetime_dialog and host.lifetime_dialog.running))
    assert host.dataset is previous and stored['dataset'] is None
    assert host.pages.currentWidget() is host.arena and 'Project FLIM display failed' in host.errors.pop()

    browser.recent_list.itemDoubleClicked.emit(item)
    wait(app, lambda: not host.busy and not (host.lifetime_dialog and host.lifetime_dialog.running))
    assert not host.errors and host.scalar_workspace is not None
    assert host.project_path == project and [entry['id'] for entry in host._volume_sources] == ids
    assert stored['dataset'] is host.dataset and host.current_frame == 2
    assert host.sections.display_roi == roi and host.sections.visible_planes() == ('XY',)
    assert host.lifetime_dialog.result['config']['palette'] == 'viridis'
    np.testing.assert_array_equal(host.lifetime_dialog.data['lifetime'], np.full((1, 8, 9), 32))


def test_cold_recent_time_pair_keeps_scene_if_first_display_fails(host, app, tmp_path, monkeypatch):
    import tifffile
    from weiview.scalar.lifetime_dialog import LifetimeDialog
    from weiview.scalar.scalar_time_import import install_time_pair, load_time_folders

    folders = [tmp_path / role for role in ('Intensity', 'Lifetime')]
    for role, folder in enumerate(folders):
        folder.mkdir()
        for frame in range(2):
            tifffile.imwrite(folder / f'T{frame:04}.tiff', np.full((8, 9), 1 + role + frame, dtype=np.float32))
    install_time_pair(host, *load_time_folders(*folders))
    wait(app, lambda: host.scalar_workspace.matches() and not host.lifetime_dialog.running)
    host.set_frame(1)
    host.arena_session.save_preview()
    recent = next(row for row in ArenaHistory(host.settings).entries if row['path'] == str(folders[0]))
    metadata = dict(recent['display_metadata'], kind=recent['kind'])
    original, _ = volumes()
    host.set_dataset(original)
    catalog = tuple(host._volume_sources)

    def fail(data, config, **kwargs):
        raise RuntimeError('Recent FLIM display failed')

    with monkeypatch.context() as failure:
        failure.setattr(LifetimeDialog, 'calculate', staticmethod(fail))
        host.open_recent_source(recent['path'], metadata)
        wait(app, lambda: not host.busy and not (host.lifetime_dialog and host.lifetime_dialog.running))
    assert host.dataset is original and tuple(host._volume_sources) == catalog
    assert host.scalar_workspace is None and 'Recent FLIM display failed' in host.errors.pop()

    host.open_recent_source(recent['path'], metadata)
    wait(app, lambda: not host.busy and host.scalar_workspace.matches())
    assert host.current_frame == 1 and not host.errors
    assert '已配对 2 帧' in host.statusBar().currentMessage()
    np.testing.assert_array_equal(host.lifetime_dialog.data['lifetime'], np.full((1, 8, 9), 3))


def test_failed_import_does_not_create_recent(host,app,tmp_path):
    a,_=volumes();host.set_dataset(a)
    before=list(host.arena_browser._history.entries)
    import_scene(host,[[str(tmp_path/'missing.tif')]])
    wait(app,lambda:not host.busy)
    assert host.dataset is a and host.arena_browser._history.entries==before
    assert '缺失' in host.errors[0] or 'missing.tif' in host.errors[0]
    host.errors.clear()


def test_recent_flim_time_keeps_distinct_lifetime_pairs_for_same_intensity(host, app, tmp_path, monkeypatch):
    import tifffile
    from weiview.scalar import scalar_time_import

    intensity = tmp_path / 'Intensity'
    values = [tmp_path / group / 'Lifetime' for group in ('First fit', 'Second fit')]
    for index, folder in enumerate([intensity, *values]):
        folder.mkdir(parents=True)
        for frame in range(2):
            pixels = np.arange(64, dtype=np.float32).reshape(8, 8) + frame + index + 1
            tifffile.imwrite(folder / f'T{frame:04}.tiff', pixels)

    host.set_dataset(volumes()[0])
    host.scene_flim_button.click()
    for folder in values:
        previous = host.dataset
        monkeypatch.setattr(scalar_time_import, 'choose_time_folders',
                            lambda parent: scalar_time_import.scan_time_folders(intensity, folder))
        host.scalar_workspace.sources_panel.time_action.trigger()
        wait(app, lambda: not host.busy and host.dataset is not previous and
             host.scalar_workspace.matches() and not host.scalar_workspace.controller.running)

    def saved_pairs():
        return {row['display_metadata']['scalar_display']['value_source']: row
                for row in ArenaHistory(host.settings).entries if row['path'] == str(intensity)}

    pairs = saved_pairs()
    assert set(pairs) == set(map(str, values))
    assert len({entry['series_key'] for entry in pairs.values()}) == 2
    assert all(not arena_preview_image(entry['preview_png']).isNull() for entry in pairs.values())

    ids = [volume['id'] for volume in host._volume_sources[-2:]]

    def check_scene_labels():
        for identity, folder in zip(ids, values):
            item = host._scene_item_for_key(('source', identity))
            assert f'寿命 {folder.parent.name}' in item.text(0)
            assert str(intensity) in item.toolTip(0) and str(folder) in item.toolTip(0)

    check_scene_labels()
    project = tmp_path / 'both FLIM pairs.weiview'
    host.save_to(project)
    old_dataset = host.dataset
    host.load_session(str(project))
    wait(app, lambda: not host.busy and host.dataset is not old_dataset and
         host.scalar_workspace.matches() and not host.scalar_workspace.controller.running)
    archived = next(volume for volume in host._volume_sources if volume['id'] == ids[0])
    assert archived['dataset'] is None and archived.get('project_snapshot')
    check_scene_labels()
    previous = host.dataset
    host.tree.itemActivated.emit(host._scene_item_for_key(('source', ids[0])), 0)
    wait(app, lambda: not host.busy and host.dataset is not previous and
         host.scalar_workspace.matches() and not host.scalar_workspace.controller.running)
    assert host.scalar_workspace.controller.data['lifetime_source'] == str(values[0])
    assert host.scalar_workspace.controller.data['lifetime'][0, 0, 0] == 2
    host.tree.setCurrentItem(host._scene_item_for_key(('source', ids[1])))
    host.scene_delete.click()
    assert host._scene_item_for_key(('source', ids[1])) is None
    assert host._scene_item_for_key(('source', ids[0])) is not None
    assert all((folder / 'T0000.tiff').is_file() for folder in [intensity, *values])

    host.set_dataset(None)
    host.show_arena()
    browser = host.arena_browser
    for index, folder in enumerate(values):
        browser.search_edit.setText(folder.parent.name)
        visible = [browser.recent_list.item(row) for row in range(browser.recent_list.count())
                   if not browser.recent_list.item(row).isHidden()]
        assert len(visible) == 1
        assert folder.parent.name in visible[0].text() and str(folder) in visible[0].toolTip()
        browser._open_recent(visible[0])
        wait(app, lambda: not host.busy and host.scalar_workspace.matches() and not host.scalar_workspace.controller.running)
        assert host.scalar_workspace.controller.data['lifetime_source'] == str(folder)
        assert host.scalar_workspace.controller.data['lifetime'][0,0,0] == index + 2
        host.show_arena()

    assert {path: entry['series_key'] for path, entry in saved_pairs().items()} == {
        path: entry['series_key'] for path, entry in pairs.items()}
    assert not host.errors


def test_library_explains_empty_search_and_unavailable_folder(host,app,tmp_path):
    browser=host.arena_browser
    host.show_arena()
    wait(app,lambda:browser._scan_job is None)
    assert browser.empty_button.text()=='添加文件夹'
    directory=tmp_path/'data';directory.mkdir()
    source=directory/'slice.npy'
    save_dataset(source,volumes()[0])
    browser.add_folder(directory)
    wait(app,lambda:browser._scan_job is None)
    assert browser.file_view.currentWidget() is browser.file_list
    browser.file_list.setCurrentRow(0)
    assert browser.open_button.isEnabled()
    browser.search_edit.setText('other-name')
    assert browser.empty_button.text()=='清空搜索' and not browser.open_button.isEnabled()
    browser.empty_button.click()
    assert browser.file_view.currentWidget() is browser.file_list
    directory.rename(tmp_path/'moved')
    browser.refresh()
    wait(app,lambda:browser._scan_job is None)
    assert browser.empty_heading.text()=='无法读取文件夹'
    assert browser.empty_button.text()=='刷新' and str(directory) in browser.status_label.toolTip()


def test_library_stack_uses_the_most_recent_folder_or_file_selection(app, tmp_path):
    import tifffile
    from weiview.library.arena_browser import ArenaBrowser

    browser = ArenaBrowser()
    browser.resize(780, 520)
    browser.show()
    requested = []
    browser.stackRequested.connect(requested.append)
    first = tmp_path / 'first'
    second = tmp_path / 'second'
    for index, directory in enumerate((first, second)):
        directory.mkdir()
        tifffile.imwrite(directory / 'Z001.tif', np.full((8, 10), index, dtype=np.uint16))

    try:
        browser.add_folder(first)
        wait(app, lambda: browser._scan_job is None)
        browser.file_list.setCurrentRow(0)

        browser.add_folder(second)
        wait(app, lambda: browser._scan_job is None)
        assert browser.folder_list.currentItem().text() == 'second'
        assert not browser.selected_paths()
        browser.stack_button.click()
        assert requested == [str(second)]
        assert len(browser.all_paths()) == 2

        browser.file_list.setCurrentRow(0)
        browser.stack_button.click()
        assert requested[-1] == str(first)

        second_row = browser.folder_list.visualItemRect(browser.folder_list.currentItem())
        QtTest.QTest.mouseClick(browser.folder_list.viewport(), QtCore.Qt.LeftButton, pos=second_row.center())
        browser.stack_button.click()
        assert requested[-1] == str(second)

        browser.add_folder(first)
        wait(app, lambda: browser._scan_job is None)
        assert browser.folder_list.currentItem().text() == 'first'
        assert browser.folder_list.count() == 2
    finally:
        browser.close()


def test_recent_keeps_openable_source_when_preview_generation_fails(host, app, tmp_path, monkeypatch):
    from weiview.library import arena_host

    first, _ = volumes()
    path = tmp_path / 'intensity.npy'
    save_dataset(path, first)
    host.set_dataset(first)

    def missing_preview(*args, **kwargs):
        raise ValueError('preview unavailable')

    monkeypatch.setattr(arena_host, 'display_thumbnail', missing_preview)
    host.arena_session.remember(path, '0')
    browser = host.arena_browser
    entry = browser._history.entries[0]
    assert entry['path'] == str(path) and entry['preview_png'] == ''
    item = browser.recent_list.item(0)
    assert not item.icon().isNull() and '预览不可用' in item.toolTip()
    browser._open_recent(item)
    wait(app, lambda: not host.busy and host.dataset is not first)
    np.testing.assert_array_equal(host.dataset.data, first.data)


def test_library_disambiguates_same_named_previews_by_source(app, tmp_path):
    import tifffile
    from weiview.library.arena_browser import ArenaBrowser

    paths = []
    for group in ('set-A', 'set-B'):
        path = tmp_path / group / 'Lifetime' / 'T0000.tiff'
        path.parent.mkdir(parents=True)
        tifffile.imwrite(path, np.arange(288, dtype=np.uint16).reshape(16, 18))
        paths.append(path)

    browser = ArenaBrowser()
    browser.resize(780, 550)
    browser.set_history_store(QtCore.QSettings(str(tmp_path / 'library.ini'), QtCore.QSettings.IniFormat))
    browser.show()
    try:
        for path in paths:
            browser.add_folder(path.parent)
            browser.remember_opened(path, rgb=np.full((16, 18, 3), 180, dtype=np.uint8), series_key='0')
        wait(app, lambda: browser.file_list.count() == 2)

        def titles(view):
            return {tuple(view.item(row).text().splitlines()) for row in range(view.count())}

        sources = {str(Path(group) / 'Lifetime') for group in ('set-A', 'set-B')}
        assert titles(browser.folder_list) == {(source,) for source in sources}
        assert titles(browser.file_list) == {('T0000.tiff', source) for source in sources}
        assert titles(browser.recent_list) == {('T0000.tiff · 序列 1', source) for source in sources}
        wait(app, lambda: all(not item.icon().isNull() for item in browser._items.values()))
        assert titles(browser.file_list) == {('T0000.tiff', source) for source in sources}

        browser.search_edit.setText('SET-b')
        visible = [browser.file_list.item(row).text() for row in range(2) if not browser.file_list.isRowHidden(row)]
        assert visible == [f'T0000.tiff\n{Path("set-B") / "Lifetime"}']
        browser.search_edit.clear()

        paths[1].unlink()
        browser.refresh()
        wait(app, lambda: browser._scan_job is None)
        assert titles(browser.file_list) == {('T0000.tiff',)}
        assert titles(browser.recent_list) == {('T0000.tiff · 序列 1', source) for source in sources}
    finally:
        browser.close()
