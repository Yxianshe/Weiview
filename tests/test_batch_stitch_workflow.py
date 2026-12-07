import json
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import numpy as np
from PyQt5 import QtWidgets

from test_multiple_flim_ui import app, host, wait
from weiview.analysis.presets import build_preset
from weiview.batch import batch_runner
from weiview.batch.pipeline_core import build_pipeline
from weiview.data_io.data import VolumeDataset, save_dataset
from weiview.preprocessing import stitch_io


def test_batch_input_list_survives_empty_library_selection_and_reopening(host, app, tmp_path):
    dataset = VolumeDataset(np.arange(120, dtype=np.uint16).reshape(1, 1, 3, 5, 8))
    first = tmp_path / '同名.npy'
    folder = tmp_path / '图像库'
    folder.mkdir()
    second = folder / first.name
    for path in (first, second):
        save_dataset(path, dataset)

    host.open_batch_pipeline()
    dialog = host.pipeline_dialog
    dialog.set_inputs([first])
    browser = host.arena_browser
    browser.set_config(dict(roots=[folder]))
    wait(app, lambda: browser.all_paths() == [str(second)])
    browser.file_list.clearSelection()
    dialog.use_selection()
    assert dialog._inputs == [str(first)] and '没有选中' in dialog.status.text()

    browser.file_list.setCurrentRow(0)
    dialog.use_selection()
    dialog.use_all()
    assert dialog._inputs == [str(first), str(second)]
    labels = [dialog.inputs.item(i).text() for i in range(dialog.inputs.count())]
    assert all(label.startswith(first.name) for label in labels) and labels[0] != labels[1]
    assert dialog.inputs.item(1).toolTip() == str(second)
    dialog.tabs.setCurrentWidget(dialog.run_page)
    assert dialog.log.isHidden()
    dialog.inputs.item(0).setSelected(True)
    dialog.remove_input_button.click()
    assert dialog._inputs == [str(second)] and first.is_file()

    preset = build_preset('process', {'method': 'gaussian', 'sigma': 1.0}, dataset)
    dialog.set_pipeline(build_pipeline('保留草稿', [preset]))
    dialog.output_edit.setText(str(tmp_path / '批处理'))
    dialog.close()
    host.open_batch_pipeline()
    assert host.pipeline_dialog is dialog and dialog.isVisible()
    assert dialog._inputs == [str(second)]
    assert dialog.steps.count() == 1 and dialog.name_edit.text() == '保留草稿'
    assert Path(dialog.output_edit.text()) == tmp_path / '批处理'

    dialog.run_button.click()
    wait(app, lambda: not host.busy and not dialog.running)
    assert [Path(row['source']) for row in dialog.last_manifest['files']] == [second]
    assert dialog.last_manifest['files'][0]['status'] == 'ok'
    dialog.clear_input_button.click()
    assert dialog._inputs == [] and second.is_file()


def test_batch_empty_or_cancelled_folder_scan_preserves_existing_inputs(host, app, tmp_path, monkeypatch):
    from weiview.library import arena_index

    first = tmp_path / '既有.npy'
    folder = tmp_path / '新目录'
    folder.mkdir()
    dataset = VolumeDataset(np.ones((3, 5, 8), dtype=np.uint16))
    save_dataset(first, dataset)
    host.open_batch_pipeline()
    dialog = host.pipeline_dialog
    dialog.set_inputs([first])
    monkeypatch.setattr(QtWidgets.QFileDialog, 'getExistingDirectory', lambda *_: str(folder))
    dialog.choose_input()
    wait(app, lambda: not host.busy)
    assert dialog._inputs == [str(first)] and '没有找到' in dialog.status.text()

    read_started = Event()
    release = Event()
    second = folder / '扫描结果.npy'
    save_dataset(second, dataset)

    def late_scan(*_, cancel=None, **__):
        read_started.set()
        assert release.wait(10)
        assert cancel()
        return dict(files=[{'path': str(second)}], errors=[])

    with monkeypatch.context() as patch:
        patch.setattr(arena_index, 'scan_library', late_scan)
        dialog.choose_input()
        try:
            wait(app, read_started.is_set)
            assert host.open_operation is not None
            host.open_operation.dialog.cancel_button.click()
            assert host.busy
        finally:
            release.set()
            wait(app, lambda: not host.busy)
    assert dialog._inputs == [str(first)] and '已取消' in dialog.status.text()

    dialog.choose_input()
    wait(app, lambda: not host.busy)
    assert dialog._inputs == [str(first), str(second)] and not host.errors


def test_batch_retries_and_reopens_completed_files_from_a_partial_run(host, app, tmp_path, monkeypatch):
    dataset = VolumeDataset(np.arange(120, dtype=np.uint16).reshape(1, 1, 3, 5, 8),
                            spacing=(0.2, 0.3, 0.8), unit='µm', channel_names=['Signal'])
    good = tmp_path / '有效.npy'
    bad = tmp_path / '读取失败.npy'
    save_dataset(good, dataset)
    bad.write_bytes(b'invalid array')

    host.open_batch_pipeline()
    dialog = host.pipeline_dialog
    preset = build_preset('process', {'method': 'gaussian', 'sigma': 1.0}, dataset)
    dialog.set_pipeline(build_pipeline('分析', [preset]))
    dialog.set_inputs([good, bad])
    dialog.output_edit.setText(str(tmp_path / '批处理'))
    with monkeypatch.context() as patch:
        patch.setattr(host, 'lifetime_dialog', SimpleNamespace(running=True))
        dialog.run_button.click()
        assert not dialog.running and not dialog.event_timer.isActive()
        assert dialog.run_button.isEnabled() and '稍后可重试' in dialog.status.text()

    dialog.run_button.click()
    wait(app, lambda: not host.busy and not dialog.running)
    manifest = dialog.last_manifest
    assert [item['status'] for item in manifest['files']] == ['ok', 'error']
    assert '完成 1' in dialog.status.text() and '失败 1' in dialog.status.text()

    dialog.open_selected_history()
    history = host.batch_history_dialogs[-1]
    history.file_table.setCurrentItem(history.file_table.topLevelItem(1))
    assert not history.open_button.isEnabled()
    history.file_table.setCurrentItem(history.file_table.topLevelItem(0))
    assert history.open_button.isEnabled()
    history.open_button.click()
    wait(app, lambda: not host.busy and host.dataset is not None)
    assert host.dataset.shape == dataset.shape and host.dataset.spacing == dataset.spacing
    assert not host.errors

    original_project = Path(manifest['files'][0]['project'])
    original_bytes = original_project.read_bytes()
    save_dataset(bad, dataset)
    dialog.name_edit.setText('待编辑的流程')
    draft_output = tmp_path / '之后再用'
    dialog.output_edit.setText(str(draft_output))
    assert history.retry_button.isEnabled() and '1' in history.retry_button.text()
    history.retry_button.click()
    assert not history.retry_button.isEnabled()
    assert dialog.run_scope.currentWidget() is dialog.retry_scope
    assert dialog.retry_inputs.count() == 1 and dialog.retry_inputs.item(0).toolTip() == str(bad)
    assert dialog.retry_output.text() == str(Path(manifest['run_dir']).parent)
    wait(app, lambda: not host.busy and not dialog.running)
    retry = dialog.last_manifest
    assert retry['retry_of'] == manifest['run_id']
    assert retry['pipeline']['name'] == '分析'
    assert [item['source'] for item in retry['files']] == [str(bad)]
    assert retry['files'][0]['status'] == 'ok'
    assert Path(retry['run_dir']).parent == Path(manifest['run_dir']).parent
    assert retry['run_dir'] != manifest['run_dir'] and original_project.read_bytes() == original_bytes
    assert dialog.name_edit.text() == '待编辑的流程'
    assert dialog.output_edit.text() == str(draft_output) and not draft_output.exists()
    assert dialog._inputs == [str(good), str(bad)]
    assert dialog.run_scope.currentWidget() is dialog.run_draft
    dialog.open_selected_history()
    assert not host.batch_history_dialogs[-1].retry_button.isEnabled()

    active = host.dataset
    started = Event()
    release = Event()
    run_batch = batch_runner.run_batch

    def hold_before_first_file(*args, **kwargs):
        started.set()
        release.wait(10)
        return run_batch(*args, **kwargs)

    monkeypatch.setattr(batch_runner, 'run_batch', hold_before_first_file)
    dialog.run_button.click()
    try:
        wait(app, started.is_set)
        dialog.cancel_button.click()
        dialog.set_task_enabled(False)
        assert not dialog.cancel_button.isEnabled()
    finally:
        release.set()
    wait(app, lambda: not host.busy and not dialog.running)
    assert dialog.last_manifest['status'] == 'cancelled'
    assert '未执行 2' in dialog.status.text() and dialog.history_list.count() >= 2
    assert dialog.run_button.isEnabled() and host.dataset is active and not host.errors


def test_batch_cancel_after_project_write_keeps_completed_file_openable(host, app, tmp_path, monkeypatch):
    dataset = VolumeDataset(np.arange(120, dtype=np.uint16).reshape(1, 1, 3, 5, 8))
    paths = [tmp_path / 'saved.npz', tmp_path / 'still-pending.npz']
    for path in paths:
        save_dataset(path, dataset)
    host.open_batch_pipeline()
    dialog = host.pipeline_dialog
    preset = build_preset('process', {'method': 'gaussian', 'sigma': 1.0}, dataset)
    dialog.set_pipeline(build_pipeline('批处理', [preset]))
    dialog.set_inputs(paths)
    dialog.output_edit.setText(str(tmp_path / 'outputs'))
    committed, release = Event(), Event()
    save_project = batch_runner.save_project

    def hold_after_project_write(path, *args):
        save_project(path, *args)
        committed.set()
        if not release.wait(10):
            raise RuntimeError('Write was not released')

    monkeypatch.setattr(batch_runner, 'save_project', hold_after_project_write)
    dialog.run_button.click()
    try:
        wait(app, committed.is_set)
        dialog.cancel_button.click()
        dialog.drain_progress()
        waiting_for_cancel = dialog.status.text()
        log_available = dialog.log.isVisible() and dialog.log.isEnabled()
    finally:
        release.set()
    wait(app, lambda: not host.busy and not dialog.running)
    manifest = dialog.last_manifest
    assert manifest['status'] == 'cancelled'
    assert [item['status'] for item in manifest['files']] == ['ok', 'not_started']
    assert '正在取消' in waiting_for_cancel
    assert log_available
    completed = manifest['files'][0]
    assert Path(completed['project']).is_file()
    assert completed['steps'][0]['status'] == 'ok' and Path(completed['steps'][0]['csv']).is_file()
    assert '完成 1' in dialog.status.text() and '未执行 1' in dialog.status.text()

    dialog.open_selected_history()
    history = host.batch_history_dialogs[-1]
    assert history.open_button.isEnabled()
    history.open_button.click()
    wait(app, lambda: not host.busy and host.dataset is not None)
    assert host.project_path == Path(completed['project']) and host.dataset.shape == dataset.shape
    assert not host.errors

    moved = tmp_path / '移动后的批处理'
    Path(manifest['run_dir']).rename(moved)
    host.open_batch_history(moved / 'batch_manifest.json')
    moved_history = host.batch_history_dialogs[-1]
    assert moved_history is not history and moved_history.open_button.isEnabled()
    assert moved_history._loaded and moved_history.manifest['run_dir'] == str(moved)
    moved_item = moved_history.manifest['files'][0]
    assert moved_item['source'] == str(paths[0])
    assert Path(moved_item['steps'][0]['csv']).is_file() and Path(moved_item['steps'][0]['csv_types']).is_file()
    history_path = moved / 'batch_manifest.json'
    updated = json.loads(history_path.read_text(encoding='utf-8'))
    updated['files'][0]['elapsed_s'] = 9.5
    history_path.write_text(json.dumps(updated, ensure_ascii=False), encoding='utf-8')
    moved_history.reload_button.click()
    assert moved_history.file_table.topLevelItem(0).text(5) == '9.5'
    moved_history.open_button.click()
    wait(app, lambda: not host.busy)
    assert host.project_path == Path(moved_item['project']) and not host.errors

    moved_history.retry_button.click()
    wait(app, lambda: not host.busy and not dialog.running)
    retry = dialog.last_manifest
    assert retry['retry_of'] == manifest['run_id'] and retry['status'] == 'ok'
    assert [item['source'] for item in retry['files']] == [str(paths[1])]
    assert Path(retry['run_dir']).parent == moved.parent
    assert Path(moved_item['project']).is_file() and not host.errors


def test_batch_passes_cancellation_into_the_input_reader(tmp_path, monkeypatch):
    dataset = VolumeDataset(np.arange(120, dtype=np.uint16).reshape(1, 1, 3, 5, 8))
    path = tmp_path / 'input.npz'
    save_dataset(path, dataset)
    preset = build_preset('process', {'method': 'gaussian', 'sigma': 1.0}, dataset)
    pipeline = build_pipeline('批处理', [preset])
    cancelled = Event()
    observed = []

    def read_during_cancel(path, *, cancel=None):
        cancelled.set()
        observed.append(cancel is not None and cancel())
        if observed[-1]:
            raise InterruptedError('读取取消')
        return dataset

    monkeypatch.setattr(batch_runner, 'load_dataset', read_during_cancel)
    manifest = batch_runner.run_batch([path], tmp_path / 'outputs', pipeline, cancel=cancelled.is_set)
    assert observed == [True]
    assert manifest['status'] == manifest['files'][0]['status'] == 'cancelled'
    assert manifest['files'][0]['project'] is None


def test_stitch_preserves_layout_and_result_across_close_without_staged_pixels(host, app, tmp_path, monkeypatch):
    paths = [tmp_path / f'图块{i}.npy' for i in (1, 2)]
    for path, value in zip(paths, (3, 9)):
        save_dataset(path, VolumeDataset(np.full((2, 4, 5), value, dtype=np.uint16),
                                         spacing=(.2, .3, .8), unit='µm'))
    host.open_stitcher()
    dialog = host.stitch_dialog
    dialog.cache_parent = tmp_path / 'cache'
    dialog.import_paths(paths)
    wait(app, lambda: not host.busy and not dialog.running)
    dialog.output.setText(str(tmp_path / '拼接'))
    dialog.table.selectRow(1)
    dialog.run_button.click()
    wait(app, lambda: not host.busy and not dialog.running)
    project = Path(dialog.result['project'])
    previous_cache = Path(dialog._cache.name)
    previous_positions = dialog.positions.copy()

    original_stage = stitch_io.stage_tiles
    staged = []
    def track_stage(*args, **kwargs):
        staged.append(True)
        return original_stage(*args, **kwargs)
    monkeypatch.setattr(stitch_io, 'stage_tiles', track_stage)
    assert dialog.close()
    assert not previous_cache.exists() and not dialog.tileset['datasets']
    host.open_stitcher()
    assert host.stitch_dialog is dialog and dialog.open_button.isEnabled()
    assert Path(dialog.result['project']) == project and dialog.preview.selected_index == 1
    assert dialog.output.text() == str(tmp_path / '拼接') and not staged
    np.testing.assert_array_equal(dialog.positions, previous_positions)

    dialog.run_button.click()
    wait(app, lambda: not host.busy and not dialog.running)
    assert len(staged) == 1 and Path(dialog.result['project']) != project
    assert not list(dialog.cache_parent.iterdir()) and not dialog.tileset['datasets']
    last = dialog.result
    save_dataset(paths[-1], VolumeDataset(np.zeros((2, 4, 6), dtype=np.uint16),
                                          spacing=(.2, .3, .8), unit='µm'))
    dialog.run_button.click()
    wait(app, lambda: not host.busy and not dialog.running)
    assert dialog.result is last and '源文件发生变化' in host.errors[-1]
    dialog.open_button.click()
    wait(app, lambda: not host.busy and host.dataset is not None)
    np.testing.assert_array_equal(host.dataset.data[..., :5], 3)
    np.testing.assert_array_equal(host.dataset.data[..., 5:], 9)


def test_stitch_append_keeps_alignment_and_blank_preview_clears_the_table_selection(host, app, tmp_path):
    dataset = VolumeDataset(np.ones((2, 2, 2, 4, 5), dtype=np.uint16),
                            spacing=(.2, .3, .8), unit='µm', channel_names=['A','B'])
    paths = [tmp_path / f'tile-{i}.npy' for i in range(3)]
    for path in paths:
        save_dataset(path, dataset)
    host.open_stitcher()
    dialog = host.stitch_dialog
    dialog.cache_parent = tmp_path / 'cache'
    dialog.import_paths(paths[:2])
    wait(app, lambda: not host.busy and not dialog.running)
    dialog.rows.setValue(2)
    dialog.columns.setValue(2)
    dialog.channel.setCurrentIndex(1)
    dialog.frame.setValue(2)
    dialog.table.selectRow(1)
    positions = np.array([[0, 0, 0], [.8, .3, 0]])
    dialog.set_positions(positions)

    dialog.import_paths(paths, preserve_existing=True)
    wait(app, lambda: not host.busy and not dialog.running)
    np.testing.assert_array_equal(dialog.positions[:2], positions)
    assert (dialog.rows.value(), dialog.columns.value()) == (2, 2)
    assert dialog.channel.currentIndex() == 1 and dialog.frame.value() == 2
    assert dialog.preview.selected_index == 1
    dialog.preview.selectionChanged.emit(-1)
    assert not dialog.table.selectedItems() and dialog.preview.selected_index == -1
    assert not dialog.remove_tile_button.isEnabled()
    dialog.remove_tiles()
    assert dialog.table.rowCount() == 3 and not host.errors


def test_stitch_releases_refused_import_and_preserves_a_committed_result(host, app, tmp_path, monkeypatch):
    tile_shape = (1, 1, 2, 4, 5)
    paths = [tmp_path / '图块1.npy', tmp_path / '图块2.npy']
    for path, value in zip(paths, (3, 9)):
        save_dataset(path, VolumeDataset(np.full(tile_shape, value, dtype=np.uint16),
                                          spacing=(0.2, 0.3, 0.8), unit='µm', channel_names=['Signal']))
    host.open_stitcher()
    dialog = host.stitch_dialog
    dialog.cache_parent = tmp_path / 'cache'
    with monkeypatch.context() as patch:
        patch.setattr(host, 'lifetime_dialog', SimpleNamespace(running=True))
        dialog.import_paths(paths)
        assert not dialog.running and not dialog.timer.isActive()
        assert dialog._pending_cache is None and not list(dialog.cache_parent.iterdir())
        assert dialog.run_button.isEnabled() and '稍后可重试' in dialog.status.text()

    dialog.import_paths(paths)
    wait(app, lambda: not host.busy and not dialog.running)
    assert len(dialog.tileset['tiles']) == 2
    dialog.register.setChecked(False)
    dialog.output.setText(str(tmp_path / '拼接'))
    committed = Event()
    release = Event()
    save_project = stitch_io.save_project

    def finish_after_cancel(*args, **kwargs):
        save_project(*args, **kwargs)
        committed.set()
        if not release.wait(10):
            raise RuntimeError('Project write was not released')

    monkeypatch.setattr(stitch_io, 'save_project', finish_after_cancel)
    dialog.run_button.click()
    try:
        wait(app, committed.is_set)
        dialog.cancel_button.click()
        dialog.set_task_enabled(False)
        assert not dialog.cancel_button.isEnabled()
    finally:
        release.set()
    wait(app, lambda: not host.busy and not dialog.running)
    assert dialog.open_button.isEnabled() and Path(dialog.result['project']).is_file()
    assert dialog.result['record']['status']=='ok'
    assert json.loads((Path(dialog.result['run_dir'])/'stitch_manifest.json').read_text(encoding='utf-8'))['status']=='ok'
    assert not dialog.result_context.isVisible()
    assert not dialog.edge_table.isVisible() and '正在写入结果工程' in dialog.log.toPlainText()

    original_positions=dialog.positions.copy()
    modified=original_positions.copy();modified[-1,0]+=2
    dialog.set_positions(modified)
    assert dialog.open_button.text()=='打开旧结果' and dialog.result_context.isVisible()
    dialog.set_positions(original_positions)
    assert dialog.open_button.text()=='打开结果' and not dialog.result_context.isVisible()
    dialog.dtype.setCurrentIndex(dialog.dtype.findData('float32'))
    assert 'Float32' in dialog.geometry_note.text() and dialog.open_button.text()=='打开旧结果'
    dialog.open_button.click()
    wait(app, lambda: not host.busy and host.dataset is not None)
    assert host.dataset.spacing == (0.2, 0.3, 0.8)
    assert host.dataset.shape == (1, 1, 2, 4, 10)
    np.testing.assert_array_equal(host.dataset.data[..., :5], 3)
    np.testing.assert_array_equal(host.dataset.data[..., 5:], 9)
    assert not host.errors
