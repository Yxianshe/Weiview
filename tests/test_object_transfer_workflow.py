import csv
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt5 import QtCore, QtWidgets

from test_multiple_flim_ui import app, host, wait
from weiview.analysis.analysis import measure_labels
from weiview.app import save_paths
from weiview.cells.cell_recipe import default_cell_recipe
from weiview.data_io.data import VolumeDataset, load_dataset
from weiview.data_io.object_import_dialog import ObjectImportDialog
from weiview.data_io.project_io import write_project_bundle
from weiview.spots.spot_edit import edit_spot


def volume(offset=0):
    return VolumeDataset(np.full((2, 1, 4, 6, 8), 20 + offset, dtype=np.uint16),
                         name='双帧图像', spacing=(0.4, 0.5, 1.2), unit='µm',
                         channel_names=['荧光'], frame_times=(0, 7.5),
                         spatial_provenance={'calibration_before': {'spacing_xyz': [1, 1, 1], 'unit': 'px'}})


def add_spot(host, name, x):
    ds = host.dataset
    empty = dict(rows=[], points=np.empty((0, 3)), radii=np.empty(0))
    result = edit_spot(empty, ds.volume(0, 0), ds.spacing, None, point=(x, 1, 1.2), radius=.6)
    return host.accept_result('spots', result, 0, 0, {}, name=name)


def test_scene_delete_roi_and_time_edit_follow_one_undo_history(host, app):
    from weiview.time import time_host
    from weiview.time.time_edit import crop_time

    source = volume()
    host.set_dataset(source)
    first = add_spot(host, '保留斑点', .8)
    second = add_spot(host, '删除斑点', 2.4)
    actor = host.view.objects[second['id']]
    host.tree.setCurrentItem(host._scene_item_for_key(('object', second['id'])))
    host.scene_delete.click()
    assert [obj['id'] for obj in host.objects] == [first['id']]
    assert host.undo_action.isEnabled() and '场景删除' in host.undo_action.toolTip()
    host._apply_slice_roi((0, 1), ((1, 6), (1, 4)))
    cropped = host.roi_state()
    time_host._start(host, lambda cancel: crop_time(source, 0, 0, cancel=cancel))
    wait(app, lambda: not host.busy and host.dataset.n_frames == 1)

    host.undo_action.trigger()
    assert host.dataset is source and host.roi_state() == cropped
    host.undo_action.trigger()
    assert host.sections.display_roi is None and len(host.objects) == 1
    host.undo_action.trigger()
    assert [obj['id'] for obj in host.objects] == [first['id'], second['id']]
    assert host.view.objects[second['id']] is actor

    host.redo_action.trigger()
    assert [obj['id'] for obj in host.objects] == [first['id']]
    assert second['id'] not in host.view.objects
    host.redo_action.trigger()
    assert host.roi_state() == cropped
    host.redo_action.trigger()
    assert host.dataset.n_frames == 1 and len(host.objects) == 1

    host.tree.setCurrentItem(host._scene_item_for_key(('object', first['id'])))
    host.remove_selected()
    assert not host.objects
    host.undo_action.trigger()
    assert [obj['id'] for obj in host.objects] == [first['id']]
    assert not host.errors


def test_object_statistics_export_is_independent_of_the_open_statistics_table(host, app, tmp_path, monkeypatch):
    host.set_dataset(volume())
    first = add_spot(host, '已打开统计的斑点', .8)
    selected = add_spot(host, '要导出的斑点', 2.4)
    host.set_statistics(first['result']['rows'], first['name'], source_object=first)
    host.rebuild_tree(selected['id'])
    assert host.pages.currentWidget() is host.stats
    before = host.rows
    output = tmp_path / '对象坐标.csv'
    monkeypatch.setattr(save_paths, 'choose_export_path', lambda *_: output)

    host.export_object()
    wait(app, lambda: not host.busy)
    with output.open(encoding='utf-8-sig', newline='') as stream:
        [row] = list(csv.DictReader(stream))
    assert float(row['x']) == 2.4 and row['unit'] == 'µm'
    assert host.rows is before and host.stats_model.source_rows()[0]['x'] == .8


@pytest.mark.parametrize('dtype, identity, suffix', [(np.uint32, 17, '.ome.tif'), (np.uint64, 2**53 + 7, '.npz')])
def test_label_export_preserves_exact_ids_timing_and_calibration(host, app, tmp_path, monkeypatch, dtype, identity, suffix):
    dataset = volume()
    host.set_dataset(dataset)
    labels = np.zeros(dataset.shape[-3:], dtype=dtype)
    labels[1:3, 1:4, 2:6] = identity
    result = measure_labels(labels, dataset.volume(1, 0), dataset.spacing)
    host.accept_result('surface', result, 0, 1, {}, name='第二帧标签')
    output = tmp_path / ('标签' + suffix)

    def choose(parent, title, suggested, formats):
        assert suggested.name.endswith(suffix)
        if dtype is np.uint64:
            assert {extension for _, extension, _ in formats} == {'.npz', '.npy'}
        return output

    monkeypatch.setattr(save_paths, 'choose_export_path', choose)
    host.export_object()
    wait(app, lambda: not host.busy)
    saved = load_dataset(output)
    np.testing.assert_array_equal(saved.volume(0, 0), labels)
    assert saved.data.dtype == dtype and saved.frame_times == (7.5,)
    assert saved.spacing == dataset.spacing and saved.unit == dataset.unit
    assert saved.spatial_provenance == dataset.spatial_provenance
    assert host.settings.value('last_save_directory') == str(tmp_path) and not host.errors


def test_changing_export_source_during_path_selection_creates_no_file(host, app, tmp_path, monkeypatch):
    host.set_dataset(volume())
    obj = add_spot(host, '待导出', .8)
    output = tmp_path / '已失效的坐标.csv'

    def pick_from_new_scene(*_):
        host.set_dataset(volume(10))
        return output

    monkeypatch.setattr(save_paths, 'choose_export_path', pick_from_new_scene)
    host.export_object()
    wait(app, lambda: not host.busy)
    assert not output.exists() and obj not in host.objects
    assert '已改变' in host.statusBar().currentMessage() and not host.errors


def test_project_object_import_keeps_source_statistics_and_appends_only_checked_objects(host, app, tmp_path, monkeypatch):
    host.set_dataset(volume())
    source = add_spot(host, '来自原图', 1.2)
    source_other = add_spot(host, '来自原图第二组', 1.6)
    add_spot(host, '应忽略', 2.4)
    path = tmp_path / '来源.weiview'
    host.save_to(path)
    target = volume(100)
    host.set_dataset(target)
    existing = add_spot(host, '目标原有对象', 2.0)
    host.set_statistics(existing['result']['rows'], existing['name'], source_object=existing, show=False)
    host.view.selection.set_selection({existing['id']: [1]}, emit=True)

    def choose_objects(dialog):
        assert not dialog.import_button.isEnabled()
        dialog.query.setText('来自')
        assert dialog.object_list.item(2).isHidden() and '筛选外 1' in dialog.selection_summary.text()
        dialog.select_filtered_button.click()
        assert dialog.selected_ids() == [source['id'], source_other['id']]
        assert '已选 2' in dialog.selection_summary.text() and '筛选外' not in dialog.selection_summary.text()
        dialog.alignmentCheck.setChecked(True)
        assert dialog.import_button.isEnabled()
        dialog.import_button.click()
        return dialog.result()

    monkeypatch.setattr(QtWidgets.QFileDialog, 'getOpenFileName', lambda *_: (str(path), '维观项目'))
    monkeypatch.setattr(ObjectImportDialog, 'exec_', choose_objects)
    with monkeypatch.context() as patch:
        patch.setattr(host, 'lifetime_dialog', SimpleNamespace(running=True))
        host.import_analysis_objects()
        assert host.tracking_cancel is None and not host.busy and len(host.objects) == 1
    host.import_analysis_objects()
    wait(app, lambda: not host.busy and len(host.objects) == 3)
    imported = host.objects[1]
    imported_other = host.objects[2]
    assert host.dataset is target and host.objects[0] is existing
    assert imported['name'] == source['name'] and imported['scene_uid'] != source['scene_uid']
    assert imported['result']['rows'] == source['result']['rows']
    assert imported['params']['object_import']['source_uid'] == source['scene_uid']
    assert imported_other['params']['object_import']['source_uid'] == source_other['scene_uid']
    actor = host.view.objects[imported['id']]
    assert '对象导入' in host.undo_action.toolTip()
    host.undo_action.trigger()
    assert host.objects == [existing] and not any(
        item['id'] in host.view.objects for item in (imported, imported_other)
    )
    assert host.selected_object() is existing
    assert host.stats_model.source_rows() is existing['result']['rows']
    assert host.view.selection.selection() == {existing['id']: (1,)}
    host.redo_action.trigger()
    assert host.objects[0] is existing and host.objects[1] is imported and host.objects[2] is imported_other
    assert host.view.objects[imported['id']] is actor and host.selected_object() is existing
    assert not host.errors


def test_object_import_filter_retains_a_complete_cell_family(host):
    from weiview.data_io.object_import import dataset_metadata

    meta = dataset_metadata(volume())
    records = [dict(id=1, name='细胞组合', kind='cells', frame=0, channel=0, cell_model=True),
               dict(id=2, name='胞核', kind='surface', frame=0, channel=0, cell_parent=1),
               dict(id=3, name='斑点', kind='spots', frame=0, channel=0)]
    dialog = ObjectImportDialog(dict(dataset=meta, objects=records, path='source.weiview'), meta, host)
    try:
        dialog.query.setText('胞核')
        dialog.select_filtered_button.click()
        assert dialog.selected_ids() == [1, 2] and '筛选外 1' in dialog.selection_summary.text()
        dialog.alignmentCheck.setChecked(True)
        assert dialog.import_button.isEnabled()
        dialog.clear_selection_button.click()
        assert not dialog.selected_ids() and not dialog.import_button.isEnabled()
        dialog.accept()
        assert dialog.result() != dialog.Accepted
    finally:
        dialog.deleteLater()


def test_project_import_rejects_a_source_resaved_after_listing_objects(host, app, tmp_path, monkeypatch):
    host.set_dataset(volume())
    obj = add_spot(host, '来源斑点', .8)
    path = tmp_path / '会更新的来源.weiview'
    host.save_to(path)
    dataset = host.dataset
    edited = edit_spot(obj['result'], dataset.volume(0, 0), dataset.spacing, 1, point=(2.4, 1, 1.2))
    host.replace_object_result(obj, edited)
    updated = host.prepare_session()
    host.set_dataset(volume(100))

    def resave_while_selecting(dialog):
        write_project_bundle(path, *updated)
        dialog.alignmentCheck.setChecked(True)
        dialog.import_button.click()
        return dialog.result()

    monkeypatch.setattr(QtWidgets.QFileDialog, 'getOpenFileName', lambda *_: (str(path), '维观项目'))
    monkeypatch.setattr(ObjectImportDialog, 'exec_', resave_while_selecting)
    host.import_analysis_objects()
    wait(app, lambda: not host.busy)
    assert not host.objects and any('来源工程文件已改变' in error for error in host.errors)


def test_cell_bundle_restores_components_and_refuses_a_replaced_target(host, app, tmp_path, monkeypatch):
    original = volume()
    pixels = np.repeat(original.data, 2, axis=1)
    dataset = VolumeDataset(pixels, spacing=original.spacing, unit=original.unit, channel_names=['胞体', '细胞核'])
    host.set_dataset(dataset)
    labels = np.zeros(dataset.shape[-3:], dtype=np.uint16)
    labels[1:3, 1:5, 1:6] = 1
    nuclei = np.zeros_like(labels)
    nuclei[1:3, 2:4, 2:4] = 1
    body_result = measure_labels(labels, dataset.volume(1, 0), dataset.spacing)
    nucleus_result = measure_labels(nuclei, dataset.volume(1, 1), dataset.spacing)
    root = host.accept_cell_model(dict(recipe=default_cell_recipe(dataset), body_channel=0, nucleus_channel=1,
                                       vesicle_channels=[], frame=1, source='测试来源', spacing=dataset.spacing,
                                       unit=dataset.unit, shape=labels.shape, bounds=None,
                                       model=dict(cells=body_result, nuclei=nucleus_result, vesicles=[], summary={})))
    source_child = host.objects[1]
    source_child['visible'] = False
    output = tmp_path / '完整细胞组合.npz'
    monkeypatch.setattr(save_paths, 'choose_save_path', lambda *_: output)
    host.export_cell_bundle()
    wait(app, lambda: not host.busy)
    assert output.exists() and output.with_suffix('.json').exists()

    target = VolumeDataset(pixels + 100, spacing=dataset.spacing, unit=dataset.unit, channel_names=dataset.channel_names)

    def pick_after_changing_scene(*_):
        host.set_dataset(target)
        return str(output), 'Cells 组合'

    monkeypatch.setattr(QtWidgets.QFileDialog, 'getOpenFileName', pick_after_changing_scene)
    host.import_cell_bundle()
    wait(app, lambda: not host.busy)
    assert not host.objects and '目标图像已改变' in host.statusBar().currentMessage()
    host.import_cell_bundle(output)
    wait(app, lambda: not host.busy and len(host.objects) == 2)
    restored, child = host.objects
    assert host.dataset is target and restored['cell_model'] and restored['scene_uid'] != root['scene_uid']
    assert child['cell_parent'] == restored['id'] and child['channel'] == 1 and child['visible'] is False
    assert child['result']['rows'] == source_child['result']['rows'] and child['frame'] == 1
    np.testing.assert_array_equal(child['result']['labels'], nuclei)
    assert not host.errors
