import numpy as np

from test_multiple_flim_ui import app, host, wait
from weiview.data_io.data import VolumeDataset


def prepare_surface(host):
    data = np.zeros((2, 1, 8, 16, 20), dtype=np.uint16)
    data[:, :, 2:6, 3:8, 2:6] = 80
    data[:, :, 2:6, 8:13, 12:17] = 120
    host.set_dataset(VolumeDataset(data, spacing=(.4, .5, 1.2), unit='µm'))
    host.choose_analysis('surface')
    host.sigma.setValue(0)
    host.min_voxels.setValue(3)
    host.threshold.setValue(30)


def preview(host, app):
    host.run_button.click()
    wait(app, lambda: not host.busy)
    assert not host.errors
    assert host._pending_creation is not None
    return host._pending_creation['records'][0]


def test_creation_preview_uses_roi_until_applying_to_full_image(host, app, tmp_path, monkeypatch):
    from threading import Event

    prepare_surface(host)
    host._roi_from_box(((0, 8), (0, 15), (0, 7)))
    host.crop_scope.setChecked(True)
    host.creation_full_image_final.setChecked(True)
    draft = preview(host, app)
    assert len(draft['result']['rows']) == 1
    assert not draft['result']['labels'][..., 9:].any()
    assert host.apply_creation_button.text() == '创建全图'
    assert not host.objects

    host.set_frame(1)
    assert host._creation_preview_actor is None
    assert '当前帧在预览范围外' in host.preview_status.text()

    original_analysis = host._analysis_call
    started = Event()

    def wait_for_cancel(kind,volume,params,spacing):
        started.set()
        if not host.tracking_cancel.wait(5):raise RuntimeError('Cancellation was not requested')
        return original_analysis(kind,volume,params,spacing)

    with monkeypatch.context() as patch:
        patch.setattr(host,'_analysis_call',wait_for_cancel)
        host.apply_creation_button.click()
        wait(app,started.is_set)
        host.cancel_tracking_button.click()
        wait(app,lambda:not host.busy)
    assert not host.objects and host._pending_creation['records'][0] is draft

    host.apply_creation_button.click()
    wait(app, lambda: not host.busy)
    obj = host.objects[0]
    assert obj['frame'] == 0 and len(obj['result']['rows']) == 2
    assert obj['creation_scope']['final_full_image'] is True
    assert obj['creation_scope']['tuning_roi'] == [[0, 8], [0, 15], [0, 7]]
    assert host._pending_creation is None and not host.errors
    path = tmp_path/'分割结果.weiview'
    host.save_to(path)
    host.load_session(str(path))
    wait(app,lambda:not host.busy)
    restored=host.objects[0]
    assert restored['scene_uid']==obj['scene_uid'] and restored['creation_scope']==obj['creation_scope']
    np.testing.assert_array_equal(restored['result']['labels'],obj['result']['labels'])


def test_creation_settings_invalidate_preview_and_replacement_keeps_undo(host, app):
    prepare_surface(host)
    preview(host, app)
    host.threshold.setValue(35)
    assert host._pending_creation is None and not host.apply_creation_button.isEnabled()
    assert '重新计算预览' in host.preview_status.text()

    host.crop_scope.setChecked(True)
    host._roi_from_box(((0, 8), (0, 15), (0, 7)))
    preview(host, app)
    host._roi_from_box(((0, 19), (0, 15), (0, 7)))
    assert host._creation_preview_actor is None and not host.apply_creation_button.isEnabled()

    preview(host, app)
    host.apply_creation_button.click()
    obj = host.objects[0]
    original_result = obj['result']
    original_scope = obj['creation_scope']
    assert len(original_result['rows']) == 2

    host.creation_target.setCurrentIndex(host.creation_target.findData('replace'))
    host._roi_from_box(((0, 8), (0, 15), (0, 7)))
    preview(host, app)
    host.cancel_creation_button.click()
    assert obj['result'] is original_result and host.view.objects[obj['id']].GetVisibility()
    preview(host, app)
    host.apply_creation_button.click()
    assert host.objects == [obj] and len(obj['result']['rows']) == 1
    assert obj['creation_scope']['roi'][0] == [0, 8]
    host.undo_object(obj)
    assert obj['result'] is original_result and obj['creation_scope'] == original_scope
    assert not host.errors
