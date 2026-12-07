import json
from threading import Event
from types import SimpleNamespace

import numpy as np

from test_creation_preview import prepare_surface, preview
from test_multiple_flim_ui import app, host, wait
from weiview.app import save_paths
from weiview.colocalization import relation_workflow
from weiview.data_io.data import VolumeDataset


def compute(dialog, host, app):
    dialog.compute_button.click()
    wait(app,lambda:not host.busy and not dialog.running)
    assert dialog.result is not None,dialog.status.text()
    return dialog.result


def assert_can_retry(dialog, host, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(host,'lifetime_dialog',SimpleNamespace(running=True))
        dialog.compute_button.click()
        assert not dialog.running and dialog.compute_button.isEnabled()
        assert '稍后可重试' in dialog.status.text()


def test_voxel_colocalization_export_checks_draft_and_channel_is_undoable(host, app, tmp_path, monkeypatch):
    z,y,x=np.indices((4,8,10))
    a=(x+y+z).astype(np.uint16)
    b=(x+z*2).astype(np.uint16)
    dataset=VolumeDataset(np.repeat(np.stack((a,b))[None],2,axis=0),spacing=(.3,.4,.9),unit='µm',
                          channel_names=['A','B'],frame_times=(0.,2.),
                          spatial_provenance={'calibration_before':{'spacing_xyz':[1,1,1],'unit':'px'}})
    host.set_dataset(dataset)
    host.open_coloc()
    dialog=host.coloc_dialog
    dialog.threshold_a.setValue(5)
    dialog.threshold_b.setValue(7)
    assert_can_retry(dialog,host,monkeypatch)

    result=compute(dialog,host,app)
    intersection=(a>5)&(b>7)
    assert result['frames'][0]['metrics']['selected_both']==np.count_nonzero(intersection)
    output=tmp_path/'共定位统计.json'

    def change_draft(*_):
        dialog.threshold_a.setValue(6)
        return output

    monkeypatch.setattr(save_paths,'choose_save_path',change_draft)
    dialog.export_button.click()
    assert not output.exists() and dialog.result is None and not dialog.create_button.isEnabled()
    dialog.threshold_a.setValue(5)
    compute(dialog,host,app)
    monkeypatch.setattr(save_paths,'choose_save_path',lambda *args:output)
    dialog.export_button.click()
    wait(app,lambda:not host.busy and not dialog.running)
    saved=json.loads(output.read_text(encoding='utf-8'))
    assert saved['frames'][0]['metrics']['selected_both']==int(intersection.sum())
    assert output.with_suffix('.csv').exists()

    dialog.create_button.click()
    wait(app,lambda:not host.busy and not dialog.running)
    derived=host.dataset
    assert derived.n_channels==3 and dialog.source_valid() and len(host.coloc_records)==1
    np.testing.assert_array_equal(derived.data[:,:2],dataset.data)
    np.testing.assert_array_equal(derived.volume(0,2),intersection)
    assert not derived.volume(1,2).any() and derived.spatial_provenance==dataset.spatial_provenance
    dialog.close_button.click()
    host.undo_action.trigger()
    assert host.dataset is dataset and not host.coloc_records
    host.redo_action.trigger()
    assert host.dataset is derived and len(host.coloc_records)==1 and not host.errors


def test_relation_geometry_invalidates_live_result_but_preserves_history(host, app, tmp_path, monkeypatch):
    prepare_surface(host)
    preview(host,app)
    host.apply_creation_button.click()
    surface=host.selected_object()
    host.choose_analysis('spots')
    host.add_manual_spot(1.4,2.5,4.2)
    wait(app,lambda:not host.busy and len(host.objects)==2)
    spot=next(obj for obj in host.objects if obj['kind']=='spots')
    host.open_relations()
    dialog=host.relation_dialog
    dialog.source_a.setCurrentIndex(dialog.source_a.findData(spot['id']))
    dialog.source_b.setCurrentIndex(dialog.source_b.findData(surface['id']))
    dialog.mode.setCurrentIndex(dialog.mode.findData('spots_in_labels'))
    assert_can_retry(dialog,host,monkeypatch)
    result=compute(dialog,host,app)
    assert result['summary']['assigned_count']==1 and result['summary']['target_count']==2
    assert dialog.models[0].rowCount()==1 and dialog.models[1].rowCount()==2

    started=Event();build=relation_workflow.build_relations

    def recalculate(*args,**kwargs):
        started.set()
        if not dialog.cancel_event.wait(5):raise RuntimeError('Cancellation was not requested')
        return build(*args,**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(relation_workflow,'build_relations',recalculate)
        dialog.compute_button.click()
        wait(app,started.is_set)
        dialog.cancel_button.click()
        wait(app,lambda:not host.busy and not dialog.running)
    assert dialog.result is result and '已取消' in dialog.status.text()

    dialog.remember_button.click()
    wait(app,lambda:not host.busy and not dialog.running)
    record=host.relation_records[0]
    old=surface['result']
    host.replace_object_result(surface,dict(old,labels=old['labels'].copy()))
    dialog.copy_button.click()
    assert dialog.result is None and len(host.objects)==2 and '重新计算' in dialog.status.text()

    dialog.load_record(record)
    assert dialog.export_button.isEnabled() and not dialog.copy_button.isEnabled()
    path=tmp_path/'对象关系.json'
    monkeypatch.setattr(save_paths,'choose_save_path',lambda *args:path)
    dialog.export_button.click()
    wait(app,lambda:not host.busy and not dialog.running)
    exported=json.loads(path.read_text(encoding='utf-8'))
    assert exported['summary']['assigned_count']==1 and exported['context']==record['context']
    dialog.close_button.click()

    project=tmp_path/'对象关系工程.weiview'
    host.save_to(project)
    host.load_session(str(project))
    wait(app,lambda:not host.busy)
    assert host.relation_records[0]['summary']['assigned_count']==1 and not host.errors


def test_spot_colocalization_recovers_after_refused_task(host, app, monkeypatch):
    from weiview.spots.spot_edit import edit_spot

    prepare_surface(host)
    dataset=host.dataset
    for name,point in [('A',(1.,2.,2.4)),('B',(1.2,2.,2.4))]:
        empty=dict(points=np.empty((0,3)),radii=np.empty(0),rows=[])
        result=edit_spot(empty,dataset.volume(),dataset.spacing,None,point=point,radius=.5)
        host.accept_result('spots',result,0,0,{},name=name)
    host.open_spot_colocalization()
    dialog=host.spot_coloc_dialog
    for field,obj in zip(dialog.source_fields,host.objects):field.setCurrentIndex(field.findData(obj['id']))
    dialog.distance.setText('0.25')
    assert_can_retry(dialog,host,monkeypatch)
    result=compute(dialog,host,app)
    assert result['summary']['pair_count']==1 and result['summary']['matched_counts']==[1,1]
    assert not host.errors


def test_contact_events_recovers_after_refused_task(host, app, monkeypatch):
    prepare_surface(host)
    scope=host.creation_time_scope
    scope.modeCombo.setCurrentIndex(scope.modeCombo.findData('all'))
    host.crop_scope.setChecked(True)
    host.creation_hide_previous.setChecked(False)
    sources=[]
    for limits in ((0,8),(10,19)):
        host._roi_from_box((limits,(0,15),(0,7)))
        preview(host,app)
        host.apply_creation_button.click()
        sources.append([obj['id'] for obj in host.objects[-2:]])
    host.open_contact_analysis()
    dialog=host.contact_dialog
    dialog.source_a.set_ids(sources[0]);dialog.source_b.set_ids(sources[1]);dialog.distance.setText('10')
    assert_can_retry(dialog,host,monkeypatch)
    result=compute(dialog,host,app)
    assert result['summary']['accepted_event_count']==1 and result['summary']['contact_observations']==2
    assert not host.errors
