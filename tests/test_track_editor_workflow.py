import csv
from threading import Event
from types import SimpleNamespace

import numpy as np
from PyQt5 import QtCore, QtGui, QtTest, QtWidgets

from test_multiple_flim_ui import app, host, volumes, wait
from weiview.app import save_paths
from weiview.data_io.data import VolumeDataset
from weiview.tracking import tracking_graph
from weiview.tracking.tracking_io import load_tracks


def test_track_draft_link_split_undo_export_and_close(host, app, tmp_path, monkeypatch):
    dataset,_=volumes()
    host.set_dataset(VolumeDataset(np.repeat(dataset.data,4,axis=0),spacing=(.4,.5,1.2),unit='µm',
                                  channel_names=['Signal'],frame_times=(0.,1.,3.,6.)),initial_frame=2)
    host.sections.set_position((5,6,3))
    host.open_track_editor()
    editor=host.track_dialog
    assert editor.time.value()==editor.edit_frame.value()==3 and editor.index.value()==3
    assert '3 s' in editor.info.text()

    for frame in (1,2,3):
        editor.edit_frame.setValue(frame)
        for field,value in zip(editor.coordinates,(2.+frame*.4,2.5,2.4)):field.setValue(value)
        editor.add_button.click()
        wait(app,lambda:not host.busy and not editor.running)
    identities=[row['id'] for row in editor.draft['rows']]
    assert len(identities)==3 and not host.objects

    def choose_link(a,b):
        editor.source_id.setText(str(a));editor.target_id.setText(str(b))

    choose_link(*identities[:2])
    draft=editor.draft
    with monkeypatch.context() as patch:
        patch.setattr(host,'lifetime_dialog',SimpleNamespace(running=True))
        editor.link_button.click()
        assert editor.draft is draft and not editor.running and not host.busy
        assert editor.link_button.isEnabled() and '稍后可重试' in editor.status.text()

    started=Event();link=tracking_graph.link_observations

    def wait_for_cancel(*args, **kwargs):
        started.set()
        if not editor.cancel_event.wait(5):raise RuntimeError('Cancellation was not requested')
        return link(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(tracking_graph,'link_observations',wait_for_cancel)
        editor.link_button.click()
        wait(app,started.is_set)
        editor.cancel_button.click()
        wait(app,lambda:not host.busy and not editor.running)
    assert editor.draft is draft and '已取消' in editor.status.text()

    editor.link_button.click()
    wait(app,lambda:not host.busy and not editor.running)
    choose_link(*identities[1:]);editor.link_button.click()
    wait(app,lambda:not host.busy and not editor.running)
    editor.apply_button.click()
    obj=editor.obj;original=obj['result']
    assert len(original['edges'])==2 and original['summary'][0]['duration']==2
    assert not editor.dirty and not editor.apply_button.isEnabled()

    host.view.selection.set_level('tracks','track')
    host.set_statistics(host.scene_rows(obj),obj['name'],source_object=obj)
    assert editor.select_from_scene('track',[original['summary'][0]['track_id']])
    assert set(editor.selected_ids())==set(identities) and editor.time.value()==1
    choose_link(*identities[:2]);editor.unlink_button.click()
    wait(app,lambda:not host.busy and not editor.running)
    assert len(editor.draft['summary'])==2 and obj['result'] is original
    assert set(editor.selected_ids())==set(identities)
    editor.undo_button.click()
    assert not editor.dirty and not editor.apply_button.isEnabled()
    assert len(editor.draft['summary'])==1 and set(editor.selected_ids())==set(identities)

    editor.unlink_button.click()
    wait(app,lambda:not host.busy and not editor.running)
    with monkeypatch.context() as patch:
        patch.setattr(host,'lifetime_dialog',SimpleNamespace(running=True))
        editor.apply_button.click()
        assert not editor.running and editor.dirty and obj['result'] is original
    editor.apply_button.click()
    wait(app,lambda:not host.busy and not editor.running)
    assert len(obj['result']['summary'])==len(host.stats_model.source_rows())==2
    assert editor.undo_scene_button.isEnabled() and not editor.dirty
    editor.undo_scene_button.click()
    assert obj['result'] is original and len(host.stats_model.source_rows())==1
    assert not editor.undo_scene_button.isEnabled()

    editor.select(identities[-1])
    editor.edit_frame.setValue(4);editor.move_button.click()
    wait(app,lambda:not host.busy and not editor.running)
    assert editor.time.value()==4 and editor.draft['summary'][0]['duration']==3
    editor.undo_button.click()
    assert editor.time.value()==3 and editor.current_id==identities[-1] and not editor.dirty
    editor.remove_button.click()
    wait(app,lambda:not host.busy and not editor.running)
    assert len(editor.draft['rows'])==2 and editor.current_id is None
    editor.undo_button.click()
    assert editor.selected_ids()==[identities[-1]] and editor.time.value()==3 and not editor.dirty

    archive=tmp_path/'追踪结果.NPZ'
    monkeypatch.setattr(save_paths,'choose_save_path',lambda *args:archive)
    companion=tmp_path/'追踪结果.points.csv'
    companion.write_text('already exists',encoding='utf-8')
    monkeypatch.setattr(QtWidgets.QMessageBox,'question',lambda *args:QtWidgets.QMessageBox.No)
    editor.export_dialog()
    assert not host.busy and not archive.exists() and companion.read_text(encoding='utf-8')=='already exists'
    monkeypatch.setattr(QtWidgets.QMessageBox,'question',lambda *args:QtWidgets.QMessageBox.Yes)
    editor.export_dialog()
    wait(app,lambda:not host.busy and not editor.running)
    restored=load_tracks(archive)
    assert [row['id'] for row in restored['result']['rows']]==identities
    assert restored['context']['spacing']==[.4,.5,1.2]
    assert len(list(tmp_path.glob('追踪结果.*')))==6
    with (tmp_path/'追踪结果.edges.csv').open(encoding='utf-8-sig',newline='') as stream:
        links=list(csv.DictReader(stream))
    assert [(int(row['source_observation_id']),int(row['target_observation_id'])) for row in links]==list(zip(identities,identities[1:]))

    editor.unlink_button.click()
    wait(app,lambda:not host.busy and not editor.running)
    assert editor.close_button.text()=='放弃草稿'
    editor.close_button.click()
    assert host.track_dialog is None and obj['result'] is original and not host.errors

    project=tmp_path/'轨迹场景.weiview'
    host.save_to(project)
    host.load_session(str(project))
    wait(app,lambda:not host.busy)
    track=host.objects[0]['result']
    np.testing.assert_array_equal(track['edges'],original['edges'])
    assert [row['id'] for row in track['rows']]==identities and host.dataset.frame_times==(0.,1.,3.,6.)
    assert not host.errors


def test_track_draft_redo_restores_the_graph_and_clears_after_a_new_edit(host, app):
    dataset,_=volumes()
    host.set_dataset(VolumeDataset(np.repeat(dataset.data,3,axis=0),frame_times=(0.,1.,3.)))
    host.open_track_editor()
    editor=host.track_dialog
    editor.add_button.click()
    wait(app,lambda:not host.busy and not editor.running)
    identity=editor.draft['rows'][0]['id']
    editor.select(identity)
    editor.edit_frame.setValue(3)
    editor.coordinates[0].setValue(2)
    editor.move_button.click()
    wait(app,lambda:not host.busy and not editor.running)
    changed=editor.draft
    assert editor.time.value()==3 and not host.objects

    def shortcut(action, sequence):
        key=QtGui.QKeySequence(sequence)
        assert key in action.shortcuts() and action.isEnabled()
        QtWidgets.QApplication.sendEvent(action,QtGui.QShortcutEvent(key,0))

    shortcut(editor.undo_action,'Ctrl+Z')
    assert editor.time.value()==1 and editor.selected_ids()==[identity]
    shortcut(editor.redo_action,'Ctrl+Shift+Z')
    assert editor.draft is changed and editor.time.value()==3
    assert editor.selected_ids()==[identity] and editor.coordinates[0].value()==2
    assert not editor.redo_button.isEnabled() and not host.objects

    editor.undo_button.click()
    assert editor.redo_button.isEnabled()
    editor.show_points.setChecked(False)
    assert not editor.redo_button.isEnabled() and not editor.redo_action.isEnabled()
    editor.apply_button.click()
    assert len(host.objects)==1 and not editor.undo_button.isEnabled()
    assert not editor.redo_button.isEnabled()


def test_escape_and_window_close_protect_unapplied_track_draft(host, app):
    dataset,_=volumes()
    host.set_dataset(dataset)
    host.open_track_editor()
    editor=host.track_dialog
    editor.add_button.click()
    wait(app,lambda:not host.busy and not editor.running)
    draft=editor.draft
    prompts=[]

    def choose_close(discard=False):
        prompt=next((box for box in app.topLevelWidgets() if isinstance(box,QtWidgets.QMessageBox)
                     and box.isVisible() and box.parent() is editor),None)
        if prompt is not None:
            prompts.append(prompt.defaultButton().text())
            target=next((button for button in prompt.buttons() if prompt.buttonRole(button)==prompt.DestructiveRole),None) if discard else prompt.defaultButton()
            (target or prompt.defaultButton()).click()

    QtCore.QTimer.singleShot(0,choose_close)
    QtTest.QTest.keyClick(editor,QtCore.Qt.Key_Escape)
    assert host.track_dialog is editor and editor.isVisible() and editor.draft is draft
    QtCore.QTimer.singleShot(0,choose_close)
    assert not editor.close()
    assert prompts==['继续编辑','继续编辑'] and editor.draft is draft and not host.objects

    QtCore.QTimer.singleShot(0,lambda:choose_close(discard=True))
    assert editor.close()
    assert host.track_dialog is None and not host.objects


def test_track_table_filter_never_leaves_hidden_edit_targets(host, app):
    dataset,_=volumes()
    host.set_dataset(dataset)
    host.open_track_editor()
    editor=host.track_dialog
    assert not editor.remove_button.isEnabled() and not editor.move_button.isEnabled()

    for x in (1.25,5.25):
        editor.coordinates[0].setValue(x)
        editor.add_button.click()
        wait(app,lambda:not host.busy and not editor.running)
    first,second=[row['id'] for row in editor.draft['rows']]
    editor.select(first)
    selection=editor.table_views['rows'].selectionModel()
    proxy=editor.proxies['rows']
    row=proxy.mapFromSource(editor.models['rows'].index(editor.row_lookup[second],0))
    selection.select(row,QtCore.QItemSelectionModel.Select|QtCore.QItemSelectionModel.Rows)
    assert set(editor.selected_ids())=={first,second}

    editor.table_views['rows'].sortByColumn(0,QtCore.Qt.DescendingOrder)
    assert set(editor.selected_ids())=={first,second} and editor.current_id==first
    editor.queries['rows'].setText('5.25')
    assert editor.selected_ids()==[second] and editor.current_id==second
    assert editor.current.text()==str(second) and editor.coordinates[0].value()==5.25
    editor.current.setText(str(first))
    editor.point_assignment_buttons[0].click()
    assert editor.source_id.text()==str(second)

    draft=editor.draft
    editor.queries['rows'].setText('无匹配')
    assert proxy.rowCount()==0 and not editor.selected_ids() and editor.current_id is None
    assert not editor.current.text() and not editor.remove_button.isEnabled() and not editor.move_button.isEnabled()
    editor.remove()
    editor.move()
    assert editor.draft is draft and not editor.running
    editor.queries['rows'].clear()
    assert not editor.selected_ids()

    editor.current.setText(str(second))
    QtTest.QTest.keyClick(editor.current,QtCore.Qt.Key_Return)
    assert editor.selected_ids()==[second]
    editor.queries['rows'].setText('5.25')
    editor.timeline.observationPicked.emit(first)
    assert not editor.queries['rows'].text() and editor.selected_ids()==[first]
    editor.remove_button.click()
    wait(app,lambda:not host.busy and not editor.running)
    assert [row['id'] for row in editor.draft['rows']]==[second] and not editor.selected_ids()
    editor.undo_button.click()
    assert editor.draft is draft and editor.selected_ids()==[first]
