import csv
from types import SimpleNamespace

import numpy as np
from PyQt5 import QtCore, QtWidgets

from test_creation_preview import prepare_surface, preview
from test_multiple_flim_ui import app, host, wait
from weiview.app import save_paths
from weiview.app.edit_history import RoiState
from weiview.classification.classifications import FORMAT


def create_surface(host, app):
    preview(host, app)
    host.apply_creation_button.click()
    return host.selected_object()


def rules(name='低强度'):
    return dict(format=FORMAT, groups=[
        dict(id='dim', name=name, color='#E06A43', mode='rules', rules=[dict(field='mean_intensity', max=100)]),
        dict(id='bright', name='高强度', color='#4D9BED', mode='rules', rules=[dict(field='mean_intensity', min=101)]),
    ])


def test_classification_preview_apply_undo_controls_and_saved_project(host, app, tmp_path, monkeypatch):
    prepare_surface(host)
    obj=create_surface(host,app)
    original=obj['result'];actor=host.view.objects[obj['id']]
    assert len(original['rows'])==2
    host.open_classifications(obj)
    dialog=host.classification_dialog
    dialog.controls.set_configuration(rules(),emit=True)

    with monkeypatch.context() as patch:
        patch.setattr(host,'lifetime_dialog',SimpleNamespace(running=True))
        dialog.controls.preview_button.click()
        assert not dialog.running and dialog.controls.preview_button.isEnabled()

    dialog.controls.preview_button.click()
    wait(app,lambda:not host.busy)
    preview_actor=dialog.view.objects['classification-preview']
    assert dialog.apply_button.isEnabled() and obj['result'] is original
    assert preview_actor._instance_coloring['field']=='classification'
    assert getattr(actor,'_instance_coloring',{}).get('field','uniform')=='uniform'
    assert dialog.model.source_rows()[0]['classification']=='低强度'
    dialog.colorize.setChecked(False)
    assert preview_actor._instance_coloring['field']=='uniform'
    dialog.colorize.setChecked(True)
    dialog.statistics_button.click()
    assert [r['classification'] for r in host.stats_model.source_rows()]==['低强度']
    dialog.controls.set_current_group('bright',emit=True)
    assert [r['classification'] for r in host.stats_model.source_rows()]==['高强度']

    dialog.controls.set_configuration(rules('弱信号'),emit=True)
    assert not dialog.apply_button.isEnabled() and not dialog.statistics_button.isEnabled()
    assert host.stats_model.source_rows() is original['rows']
    assert preview_actor._instance_coloring['field']=='uniform'

    dialog.controls.preview_button.click()
    wait(app,lambda:not host.busy)
    prepared=dialog.preview_result
    dialog.apply_button.click()
    wait(app,lambda:not host.busy and host.classification_dialog is None)
    assert obj['result'] is prepared and host.view.objects[obj['id']] is actor
    assert actor._instance_coloring['field']=='classification'
    assert host.stats_model.source_rows() is prepared['rows']
    assert {r['classification'] for r in prepared['rows']}=={'弱信号','高强度'}

    path=tmp_path/'分类场景.weiview'
    host.save_to(path)
    host.undo_object(obj)
    assert obj['result'] is original and actor._instance_coloring['field']=='uniform'
    assert host.stats_model.source_rows() is original['rows']
    host.load_session(str(path))
    wait(app,lambda:not host.busy)
    restored=host.objects[0]
    assert {r['classification'] for r in restored['result']['rows']}=={'弱信号','高强度'}
    np.testing.assert_array_equal(restored['result']['labels'],original['labels'])
    assert not host.errors


def test_stats_export_follows_the_table_after_another_object_is_selected(host, app, tmp_path, monkeypatch):
    prepare_surface(host)
    first=create_surface(host,app)
    host.threshold.setValue(105)
    second=create_surface(host,app)
    assert len(first['result']['rows'])==2 and len(second['result']['rows'])==1
    host.set_statistics(first['result']['rows'],first['name'],source_object=first)
    host.rebuild_tree(second['id'])
    host.object_selected()
    assert host.selected_object() is second and host.rows is second['result']['rows']

    output=tmp_path/'当前统计表.csv'
    monkeypatch.setattr(save_paths,'choose_export_path',lambda *args:output)
    host.export_statistics_table()
    wait(app,lambda:not host.busy and output.exists())
    with output.open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    assert [int(row['id']) for row in rows]==[r['id'] for r in first['result']['rows']]

    host.restore_roi(RoiState(((10,19),(0,15),(0,7)),True,False,False,False))
    source_row=next(i for i,row in enumerate(first['result']['rows']) if row['x']/host.dataset.spacing[0]<10)
    index=host.stats_proxy.mapFromSource(host.stats_model.index(source_row,0))
    host.focus_statistic(index)
    assert host.pages.currentWidget() is host.stats and 'ROI 外' in host.statusBar().currentMessage()
    host.clear_roi()
    host.focus_statistic(index)
    assert host.pages.currentWidget() is host.sections and host.sections.indices[0]<10
    assert not host.errors


def test_statistics_plot_and_exports_follow_the_current_rows(host, app, tmp_path, monkeypatch):
    from weiview.measurements.statistics_plot import StatisticsPlotDialog

    rows = [
        dict(id=1, label='保留', intensity=7.),
        dict(id=2, label='隐藏', intensity=90.),
        dict(id=3, label='保留', intensity=11.),
    ]
    host.set_statistics(rows, '独立统计')
    selection = host.table.selectionModel()
    for row in (0, 2):
        selection.select(host.stats_proxy.mapFromSource(host.stats_model.index(row, 0)),
                         QtCore.QItemSelectionModel.Select | QtCore.QItemSelectionModel.Rows)
    host.stats_proxy.sort(2, QtCore.Qt.DescendingOrder)
    host.stats_filter.setText('保留')
    assert sorted(host.stats_proxy.source_row(index) for index in selection.selectedRows()) == [0, 2]

    plotted = []
    def choose_column(dialog):
        dialog.setTextValue('intensity')
        return QtWidgets.QDialog.Accepted
    monkeypatch.setattr(QtWidgets.QInputDialog, 'exec_', choose_column)
    monkeypatch.setattr(StatisticsPlotDialog, 'exec_', lambda dialog: plotted.extend(dialog.values))
    host.plot_stats()
    assert plotted == [11., 7.]

    output = tmp_path / '已有统计.csv'
    output.write_text('original', encoding='utf-8')
    def choose_after_filter_changed(*args):
        host.stats_filter.setText('隐藏')
        return output
    monkeypatch.setattr(save_paths, 'choose_export_path', choose_after_filter_changed)
    host.export_statistics_table(filtered=True)
    assert not host.busy and output.read_text(encoding='utf-8') == 'original'
    assert '已改变' in host.statusBar().currentMessage()

    host.stats_filter.setText('保留')
    selection.select(host.stats_proxy.index(0, 0),
                     QtCore.QItemSelectionModel.ClearAndSelect | QtCore.QItemSelectionModel.Rows)
    monkeypatch.setattr(save_paths, 'choose_export_path', lambda *args: output)
    host.stats_export_selection.click()
    wait(app, lambda: not host.busy)
    with output.open(encoding='utf-8-sig', newline='') as stream:
        assert [row['id'] for row in csv.DictReader(stream)] == ['3']


def test_saved_classification_profile_is_used_by_subsequent_creation(host, app):
    prepare_surface(host)
    host.open_classifications(profile_kind='surface')
    dialog=host.classification_dialog
    dialog.controls.set_configuration(rules(),emit=True)
    dialog.controls.preview_button.click()
    wait(app,lambda:not host.busy)
    assert dialog.apply_button.isEnabled()
    dialog.apply_button.click()
    assert host.classification_dialog is None and 'surface' in host.classification_enabled_kinds
    obj=create_surface(host,app)
    assert {r['classification'] for r in obj['result']['rows']}=={'低强度','高强度'}
    assert host.view.objects[obj['id']]._instance_coloring['field']=='classification'
    assert not host.errors
