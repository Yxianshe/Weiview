import numpy as np
import pytest
from PyQt5 import QtCore, QtTest, QtWidgets

from test_multiple_flim_ui import app, host, volumes, wait
from weiview.app.edit_history import RoiState
from weiview.data_io.data import VolumeDataset, load_dataset, save_dataset
from weiview.preprocessing import processing_preview_host
from weiview.preprocessing.flatfield_dialog import FlatFieldDialog
from weiview.preprocessing.image_process_dialog import ImageProcessDialog
from weiview.preprocessing.measured_psf_dialog import MeasuredPSFDialog


def test_processing_preview_export_apply_undo_and_redo(host, app, tmp_path, monkeypatch):
    from weiview.measurements.measurement_core import make_measurement

    intensity,lifetime=volumes()
    data=np.concatenate((intensity.data,intensity.data*2),axis=0).astype(np.uint16)
    original=VolumeDataset(data,spacing=(.4,.6,1.6),unit='µm',channel_names=['Signal'],
                           name='Sample',frame_times=(0.,3.5),
                           spatial_provenance={'calibration_before':{'spacing_xyz':[.5,.5,2.0],'unit':'µm'}})
    host.set_dataset(original,initial_frame=1)
    host.open_lifetime()
    pane=host.scalar_workspace
    pane.controller.set_pair(dict(intensity=original.volume(1,0),lifetime=lifetime.volume(),
        spacing=original.spacing,unit=original.unit,intensity_source='Intensity',lifetime_source='Lifetime'))
    pane.controller.apply_display()
    wait(app,lambda:pane.matches() and not pane.controller.running)
    host.choose_analysis('spots')
    host.add_manual_spot(3,4,3.2)
    wait(app,lambda:not host.busy and bool(host.objects))
    key=host.objects[0]['id'];actor=host.view.objects[key]
    host.measurement_records=[make_measurement(id=1,plane='XZ',frame=1,channels=[0],slice_index=6,
        points_uv=[(3,1),(8,2)],shape=original.shape,spacing=original.spacing,unit=original.unit)]
    host.refresh_measurements()
    host.show_slice_plane('XZ')
    roi=RoiState(((2,12),(3,11),(0,4)),True,False,False,False)
    host.restore_roi(roi)

    def configure(dialog):
        dialog.methodCombo.setCurrentIndex(dialog.methodCombo.findData('normalize'))
        dialog.use_roiCheck.setChecked(True)
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(ImageProcessDialog,'exec_',lambda dialog:QtWidgets.QDialog.Rejected)
    host.image_process_action.trigger()
    assert not host.busy and host.image_process_dialog is None and host.dataset is original

    host.choose_analysis('process')
    host.show_slice_plane('XZ')
    host.process_method.setCurrentIndex(host.process_method.findData('normalize'))

    def configure_from_sidebar(dialog):
        assert dialog.methodCombo.currentData()=='normalize'
        return configure(dialog)

    monkeypatch.setattr(ImageProcessDialog,'exec_',configure_from_sidebar)
    host.run_button.click()
    wait(app,lambda:not host.busy and host.image_process_dialog is not None)
    preview=host.image_process_dialog
    preview.before.set_position((6,7,2))
    preview.time_spin.setValue(1)
    assert preview.before.indices==preview.after.indices==[6,7,2]
    assert preview.before.t==preview.after.t==0
    preview.close_button.click()
    assert host.image_process_dialog is None and host.dataset is original and pane.matches()

    monkeypatch.setattr(ImageProcessDialog,'exec_',configure)
    host.image_process_action.trigger()
    wait(app,lambda:not host.busy and host.image_process_dialog is not None)
    preview=host.image_process_dialog
    derived=preview.derived
    np.testing.assert_array_equal(derived.data[0],original.data[0])
    np.testing.assert_array_equal(derived.data[...,0],original.data[...,0])
    assert derived.data[1,0,2,6,6]<1 and original.data[1,0,2,6,6]>1
    output=tmp_path/'处理结果.ome.tif'
    monkeypatch.setattr(processing_preview_host,'choose_export_path',lambda *args:output)
    preview.export_button.click()
    wait(app,lambda:not host.busy and output.exists())
    saved=load_dataset(output)
    np.testing.assert_array_equal(saved.data,derived.data)
    assert saved.spacing==original.spacing and saved.frame_times==original.frame_times
    assert saved.spatial_provenance==original.spatial_provenance
    assert host.dataset is original and host.view.objects[key] is actor

    preview.apply_button.click()
    assert host.dataset is derived and not host.objects and pane.binding_record() is None
    assert host.current_frame==1 and host.roi_state()==roi and len(host.measurement_records)==1
    host.undo_action.trigger()
    assert host.dataset is original and pane.matches() and host.view.objects[key] is actor
    assert host.objects[0]['id']==key and host.roi_state()==roi
    assert host.sections.visible_planes()==('XZ',) and host.current_frame==1
    host.redo_action.trigger()
    assert host.dataset is derived and not host.objects and pane.binding_record() is None
    assert not host.errors


def test_resample_preserves_physical_view_catalog_and_export_metadata(host, app, tmp_path, monkeypatch):
    from weiview.app.snapshot import captured_spatial_metadata
    from weiview.data_io.multiple_data import source_entry
    from weiview.preprocessing.resample_dialog import Resample3DDialog
    from weiview.scene.roi_box_core import indices_from_world, world_edges

    first, other = volumes()
    original = VolumeDataset(first.data, spacing=(.4, .6, 1.2), unit='µm',
                            spatial_provenance={'calibrated_axes': ['X', 'Y']})
    host.set_dataset(original)
    host._volume_sources = [source_entry(original), source_entry(other)]
    ids = [entry['id'] for entry in host._volume_sources]
    host.resize(1080, 720)
    host.show()
    host.show_slice_plane('XZ')
    bounds = ((3, 13), (2, 12), (1, 4))
    roi = RoiState(bounds, True, False, False, False, (('Cell', bounds),))
    host.restore_roi(roi)
    host.sections.set_position((6, 7, 2))
    QtTest.QTest.qWait(35)
    canvas = host.sections.canvases['XZ']
    canvas.zoom_at(canvas.viewport().rect().center() + QtCore.QPoint(18, 10), 1.5)
    saved_view = canvas.viewport_state()

    def configure(dialog):
        for field, size in zip(dialog.size_fields, (35, 31, 9)):
            field.setValue(size)
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(Resample3DDialog, 'exec_', configure)
    host.resample_action.trigger()
    wait(app, lambda: not host.busy and host.resample_preview is not None)
    preview = host.resample_preview
    derived = preview.derived
    assert preview.before.indices == [6, 7, 2] and preview.after.indices == [12, 14, 4]
    assert preview.before.visible_planes() == preview.after.visible_planes() == ('XZ',)
    assert preview.before.labels['XZ'].text() == preview.after.labels['XZ'].text() == 'XZ · Y=4.2 µm'
    assert preview.before.labels['XY'].text() == 'XY · Z 第 3 层'
    path = tmp_path / 'resampled.ome.tif'
    monkeypatch.setattr(QtWidgets.QFileDialog, 'getSaveFileName', lambda *args: (str(path), ''))
    preview.export_button.click()
    wait(app, lambda: not host.busy and path.exists())
    reopened = load_dataset(path)
    assert reopened.spatial_provenance['calibrated_axes'] == ['X', 'Y']
    assert reopened.spatial_provenance['resampling']['source_spacing_xyz'] == [.4, .6, 1.2]
    assert reopened.spatial_provenance['resampling']['result_spacing_xyz'] == [.2, .3, .6]

    preview.apply_button.click()
    QtTest.QTest.qWait(35)
    assert host.dataset is derived and host.sections.visible_planes() == ('XZ',)
    assert [entry['id'] for entry in host._volume_sources] == ids
    assert host._volume_sources[0]['dataset'] is derived and host._volume_sources[1]['dataset'] is other
    mapped = indices_from_world(world_edges(roi.bounds, original.shape[-3:], original.spacing),
                                derived.shape[-3:], derived.spacing)
    assert host.sections.display_roi == mapped and host.sections.indices == [12, 14, 4]
    assert host.saved_regions == (('Cell', mapped),)
    viewport = canvas.viewport_state()
    assert viewport['scale'] == pytest.approx(saved_view['scale'])
    centers = [saved_view['center'][i] + (derived.spacing[axis] - original.spacing[axis]) / 2
               for i, axis in enumerate((0, 2))]
    # Qt rounds scroll positions both when centering and when the viewport resizes.
    assert viewport['center'] == pytest.approx(centers, abs=2.1 / viewport['scale'])
    spatial = captured_spatial_metadata(derived, host.roi_state(), handles_visible=False)
    assert spatial['calibration_before']['spacing_xyz'] == [.4, .6, 1.2]
    assert spatial['calibration_after']['spacing_xyz'] == [.2, .3, .6]
    assert spatial['resampling'] == reopened.spatial_provenance['resampling']

    host.undo_action.trigger()
    QtTest.QTest.qWait(35)
    assert host.dataset is original and host.roi_state() == roi
    assert host.sections.indices == [6, 7, 2] and host.sections.visible_planes() == ('XZ',)
    assert [entry['id'] for entry in host._volume_sources] == ids
    assert canvas.viewport_state()['scale'] == pytest.approx(saved_view['scale'])
    host.redo_action.trigger()
    assert host.dataset is derived and host.sections.display_roi == mapped
    assert host.saved_regions == (('Cell', mapped),)
    assert host.sections.indices == [12, 14, 4] and not host.errors


@pytest.mark.parametrize('kind',('flatfield','measured_psf'))
def test_reference_processing_results_use_workspace_undo(host, app, tmp_path, monkeypatch, kind):
    dataset,_=volumes()
    host.set_dataset(dataset)
    path=tmp_path/'reference.tiff'
    if kind=='flatfield':
        reference=np.broadcast_to(np.linspace(.8,1.3,dataset.shape[-1],dtype=np.float32),dataset.shape[-3:])
        dialog_type=FlatFieldDialog
    else:
        reference=np.ones((3,3,3),dtype=np.float32)
        dialog_type=MeasuredPSFDialog
    save_dataset(path,VolumeDataset(reference))

    def configure(dialog):
        if kind=='flatfield':dialog.flat_path.setText(str(path))
        else:
            dialog.psf_path.setText(str(path))
            dialog.sampling_override.setChecked(True)
            dialog.iterations.setValue(1)
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(dialog_type,'exec_',configure)
    getattr(host,'open_'+kind)()
    wait(app,lambda:not host.busy)
    assert not host.errors
    preview=getattr(host,kind+'_dialog')
    assert preview is not None
    derived=preview.derived
    preview.apply_button.click()
    assert host.dataset is derived and not np.array_equal(dataset.data,derived.data)
    host.undo_action.trigger()
    assert host.dataset is dataset
    assert not host.errors
