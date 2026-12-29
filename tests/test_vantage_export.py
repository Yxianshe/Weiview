"""Vantage 图表与快照联调 / chart export checks."""
import xml.etree.ElementTree as ET

import numpy as np
import pytest
from PIL import Image
from PyQt5 import QtCore, QtWidgets

from test_creation_preview import prepare_surface, preview
from test_multiple_flim_ui import app, host, wait
from weiview.app import save_paths, snapshot
from weiview.measurements.vantage_plot import VantagePlot
from weiview.measurements import vantage_workflow as workflow


def chart(host, app):
    prepare_surface(host)
    preview(host, app)
    host.apply_creation_button.click()
    wait(app, lambda: not host.busy)
    host.open_vantage()
    dialog = host.vantage_dialog
    dialog.compute_button.click()
    wait(app, lambda: not host.busy)
    assert dialog.plot.displayed_count == 2
    return dialog


def test_statistics_dialog_exports_white_vector_histogram(host, tmp_path, monkeypatch):
    from weiview.measurements.statistics_plot import StatisticsPlotDialog

    dialog = StatisticsPlotDialog([{'x': i} for i in [1, np.nan, 2, 3]], 'x', host)
    target = tmp_path / '统计.svg'
    monkeypatch.setattr(save_paths, 'choose_export_path', lambda *args: target)
    assert sum(patch.get_height() for patch in dialog.bars) == 3
    dialog.save_button.menu().actions()[1].trigger()
    assert '#ffffff' in target.read_text(encoding='utf-8')
    assert '数量' in target.read_text(encoding='utf-8')
    dialog.close()


def test_time_axis_maps_one_based_frames_without_affecting_sources(host, app):
    dialog = chart(host, app)
    dialog.mode.setCurrentIndex(dialog.mode.findData('2d'))
    field = dialog.variables['x']
    assert field.findData('_v_timepoint') >= 0
    field.setCurrentIndex(field.findData('_v_timepoint'))
    dialog.compute_button.click()
    wait(app, lambda: not host.busy)
    assert dialog.result['parameters']['x'] == '_v_timepoint'
    assert '时间 T' in dialog.plot.axes.get_xlabel()
    assert [row['_v_timepoint'] for row in dialog.result['rows']] == [1, 1]
    assert all('_v_timepoint' not in row for row in host.objects[0]['result']['rows'])


def test_track_fields_distinguish_distance_displacement_and_length():
    from weiview.tracking.tracking import track_points

    result = track_points([np.array([[x, 0., 0.]]) for x in [0., 2., 1.]], 4.)
    obj = dict(kind='tracks', id=1, name='往返', result=result, channel=0, frame=-1)
    observed = workflow.build_catalog([obj])
    assert [row['_v_timepoint'] for row in observed] == [1, 2, 3]
    assert [row['_v_frame'] for row in observed] == [0, 1, 2]
    track, = workflow.build_catalog([obj], level='tracks')
    assert '_v_timepoint' not in track
    assert (track['distance'], track['displacement'], track['length']) == (3., 1., 3)
    assert '路程' in workflow.field_title('distance', {'tracks'})
    assert '位移' in workflow.field_title('displacement', {'tracks'})
    assert '观测数' in workflow.field_title('length', {'tracks'})


def test_gallery_camera_preserves_independent_user_rotations(host, app):
    dialog = chart(host, app)
    objects = dialog.object_view
    rows = dialog.result['rows']
    labels = dialog.objects[0]['result']['labels'].copy()
    camera = objects.view.renderer.GetActiveCamera()
    camera.Azimuth(15)
    xyz = camera.GetDirectionOfProjection()
    objects.set_data(dialog.objects, rows, layout='gallery')
    assert camera.GetParallelProjection()
    np.testing.assert_allclose(camera.GetDirectionOfProjection(), (0., 0., -1.))
    camera.Azimuth(11)
    gallery = camera.GetDirectionOfProjection()
    objects.set_data(dialog.objects, rows, layout='time')
    np.testing.assert_allclose(camera.GetDirectionOfProjection(), gallery)
    objects.set_data(dialog.objects, rows, layout='xyz')
    assert not camera.GetParallelProjection()
    np.testing.assert_allclose(camera.GetDirectionOfProjection(), xyz)
    objects.set_data(dialog.objects, rows, layout='gallery')
    np.testing.assert_allclose(camera.GetDirectionOfProjection(), gallery)
    np.testing.assert_array_equal(dialog.objects[0]['result']['labels'], labels)


def test_chart_snapshot_dimensions_transparency_and_invalidated_result(host, app, tmp_path, monkeypatch):
    dialog = chart(host, app)
    target = tmp_path / '图表.tif'
    expected = []

    def select_size(editor):
        editor.size_mode.setCurrentIndex(editor.size_mode.findData('fixed'))
        editor.width_px.setValue(603)
        editor.height_px.setValue(391)
        editor.dpi.setValue(450)
        editor.transparent.setChecked(True)
        editor.format.setCurrentIndex(editor.format.findData('tiff'))
        expected.append(editor._preview_renderer(editor.settings(), None)[0])
        return QtWidgets.QDialog.Accepted

    monkeypatch.setattr(snapshot.SnapshotDialog, 'exec_', select_size)
    monkeypatch.setattr(save_paths, 'choose_save_path', lambda *args: target)
    dialog.chart_button.menu().actions()[0].trigger()
    with Image.open(target) as image:
        assert image.size == (603, 391) and image.mode == 'RGBA'
        assert image.info['dpi'] == pytest.approx((450, 450))
        assert image.getpixel((0, 0))[3] == 0
        np.testing.assert_array_equal(np.asarray(image), expected[0])

    def invalidate(*args):
        dialog.bins.setValue(27)
        return tmp_path / 'stale.tif'

    monkeypatch.setattr(save_paths, 'choose_save_path', invalidate)
    dialog.chart_button.menu().actions()[0].trigger()
    assert not (tmp_path / 'stale.tif').exists()
    assert not dialog.chart_button.isEnabled()


@pytest.mark.parametrize('mode', ['histogram', 'box', 'scatter', 'scatter3d', 'time'])
def test_paper_plot_preserves_series_and_screen(app, tmp_path, mode):
    plot = VantagePlot()
    rows = [dict(x=i, y=2*i, z=i+3, _v_group='来源', _v_unit='µm',
                 _v_kind='filaments') for i in range(1, 8)]
    plot.set_data(mode, rows, x='x', y='y', z='z', color='y')
    plot.canvas.draw()
    size = plot.figure.get_size_inches().copy()
    palette = plot.figure.get_facecolor()
    points = plot.displayed_indices.copy()
    output = plot.paper_pixels(982, 631)
    assert output.shape == (631, 982, 3)
    assert output[0, 0].min() == 255 and np.count_nonzero(output < 180) > 20
    plot.save_to(tmp_path / '白底.svg', paper=True)
    plot.save_to(tmp_path / '白底.pdf', paper=True)
    tree = ET.parse(tmp_path / '白底.svg')
    assert tree.findall('.//{http://www.w3.org/2000/svg}text')
    assert (tmp_path / '白底.pdf').read_bytes().startswith(b'%PDF')
    np.testing.assert_array_equal(plot.figure.get_size_inches(), size)
    np.testing.assert_array_equal(plot.displayed_indices, points)
    assert plot.figure.get_facecolor() == palette
    plot.deleteLater()
    app.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
