"""Regression checks for display-only response, real GPU rendering and preset previews."""
from copy import deepcopy

import numpy as np
import pytest
from vtk.util.numpy_support import vtk_to_numpy

from test_multiple_flim_ui import app, host, wait
from weiview.app.snapshot import capture_view
from weiview.data_io.data import VolumeDataset
from weiview.rendering.volume_lighting_dialog import PALETTES, VolumeLightingDialog
from weiview.rendering.volume_preview import VolumeComparisonDialog, edit_volume_preset
from weiview.rendering.volume_style import display_nodes, new_volume_appearance, preset_style
from weiview.rendering.volume_transfer import with_profile
from weiview.scene.scene_appearance import normalize_scene_appearance


def test_volume_response_and_old_project_defaults():
    assert 'volume_style' not in normalize_scene_appearance({})
    state = new_volume_appearance()
    assert normalize_scene_appearance(state)['volume_style'] == state['volume_style']
    assert state['volume_style']['blend']['sigma'] == 0.
    for invalid in (dict(shaded={}), dict(mip=dict(preset_style('mip'), sigma=.5)),
                    dict(shadow=dict(preset_style('shadow'), depth=np.nan)),
                    dict(blend=dict(preset_style('blend'), density=1.5))):
        with pytest.raises(ValueError):
            normalize_scene_appearance(dict(volume_style=invalid))
    for gamma in (.4, 1., 2.4):
        x, rgb, alpha, legend = display_nodes('mip', dict(cutoff=0., gain=1.), 8., 264., gamma)
        np.testing.assert_allclose(rgb * alpha, ((x - 8.) / 256.) ** (1. / gamma), atol=1e-8)
        np.testing.assert_allclose(legend, rgb * alpha)


def test_derived_volume_respects_spacing_profiles_and_flim(host, app):
    from weiview.scalar.lifetime_dialog import LifetimeDialog, display_config

    point = np.zeros((9, 17, 17), np.uint16)
    point[4, 8, 8] = 4000
    dataset = VolumeDataset(point.copy(), spacing=(.5, .5, 3.))
    host.set_dataset(dataset)
    view = host.view
    image = view.image
    raw = image.GetPointData().GetScalars()
    host.channels[0] = with_profile(host.channels[0], 'shaded', dict(low=40., high=160., opacity=.23))
    host.channels[0].update(low=0., high=4000.)
    view.update_transfer(host.channels)
    state = deepcopy(view.scene_appearance)
    state['volume_style']['shaded'] = preset_style('shaded')
    view.set_scene_appearance(state, mode='shaded')
    derived = image.GetPointData().GetArray(view.mapper.GetArrayName())
    blurred = vtk_to_numpy(derived).reshape(point.shape)
    assert 0. < blurred[4, 8, 9] < blurred[4, 8, 8] < 4000.
    assert blurred[5, 8, 8] < .01 * blurred[4, 8, 9]
    assert view.prop.GetScalarOpacity().GetValue(4000.) == pytest.approx(.23)
    view.set_scene_appearance(dict(state, light_intensity=.9))
    assert image.GetPointData().GetArray(view.mapper.GetArrayName()) is derived
    assert view.mapper.GetInput() is image and image.GetPointData().GetScalars() is raw
    np.testing.assert_array_equal(vtk_to_numpy(raw).reshape(point.shape), point)
    host.set_render_mode('mip')
    assert image.GetPointData().GetNumberOfArrays() == 1 and view.mapper.GetScalarMode() == 0
    host.set_render_mode('shaded')
    pair = dict(intensity=point, lifetime=np.ones_like(point, dtype=np.float32), spacing=dataset.spacing,
                scalar_name='Lifetime', scalar_unit='ns', intensity_source='I', lifetime_source='L', unit='µm')
    result = LifetimeDialog.calculate(pair, display_config(pair, dict(lifetime_range=(0., 2.))))
    view.set_display(result)
    assert view.mode == 'mip' and view.mapper.GetScalarMode() == 0 and not view._volume_fill
    assert view.image.GetPointData().GetScalars().GetNumberOfComponents() == 4
    host.render_data()
    assert view.prop.GetIndependentComponents() and view._display_sigma == 0.
    np.testing.assert_array_equal(dataset.volume(), point)


def test_depth_cue_follows_the_camera_and_leaves_mip_unchanged(host, app):
    cells = np.zeros((40, 40, 40), np.uint8)
    cells[3:11, 14:26, 5:15] = 255
    cells[29:37, 14:26, 25:35] = 255
    host.resize(1050, 740)
    host.show()
    host.set_dataset(VolumeDataset(cells))
    host.set_view('3d')
    host.channels[0].update(low=0., high=255., color=[1., 1., 1.])
    view = host.view
    view.update_transfer(host.channels)
    settings = dict(view.scene_appearance, frame_visible=False, background='black')
    host.colorbar_toggle.setChecked(False)
    app.processEvents()

    def render(mode, depth, camera_z):
        styles = dict(settings['volume_style'], blend=dict(preset_style('blend'), sigma=0., depth=depth))
        view.set_scene_appearance(dict(settings, volume_style=styles), mode=mode)
        view.restore_camera(dict(position=(19.5, 19.5, camera_z), focal=(19.5, 19.5, 19.5),
                                 up=(0., 1., 0.), parallel=True, scale=20.))
        return capture_view(view, 240, 240)

    def peaks(pixels):
        return [pixels[110:130, x-10:x+10].mean() for x in (60, 180)]

    dim, bright = peaks(render('blend', 1., 95.))
    assert bright > dim * 1.5 and dim > 0
    # From behind the X axis is reversed, so the other cell is now screen right.
    dim, bright = peaks(render('blend', 1., -95.))
    assert bright > dim * 1.5 and dim > 0
    left, right = peaks(render('blend', 0., 95.))
    assert left == pytest.approx(right, abs=2)
    np.testing.assert_array_equal(render('mip', 1., 95.), render('mip', 0., 95.))


def test_comparison_cancel_and_save_preserve_scene_and_hidden_channels(host, app, monkeypatch, tmp_path):
    z, y, x = np.indices((14, 26, 30))
    data = np.stack((x + y, z + y, (x - 12)**2 + (z - 7)**2))[None].astype(np.uint16)
    host.resize(1040, 735)
    host.show()
    host.set_dataset(VolumeDataset(data))
    host.channels[1]['visible'] = False
    host.render_data()
    host.set_view('3d')
    host._apply_slice_roi((0, 1), ((3, 22), (4, 20)))
    view = host.view
    app.processEvents()
    camera, crop = view.camera_state(), view.mapper.GetCroppingRegionPlanes()
    channels, state = deepcopy(host.channels), deepcopy(view.scene_appearance)
    initial = capture_view(view, 354, 250)
    selected = []

    def pick(choices):
        selected.extend(choices.tiles)
        choices.tiles['cells'].click()
        return choices.result()

    def preview(dialog):
        dialog.palette_combo.setCurrentIndex(1)
        dialog.background.setCurrentIndex(1)
        dialog.compare.click()
        assert selected == ['mip', 'blend', 'cells', 'shadow']
        assert view.mode == 'shaded' and view.channels[0]['color'] == list(PALETTES[0][1][0])
        assert host.channels == channels
        dialog.reject()
        return dialog.result()

    monkeypatch.setattr(VolumeComparisonDialog, 'exec_', pick)
    monkeypatch.setattr(VolumeLightingDialog, 'exec_', preview)
    edit_volume_preset(host)
    assert host.channels == channels and view.scene_appearance == state
    np.testing.assert_array_equal(initial, capture_view(view, 354, 250))

    def apply(dialog):
        dialog.choose_preset('shadow')
        dialog.palette_combo.setCurrentIndex(2)
        dialog.style_fields['depth'].setValue(.59)
        dialog.light_rig.setCurrentIndex(2)
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(VolumeLightingDialog, 'exec_', apply)
    edit_volume_preset(host)
    assert view.mode == 'shadow' and host.channels[1] == channels[1]
    assert host.channels[2]['color'] == list(PALETTES[1][1][1])
    assert view.camera_state() == camera and view.mapper.GetCroppingRegionPlanes() == crop
    assert view.mapper.GetCropping() and len(view.scene_appearance['lights']) == 2
    saved = deepcopy(view.scene_appearance)
    assert saved['volume_style']['shadow']['depth'] == .59
    path = tmp_path / 'volume.weiview'
    host.save_to(path)
    wait(app, lambda: not host.busy and path.exists())
    host.load_session(path)
    wait(app, lambda: not host.busy)
    assert view.mode == 'shadow' and view.scene_appearance == saved and not host.errors
    assert host.channels[2]['color'] == list(PALETTES[1][1][1])
