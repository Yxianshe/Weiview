"""Peak-aware FLIM overviews, ROI refinement and paired animation colors."""
import json

import numpy as np
import pytest
from PIL import Image

from test_multiple_flim_ui import app, host, wait
from weiview.app.snapshot import capture_view
from weiview.data_io.data import VolumeDataset
from weiview.scalar import lifetime_dialog, scalar_mip
from weiview.scalar.lifetime_display import map_volume_rgba
from weiview.scene.roi_box_core import world_edges


def _pair(image, values):
    return dict(intensity=image, lifetime=values, spacing=(.5, .5, 1.2), unit='µm',
                scalar_name='Lifetime', scalar_unit='ns', intensity_source='I', lifetime_source='τ')


def _rgba(packed):
    red, green = packed[..., 0], packed[..., 1]
    return np.stack((red & 255, green & 255, green >> 8, red >> 8), axis=-1).astype(np.uint8)


@pytest.mark.parametrize('dtype,mode', [(np.float32, 'scalar'), (np.float64, 'scalar_depth'),
                                        (np.uint16, 'scalar_depth'), (np.uint64, 'scalar')])
def test_peak_grid_keeps_one_valid_raw_pair_per_block(monkeypatch, dtype, mode):
    image = np.zeros((5, 5, 7), dtype=dtype)
    values = np.ones(image.shape, np.float32)
    lower = dtype(2**54 if dtype == np.uint64 else 9)
    higher = np.nextafter(lower, dtype(20)) if image.dtype.kind == 'f' else lower + dtype(1)
    image[1, 0, 0], image[1, 1, 1] = lower, higher
    values[1, 1, 1] = 4.5
    image[2, 0, 0] = lower
    # First valid maximum within a plane, including a right and bottom partial block.
    image[1, 0, 3] = image[1, 1, 2] = lower
    values[1, 0, 3], values[1, 1, 2] = 3., 2.
    image[1, 4, 6] = 5
    # Masked, nonfinite and nonpositive scalar values cannot hide a valid winner.
    image[1, 2:4, :2] = 50
    values[1, 2, 1], values[1, 3, 0] = np.nan, -1.
    image[1, 3, 1], values[1, 3, 1] = 6, 2.
    image[0] = 100
    image[3] = 1
    region = (0, 1, 2, ((0., 2.), (.6, 2.), (.6, 2.6), (0., 2.6)))
    pair = _pair(image, values)
    config = lifetime_dialog.display_config(pair, dict(
        lifetime_range=(0., 6.), intensity_range=(0., 5.), opacity=1., brightness_rgb=False,
        positive_only=True, threshold=1., volume_mode='brightest', z_range=(1, 4),
        depth_range=(0., 4.8), color_mode=mode, excluded_regions=(region,)))
    monkeypatch.setattr(scalar_mip, 'MIP_TEXTURE_VOXELS', 36)
    monkeypatch.setattr(lifetime_dialog, 'SCALAR_PREVIEW_MAX_VOXELS', 36)
    image.setflags(write=False)
    values.setflags(write=False)
    result = lifetime_dialog.LifetimeDialog.calculate(pair, config)
    assert result['step_xy'] == result['mip_step_xy'] == 2
    packed = result['mip_voxels']
    assert packed.shape == (3, 3, 4, 4)
    expected = map_volume_rgba(image, values, config, 1.2, 1, result['exclusion'])
    actual = _rgba(packed)
    for y, x in [(1, 1), (0, 3), (4, 6), (3, 1)]:
        assert expected[0, y, x, 3] == 255
        np.testing.assert_array_equal(actual[0, y // 2, x // 2], expected[0, y, x])
    assert not actual[2].any()
    assert tuple(packed[0, 0, 0, 2:]) > tuple(packed[1, 0, 0, 2:])
    assert result['projection']['source_z'][1, 1] == 1
    assert result['projection']['lifetime'][1, 1] == 4.5


def test_native_roi_excludes_bright_neighbors_and_matches_movie(host, app, monkeypatch, tmp_path):
    image = np.zeros((12, 38, 54), dtype=np.uint16)
    image[3], image[4] = 10, 25
    image[3, :, 12] = 40
    values = np.full(image.shape, 5., np.float32)
    values[3, :, 13:31] = 1.
    pair = _pair(image, values)
    config = lifetime_dialog.display_config(pair, dict(lifetime_range=(0., 6.), intensity_range=(0., 10.),
        opacity=1., brightness_rgb=False, volume_mode='brightest', show_colorbar=False))
    host.resize(1080, 720)
    host.show()
    host.set_dataset(VolumeDataset(image, spacing=pair['spacing'], unit=pair['unit']))
    host.open_lifetime()
    view = host.view
    host.apply_scene_appearance(dict(view.scene_appearance, frame_visible=False, background='black'))
    host.set_view('3d')
    monkeypatch.setattr(scalar_mip, 'MIP_TEXTURE_VOXELS', image.size // 4)
    compute = lifetime_dialog.LifetimeDialog.calculate
    result = compute(pair, config)
    host.lifetime_dialog.set_pair(pair, prepared_result=result)
    view.restore_camera(dict(position=(13., 9., 60.), focal=(13., 9., 4.), up=(0., 1., 0.),
                             parallel=True, scale=10., rotation_center=(13., 9., 4.)))
    view._settled()
    camera = view.camera_state()
    overview = view.owner
    assert host.scalar_workspace.animation_metadata()['xy_sampling'] == 'block_max'
    bounds = ((13, 30), (9, 28), (3, 3))
    planes = world_edges(bounds, image.shape, pair['spacing'])
    view._interacting()
    view.set_crop(planes)
    assert view.owner is overview
    view._settled()
    assert view.mapper.GetInput().GetSpacing() == pair['spacing']
    assert view.camera_state() == camera
    assert '原始体素' in host.lifetime_dialog.status.text()
    scene = capture_view(view, 320, 240, transparent=True)
    expected = map_volume_rgba(image, values, config, 1.2, 1, None)
    np.testing.assert_allclose(scene[120, 140], expected[3, 19, 21], atol=3)
    assert not scene[120, 225, 3]
    path = tmp_path / 'roi.png'
    host.export_animation(path, count=1, width=320, height=240, transparent=True)
    wait(app, lambda: not host.busy and host.animation_export is None)
    folder = tmp_path / 'roi_frames'
    with Image.open(folder / 'frame_000001.png') as exported:
        np.testing.assert_array_equal(np.asarray(exported), scene)
    meta = json.loads((folder / 'animation.json').read_text(encoding='utf-8'))['flim']
    assert meta['xy_step'] == 1 and meta['xy_sampling'] == 'native'
    assert meta['grid_roi_xyz_inclusive'] == [list(pair) for pair in bounds]
    view.set_crop(None)
    assert view.owner is overview
    monkeypatch.setattr(scalar_mip, 'MIP_TEXTURE_VOXELS', image.size)
    host.lifetime_dialog.set_pair(pair, prepared_result=compute(pair, config))
    view.restore_camera(camera)
    view.set_crop(planes)
    native = capture_view(view, 320, 240, transparent=True)
    np.testing.assert_allclose(scene, native, atol=3)
    assert not host.errors
