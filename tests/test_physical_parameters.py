"""Physical-scale suggestions must not change an analysis until applied."""
import numpy as np
import pytest

from test_creation_preview import prepare_surface, preview
from test_multiple_flim_ui import app, host, wait
from weiview.colocalization.psf_blocks import PsfBlocksDialog, psf_blocks
from weiview.data_io.data import VolumeDataset
from weiview.surfaces.surface_detail import SurfaceDetailDialog, surface_detail


def test_detail_uses_short_axis_or_xy_sampling_limit():
    assert surface_detail((.6, .4, 3), 20) == pytest.approx(.8)
    assert surface_detail((.4, .6, 3), 4) == pytest.approx(.4)
    for invalid in (0, -2, np.nan, np.inf):
        with pytest.raises(ValueError):
            surface_detail((.2, .2, 1), invalid)


def test_surface_applies_only_explicit_gaussian_conversion(host, app):
    prepare_surface(host)
    host.background_sigma.setValue(2)
    host.choose_analysis('spots')
    assert host.surface_detail_button.isHidden()
    host.choose_analysis('surface')
    assert not host.surface_detail_button.isHidden()
    host.surface_detail_button.click()
    dialog = host.findChild(SurfaceDetailDialog)
    assert not dialog.apply_button.isEnabled()
    dialog.diameter.setText('5')
    assert dialog.apply_button.isEnabled()
    assert host.sigma.value() == 0
    dialog.reject()
    assert host.sigma.value() == 0
    app.processEvents()
    host.surface_detail_button.click()
    dialog = next(d for d in host.findChildren(SurfaceDetailDialog) if d.isVisible())
    dialog.diameter.setText('5')
    dialog.apply_button.click()
    assert host.sigma.value() == pytest.approx(.21)
    assert host.background_sigma.value() == 2
    assert len(preview(host, app)['result']['rows']) == 2


def test_psf_uses_xyz_ceiling_including_exact_decimal_multiples():
    assert psf_blocks((.1, .2, .6), (.31, .4, .4)) == (4, 2, 1)
    assert psf_blocks((.1, .05, .7), (.3, .15, 2.1)) == (3, 3, 3)
    for invalid in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError):
            psf_blocks((1, 1, 1), (1, invalid, 1))


def open_coloc(host, *, depth=5, axes='XYZ'):
    z, y, x = np.indices((depth, 12, 15))
    host.set_dataset(VolumeDataset(np.stack([x+y+z, y+2*z])[None].astype('uint16'),
                                   spacing=(.1, .2, .6), unit='µm',
                                   spatial_provenance={'calibrated_axes': list(axes)}))
    host.open_coloc()
    dialog = host.coloc_dialog
    assert not dialog.psf_button.isEnabled()
    dialog.randomize.setChecked(True)
    dialog.psf_button.click()
    return dialog, dialog.findChild(PsfBlocksDialog)


def test_psf_apply_recomputes_only_after_explicit_confirmation(host, app):
    dialog, helper = open_coloc(host)
    previous = dialog.parameters()
    assert previous['block_xyz'] == [3, 3, 3]
    for field, value in zip(helper.widths, ('0.31', '0.40', '0.7')):
        field.setText(value)
    assert helper.apply_button.isEnabled() and dialog.parameters() == previous
    helper.widths[1].setText('3000')
    assert not helper.apply_button.isEnabled()
    helper.widths[1].setText('0.4')
    helper.apply_button.click()
    assert dialog.parameters() == dict(previous, block_xyz=[4, 2, 2])
    dialog.threshold_a.setValue(3)
    dialog.threshold_b.setValue(2)
    dialog.compute_button.click()
    wait(app, lambda: not host.busy and not dialog.running)
    assert dialog.result['parameters']['block_xyz'] == [4, 2, 2]
    dialog.close()


def test_missing_z_calibration_requires_single_plane(host):
    dialog, helper = open_coloc(host, axes='XY')
    assert not helper.apply_button.isEnabled()
    assert '标定' in helper.result_label.text()
    helper.reject()
    assert dialog.parameters()['block_xyz'] == [3, 3, 3]
    dialog.close()


def test_single_plane_does_not_invent_psf_depth(host):
    dialog, helper = open_coloc(host, axes='XY', depth=1)
    assert len(helper.widths) == 2
    for field in helper.widths:
        field.setText('0.4')
    helper.apply_button.click()
    assert dialog.parameters()['block_xyz'] == [4, 2, 1]
    dialog.close()
