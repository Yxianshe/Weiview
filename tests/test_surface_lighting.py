"""Voxel label display, material draft isolation and scene portability."""
from copy import deepcopy

import numpy as np
import pytest
from vtk.util.numpy_support import vtk_to_numpy

from test_multiple_flim_ui import app, host, wait
from weiview.analysis.analysis import measure_labels
from weiview.app.snapshot import capture_view
from weiview.data_io.data import VolumeDataset
from weiview.rendering.rendering import make_surface
from weiview.rendering.surface_lighting import set_label_shading
from weiview.scene.geometry_export_vtk import snapshot_blender_mesh
from weiview.scene.object_material_dialog import ObjectMaterialDialog
from weiview.scene.object_materials import material_from_actor, material_preset
from weiview.scene.scene_appearance import normalize_scene_appearance


def test_label_shading_preserves_thin_contacts_and_large_ids():
    labels = np.random.default_rng(102).integers(0, 3, (12, 18, 20), dtype=np.uint64)
    labels[labels > 0] += 2**42
    labels[:3] = 0
    labels[0, :, 4:16] = 2**42
    actor = make_surface(labels, (.2, .2, 1.4), (.4, .75, 1.))
    mesh = actor.GetMapper().GetInput()
    arrays = (mesh.GetPoints().GetData(), mesh.GetPolys().GetConnectivityArray(),
              mesh.GetCellData().GetArray('BoundaryLabels'))
    points, indices, boundaries = (vtk_to_numpy(array).copy() for array in arrays)
    assert set(np.unique(boundaries)) == set(np.unique(labels))
    for mode in ('smooth', 'soft', 'facets'):
        set_label_shading(actor, mode)
        assert actor.GetMapper().GetInput() is mesh
        np.testing.assert_array_equal(vtk_to_numpy(mesh.GetPoints().GetData()), points)
        np.testing.assert_array_equal(vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()), indices)
        np.testing.assert_array_equal(vtk_to_numpy(mesh.GetCellData().GetArray('BoundaryLabels')), boundaries)
        normals = mesh.GetPointData().GetNormals()
        if mode == 'facets':
            assert normals is None
        else:
            # SurfaceNets can allocate unused vertices at label contacts.
            directions = vtk_to_numpy(normals)[indices]
            np.testing.assert_allclose(np.linalg.norm(directions, axis=-1), 1., atol=1.e-5)
    with pytest.raises(ValueError):
        normalize_scene_appearance({'label_shading': 'invalid'})


def _load(host, app):
    z, y, x = np.indices((19, 28, 32))
    labels = (((x - 13) ** 2 + (y - 14) ** 2 + (z - 9) ** 2) < 72).astype(np.uint16)
    volume = (labels * 112 + y + x).astype(np.uint16)
    host.resize(1090, 760)
    host.show()
    host.set_dataset(VolumeDataset(volume))
    host.set_view('3d')
    obj = host.accept_result('surface', measure_labels(labels, volume), 0, 0, {}, name='细胞核')
    host.apply_scene_appearance(dict(host.view.scene_appearance, frame_visible=False, volume_visible=False,
                                     scene_rendering='structure'))
    host.rebuild_tree(obj['id'])
    app.processEvents()
    return obj, host.view.objects[obj['id']]


def test_surface_light_selection_material_preview_and_project(host, app, monkeypatch, tmp_path):
    obj, actor = _load(host, app)
    view = host.view
    source = deepcopy(obj['result']['rows'])
    labels = obj['result']['labels'].copy()
    original = actor.GetProperty()
    stage = view.camera_state()
    selection = {obj['id']: (1,)}
    view.selection.set_selection(selection, emit=True)
    preview = view.make_actor('surface', obj['result'], host.dataset.spacing, obj['color'])
    view.renderer.AddActor(preview)
    for mode in ('facets', 'soft'):
        host.label_shading.setCurrentIndex(host.label_shading.findData(mode))
        assert actor._label_shading == preview._label_shading == mode
        assert view.selection.selection() == selection
        mesh = snapshot_blender_mesh(obj, actor, 'px')
        assert (mesh['normals'] is None) == (mode == 'facets')
    view.renderer.RemoveActor(preview)
    view.selection.set_selection({}, emit=True)
    before = capture_view(view, 360, 240)
    saved = deepcopy({k: v for k, v in obj.items() if k in ('material', 'opacity')})

    def preview(d):
        d.preset.setCurrentIndex(d.preset.findData('context'))
        assert actor.GetProperty() is not original and actor.GetProperty().GetOpacity() == .18
        assert saved == {k: v for k, v in obj.items() if k in ('material', 'opacity')}
        assert not np.array_equal(capture_view(view, 360, 240), before)
        d.live.click()
        assert actor.GetProperty() is original
        d.live.click()
        d.numbers['opacity'].setText('-0.1')
        assert not d.apply_button.isEnabled()
        d.reset_button.click()
        assert d.parameters() == d.original
        d.preset.setCurrentIndex(d.preset.findData('subject'))
        d.reject()
        return d.result()

    monkeypatch.setattr(ObjectMaterialDialog, 'exec_', preview)
    host.configure_object_material()
    assert actor.GetProperty() is original and view.camera_state() == stage
    np.testing.assert_array_equal(capture_view(view, 360, 240), before)

    def confirm(d):
        d.preset.setCurrentIndex(d.preset.findData('context'))
        d.numbers['opacity'].setValue(.2175)
        d.apply_button.click()
        return d.result()

    monkeypatch.setattr(ObjectMaterialDialog, 'exec_', confirm)
    host.configure_object_material()
    assert actor.GetProperty() is original and obj['opacity'] == original.GetOpacity() == .2175
    assert obj['material'] == material_from_actor(actor) == material_preset('context', 'surface')['material']
    assert source == obj['result']['rows']
    np.testing.assert_array_equal(obj['result']['labels'], labels)
    path = tmp_path / 'lighting.weiview'
    host.save_to(path)
    wait(app, lambda: not host.busy and path.is_file())
    host.load_session(path)
    wait(app, lambda: not host.busy)
    restored = view.objects[host.objects[0]['id']]
    assert restored._label_shading == host.label_shading.currentData() == 'soft'
    assert material_from_actor(restored) == obj['material']
    assert restored.GetProperty().GetOpacity() == .2175 and not host.errors
