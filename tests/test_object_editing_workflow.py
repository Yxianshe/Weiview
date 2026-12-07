from threading import Event
from types import SimpleNamespace

import numpy as np

from test_creation_preview import prepare_surface
from test_multiple_flim_ui import app, host, wait
from weiview.analysis.analysis import measure_labels
from weiview.filaments.filament_graph import build_graph
from weiview.spots.spot_edit import edit_spot
from weiview.surfaces import surface_cut


def add_surface(host, name):
    volume = host.dataset.volume(0, 0)
    labels = np.zeros(volume.shape, dtype=np.uint16)
    labels[2:6, 3:8, 2:6] = 1
    labels[2:6, 8:13, 12:17] = 2
    result = measure_labels(labels, volume, host.dataset.spacing)
    return host.accept_result('surface', result, 0, 0, {}, name=name)


def test_instance_preview_preserves_selection_and_draft_when_switching_objects(host, app):
    prepare_surface(host)
    first = add_surface(host, '表面 A')
    other = add_surface(host, '表面 B')
    host.rebuild_tree(first['id'])
    host.scene_scope.setCurrentIndex(host.scene_scope.findData(False))
    host.instance_edit_button.click()
    editor = host.object_dialog
    assert editor.rule_table.isHidden()
    original = {first['id']: (1,), other['id']: (2,)}
    host.view.selection.set_selection(original, emit=True)
    editor.add_rule()
    assert not editor.rule_table.isHidden()
    editor.rule_table.cellWidget(0, 0).setCurrentText('id')
    editor.rule_table.cellWidget(0, 1).setText('2')
    editor.rule_table.cellWidget(0, 2).setText('2')
    editor.preview_button.click()
    assert host.view.selection.selection() == {first['id']: (2,), other['id']: (2,)}
    editor.clear_preview_button.click()
    assert host.view.selection.selection() == original

    editor.ids.setText('1')
    host.rebuild_tree(other['id'])
    host.scene_edit_button.click()
    assert host.object_dialog is editor and editor.obj is first and editor.ids.text() == '1'
    assert '请先' in host.statusBar().currentMessage()
    editor.preview_button.click()
    editor.close_button.click()
    assert host.object_dialog is None
    assert host.view.selection.selection() == original
    host.instance_edit_button.click()
    assert host.object_dialog.obj is other


def test_instance_ids_and_axis_bounds_are_verified_before_editing(host, app, tmp_path):
    prepare_surface(host)
    obj = add_surface(host, '编辑对象')
    host.instance_edit_button.click()
    editor = host.object_dialog
    previous = obj['result']
    editor.ids.setText('999')
    editor.edit('keep')
    wait(app, lambda: not host.busy)
    assert obj['result'] is previous and '999' in editor.edit_error.text()

    editor.axis.setCurrentText('Z')
    assert editor.cut_index.maximum() == previous['labels'].shape[0] - 1
    editor.ids.setText('1')
    editor.cut_index.setValue(4)
    editor.edit('cut')
    wait(app, lambda: not host.busy)
    assert len(obj['result']['rows']) == 3 and not host.errors
    np.testing.assert_array_equal(obj['result']['labels'] > 0, previous['labels'] > 0)
    host.undo_object(obj)
    assert obj['result'] is previous
    editor.edit('cut')
    wait(app, lambda: not host.busy)
    path = tmp_path / '实例编辑.weiview'
    host.save_to(path)
    host.load_session(str(path))
    wait(app, lambda: not host.busy)
    assert host.object_dialog is None and not host.errors
    np.testing.assert_array_equal(host.objects[0]['result']['labels'], obj['result']['labels'])


def test_surface_cut_can_retry_preview_and_apply_after_flim_busy(host, app, monkeypatch):
    prepare_surface(host)
    obj = add_surface(host, '切割对象')
    source = obj['result']
    host.open_surface_cut(obj, [1])
    editor = host.surface_cut_dialog
    editor.set_plane((1.4, 0, 0), (1, 0, 0))

    with monkeypatch.context() as patch:
        patch.setattr(host, 'lifetime_dialog', SimpleNamespace(running=True))
        editor.preview_button.click()
        assert not editor.running and editor.preview_button.isEnabled() and '稍后可重试' in editor.status.text()

    prepared = Event()
    release = Event()
    prepare_cut = surface_cut.prepare_surface_cut

    def hold_preview(*args, **kwargs):
        value = prepare_cut(*args, **kwargs)
        prepared.set()
        release.wait(10)
        return value

    with monkeypatch.context() as patch:
        patch.setattr(surface_cut, 'prepare_surface_cut', hold_preview)
        editor.preview_button.click()
        try:
            wait(app, prepared.is_set)
            editor.cancel_button.click()
        finally:
            release.set()
            wait(app, lambda: not host.busy and not editor.running)
    assert obj['result'] is source and editor.patch is None and '已取消' in editor.status.text()

    editor.preview_button.click()
    wait(app, lambda: not host.busy and not editor.running)
    assert editor.commit_button.isEnabled()
    editor.commit_button.click()
    assert editor.changes == 1 and obj['result'] is source
    with monkeypatch.context() as patch:
        patch.setattr(host, 'lifetime_dialog', SimpleNamespace(running=True))
        editor.apply_button.click()
        assert not editor.running and editor.apply_button.isEnabled() and '稍后可重试' in editor.status.text()
    editor.apply_button.click()
    wait(app, lambda: not host.busy and host.surface_cut_dialog is None)
    assert len(obj['result']['rows']) == 3 and not host.errors
    np.testing.assert_array_equal(obj['result']['labels'] > 0, source['labels'] > 0)


def test_drawing_keeps_its_brush_draft_if_a_task_cannot_start(host, app, monkeypatch):
    prepare_surface(host)
    obj = add_surface(host, '手动绘制')
    original = obj['result']
    host.draw_surface(obj)
    editor = host.label_dialog
    editor.index.setValue(3)
    editor.radius.setValue(1)
    editor.new_id_button.click()
    editor.begin_stroke((9, 4))
    editor.end_stroke()
    assert editor.changes == 1 and editor.apply_button.isEnabled()
    draft = editor.labels.copy()
    with monkeypatch.context() as patch:
        patch.setattr(host, 'lifetime_dialog', SimpleNamespace(running=True))
        editor.interpolate()
        assert not editor.running and '稍后可重试' in editor.status.text()
        editor.apply_button.click()
        assert not editor.running and editor.apply_button.isEnabled() and '稍后可重试' in editor.status.text()
    assert obj['result'] is original
    np.testing.assert_array_equal(editor.labels, draft)
    editor.apply_button.click()
    wait(app, lambda: not host.busy and host.label_dialog is None)
    assert not host.errors
    np.testing.assert_array_equal(obj['result']['labels'], draft)


def test_filament_diameter_colors_and_tubes_roundtrip_with_black_background(host, app, tmp_path):
    from matplotlib import colormaps
    from vtk.util.numpy_support import vtk_to_numpy
    from weiview.app.snapshot import capture_view
    from weiview.data_io.data import VolumeDataset

    dataset = VolumeDataset(np.zeros((24, 32, 44), dtype=np.uint8), unit='µm')
    host.resize(1150, 780)
    host.show()
    host.set_dataset(dataset)
    result = build_graph([[8, 12, 12], [20, 15, 12], [35, 26, 12], [33, 7, 12], [14, 11, 12]],
                         [[0, 4], [4, 1], [1, 2], [1, 3]], radii=[4., 2.5, 1., 1.5, 3.2])
    radii = result['radii'].copy()
    obj = host.accept_result('filaments', result, 0, 0, {}, name='分支示例', allow_empty=True)
    assert host.object_filament_tubes.isVisible() and not host.object_filament_tubes.isChecked()
    host.object_filament_tubes.click()
    actor = host.view.objects[obj['id']]
    mesh = actor.GetMapper().GetInput()
    assert mesh.GetNumberOfPolys() > 0
    triangles = vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    node_ids = vtk_to_numpy(mesh.GetPointData().GetArray('NodeId'))[triangles]
    edge_ids = vtk_to_numpy(mesh.GetCellData().GetArray('EdgeId'))
    assert set(edge_ids) == {1, 2, 3, 4}
    assert not np.any(np.all(node_ids == 5, axis=1))  # no cap at the interior bend
    for edge_id, endpoints in zip(result['edge_ids'], result['edges']):
        assert np.isin(node_ids[edge_ids == edge_id], result['node_ids'][endpoints]).all()

    host.object_coloring.setCurrentIndex(host.object_coloring.findData('diameter'))
    assert actor.GetMapper().GetInput() is mesh and actor._graph_diameter_range == (2., 8.)
    assert '2–8 µm' in host.object_color_legend.text()
    colors = vtk_to_numpy(mesh.GetPointData().GetArray('FilamentDiameterColor'))
    diameters = 2 * vtk_to_numpy(mesh.GetPointData().GetArray('Radius'))
    np.testing.assert_array_equal(colors, colormaps['viridis']((diameters - 2) / 6, bytes=True)[:, :3])
    host.object_coloring.setCurrentIndex(host.object_coloring.findData('branch'))
    assert actor.GetMapper().GetArrayName() == 'FilamentColor' and actor.GetMapper().GetInput() is mesh
    host.object_coloring.setCurrentIndex(host.object_coloring.findData('diameter'))

    host.scene_background.setCurrentIndex(host.scene_background.findData('black'))
    assert host.view.renderer.GetBackground() == (0., 0., 0.)
    assert not host.view.renderer.GetGradientBackground()
    preview = capture_view(host.view, 320, 240)
    assert not preview[3, 3].any() and preview.max() > 100

    project = tmp_path / 'filament.weiview'
    host.save_to(project)
    wait(app, lambda: not host.busy and project.exists())
    host.load_session(project)
    wait(app, lambda: not host.busy and host.dataset is not dataset)
    restored = host.objects[0]
    actor = host.view.objects[restored['id']]
    assert restored['result']['filament_meta']['display'] == {'color_by': 'diameter', 'tubes': True}
    assert actor.GetMapper().GetArrayName() == 'FilamentDiameterColor'
    assert host.view.scene_appearance['background'] == 'black'
    np.testing.assert_array_equal(restored['result']['radii'], radii)
    assert not host.errors


def test_nearly_straight_filament_trunk_sweeps_through_a_fork():
    from vtk.util.numpy_support import vtk_to_numpy
    from weiview.filaments.filament_rendering import make_graph_actor

    graph = build_graph([[0, 0, 0], [4, 0, 0], [8, 1, 0], [4, 4, 0]],
                        [[0, 1], [1, 2], [1, 3]], radii=[1.5, 1.25, 1., .5])
    actor = make_graph_actor(graph, (.4, .6, 1.), tubes=True, color_by='diameter')
    mesh = actor.GetMapper().GetInput()
    faces = vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    nodes = vtk_to_numpy(mesh.GetPointData().GetArray('NodeId'))[faces]
    edge_ids = vtk_to_numpy(mesh.GetCellData().GetArray('EdgeId'))
    junction_caps = np.all(nodes == graph['node_ids'][1], axis=1)
    assert set(edge_ids[junction_caps]) == {graph['edge_ids'][2]}
    for edge_id, endpoints in zip(graph['edge_ids'], graph['edges']):
        cells = nodes[edge_ids == edge_id]
        assert len(cells) and np.isin(cells, graph['node_ids'][endpoints]).all()
    assert mesh.GetPointData().GetArray('FilamentDiameterColor') is not None


def test_filament_side_branch_blends_normals_and_keeps_measured_diameter():
    from vtk.util.numpy_support import vtk_to_numpy
    from weiview.filaments.filament_rendering import make_graph_actor

    graph = build_graph([[-7, 0, 0], [0, 0, 0], [7, 0, 0], [0, .8, 0],
                         [0, 1.65, 0], [0, 2.5, 0], [0, 5., 0]],
                        [[0, 1], [1, 2], [1, 3], [3, 4], [4, 5], [5, 6]],
                        radii=[1.6, 1.6, 1.6, .85, .85, .85, .85])
    radii = graph['radii'].copy()
    mesh = make_graph_actor(graph, (.4, .6, 1.), tubes=True).GetMapper().GetInput()
    points = vtk_to_numpy(mesh.GetPoints().GetData())
    normals = vtk_to_numpy(mesh.GetPointData().GetNormals())
    nodes = vtk_to_numpy(mesh.GetPointData().GetArray('NodeId'))
    near = np.flatnonzero(nodes == graph['node_ids'][4])
    side = near[np.argmax(points[near, 0])]
    assert normals[side, 1] > .6  # At the join the normal turns toward the trunk surface.
    far = nodes == graph['node_ids'][6]
    np.testing.assert_allclose(np.linalg.norm(points[far][:, (0, 2)], axis=1), .85, atol=1e-6)
    np.testing.assert_array_equal(vtk_to_numpy(mesh.GetPointData().GetArray('Radius')), radii[nodes - 1])
    np.testing.assert_array_equal(graph['radii'], radii)


def test_fine_volume_quality_recovers_native_grid_in_every_mode(host, monkeypatch):
    from weiview.data_io.data import VolumeDataset
    from weiview.rendering import rendering
    from weiview.rendering.render_modes import RENDER_MODES

    monkeypatch.setattr(rendering, 'VOLUME_PREVIEW_MAX_VOXELS', 7_000, raising=False)
    data = np.arange(21 * 28 * 36, dtype=np.uint16).reshape(21, 28, 36)
    dataset = VolumeDataset(data)
    original = data.copy()
    host.set_dataset(dataset)
    assert host.view.step == 2
    camera = host.view.camera_state()
    host.volume_quality.setCurrentIndex(host.volume_quality.findData('fine'))
    for mode in RENDER_MODES:
        host.set_render_mode(mode)
        assert host.view.step == 1
        assert host.view.mapper.GetInput().GetDimensions() == (36, 28, 21)
        assert host.view.mapper.GetSampleDistance() < .4
    assert host.view.camera_state() == camera
    np.testing.assert_array_equal(dataset.volume(), original)
    host.volume_quality.setCurrentIndex(host.volume_quality.findData('balanced'))
    assert host.view.step == 2


def test_volume_preset_previews_then_persists_tuned_lighting(host, app, tmp_path, monkeypatch):
    from copy import deepcopy
    from PyQt5 import QtWidgets
    from weiview.data_io.data import VolumeDataset
    from weiview.rendering.volume_lighting_dialog import VolumeLightingDialog

    z, y, x = np.indices((15, 18, 23))
    host.set_dataset(VolumeDataset((3*x + y + z).astype(np.uint8)))
    host.set_view('3d')
    original = deepcopy(host.view.scene_appearance)
    channels = deepcopy(host.channels)
    uploaded = host.view.mapper.GetInput()
    camera = host.view.camera_state()

    def preview_and_cancel(dialog):
        dialog.preset.setCurrentIndex(dialog.preset.findData('cells'))
        dialog.preview_button.click()
        assert host.view.mode == 'shaded' and host.view.prop.GetAmbient() > .35
        dialog.reject()
        return QtWidgets.QDialog.Rejected

    monkeypatch.setattr(VolumeLightingDialog, 'exec_', preview_and_cancel)
    host.volume_preset_button.click()
    assert host.view.mode == 'mip' and host.view.scene_appearance == original

    def tune_and_apply(dialog):
        dialog.preset.setCurrentIndex(dialog.preset.findData('cells'))
        dialog.fields['ambient'].setValue(.56)
        dialog.apply_button.click()
        return dialog.result()

    monkeypatch.setattr(VolumeLightingDialog, 'exec_', tune_and_apply)
    host.volume_preset_button.click()
    assert host.render_combo.currentData() == 'shaded'
    assert host.view.prop.GetAmbient() == .56 and host.view.scene_appearance['volume_lighting']['ambient'] == .56
    assert host.channels == channels and host.view.mapper.GetInput() is uploaded
    assert host.view.camera_state() == camera

    project = tmp_path / 'lighting.weiview'
    host.save_to(project)
    wait(app, lambda: not host.busy and project.exists())
    host.load_session(project)
    wait(app, lambda: not host.busy)
    assert host.view.mode == 'shaded' and host.view.prop.GetAmbient() == .56 and not host.errors


def test_structure_rendering_preserves_translucent_depth_in_preview_and_export(host, app, tmp_path):
    import json
    from PIL import Image
    import vtk
    from weiview.app.snapshot import capture_view
    from weiview.data_io.data import VolumeDataset

    dataset = VolumeDataset(np.ones((22, 22, 22), dtype=np.uint8))
    host.resize(1100, 760)
    host.show()
    host.set_dataset(dataset)
    view = host.view
    host.apply_scene_appearance(dict(volume_visible=False, frame_visible=False, background='black'))
    view.restore_camera(dict(position=(10, 10, 50), focal=(10, 10, 10), up=(0, 1, 0),
                             parallel=True, scale=12))
    app.processEvents()
    host.scene_rendering.setCurrentIndex(host.scene_rendering.findData('structure'))
    assert view.scene_appearance['scene_rendering'] == 'structure'
    assert view.renderer.GetLights().GetNumberOfItems() == 2

    # Put the nearer blue layer in first to exercise fragment depth ordering.
    for z, color in ((14, (0, 0, 1)), (8, (1, 0, 0))):
        plane = vtk.vtkPlaneSource()
        plane.SetOrigin(3, 3, z);plane.SetPoint1(17, 3, z);plane.SetPoint2(3, 17, z)
        mapper = vtk.vtkPolyDataMapper();mapper.SetInputConnection(plane.GetOutputPort())
        actor = vtk.vtkActor();actor.SetMapper(mapper)
        prop = actor.GetProperty();prop.LightingOff();prop.SetColor(color);prop.SetOpacity(.5)
        view.renderer.AddActor(actor)

    preview = capture_view(view, 320, 240)
    np.testing.assert_allclose(preview[120, 160], (64, 0, 128), atol=2)
    rgba = capture_view(view, 320, 240, transparent=True)
    np.testing.assert_allclose(rgba[120, 160], (85, 0, 170, 191), atol=3)
    assert not rgba[3, 3].any()

    runner = host.export_animation(tmp_path / 'structure.png', count=1, width=320, height=240)
    wait(app, lambda: not host.busy)
    assert runner.completed, runner.error
    output = tmp_path / 'structure_frames'
    np.testing.assert_array_equal(np.asarray(Image.open(output / 'frame_000001.png')), preview)
    metadata = json.loads((output / 'animation.json').read_text(encoding='utf-8'))
    assert metadata['scene_appearance']['scene_rendering'] == 'structure'

    # The volume projection still chooses a single maximum along each ray.
    assert not view.renderer.GetUseDepthPeelingForVolumes()
    host.set_render_mode('blend')
    assert view.renderer.GetUseDepthPeelingForVolumes()
    project = tmp_path / 'structure.weiview'
    host.save_to(project)
    wait(app, lambda: not host.busy and project.exists())
    host.scene_rendering.setCurrentIndex(host.scene_rendering.findData('standard'))
    assert not view.renderer.GetUseDepthPeeling() and view.renderer.GetLights().GetNumberOfItems() == 1
    host.load_session(project)
    wait(app, lambda: not host.busy and host.dataset is not dataset)
    assert host.scene_rendering.currentData() == 'structure' and view.renderer.GetUseDepthPeeling()
    assert not host.errors


def test_constructed_surface_shades_smoothly_without_changing_geometry_or_ids(host):
    from vtk.util.numpy_support import vtk_to_numpy
    from weiview.data_io.data import VolumeDataset
    from weiview.surfaces.surface_construction import construct_surface

    z, y, x = np.indices((18, 18, 18))
    labels = ((x-8)**2 + (y-8)**2 + (z-8)**2 < 36).astype(np.uint16)
    dataset = VolumeDataset(labels)
    host.set_dataset(dataset)
    surface = construct_surface(measure_labels(labels, labels, dataset.spacing), dataset.spacing, {})
    obj = host.accept_result('surface', surface, 0, 0, {})
    mesh = host.view.objects[obj['id']].GetMapper().GetInput()
    normals = mesh.GetPointData().GetNormals()
    assert normals is not None, 'Reconstructed surface must have smooth lighting normals'
    np.testing.assert_allclose(np.linalg.norm(vtk_to_numpy(normals), axis=1), 1, atol=1e-6)
    np.testing.assert_array_equal(vtk_to_numpy(mesh.GetPoints().GetData()), surface['surface_vertices'])
    np.testing.assert_array_equal(vtk_to_numpy(mesh.GetPolys().GetConnectivityArray()).reshape(-1, 3),
                                  surface['surface_triangles'])
    np.testing.assert_array_equal(vtk_to_numpy(mesh.GetCellData().GetArray('SurfaceId')), surface['surface_ids'])


def test_filament_draft_stays_bound_and_retries_edge_cut(host, app, monkeypatch):
    prepare_surface(host)
    volume = host.dataset.volume(0, 0)
    spacing = host.dataset.spacing

    def add_graph(y, name):
        graph = build_graph([[1.0, y, 3.6], [2.0, y, 3.6]], [[0, 1]], spacing=spacing, volume=volume)
        return host.accept_result('filaments', graph, 0, 0, {}, name=name, allow_empty=True)

    first = add_graph(2.0, '丝状图 A')
    other = add_graph(4.0, '丝状图 B')
    original, untouched = first['result'], other['result']
    host.open_filament_editor(first)
    editor = host.filament_dialog
    edge = int(editor.draft['edge_ids'][0])
    with monkeypatch.context() as patch:
        patch.setattr(host, 'lifetime_dialog', SimpleNamespace(running=True))
        editor.cut_edge(edge, .5)
        assert not editor.running and editor.settings.isEnabled() and '稍后可重试' in editor.status.text()
    editor.cut_edge(edge, .5)
    wait(app, lambda: not host.busy and not editor.running)
    assert editor.dirty and len(editor.draft['edges']) == 2 and first['result'] is original
    host.open_filament_editor(other)
    assert host.filament_dialog is editor and editor.obj is first and editor.dirty
    editor.apply_button.click()
    wait(app, lambda: not host.busy and not editor.dirty)
    assert len(first['result']['edges']) == 2 and other['result'] is untouched and not host.errors


def test_spot_edit_stays_bound_and_retries_after_flim_busy(host, app, monkeypatch):
    prepare_surface(host)
    volume = host.dataset.volume(0, 0)
    spacing = host.dataset.spacing

    def add_spot(y, name):
        empty = dict(rows=[], points=np.empty((0, 3)), radii=np.empty(0))
        result = edit_spot(empty, volume, spacing, None, point=(1.2, y, 3.6), radius=.6)
        return host.accept_result('spots', result, 0, 0, {}, name=name)

    first = add_spot(2.0, '斑点 A')
    other = add_spot(4.0, '斑点 B')
    original, untouched = first['result'], other['result']
    host.edit_spots(first, 1)
    editor = host.spot_edit_dialog
    editor.coordinates[0].setText('1.6')
    host.edit_spots(other, 1)
    assert host.spot_edit_dialog is editor and editor.obj is first and editor.coordinates[0].text() == '1.6'
    with monkeypatch.context() as patch:
        patch.setattr(host, 'lifetime_dialog', SimpleNamespace(running=True))
        editor.apply_button.click()
        assert editor.apply_button.isEnabled() and '稍后可重试' in editor.draft_error.text()
    assert first['result'] is original
    editor.apply_button.click()
    wait(app, lambda: not host.busy)
    np.testing.assert_array_equal(first['result']['points'][0], (1.6, 2.0, 3.6))
    assert other['result'] is untouched and not host.errors
    editor.close_button.click()
    host.edit_spots(other, 1)
    assert host.spot_edit_dialog.obj is other and host.spot_edit_dialog.coordinates[0].value() == 1.2


def test_cancelled_instance_calculation_skips_morphology_and_history(host, app):
    prepare_surface(host)
    obj = add_surface(host, '已有形态统计')
    obj['params']['measure_morphology'] = True
    original = obj['result']
    discarded = []
    assert host.run_object_operation(obj, '停止后的对象操作', lambda: None,
                                     on_discard=lambda: discarded.append(True))
    wait(app, lambda: not host.busy)
    assert discarded == [True] and not host.errors
    assert obj['result'] is original and not host.object_history.get(obj['id'])
