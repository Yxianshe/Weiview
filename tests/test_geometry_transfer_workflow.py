import json
import struct
from threading import Event
from types import SimpleNamespace

import numpy as np
from PyQt5 import QtCore, QtWidgets
from vtk.util.numpy_support import vtk_to_numpy

from test_multiple_flim_ui import app, host, wait
from test_object_transfer_workflow import volume
from weiview.analysis.analysis import measure_labels
from weiview.app import save_paths
from weiview.data_io.data import VolumeDataset
from weiview.scene import geometry_export
from weiview.scene.external_object_dialog import ExternalObjectDialog
from weiview.scene.external_objects import external_bounds
from weiview.scene.geometry_scene import read_geometry


def add_surface(host, name, start, frame=0):
    ds = host.dataset
    labels = np.zeros(ds.shape[-3:], dtype=np.uint32)
    labels[1:3, 1:4, start:start + 2] = 1
    result = measure_labels(labels, ds.volume(frame, 0), ds.spacing)
    return host.accept_result('surface', result, 0, frame, {}, name=name)


def select_scene_rows(host, *keys):
    with QtCore.QSignalBlocker(host.tree):
        host.tree.clearSelection()
        for key in keys:
            item = host._scene_item_for_key(key)
            item.setSelected(True)
        host.tree.setCurrentItem(item, 0, QtCore.QItemSelectionModel.NoUpdate)


def choose_destination(monkeypatch, path):
    monkeypatch.setattr(save_paths, 'choose_export_path', lambda *_: path)
    monkeypatch.setattr(QtWidgets.QFileDialog, 'getSaveFileName', lambda *_: (str(path), 'VRML2'))


def test_blender_export_preserves_scene_camera_transparency_and_tube_radii(host, app, tmp_path, monkeypatch):
    from weiview.filaments.filament_graph import build_graph

    host.resize(1100, 760)
    host.show()
    host.set_dataset(volume())
    shell = add_surface(host, '半透明组织', 1)
    host.view.objects[shell['id']].GetProperty().SetOpacity(.27)
    graph = build_graph([[1, 2, 3], [2, 2, 3], [3, 2, 3]], [[0, 1], [1, 2]], radii=[.35, .3, .17])
    graph['filament_meta']['display'] = dict(tubes=False, color_by='diameter')
    tube_object = host.accept_result('filaments', graph, 0, 0, {}, name='管网')
    hidden = add_surface(host, '隐藏层', 5, frame=1)
    assert not host.object_visible(hidden)
    host.view.restore_camera(dict(position=(10., 12., 22.), focal=(5., 4., 3.), up=(0, 1, 0), parallel=True, scale=9.))
    path = tmp_path / '组织与管网.glb'
    choose_destination(monkeypatch, path)
    host.blender_export_action.trigger()
    wait(app, lambda: not host.busy and path.exists())

    data = path.read_bytes()
    assert struct.unpack_from('<4sII', data) == (b'glTF', 2, len(data))
    length = struct.unpack_from('<I', data, 12)[0]
    document = json.loads(data[20:20+length])
    nodes = {node['name']: node for node in document['nodes']}
    assert '隐藏层' not in nodes and len(document['meshes']) == 2
    shell_primitive = document['meshes'][nodes['半透明组织']['mesh']]['primitives'][0]
    mat = document['materials'][shell_primitive['material']]
    assert mat['alphaMode'] == 'BLEND' and mat['pbrMetallicRoughness']['baseColorFactor'][3] == .27
    tube = document['meshes'][nodes['管网']['mesh']]['primitives'][0]['attributes']
    assert {'POSITION', 'NORMAL', 'COLOR_0', '_WEIVIEW_RADIUS'} <= set(tube)
    assert json.loads(nodes['管网']['extras']['weiview_radius_by_node']) == [['1', .35], ['2', .3], ['3', .17]]
    assert host.view.objects[tube_object['id']].GetMapper().GetInput().GetNumberOfPolys() == 0
    camera = document['cameras'][0]
    assert camera['type'] == 'orthographic'
    np.testing.assert_allclose(camera['orthographic']['ymag'], 9e-6)
    matrix = np.asarray(next(node['matrix'] for node in nodes.values() if 'camera' in node)).reshape(4, 4).T
    np.testing.assert_allclose(matrix[:3, 3], np.array([10., 22., -12.]) * 1e-6)
    assert not host.errors


def test_blender_keeps_label_normals_material_and_light_frames(host, app, tmp_path, monkeypatch):
    from weiview.scene.scene_lights import appearance_with_lights

    host.resize(1080, 760)
    host.show()
    host.set_dataset(volume())
    obj = add_surface(host, '主体', 1)
    prop = host.view.objects[obj['id']].GetProperty()
    prop.SetSpecular(.2)
    prop.SetSpecularPower(24.)
    lights = [dict(id=1, name='主光'), dict(id=2, name='固定', space='data', elevation=90., intensity=.3),
              dict(id=3, enabled=False), dict(id=4, intensity=0.)]
    host.apply_scene_appearance(appearance_with_lights(dict(host.view.scene_appearance, label_shading='soft'), lights))
    path = tmp_path / '灯光.glb'
    choose_destination(monkeypatch, path)
    host.blender_export_action.trigger()
    wait(app, lambda: not host.busy and path.exists())

    data = path.read_bytes()
    doc = json.loads(data[20:20 + struct.unpack_from('<I', data, 12)[0]])
    nodes = doc['nodes']
    indexes = {node['name']: i for i, node in enumerate(nodes)}
    shell = nodes[indexes['主体']]
    primitive = doc['meshes'][shell['mesh']]['primitives'][0]
    assert 'NORMAL' in primitive['attributes']
    mat = doc['materials'][primitive['material']]
    assert mat['extensions']['KHR_materials_specular']['specularFactor'] == .2
    assert shell['extras']['weiview_material']['specular_power'] == 24.
    lamps = doc['extensions']['KHR_lights_punctual']['lights']
    assert [light['name'] for light in lamps] == ['主光', '固定']
    np.testing.assert_allclose(lamps[1]['intensity'] / lamps[0]['intensity'], .3)
    camera = next(node for node in nodes if 'camera' in node)
    assert camera['children'] == [indexes['主光']]
    roots = doc['scenes'][doc['scene']]['nodes']
    assert indexes['固定'] in roots and indexes['主光'] not in roots
    # Local +Z points towards the light. Data +Y is glTF -Z.
    for name, sign in (('主光', 1), ('固定', -1)):
        matrix = np.asarray(nodes[indexes[name]]['matrix']).reshape(4, 4).T
        np.testing.assert_allclose(matrix[:3, 2], (0., 0., sign), atol=1.e-7)
    assert not host.errors


def test_geometry_export_uses_all_selected_tree_rows_and_physical_coordinates(host, app, tmp_path, monkeypatch):
    host.set_dataset(volume())
    first = add_surface(host, '左侧', 1)
    omitted = add_surface(host, '未选中', 3)
    last = add_surface(host, '隐藏的第二帧对象', 5, frame=1)
    last['visible'] = False
    actor = host.view.objects[last['id']]
    actor.SetVisibility(False)
    actor.SetPosition(4, .5, 1.2)
    select_scene_rows(host, ('object', first['id']), ('object', last['id']))
    assert [obj['id'] for obj in host.selected_scene_objects()] == [first['id'], last['id']]
    path = tmp_path / '所选几何.wrl'
    choose_destination(monkeypatch, path)

    host.export_geometry()
    wait(app, lambda: not host.busy)
    scene = read_geometry(path)
    metadata = [json.loads(line.removeprefix('# Object ')) for line in path.read_text().splitlines()
                if line.startswith('# Object ')]
    assert [(row['name'], row['unit']) for row in metadata] == [(first['name'], 'µm'), (last['name'], 'µm')]
    assert omitted['name'] not in [row['name'] for row in metadata]
    for entry, obj in zip(scene['objects'], (first, last), strict=True):
        prop = host.view.objects[obj['id']]
        points = vtk_to_numpy(prop.GetMapper().GetInput().GetPoints().GetData())
        np.testing.assert_allclose(entry['vertices'], points.astype(float) + prop.GetPosition(), rtol=0, atol=1e-12)
    assert host.settings.value('last_save_directory') == str(tmp_path) and not host.errors


def test_selected_root_and_child_are_deduplicated_and_reimport_with_declared_units(host, app, tmp_path, monkeypatch):
    source = volume()
    host.set_dataset(source)
    first = add_surface(host, '表面一', 1)
    add_surface(host, '表面二', 4)
    select_scene_rows(host, ('scene', 'root'), ('object', first['id']))
    path = tmp_path / '场景.iv'
    choose_destination(monkeypatch, path)
    host.export_geometry()
    wait(app, lambda: not host.busy)
    parts = read_geometry(path)['objects']
    assert len(parts) == 2
    vertices = np.concatenate([part['vertices'] for part in parts])

    target = VolumeDataset(source.data, spacing=tuple(s * 1000 for s in source.spacing), unit='nm')
    host.set_dataset(target)

    def accept_import(dialog):
        assert dialog.coordinate_unit.currentText() == 'µm'
        assert dialog.parameters()['unit_scale'] == 1000
        dialog.apply_button.click()
        return dialog.result()

    monkeypatch.setattr(ExternalObjectDialog, 'exec_', accept_import)
    with monkeypatch.context() as patch:
        patch.setattr(host, 'lifetime_dialog', SimpleNamespace(running=True))
        host.import_external(path)
        assert not host.busy and host.tracking_cancel is None and not host.objects
    host.import_external(path)
    wait(app, lambda: not host.busy and len(host.objects) == 1)
    obj = host.objects[0]
    assert host.dataset is target and obj['kind'] == 'external'
    bounds = np.column_stack((vertices.min(0), vertices.max(0)))
    np.testing.assert_allclose(external_bounds(obj['result']), 1000 * bounds)
    before = obj['result']
    host.edit_external()
    editor = host.external_dialog
    editor.coordinate_unit.setCurrentText('nm')
    editor.translation[0].setValue(150)
    with monkeypatch.context() as patch:
        patch.setattr(host, 'lifetime_dialog', SimpleNamespace(running=True))
        editor.apply_button.click()
        assert not editor._busy and editor.apply_button.isEnabled() and not host.tracking_cancel
    assert obj['result'] is before
    editor.apply_button.click()
    wait(app, lambda: not host.busy and obj['result'] is not before)
    shifted = bounds + np.array([[150], [0], [0]])
    np.testing.assert_allclose(external_bounds(obj['result']), shifted)
    editor.close()

    exported = tmp_path / '换算后外部对象.wrl'
    choose_destination(monkeypatch, exported)
    host.export_geometry()
    wait(app, lambda: not host.busy)
    text = exported.read_text(encoding='utf-8')
    assert all(json.loads(line.removeprefix('# Object '))['unit'] == 'nm' for line in text.splitlines()
               if line.startswith('# Object '))
    points = np.concatenate([entry['vertices'] for entry in read_geometry(exported)['objects']])
    np.testing.assert_allclose(np.column_stack((points.min(0), points.max(0))), shifted, atol=1e-10)
    assert not host.errors


def test_geometry_export_drops_stale_source_and_cancel_preserves_existing_file(host, app, tmp_path, monkeypatch):
    host.set_dataset(volume())
    add_surface(host, '要导出的表面', 1)
    path = tmp_path / '原有几何.wrl'
    path.write_text('original geometry', encoding='utf-8')
    choose_destination(monkeypatch, path)
    with monkeypatch.context() as patch:
        patch.setattr(host, 'lifetime_dialog', SimpleNamespace(running=True))
        host.export_geometry()
        assert not host.busy and host.tracking_cancel is None
    entered, release = Event(), Event()
    write_object = geometry_export._write_object

    def pause_export(*args):
        entered.set()
        release.wait(10)
        return write_object(*args)

    monkeypatch.setattr(geometry_export, '_write_object', pause_export)
    host.export_geometry()
    try:
        wait(app, entered.is_set)
        host.cancel_tracking_button.click()
    finally:
        release.set()
        wait(app, lambda: not host.busy)
    assert path.read_text(encoding='utf-8') == 'original geometry'
    assert not list((tmp_path / 'temp').glob('geometry-*.tmp'))
    assert '已取消' in host.statusBar().currentMessage() and not host.errors

    def choose_after_replacing_source(*_):
        host.set_dataset(volume(10))
        return path

    monkeypatch.setattr(save_paths, 'choose_export_path', choose_after_replacing_source)
    host.export_geometry()
    assert not host.busy and '已改变' in host.statusBar().currentMessage()
    assert path.read_text(encoding='utf-8') == 'original geometry'
