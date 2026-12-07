from dataclasses import replace

import numpy as np
import pytest

from weiview.channels.channel_edit import append_channels
from weiview.data_io.data import VolumeDataset, save_dataset
from weiview.data_io.multiple_data import combine_datasets
from weiview.scalar.scalar_sources import load_selected_pair
from weiview.data_io.multiple_data import read_source
from weiview.time.time_edit import append_time


def dataset(value, name='source', spacing=(1, 1, 1)):
    return VolumeDataset(np.full((3, 5, 7), value, dtype=np.float32), spacing=spacing, name=name)


def test_overlay_keeps_original_values_and_labels():
    a, b = dataset(2, 'A'), dataset(8, 'B')
    result = combine_datasets([a, b])
    assert result['dataset'].shape == (1, 2, 3, 5, 7)
    assert result['dataset'].channel_names == ['A · Channel 1', 'B · Channel 1']
    np.testing.assert_array_equal(result['dataset'].volume(c=0), a.volume())
    np.testing.assert_array_equal(result['dataset'].volume(c=1), b.volume())
    assert not np.shares_memory(result['dataset'].data, a.data)


def test_overlay_rejects_different_grids_without_changing_inputs():
    a, b = dataset(2), dataset(8, spacing=(2, 1, 1))
    with pytest.raises(ValueError): combine_datasets([a, b])
    assert np.all(a.data == 2) and np.all(b.data == 8)


@pytest.mark.parametrize('append,axis', [(append_channels, 1), (append_time, 0)])
def test_append_checks_spatial_calibration_on_sampled_axes(append, axis):
    plane = np.full((1, 4, 7), 2, dtype=np.uint16)
    target = VolumeDataset(plane, spacing=(.25, .5, 1), unit='µm',
                           spatial_provenance={'calibrated_axes': ['X', 'Y']})
    source = VolumeDataset(plane * 4, spacing=(250, 500, 2000), unit='nm',
                           spatial_provenance={'calibrated_axes': ['X', 'Y', 'Z']})
    result = append(target, source)
    output = result['dataset']
    assert not result['summary']['calibration_overridden']
    np.testing.assert_array_equal(output.data, np.concatenate((target.data, source.data), axis=axis))
    assert output.spacing == target.spacing and output.unit == target.unit
    assert output.spatial_provenance == target.spatial_provenance

    source_volume = replace(source, data=np.repeat(source.data, 3, axis=2))
    target_volume = replace(target, data=np.repeat(target.data, 3, axis=2), spacing=(.25, .5, 2))
    with pytest.raises(ValueError, match='标定轴.*XY.*XYZ'):
        append(target_volume, source_volume)
    result = append(target_volume, source_volume, align_by_index=True)
    assert result['summary']['calibration_overridden']
    assert result['dataset'].spatial_provenance == target.spatial_provenance

    shifted = replace(source, spacing=(300, 500, 2000))
    with pytest.raises(ValueError, match='间距.*0.25.*300'):
        append(target, shifted)


def test_pair_does_not_require_matching_filenames_or_folders(tmp_path):
    a = tmp_path / 'intensity.npy'; b = tmp_path / 'anything.npy'
    save_dataset(a, dataset(40)); save_dataset(b, dataset(3.5))
    intensity, pair = load_selected_pair(str(a), str(b))
    assert np.all(pair['intensity'] == 40) and np.all(pair['lifetime'] == 3.5)
    assert pair['intensity_source'] == str(a.resolve())
    assert pair['lifetime_source'] == str(b.resolve())


def test_pair_rejects_calibration_mismatch(tmp_path):
    a = tmp_path / 'a.npy'; b = tmp_path / 'b.npy'
    save_dataset(a, dataset(40)); save_dataset(b, dataset(3.5, spacing=(2, 1, 1)))
    with pytest.raises(ValueError): load_selected_pair(str(a), str(b))


def test_flim_compares_calibrated_axes_and_keeps_intensity_calibration():
    plane = np.ones((1, 4, 7), dtype=np.float32)
    intensity = VolumeDataset(plane, spacing=(.25, .5, 1), unit='µm',
                              spatial_provenance={'calibrated_axes': ['X', 'Y']})
    lifetime = VolumeDataset(plane * 3, spacing=(250, 500, 2000), unit='nm',
                              spatial_provenance={'calibrated_axes': ['X', 'Y', 'Z']})
    dataset, pair = load_selected_pair(intensity, lifetime)
    assert dataset is intensity and pair['spacing'] == intensity.spacing
    assert pair['spatial_provenance']['calibrated_axes'] == ['X', 'Y']
    np.testing.assert_array_equal(pair['lifetime'], plane * 3)

    volume = np.repeat(plane, 3, axis=0)
    intensity = replace(intensity, data=volume, spacing=(.25, .5, 2))
    lifetime = replace(lifetime, data=volume, spacing=(.25, .5, 2), unit='µm')
    with pytest.raises(ValueError, match='标定轴.*XY.*XYZ'):
        load_selected_pair(intensity, lifetime)


def test_flim_z_folders_keep_the_scalar_unit_and_reject_mixed_units(tmp_path):
    import tifffile
    from weiview.scalar.lifetime_data import load_reference, save_reference

    intensity_dir, value_dir = (tmp_path / name for name in ('intensity', 'lifetime'))
    intensity_dir.mkdir()
    value_dir.mkdir()
    pixels = np.arange(30, dtype=np.uint16).reshape(5, 6)
    for z in range(2):
        tifffile.imwrite(intensity_dir / f'Z{z:03}.tif', pixels + z)
        tifffile.imwrite(value_dir / f'Z{z:03}.tif', pixels + 10 + z,
                         metadata={'flimlab_metadata': {'unit': 'ns'}})
    _, pair = load_selected_pair(intensity_dir, value_dir)
    assert pair['scalar_name'] == 'Lifetime' and pair['scalar_unit'] == 'ns'
    pair.update(intensity_paths=[str(intensity_dir)], value_paths=[str(value_dir)])
    config = save_reference(tmp_path / 'pair.json', pair, {})
    reopened, _ = load_reference(config)
    assert reopened['scalar_unit'] == 'ns'
    np.testing.assert_array_equal(reopened['lifetime'], pair['lifetime'])

    tifffile.imwrite(value_dir / 'Z001.tif', pixels + 11, metadata={'flimlab_metadata': {'unit': 'ps'}})
    with pytest.raises(ValueError, match='Z001.*ns.*ps'):
        load_selected_pair(intensity_dir, value_dir)


def test_explicit_tiff_sequence_order_and_path_settings_roundtrip(tmp_path):
    import json
    import tifffile
    from weiview.scalar.lifetime_data import save_reference, load_reference
    a, b = [], []
    for i in (2, 1, 0):
        pi, pv = tmp_path/f'i{i}.tif', tmp_path/f'v{i}.tif'
        tifffile.imwrite(pi, np.full((5,7), 40+i, dtype=np.float32))
        tifffile.imwrite(pv, np.full((5,7), 3+i, dtype=np.float32))
        a.append(str(pi)); b.append(str(pv))
    intensity, pair = load_selected_pair(a,b)
    assert intensity.volume()[:,0,0].tolist() == [42,41,40]
    assert pair['lifetime'][:,0,0].tolist() == [5,4,3]
    pair.update(intensity_paths=a,value_paths=b,scalar_name='Lifetime',scalar_unit='ns')
    target=save_reference(tmp_path/'pair.json',pair,{})
    reopened,_=load_reference(target)
    np.testing.assert_array_equal(reopened['lifetime'],pair['lifetime'])
    assert reopened['scalar_unit']=='ns'

    record=json.loads(target.read_text(encoding='utf-8'))
    legacy={key:value for key,value in record.items() if key not in ('spacing','unit','shape_zyx','spatial_provenance')}
    target.write_text(json.dumps(legacy),encoding='utf-8')
    reopened,_=load_reference(target)
    assert reopened['spacing']==intensity.spacing and reopened['unit']==intensity.unit
    np.testing.assert_array_equal(reopened['lifetime'],pair['lifetime'])

    target.write_text(json.dumps(record),encoding='utf-8')
    for path in a+b:
        tifffile.imwrite(path,np.ones((6,7),dtype=np.float32))
    with pytest.raises(ValueError,match='源文件尺寸'):
        load_reference(target)


def test_sequence_refuses_full_volumes_and_cancel(tmp_path):
    path=tmp_path/'volume.npy'; save_dataset(path,dataset(3))
    with pytest.raises(ValueError,match='单层'): read_source([str(path),str(path)])
    with pytest.raises(InterruptedError): read_source(str(path),cancel=lambda:True)


def test_z_stack_checks_spatial_calibration_without_inventing_z_spacing(tmp_path):
    import tifffile
    from weiview.data_io.data import calibration_metadata, inspect_slice_folder, load_dataset
    from weiview.data_io.multiple_data import inspect_scene_sources

    paths = [tmp_path / name for name in ('Z001.ome.tif', 'Z002.ome.tif')]

    def write(path, value, size, unit):
        tifffile.imwrite(path, np.full((5, 7), value, np.uint16), ome=True,
                         metadata={'axes': 'YX', 'PhysicalSizeX': size, 'PhysicalSizeY': size,
                                   'PhysicalSizeXUnit': unit, 'PhysicalSizeYUnit': unit})

    write(paths[0], 1, .25, 'µm')
    write(paths[1], 2, 250, 'nm')
    for stack in (load_dataset(tmp_path), read_source(paths[::-1])):
        assert calibration_metadata(stack)['calibrated_axes'] == ['X', 'Y']
    assert load_dataset(tmp_path).volume()[:, 0, 0].tolist() == [1, 2]
    assert read_source(paths[::-1]).volume()[:, 0, 0].tolist() == [2, 1]

    write(paths[1], 2, 500, 'nm')
    report = inspect_slice_folder(tmp_path)
    assert not report['compatible'] and '空间标定' in report['files'][1]['error']
    assert 'Z002.ome.tif' in report['errors'][0]
    _, folders, _ = inspect_scene_sources([str(paths[0])])
    assert not folders
    with pytest.raises(ValueError, match='Z002.*空间标定'):
        read_source(paths)
    with pytest.raises(ValueError, match='Z002.*空间标定'):
        load_dataset(tmp_path)


def test_multiseries_tiff_uses_complete_volume_instead_of_preview(tmp_path):
    import tifffile
    from weiview.data_io.multiple_data import inspect_scene_sources

    path=tmp_path/'image.ome.tif'
    pixels=np.arange(3*12*16,dtype=np.uint16).reshape(3,12,16)
    with tifffile.TiffWriter(path,ome=True) as writer:
        writer.write(np.zeros((5,6),np.uint16),photometric='minisblack',metadata={'axes':'YX','Name':'Preview'})
        writer.write(pixels,photometric='minisblack',metadata={'axes':'ZYX','Name':'Volume'})
    notes,folders,_=inspect_scene_sources([str(path)])
    assert '16×12×3' in notes[str(path)] and not folders
    np.testing.assert_array_equal(read_source(path).volume(),pixels)
    with pytest.raises(ValueError,match='单层'):
        read_source([path,path])
