"""Read-only original Scene8/legacy Scene catalog; no body decoding or Qt."""
from pathlib import Path
import re

import numpy as np

from weiview.data_io.data import _natural_key, _text

__all__ = ['inspect_scene']


def _check(cancel):
    if cancel is not None and cancel():
        raise InterruptedError('Imaris 场景检查已取消。')


def _attribute(node, name):
    return _text(node.attrs[name]) if name in node.attrs else None


def _source_id(node):
    if 'Id' not in node.attrs:
        return None
    value = np.asarray(node.attrs['Id'])
    return int(value.item()) if value.size == 1 and value.dtype.kind in 'iu' else None


def _kind(name):
    match = re.fullmatch(r'(Filaments|Points|MegaSurfaces|Surfaces|Cells)\d+', name)
    return {'Filaments': 'filaments', 'Points': 'spots', 'MegaSurfaces': 'surface',
            'Surfaces': 'surface', 'Cells': 'cells'}[match[1]] if match else 'unknown'


def _datasets(node, cancel):
    import h5py
    result = {}

    def visit(name, value):
        _check(cancel)
        if isinstance(value, h5py.Dataset):
            fields = list(value.dtype.names or ())
            result[name] = dict(shape=list(value.shape), dtype=str(value.dtype), fields=fields,
                                record_count=int(value.shape[0]) if value.ndim == 1 and fields else None)

    if isinstance(node, h5py.Dataset):
        visit('', node)
    else:
        node.visititems(visit)
    return result


def inspect_scene(path, *, cancel=None):
    """Describe original HDF5 Scene8 objects without loading any dataset body.

    ``image`` reuses the native image-header descriptor, including unresolved
    calibration warnings. ``image_origin_xyz`` is raw ExtMin, not a mapped
    voxel-center origin. ``image_unit`` and each object unit remain separate.
    Natural object ordering does not claim to restore the original scene tree.
    Legacy Scene-only/non-HDF5 files require a decoder and are not empty scenes.
    """
    _check(cancel)
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    import h5py
    if not h5py.is_hdf5(path):
        raise ValueError('目前只检查 HDF5 Scene8；该文件不是 HDF5，不能仅凭 IMX 扩展名导入。')
    with h5py.File(path, 'r') as file:
        content = file.get('Scene8/Content')
        version = 'Scene8' if content is not None else None
        if content is None:
            content = file.get('Scene/Content')
            if content is not None:version = 'Scene'
        if content is None and ('Scene' in file or 'Scene8' in file):
            raise ValueError('文件没有可读取的 Scene8/Content 或 Scene/Content。')
        if content is not None and not isinstance(content, h5py.Group):
            raise ValueError('场景 Content 必须是对象目录。')
        image = None
        if 'DataSet' in file:
            from weiview.data_io.format_catalog import inspect_native
            image = inspect_native(path)[0]
        _check(cancel)
        info = file.get('DataSetInfo/Image')
        unit = _attribute(info, 'Unit') if info is not None else None
        origin = None
        if info is not None and all(f'ExtMin{i}' in info.attrs for i in range(3)):
            origin = [float(_text(info.attrs[f'ExtMin{i}'])) for i in range(3)]
            if not all(np.isfinite(origin)):
                raise ValueError('图像原始 ExtMin 必须有限。')
        extent_max = None
        if info is not None and all(f'ExtMax{i}' in info.attrs for i in range(3)):
            extent_max = [float(_text(info.attrs[f'ExtMax{i}'])) for i in range(3)]
            if not all(np.isfinite(extent_max)):
                raise ValueError('图像原始 ExtMax 必须有限。')
        objects = []
        if content is not None:
            for name in sorted(content, key=_natural_key):
                _check(cancel)
                node = content[name]
                objects.append(dict(source_path=f'{version}/Content/{name}', source_type=name,
                                    name=_attribute(node, 'Name') or name,
                                    source_id=_source_id(node), unit=_attribute(node, 'Unit'),
                                    kind=_kind(name) if isinstance(node, h5py.Group) else 'unknown',
                                    datasets=_datasets(node, cancel)))
        _check(cancel)
        return dict(path=str(path), scene_version=version,
                    image=image, image_origin_xyz=origin, image_extent_max_xyz=extent_max,
                    image_unit=unit, objects=objects,
                    legacy_scene_present='Scene' in file)
