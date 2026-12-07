"""无需 Qt/Java 的原生图像目录：只读头信息，不解码体素数组。"""

import json
from pathlib import Path
import zipfile

import numpy as np
import tifffile

from weiview.data_io.data import _natural_key, _text, _tiff_layout, _tiff_metadata


_METRIC_UNITS = {"m", "cm", "mm", "um", "µm", "μm", "nm", "pm"}
_METADATA_KEYS = ("axes", "spacing", "unit", "channel_names", "name")


def _numpy_axes(shape, axes):
    if axes is None:
        axes = {2: "YX", 3: "ZYX"}.get(len(shape))
        if axes is None:
            raise ValueError(f"原始数组 shape={tuple(shape)} 缺少明确 axes；4D/5D 轴不能猜测")
    axes = str(axes).upper()
    normalized = "ZYX" if axes in ("QYX", "IYX") else axes
    if (len(normalized) != len(shape) or len(set(normalized)) != len(normalized)
            or any(axis not in "TCZYX" for axis in normalized)
            or not {"X", "Y"}.issubset(normalized)):
        raise ValueError(f"不支持的数组 axes {axes!r}，shape={tuple(shape)}；需要 TCZYX 的子集")
    sizes = dict(zip(normalized, shape))
    return axes, tuple(sizes.get(axis, 1) for axis in "TCZYX")


def _descriptor(index, path, shape, dtype, metadata, *, tiff=False):
    shape = [int(size) for size in shape]
    dtype = np.dtype(dtype)
    if not shape or any(size <= 0 for size in shape):
        raise ValueError("图像维度必须非空且大于零")
    if dtype.kind not in "buif":
        raise ValueError(f"不支持的像素 dtype {dtype}；必须为实数 numeric 数组")
    if tiff:
        axes = metadata["axes"]
        _, canonical = _tiff_layout(shape, axes)
    else:
        axes, canonical = _numpy_axes(shape, metadata.get("axes"))
    spacing = [float(value) for value in metadata.get("spacing", (1., 1., 1.))]
    if len(spacing) != 3 or not all(np.isfinite(value) and value > 0 for value in spacing):
        raise ValueError("spacing 必须含三个有限正值，按 XYZ 排列")
    unit = metadata.get("unit", "px")
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("unit 必须是非空单位字符串")
    names = metadata.get("sample_channel_names", metadata.get("channel_names", []))
    if not isinstance(names, (list, tuple)) or any(not isinstance(name, str) for name in names):
        raise ValueError("channel_names 必须是通道名称列表")
    if names and len(names) != canonical[1]:
        raise ValueError(f"channel_names 数量 {len(names)} 与通道数 {canonical[1]} 不一致")
    warnings = list(metadata.get("warnings", []))
    # NPY/NPZ 的明确 XYZ 元组 + 度量单位声明覆盖三轴；TIFF/IMS 则逐轴核对物理头信息。
    calibrated = set(metadata.get("calibration_axes", "XYZ" if "spacing" in metadata and unit in _METRIC_UNITS else ""))
    if unit not in _METRIC_UNITS:
        calibrated.clear()
    missing = "".join(axis for axis in "XYZ" if axis not in calibrated)
    if missing and not warnings:
        warnings.append(f"{missing} 物理间距或度量单位未知；spacing 不代表完整物理校准")
    if axes in ("QYX", "IYX"):
        warnings.append(f"{axes} 按既有单页堆栈约定解释为 ZYX；该轴标签本身不证明物理 Z 校准")
    required = {"X", "Y", "Z"} if canonical[2] > 1 else {"X", "Y"}
    complete = required.issubset(calibrated)
    if not complete:
        warnings.append("物理校准不完整；按 (1, 1, 1) px 导入，原报告间距和单位见 physical_spacing/physical_unit")
    return dict(index=int(index), name=metadata.get("name") or path.stem, axes=axes,
                shape=shape, shape_tczyx=[int(size) for size in canonical], dtype=str(dtype),
                spacing=spacing if complete else [1., 1., 1.], unit=unit if complete else "px",
                physical_spacing=spacing, physical_unit=unit, channel_names=list(names), warnings=warnings,
                calibration_complete=complete)


def _npy_header(stream):
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
    elif version in ((2, 0), (3, 0)):
        # v2/v3 均使用四字节头长度；支持的实数 dtype 描述和字典键均为 ASCII。
        # v3 的非 ASCII 字段名只可能出现在本接口不支持的结构化 dtype 中。
        shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
    else:
        raise ValueError(f"不支持的 NPY 头版本 {version}")
    return shape, dtype


def _inspect_numpy(path):
    metadata = {}
    if path.suffix.lower() == ".npy":
        with path.open("rb") as stream:
            shape, dtype = _npy_header(stream)
        sidecar = path.with_suffix(".npy.json")
        if sidecar.is_file():
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    else:
        with zipfile.ZipFile(path) as archive:
            if "data.npy" not in archive.namelist():
                raise ValueError("NPZ 必须包含 'data' 数组")
            with archive.open("data.npy") as stream:
                shape, dtype = _npy_header(stream)
            # 小型元数据成员允许解码；绝不访问 archive['data'] 的像素。
            for key in _METADATA_KEYS:
                if f"{key}.npy" in archive.namelist():
                    with archive.open(f"{key}.npy") as stream:
                        metadata[key] = np.load(stream, allow_pickle=False).tolist()
    if not isinstance(metadata, dict):
        raise ValueError("NPY 元数据必须是 JSON 对象")
    return [_descriptor(0, path, shape, dtype, metadata)]


def _inspect_imaris(path):
    import h5py

    with h5py.File(path, "r") as handle:
        root = handle.get("DataSet/ResolutionLevel 0")
        if root is None:
            root = handle.get("DataSet/Resolution Level 0")  # 仅读取时兼容旧式文件。
        if root is None:
            raise ValueError("不支持的 Imaris 布局：缺少 DataSet/ResolutionLevel 0")
        times = sorted((key for key in root if key.startswith("TimePoint ")), key=_natural_key)
        if not times:
            raise ValueError("Imaris 没有时间点")
        channels = sorted((key for key in root[times[0]] if key.startswith("Channel ")), key=_natural_key)
        if not channels:
            raise ValueError("Imaris 没有通道")
        first = root[times[0]][channels[0]]
        if "Data" not in first or not isinstance(first["Data"], h5py.Dataset) or first["Data"].ndim != 3:
            raise ValueError("Imaris 通道必须包含三维 Data 数据集")
        image = handle.get("DataSetInfo/Image")
        attrs = image.attrs if image is not None else {}
        pixels = first["Data"]
        shape = tuple(int(_text(first.attrs.get(f"ImageSize{axis}", attrs.get(axis, size))))
                      for axis, size in zip("ZYX", pixels.shape))
        dtype = pixels.dtype
        if any(size <= 0 for size in shape):
            raise ValueError("Imaris 有效形状必须非空")
        for time in times:
            found = sorted((key for key in root[time] if key.startswith("Channel ")), key=_natural_key)
            if found != channels:
                raise ValueError("Imaris 不同时间点的通道不一致")
            for channel in channels:
                group = root[time][channel]
                pixels = group.get("Data")
                if not isinstance(pixels, h5py.Dataset):
                    raise ValueError(f"Imaris {time}/{channel} 缺少 Data 数据集")
                extent = tuple(int(_text(group.attrs.get(f"ImageSize{axis}", size)))
                               for axis, size in zip("ZYX", shape))
                if (extent != shape or pixels.ndim != 3 or pixels.dtype != dtype
                        or any(a < b for a, b in zip(pixels.shape, shape))):
                    raise ValueError(f"Imaris {time}/{channel} 形状或 dtype 不一致")
        metadata = dict(axes="TCZYX", calibration_axes=[])
        complete_extents = "Unit" in attrs and all(f"Ext{edge}{i}" in attrs for edge in ("Min", "Max") for i in range(3))
        if complete_extents:
            metadata["unit"] = _text(attrs["Unit"]) or "px"
            metadata["spacing"] = [(float(_text(attrs[f"ExtMax{i}"])) - float(_text(attrs[f"ExtMin{i}"]))) / size
                                   for i, size in enumerate(shape[::-1])]
            if metadata["unit"] in _METRIC_UNITS:
                metadata["calibration_axes"] = list("XYZ")
        names = []
        for channel in channels:
            info = handle.get(f"DataSetInfo/{channel}")
            names.append(_text(info.attrs.get("Name", "")) if info is not None else "")
        metadata["channel_names"] = names if any(names) else []
        return [_descriptor(0, path, (len(times), len(channels), *shape), dtype, metadata)]


def inspect_native(path):
    """返回标准序列 dict 列表；TIFF 金字塔只列顶层图像，IMS 只列 level 0。

    未知轴或不支持的格式抛出 ValueError，不解码/映射整幅像素。校准未知逐轴
    写入 warnings；calibration_complete 要求 XY、以及多层图像的 Z 均有明确度量校准。
    不完整时 spacing/unit 安全回退到 (1, 1, 1) px，原报告值保留在 physical_*。
    """
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        raise ValueError("原生目录检查需要图像文件；文件夹请使用切片导入")
    if not path.is_file():
        raise FileNotFoundError(path)
    extension = path.suffix.lower()
    if extension in (".tif", ".tiff"):
        with tifffile.TiffFile(path) as handle:
            rows = []
            primary = str(path)
            dataset_files = {primary}
            for index, series in enumerate(handle.series):
                # series 解析已解析 UUID/FileName；公开的 page.parent 包括伴随文件，
                # 即使 tifffile 为节约句柄已关闭该文件，仍保留其真实绝对路径。
                used = {primary}
                for page in series:
                    if page is not None:
                        used.add(str(Path(page.parent.filehandle.path).resolve()))
                dataset_files.update(used)
                row = _descriptor(index, path, series.shape, series.dtype,
                                  _tiff_metadata(handle, index), tiff=True)
                row["used_files"] = [primary, *sorted(used - {primary})]
                rows.append(row)
            for row in rows:
                row["dataset_used_files"] = [primary, *sorted(dataset_files - {primary})]
            return rows
    if extension in (".npy", ".npz"):
        return _inspect_numpy(path)
    if extension == ".ims":
        return _inspect_imaris(path)
    raise ValueError(f"原生检查不支持格式 {extension or '(无扩展名)'}；.weiview 项目请使用项目读取接口")
