"""Qt-independent volume IO. Arrays are TCZYX; spacing is always XYZ.

Raw 4D/5D arrays need explicit axes when loaded. NPY exports use an adjacent
``<filename>.npy.json`` metadata file. Projects always save a companion NPZ
snapshot, including derived pixels, and retain the original source reference.
"""

from collections import defaultdict
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image, ImageMode
import tifffile
from weiview.measurements.calibration_core import calibration_conflict


SUPPORTED_EXTENSIONS = (".tif", ".tiff", ".npy", ".npz", ".ims")
EXPORT_EXTENSIONS = (".tif", ".tiff", ".npy", ".npz")
_AXES = "TCZYX"
_MAX_SAMPLES = 262144
_SLICE_EXTENSIONS = (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp")


@dataclass
class VolumeDataset:
    data: np.ndarray
    spacing: tuple = (1, 1, 1)
    unit: str = "px"
    channel_names: list = field(default_factory=list)
    source: str = ""
    name: str = ""
    frame_times: tuple | None = None
    time_origin: str = ""
    spatial_provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        self.data = np.asanyarray(self.data)
        if self.data.ndim == 3:
            self.data = self.data[None, None]
        if self.data.ndim != 5 or any(size == 0 for size in self.data.shape):
            raise ValueError("data must be nonempty ZYX (3D) or canonical TCZYX (5D); 4D needs axes")
        if self.data.dtype.kind not in "buif":
            raise ValueError("data must contain real numeric voxel values")
        self.spacing = tuple(float(value) for value in self.spacing)
        if len(self.spacing) != 3 or not all(np.isfinite(v) and v > 0 for v in self.spacing):
            raise ValueError("spacing must contain three finite positive XYZ values")
        self.channel_names = list(self.channel_names)
        if self.channel_names and len(self.channel_names) != self.n_channels:
            raise ValueError("channel_names must be empty or contain one name per channel")
        from weiview.time.time_axis import validate_time_axis
        self.frame_times,self.time_origin=validate_time_axis(self.frame_times,self.time_origin,self.n_frames)

    @property
    def shape(self):
        return self.data.shape

    @property
    def n_frames(self):
        return self.data.shape[0]

    @property
    def n_channels(self):
        return self.data.shape[1]

    def volume(self, t=0, c=0) -> np.ndarray:
        """Return a ZYX view of one time point and channel."""
        return self.data[t, c]


def _normalize(data, axes):
    data = np.asanyarray(data)
    if axes is None:
        axes = {2: "YX", 3: "ZYX"}.get(data.ndim)
        if axes is None:
            raise ValueError("Explicit axes are required for raw 4D/5D arrays")
    axes = str(axes).upper()
    if axes in ("QYX", "IYX"):
        axes = "ZYX"
    if (len(axes) != data.ndim or len(set(axes)) != len(axes)
            or any(axis not in _AXES for axis in axes) or not {"X", "Y"}.issubset(axes)):
        raise ValueError(f"Unsupported axes {axes!r} for shape {data.shape}; use a subset of TCZYX")
    ordered = [axis for axis in _AXES if axis in axes]
    data = data.transpose([axes.index(axis) for axis in ordered])
    return data.reshape(tuple(data.shape[ordered.index(axis)] if axis in ordered else 1 for axis in _AXES))


def _text(value):
    """Decode both scalar strings and Imaris HDF5 arrays of S1 characters."""
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "S":
            return b"".join(value.ravel()).decode("utf-8").rstrip("\x00")
        if value.dtype.kind == "U":
            return "".join(value.ravel()).rstrip("\x00")
        value = value.item()
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8").rstrip("\x00")
    return str(value)


def same_name_source_parents(named_paths):
    """Return parent labels only for names shared by distinct paths."""
    groups = defaultdict(set)
    for name, path in named_paths:
        groups[name.casefold()].add(path)
    sources = {}
    for paths in groups.values():
        if len(paths) < 2:
            continue
        parents = {path: Path(path).parent for path in paths}
        try:
            shared = Path(os.path.commonpath(parents.values()))
        except ValueError:  # Windows paths on different drives.
            sources.update({path: str(parent) for path, parent in parents.items()})
            continue
        if shared in parents.values():
            shared = shared.parent
        for path, parent in parents.items():
            relative = parent.relative_to(shared)
            sources[path] = str(parent if relative == Path('.') else relative)
    return sources


def _natural_key(path):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", str(path))]


def _validate_series_index(series_index, count):
    if (isinstance(series_index, (bool, np.bool_))
            or not isinstance(series_index, (int, np.integer))):
        raise ValueError("series_index 必须是整数，不能是布尔值或小数")
    if not 0 <= series_index < count:
        raise ValueError(f"series_index={series_index} 超出图像序列范围 [0, {count})")


def _tiff_layout(shape, axes):
    """返回 TIFF 原始轴到 TC(S)ZYX 的转置顺序及展平后的 TCZYX 形状。"""
    axes = str(axes).upper()
    if axes in ("QYX", "IYX"):
        axes = "ZYX"  # 保留既有单页堆栈约定；其他未知轴不猜测。
    if (len(axes) != len(shape) or len(set(axes)) != len(axes)
            or any(axis not in "TCZYXS" for axis in axes) or not {"X", "Y"}.issubset(axes)):
        raise ValueError(f"不支持的 TIFF axes {axes!r}，shape={tuple(shape)}；需要 TCZYX 和可选样本轴 S")
    sizes = dict(zip(axes, shape))
    order = [axes.index(axis) for axis in "TCSZYX" if axis in axes]
    canonical = (sizes.get("T", 1), sizes.get("C", 1) * sizes.get("S", 1),
                 sizes.get("Z", 1), sizes["Y"], sizes["X"])
    return order, canonical


def _normalize_tiff(data, axes):
    order, shape = _tiff_layout(data.shape, axes)
    return data.transpose(order).reshape(shape)


def _ome_metadata(xml, series_index=0):
    images = ET.fromstring(xml).findall("{*}Image")
    _validate_series_index(series_index, len(images))
    image = images[series_index]
    pixels = image.find("{*}Pixels") if image is not None else None
    if pixels is None:
        return {}
    attrs = pixels.attrib
    names = [channel.get("Name", "") for channel in pixels.findall("{*}Channel")]
    metadata = {"name": image.get("Name", ""), "channel_names": names if any(names) else []}
    from weiview.data_io.ome_time import read_ome_time
    metadata.update(read_ome_time(image))
    try:
        description = json.loads(image.findtext("{*}Description") or "{}")
    except ValueError:
        description = None
    if isinstance(description, dict) and isinstance(description.get("weiview_spatial"), dict):
        metadata["spatial_provenance"] = description["weiview_spatial"]
    sizes = [float(attrs.get(f"PhysicalSize{axis}", 1)) for axis in "XYZ"]
    # OME 2016-06 为省略的 Unit 规定 µm；默认单位不意味着缺失的尺寸已知。
    units = [attrs.get(f"PhysicalSize{axis}Unit", "µm") if f"PhysicalSize{axis}" in attrs
             else attrs.get(f"PhysicalSize{axis}Unit") for axis in "XYZ"]
    # An absent physical size is not evidence of micrometer calibration.
    declared = [unit for axis, unit in zip("XYZ", units) if f"PhysicalSize{axis}" in attrs and unit]
    unit = declared[0] if declared else "px"
    scales = {"m": 1, "cm": 1e-2, "mm": 1e-3, "um": 1e-6,
              "µm": 1e-6, "μm": 1e-6, "nm": 1e-9, "pm": 1e-12}
    for index, (axis, axis_unit) in enumerate(zip("XYZ", units)):
        if f"PhysicalSize{axis}" in attrs and axis_unit and axis_unit != unit:
            if axis_unit not in scales or unit not in scales:
                raise ValueError("OME spacing uses incompatible physical units")
            sizes[index] *= scales[axis_unit] / scales[unit]
    metadata.update(spacing=tuple(sizes), unit="px" if unit in ("pixel", "reference frame") else unit)
    missing = "".join(axis for axis, axis_unit in zip("XYZ", units)
                      if f"PhysicalSize{axis}" not in attrs or not axis_unit
                      or axis_unit in ("px", "pixel", "reference frame"))
    metadata["warnings"] = ([f"{missing} 物理间距或单位未知；数值为占位/像素尺度，不代表完整物理校准"]
                            if missing else [])
    metadata["calibration_axes"] = [axis for axis, axis_unit, size in zip("XYZ", units, sizes)
                                    if f"PhysicalSize{axis}" in attrs and axis_unit in scales
                                    and np.isfinite(size) and size > 0]
    return metadata


def _tiff_metadata(handle, series_index=0):
    """仅访问选中图像的头信息；不将金字塔 level 当作序列。"""
    _validate_series_index(series_index, len(handle.series))
    series = handle.series[series_index]
    metadata = {"axes": series.axes, "name": series.name,
                "calibration_axes": [],
                "warnings": ["XYZ 物理间距未知；采用 (1, 1, 1) px 像素尺度"]}
    if handle.ome_metadata:
        metadata.update(_ome_metadata(handle.ome_metadata, series_index))
    elif handle.imagej_metadata:
        info = handle.imagej_metadata
        unit = info.get("unit", "px")
        page = series.pages[0]
        spacing = [1.0, 1.0, float(info.get("spacing", 1))]
        known = set()
        if unit not in ("px", "pixel", "pixels", ""):
            if "spacing" in info:
                known.add("Z")
            for index, tag in enumerate(("XResolution", "YResolution")):
                if tag in page.tags:
                    numerator, denominator = page.tags[tag].value
                    if numerator:
                        spacing[index] = denominator / numerator
                        known.add("XY"[index])
        missing = "".join(axis for axis in "XYZ" if axis not in known)
        metadata.update(spacing=tuple(spacing), unit=unit or "px",
                        calibration_axes=sorted(known),
                        warnings=[f"{missing} 物理间距未知；缺失轴采用占位值"] if missing else [])
    elif series.kind in ("generic", "uniform", "shaped"):
        # 普通 TIFF 的显式英寸/厘米分辨率是 XY 长度声明；NONE 仅是像素比例。
        # 不以该通用分支替代 LSM 等专用格式元数据，也不据此推断物理 Z。
        tags = series.pages[0].tags
        unit_tag = tags.get("ResolutionUnit")
        scale = {2: 25400., 3: 10000.}.get(int(unit_tag.value)) if unit_tag is not None else None
        if scale is not None:
            spacing, known = [1., 1., 1.], []
            for index, tag_name in enumerate(("XResolution", "YResolution")):
                tag = tags.get(tag_name)
                if tag is not None:
                    numerator, denominator = tag.value
                    if numerator > 0 and denominator > 0:
                        value = scale * denominator / numerator
                        if np.isfinite(value) and value > 0:
                            spacing[index] = value
                            known.append("XY"[index])
            if known:
                missing = "".join(axis for axis in "XYZ" if axis not in known)
                metadata.update(spacing=tuple(spacing), unit="µm", calibration_axes=known,
                                warnings=[f"{missing} 物理间距未知；缺失轴采用占位值"])
    if "S" in series.axes:
        samples = series.shape[series.axes.index("S")]
        channels = series.shape[series.axes.index("C")] if "C" in series.axes else 1
        names = metadata.get("channel_names", [])
        components = (list("RGBA"[:samples]) if series.pages[0].photometric == 2 and samples in (3, 4)
                      else [f"S{index + 1}" for index in range(samples)])
        if samples > 1:
            if len(names) != channels * samples:
                bases = [(names[c] if c < len(names) and names[c] else f"C{c + 1}") for c in range(channels)]
                metadata["sample_channel_names"] = ([f"{base}.{sample}" for base in bases for sample in components]
                                                    if channels > 1 or names else components)
        elif names:
            metadata["channel_names"] = names
    return metadata


def _read_tiff(path, series_index=0):
    with tifffile.TiffFile(path) as handle:
        metadata = _tiff_metadata(handle, series_index)
        series = handle.series[series_index]
        try:
            data = tifffile.memmap(path, series=int(series_index), level=0, mode="r")
        except ValueError:  # Compressed, tiled or otherwise non-mappable TIFF.
            data = series.asarray()
    return data, metadata


def _inspect_slice_header(path):
    row = dict(path=str(path), name=path.name, shape=None, axes=None, dtype=None,
               channels=None, status="ok", error="")
    calibration = _slice_header_calibration({})
    try:
        if path.suffix.lower() in (".tif", ".tiff"):
            with tifffile.TiffFile(path) as handle:
                series = handle.series[0]
                page = series.pages[0]
                row.update(shape=tuple(series.shape), axes=series.axes,
                           dtype=str(series.dtype), channels=int(page.samplesperpixel))
                if len(handle.series) != 1 or len(series.pages) != 1:
                    raise ValueError("A slice must be a single 2D image; volumes/multiple series are unsupported")
                gray = series.axes == "YX" and len(series.shape) == 2 and page.photometric in (0, 1)
                rgb = (page.photometric == 2 and page.samplesperpixel in (3, 4)
                       and series.axes in ("YXS", "SYX", "YXC", "CYX")
                       and len(series.shape) == 3
                       and series.shape[series.axes.replace("S", "C").index("C")] == page.samplesperpixel)
                if not ((gray and page.samplesperpixel == 1) or rgb):
                    raise ValueError("Unsupported/ambiguous slice axes or color model; require 2D grayscale or RGB/RGBA")
                size = path.stat().st_size
                if any(offset + count > size for offset, count in zip(page.dataoffsets, page.databytecounts)):
                    raise ValueError("Truncated TIFF pixel data (segment extends beyond file size)")
                calibration = _slice_header_calibration(_tiff_metadata(handle))
        else:
            with Image.open(path) as image:
                channels = len(image.getbands())
                shape = (image.height, image.width) + ((channels,) if channels > 1 else ())
                row.update(shape=shape, axes="YX" if channels == 1 else "YXC",
                           dtype=str(np.dtype(ImageMode.getmode(image.mode).typestr)), channels=channels)
                if getattr(image, "n_frames", 1) != 1:
                    raise ValueError("A slice must be a single 2D image; animated/multiframe files are unsupported")
                if image.mode not in ("1", "L", "I", "I;16", "I;16L", "I;16B", "F", "RGB", "RGBA"):
                    raise ValueError(f"Unsupported color mode {image.mode!r}; require grayscale or RGB/RGBA")
                # Checks encoded integrity where supported (e.g. PNG CRC), without decoding pixels.
                image.verify()
        if any(size <= 0 for size in row["shape"]) or np.dtype(row["dtype"]).kind not in "buif":
            raise ValueError("Slice must have nonempty dimensions and real numeric pixels")
    except Exception as exc:
        row.update(status="error", error=f"{type(exc).__name__}: {exc}")
    return row, calibration


def _slice_shape(row):
    """Canonical slice dimensions, treating TIFF's S axis as channels."""
    axes = row["axes"].replace("S", "C")
    return tuple(row["shape"][axes.index(axis)] for axis in ("YX" if row["channels"] == 1 else "YXC"))


def _check_open_cancel(cancel):
    if cancel is not None and cancel():raise InterruptedError('已取消打开图像。')


def _slice_header_calibration(metadata):
    axes = metadata.get('calibration_axes', [])
    if set(axes) == set('XYZ'):
        axes = metadata.get('spatial_provenance', {}).get('calibrated_axes', axes)
    return dict(spacing_xyz=metadata.get('spacing', (1, 1, 1)),
                unit=metadata.get('unit', 'px'), calibrated_axes=axes)


def _inspect_slice_files(paths, *, cancel=None):
    """Validate an ordered set of slice headers without decoding the pixels."""
    inspected = []
    for path in paths:
        _check_open_cancel(cancel)
        inspected.append(_inspect_slice_header(path))
    first = next(((row, grid) for row, grid in inspected if not row['error']), None)
    if first is not None:
        reference, calibration = first
        shape = _slice_shape(reference)
        axes = 'YX' if reference['channels'] == 1 else 'YXC'
        expected = f"{reference['name']}: shape {shape} ({axes}), dtype {reference['dtype']}, channels {reference['channels']}"
    else:
        reference = None
        expected = 'a single 2D grayscale or RGB/RGBA slice (no valid reference image)'
    for row, grid in inspected:
        issue = row['error']
        if not issue:
            if (_slice_shape(row) != shape or row['dtype'] != reference['dtype']
                    or row['channels'] != reference['channels']):
                issue = '切片尺寸、通道数或数据类型不一致'
            else:
                issue = calibration_conflict(calibration, grid)
        if issue:
            actual = f"shape {row['shape']} ({row['axes']}), dtype {row['dtype']}, channels {row['channels']}"
            row.update(status='error', error=f'{issue}; expected {expected}; actual {actual}')
    return [row for row, _ in inspected], reference


def inspect_slice_folder(path, *, cancel=None) -> dict:
    """Inspect every candidate image without decoding pixels or allocating a stack.

    Returns the report contract documented in ``docs/FOLDER_IMPORT.md``.
    ``compatible`` requires at least one slice and no file/folder errors; shape,
    dtype and channels use the first structurally valid slice in natural order.
    File shapes/axes retain their header layout; report shape/axes use YX/YXC.
    """
    _check_open_cancel(cancel)
    path = Path(path).expanduser().resolve()
    report = dict(folder=str(path), compatible=False, files=[], errors=[],
                  ignored_files=0, shape=None, axes=None, dtype=None, channels=None)
    if not path.is_dir():
        report["errors"].append(f"Not a slice folder: {path}")
        return report
    try:
        paths = sorted((p for p in path.iterdir() if p.is_file()),
                       key=lambda p: (_natural_key(p.name), p.name))
    except OSError as exc:
        report["errors"].append(f"Cannot inspect slice folder {path}: {exc}")
        return report
    candidates = [item for item in paths if item.suffix.lower() in _SLICE_EXTENSIONS]
    report["ignored_files"] = len(paths) - len(candidates)
    report["files"], reference = _inspect_slice_files(candidates, cancel=cancel)
    if not report["files"]:
        report["errors"].append("Folder contains no supported image slices (TIFF, PNG, JPEG, BMP)")
        return report
    if reference is not None:
        report.update(shape=_slice_shape(reference), dtype=reference["dtype"],
                      channels=reference["channels"], axes="YX" if reference["channels"] == 1 else "YXC")
    report["errors"] = [f"{row['name']}: {row['error']}" for row in report["files"] if row["error"]]
    report["compatible"] = not report["errors"]
    return report


def _read_slices(path, *, cancel=None, progress=None):
    report = inspect_slice_folder(path,**(dict(cancel=cancel) if cancel is not None else {}))
    if not report["compatible"]:
        raise ValueError("Cannot import slice folder:\n" + "\n".join(report["errors"]))
    output = np.empty((len(report["files"]), *report["shape"]), dtype=report["dtype"])
    metadata, errors = {}, []
    for index, row in enumerate(report["files"]):
        _check_open_cancel(cancel)
        pixels = None
        try:
            item = Path(row["path"])
            if item.suffix.lower() in (".tif", ".tiff"):
                pixels, info = _read_tiff(item)
            else:
                with Image.open(item) as image:
                    pixels = np.asarray(image)
                info = {}
            if pixels.shape != row["shape"] or str(pixels.dtype) != row["dtype"]:
                raise ValueError(f"Slice changed after inspection: expected shape {row['shape']}, "
                                 f"dtype {row['dtype']}; actual shape {pixels.shape}, dtype {pixels.dtype}")
            if index:
                issue = calibration_conflict(_slice_header_calibration(metadata), _slice_header_calibration(info))
                if issue:
                    raise ValueError(issue)
            axes = row["axes"].replace("S", "C")
            output[index] = pixels.transpose([axes.index(axis) for axis in report["axes"]])
            if index == 0:
                metadata = dict(info)
        except Exception as exc:
            errors.append(f"{row['name']}: cannot decode slice: {type(exc).__name__}: {exc}")
        finally:
            del pixels
        _check_open_cancel(cancel)
        if progress:progress(f"读取切片 {index+1} / {len(report['files'])}",index+1,len(report['files']))
    if errors:
        raise ValueError("Cannot import slice folder:\n" + "\n".join(errors))
    metadata["axes"] = "Z" + report["axes"]
    return output, metadata


def _read_imaris(path, *, cancel=None, progress=None):
    """Read resolution level 0 of standard Imaris HDF5 images, excluding padding."""
    import h5py

    with h5py.File(path, "r") as handle:
        root = handle.get("DataSet/ResolutionLevel 0")
        if root is None:
            root = handle.get("DataSet/Resolution Level 0")  # 兼容既有旧式文件。
        if root is None:
            raise ValueError("Unsupported Imaris layout: missing DataSet/ResolutionLevel 0")
        times = sorted((key for key in root if key.startswith("TimePoint ")), key=_natural_key)
        if not times:
            raise ValueError("Imaris image has no time points")
        from weiview.data_io.ims_time import read_ims_time
        time_info=handle.get('DataSetInfo/TimeInfo')
        time_metadata=read_ims_time(time_info.attrs if time_info is not None else {},len(times),decode=_text)
        channels = sorted((key for key in root[times[0]] if key.startswith("Channel ")), key=_natural_key)
        if not channels:
            raise ValueError("Imaris image has no channels")
        first = root[times[0]][channels[0]]
        image = handle.get("DataSetInfo/Image")
        attrs = image.attrs if image is not None else {}
        shape = tuple(int(_text(first.attrs.get(f"ImageSize{axis}", attrs.get(axis, size))))
                      for axis, size in zip("ZYX", first["Data"].shape))
        data = np.empty((len(times), len(channels), *shape), dtype=first["Data"].dtype)
        for t, time in enumerate(times):
            found = sorted((key for key in root[time] if key.startswith("Channel ")), key=_natural_key)
            if found != channels:
                raise ValueError("Imaris channels differ between time points")
            for c, channel in enumerate(channels):
                _check_open_cancel(cancel)
                group = root[time][channel]
                pixels = group["Data"]
                extent = tuple(int(_text(group.attrs.get(f"ImageSize{axis}", size)))
                               for axis, size in zip("ZYX", shape))
                if extent != shape or pixels.ndim != 3 or pixels.dtype != data.dtype or any(a < b for a, b in zip(pixels.shape, shape)):
                    raise ValueError("Imaris volumes have inconsistent shapes or dtypes")
                # Fill the final contiguous block, avoiding a second full ZYX
                # allocation while retaining the same padding selection/dtype.
                pixels.read_direct(data[t, c], source_sel=tuple(slice(0, size) for size in shape))
                if progress:progress('读取时间帧与通道',t*len(channels)+c+1,len(times)*len(channels))
        spacing = (1, 1, 1)
        unit = "px"
        if "Unit" in attrs and all(f"Ext{edge}{i}" in attrs for edge in ("Min", "Max") for i in range(3)):
            unit = _text(attrs["Unit"]) or "px"
            spacing = tuple((float(_text(attrs[f"ExtMax{i}"])) - float(_text(attrs[f"ExtMin{i}"]))) / size
                            for i, size in enumerate(shape[::-1]))
        names = []
        for channel in channels:
            info = handle.get(f"DataSetInfo/{channel}")
            names.append(_text(info.attrs.get("Name", "")) if info is not None else "")
        return data, {"axes": "TCZYX", "spacing": spacing, "unit": unit,
                      "channel_names": names if any(names) else [],**time_metadata}


def load_dataset(path, axes=None, spacing=None, *, series_index=0, cancel=None, progress=None) -> VolumeDataset:
    """Load TIFF/OME, image slice folders, NPY/NPZ or standard HDF5 Imaris.

    Explicit axes/XYZ spacing override file metadata. A spacing override retains
    the declared unit, or ``px`` when no unit is available. TIFF selects the
    requested image series (default 0), always at full resolution. RGB samples
    become channels, with C then S ordering. Other inputs have only series 0.
    """
    _check_open_cancel(cancel)
    path = Path(path).expanduser().resolve()
    metadata = {}
    is_tiff = not path.is_dir() and path.suffix.lower() in (".tif", ".tiff")
    if not is_tiff:
        _validate_series_index(series_index, 1)
    if path.is_dir():
        data, metadata = _read_slices(path,cancel=cancel,progress=progress)
    elif path.suffix.lower() in (".tif", ".tiff"):
        data, metadata = _read_tiff(path, series_index)
        if "sample_channel_names" in metadata:
            metadata["channel_names"] = metadata["sample_channel_names"]
    elif path.suffix.lower() == ".npy":
        data = np.load(path, mmap_mode="r", allow_pickle=False)
        sidecar = path.with_suffix(path.suffix + ".json")
        if sidecar.is_file():
            metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    elif path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if "data" not in archive:
                raise ValueError("NPZ must contain a 'data' array")
            data = archive["data"]
            for key in ("axes", "spacing", "unit", "channel_names", "name", "frame_times", "time_origin"):
                if key in archive:
                    metadata[key] = archive[key].tolist()
            if "spatial_provenance" in archive:
                metadata["spatial_provenance"] = json.loads(archive["spatial_provenance"].item())
    elif path.suffix.lower() == ".ims":
        data, metadata = _read_imaris(path,cancel=cancel,progress=progress)
    else:
        raise ValueError(f"Unsupported dataset format: {path.suffix or '(no extension)'}")
    _check_open_cancel(cancel)
    provenance = metadata.get('spatial_provenance', {})
    if spacing is None and 'calibration_axes' in metadata and set(metadata['calibration_axes']) != set('XYZ'):
        provenance = dict(provenance, calibrated_axes=metadata['calibration_axes'])
    return VolumeDataset(
        (_normalize_tiff if is_tiff else _normalize)(data, axes if axes is not None else metadata.get("axes")),
        spacing=spacing if spacing is not None else metadata.get("spacing", (1, 1, 1)),
        unit=metadata.get("unit", "px"), channel_names=metadata.get("channel_names", []),
        source=str(path), name=metadata.get("name") or path.stem,
        frame_times=metadata.get('frame_times'),time_origin=metadata.get('time_origin',''),
        spatial_provenance=provenance,
    )


def calibration_metadata(dataset):
    return dict(spacing_xyz=list(dataset.spacing), unit=dataset.unit,
                calibrated_axes=list(dataset.spatial_provenance.get('calibrated_axes','XYZ' if dataset.unit!='px' else '')))


def sampled_grid_conflict(reference, actual):
    """比较等尺寸数据的采样间距。单点轴没有体素间距。"""
    axes = [axis for axis, count in zip('XYZ', reversed(reference.shape[-3:])) if count > 1]
    expected, found = calibration_metadata(reference), calibration_metadata(actual)
    if all(grid['unit'] == 'px' and not grid['calibrated_axes'] for grid in (expected, found)):
        # 无物理标定的像素网格也可能有不同的索引步长。
        expected['calibrated_axes'] = found['calibrated_axes'] = axes
    return calibration_conflict(expected, found, axes=axes)


def roi_metadata(dataset, bounds):
    from weiview.scene.roi_box_core import validate_bounds, world_edges
    xyz = validate_bounds(bounds, dataset.shape[-3:])
    return dict(bounds_xyz_inclusive=xyz, shape_zyx=[high-low+1 for low,high in reversed(xyz)],
                voxel_center_origin_xyz=[low*step for (low,_),step in zip(xyz,dataset.spacing)],
                world_edges_xyz=world_edges(xyz,dataset.shape[-3:],dataset.spacing))


def crop_volume(dataset, bounds):
    from dataclasses import replace
    roi = roi_metadata(dataset, bounds)
    z, y, x = (slice(low, high+1) for low,high in reversed(roi['bounds_xyz_inclusive']))
    provenance = dict(dataset.spatial_provenance, roi=dict(roi, source=dataset.source,
                      input_shape_tczyx=dataset.shape, calibration=calibration_metadata(dataset)))
    return replace(dataset, data=dataset.data[:, :, z, y, x], name=f'{dataset.name} · ROI',
                   spatial_provenance=provenance)


def _metadata(dataset):
    from weiview.time.time_axis import validate_time_axis
    times,origin=validate_time_axis(dataset.frame_times,dataset.time_origin,dataset.n_frames)
    metadata={"axes": _AXES, "spacing": dataset.spacing, "unit": dataset.unit,
              "channel_names": dataset.channel_names, "name": dataset.name}
    if times is not None:metadata['frame_times']=times
    if origin:metadata['time_origin']=origin
    if dataset.spatial_provenance:metadata['spatial_provenance']=dataset.spatial_provenance
    return metadata


def ome_volume_metadata(dataset):
    if dataset.data.dtype.name not in ('int8','uint8','int16','uint16','int32','uint32','float32','float64'):
        raise ValueError(f'OME-TIFF cannot losslessly store {dataset.data.dtype}; use NPY or NPZ')
    metadata = {'axes': _AXES, 'Name': dataset.name}
    if dataset.spatial_provenance:
        metadata['Description']=json.dumps(dict(weiview_spatial=dataset.spatial_provenance), ensure_ascii=False)
    unit = {'um': 'µm', 'μm': 'µm', 'px': 'pixel'}.get(dataset.unit, dataset.unit)
    for axis, size in zip('XYZ', dataset.spacing):
        metadata[f'PhysicalSize{axis}'] = size
        metadata[f'PhysicalSize{axis}Unit'] = unit
    if dataset.channel_names:
        metadata['Channel'] = {'Name': dataset.channel_names}
    from weiview.data_io.ome_time import write_ome_time
    metadata.update(write_ome_time(dataset))
    return metadata


def save_dataset(path, dataset) -> None:
    """Save lossless OME-TIFF, NPZ, or NPY with a JSON calibration sidecar.

    OME-TIFF supports OME numeric pixel types; unsupported dtypes raise without
    silently casting. Use NPY/NPZ for other real numeric dtypes.
    """
    path = Path(path)
    extension = path.suffix.lower()
    metadata = _metadata(dataset)
    if extension == ".npz":
        if 'spatial_provenance' in metadata:
            metadata['spatial_provenance']=json.dumps(metadata['spatial_provenance'], ensure_ascii=False)
        with path.open("wb") as stream:
            np.savez_compressed(stream, data=dataset.data, **metadata)
    elif extension == ".npy":
        with path.open("wb") as stream:
            np.save(stream, dataset.data, allow_pickle=False)
        path.with_suffix(path.suffix + ".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    elif extension in (".tif", ".tiff"):
        tifffile.imwrite(path, dataset.data, ome=True, photometric="minisblack", metadata=ome_volume_metadata(dataset),
                         bigtiff=dataset.data.nbytes >= 2**32 - 2**25)
    else:
        raise ValueError(f"Unsupported export format: {extension or '(no extension)'}")


def save_project(path, dataset, state: dict) -> None:
    """Save a JSON project and adjacent NPZ snapshot of the current pixels."""
    path = Path(path)
    snapshot = path.with_suffix(path.suffix + ".npz")
    payload = {"version": 1, "source": str(dataset.source), "dataset": snapshot.name, "state": state}
    encoded = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    save_dataset(snapshot, dataset)
    path.write_text(encoded, encoding="utf-8")


def load_project(path, *, cancel=None) -> tuple[VolumeDataset, dict]:
    """Reopen a saved snapshot and UI/analysis state; never substitute stale source data."""
    _check_open_cancel(cancel)
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    dataset = load_dataset(path.parent / payload["dataset"], cancel=cancel)
    dataset.source = payload.get("source", dataset.source)
    return dataset, payload["state"]


def _finite_sample(volume, max_samples=_MAX_SAMPLES):
    if not isinstance(max_samples, (int, np.integer)) or max_samples <= 0:
        raise ValueError("max_samples must be a positive integer")
    data = np.asanyarray(volume)
    if data.dtype.kind not in "buif":
        raise ValueError("volume must contain real numeric values")
    step = max(1, (data.size + max_samples - 1) // max_samples)
    # A contiguous reshape is a view. Avoid flat's extra gathered sample copy;
    # retain bounded C-order gathering for strided/Fortran sources instead of
    # materializing their entire volume just to flatten it.
    sampled=np.asarray(data).reshape(-1)[::step] if data.flags.c_contiguous else data.flat[::step]
    values = np.asarray(sampled, dtype=np.float64)
    return values[np.isfinite(values)]


def _nonzero_range(lo, hi):
    if lo < hi:
        return float(lo), float(hi)
    delta = max(abs(float(lo)) * 0.01, 0.5)
    limit = np.finfo(np.float64).max
    return max(-limit, float(lo) - delta), min(limit, float(hi) + delta)


def sample_range(volume, max_samples=262144) -> tuple[float, float]:
    """Deterministic finite 1st/99.7th percentiles, with a nonzero fallback range."""
    values = _finite_sample(volume, max_samples)
    if not values.size:
        return 0.0, 1.0
    scale = max(float(np.max(np.abs(values))), 1.0)
    lo, hi = np.percentile(values / scale, (1, 99.7)) * scale
    return _nonzero_range(lo, hi)


def sample_channel_ranges(dataset, frame):
    """Sample every channel of one frame, without adopting the full dataset."""
    if (isinstance(frame, (bool, np.bool_)) or not isinstance(frame, (int, np.integer))
            or not 0 <= frame < dataset.n_frames):
        raise ValueError("frame must be an integer within the dataset")
    return [sample_range(dataset.volume(int(frame), c)) for c in range(dataset.n_channels)]


def histogram(volume, bins=128) -> tuple[np.ndarray, np.ndarray]:
    """Histogram of at most 262144 finite sampled voxels, spanning their full range."""
    if not isinstance(bins, (int, np.integer)) or bins <= 0:
        raise ValueError("bins must be a positive integer")
    values = _finite_sample(volume)
    lo, hi = _nonzero_range(values.min(), values.max()) if values.size else (0.0, 1.0)
    scale = max(abs(lo), abs(hi), 1.0)
    counts, edges = np.histogram(values / scale, bins=bins, range=(lo / scale, hi / scale))
    return counts, edges * scale
