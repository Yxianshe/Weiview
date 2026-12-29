"""Qt-free Arena discovery and real, bounded single-plane previews.

Pixel loaders intentionally do not call load_dataset: that API materializes
compressed volumes. See docs/ARENA_INDEX.md for supported streaming layouts.
"""

import io
import json
import math
import os
from pathlib import Path
import struct
import zipfile

import numpy as np
import tifffile

from weiview.data_io.data import _natural_key, _ome_metadata, _text


_EXTENSIONS = {".tif", ".tiff", ".npy", ".npz", ".ims", ".weiview"}
_JSON_BYTES = 4 * 1024 * 1024
_NPZ_METADATA_BYTES = 65536


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("Arena IO cancelled")


def _paths(values):
    return [values] if isinstance(values, (str, os.PathLike)) else values


def _identity(path):
    return os.path.normcase(str(path.resolve()))


def _json(path):
    with path.open("rb") as stream:
        data = stream.read(_JSON_BYTES + 1)
    if len(data) > _JSON_BYTES:
        raise ValueError(f"JSON metadata exceeds {_JSON_BYTES} bytes: {path}")
    payload = json.loads(data.decode("utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return payload


def scan_library(roots, *, recursive=False, exclude=(), cancel=None):
    """List supported files without decoding pixels; report scan errors honestly.

    The first root visiting a file owns its root/relative fields. Cancellation
    raises InterruptedError, so callers cannot mistake a partial scan for success.
    """
    report = {"files": [], "errors": []}
    excluded = [Path(p).expanduser().resolve() for p in _paths(exclude)]
    visited, files, companions = set(), {}, set()

    def error(path, exc):
        report["errors"].append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})

    def blocked(path):
        if any(path == p or p in path.parents for p in excluded):
            return True
        # Check ancestors as well, so explicitly adding a nested output root
        # cannot accidentally re-index a previously generated batch run.
        for parent in (path, *path.parents):
            _check_cancel(cancel)
            if parent.name.casefold() in ("output", "outputs"):
                return True
            try:
                (parent / "batch_manifest.json").stat()
                return True
            except FileNotFoundError:
                pass
        return False

    def visit(directory, root):
        _check_cancel(cancel)
        key = _identity(directory)
        if key in visited:
            return
        try:
            if blocked(directory):
                return
            visited.add(key)
            with os.scandir(directory) as entries:
                collected = []
                for entry in entries:
                    _check_cancel(cancel)
                    collected.append(entry)
            entries = sorted(collected, key=lambda entry: _natural_key(entry.name))
            for entry in entries:
                _check_cancel(cancel)
                path = Path(entry.path)
                try:
                    if entry.is_symlink() or path.is_junction():
                        if path.is_dir():
                            continue
                    if entry.is_dir(follow_symlinks=False):
                        if recursive:
                            visit(path, root)
                        continue
                    if path.suffix.lower() not in _EXTENSIONS:
                        continue
                    if any(path == p or p in path.parents for p in excluded):
                        continue
                    stat = entry.stat()
                    if not entry.is_file():
                        continue
                    canonical = path.resolve()
                    # Already canonical: a second filesystem resolution adds
                    # metadata IO for every file without changing its identity.
                    key = os.path.normcase(str(canonical))
                    if key not in files:
                        files[key] = dict(path=str(canonical), name=path.name,
                                          relative=str(path.relative_to(root)), root=str(root),
                                          suffix=path.suffix.lower(), size=stat.st_size,
                                          mtime_ns=stat.st_mtime_ns,
                                          kind="project" if path.suffix.lower() == ".weiview" else "dataset")
                except InterruptedError:
                    raise
                except Exception as exc:
                    error(path, exc)
        except InterruptedError:
            raise
        except Exception as exc:
            error(directory, exc)

    _check_cancel(cancel)
    for value in _paths(roots):
        _check_cancel(cancel)
        path = Path(value).expanduser().resolve()
        visit(path, path)
    # Collect every project reference before filtering; ordering and overlapping
    # root traversal must not expose a companion as a separate input.
    for row in files.values():
        _check_cancel(cancel)
        if row["kind"] != "project":
            continue
        path = Path(row["path"])
        companions.update((_identity(path.with_suffix(".weiview.npz")),
                           _identity(path.with_suffix(".objects.npz"))))
        try:
            payload = _json(path)
            references = [payload["dataset"]]
            if payload.get("state", {}).get("objects_file"):
                references.append(payload["state"]["objects_file"])
            for reference in references:
                companions.add(_identity(path.parent / reference))
        except InterruptedError:
            raise
        except Exception as exc:
            error(path, exc)
    _check_cancel(cancel)
    report["files"] = sorted((r for key, r in files.items() if key not in companions),
                             key=lambda r: _natural_key(r["path"]))
    report["errors"].sort(key=lambda r: _natural_key(r["path"]))
    return report


def _axes(shape, dtype, axes=None):
    if not shape or any(n <= 0 for n in shape) or np.dtype(dtype).kind not in "buif":
        raise ValueError("Preview requires nonempty real numeric pixels (no object dtype)")
    if axes is None:
        axes = {2: "YX", 3: "ZYX"}.get(len(shape))
        if axes is None:
            raise ValueError("Explicit axes are required for raw 4D/5D arrays")
    axes = str(axes).upper()
    if axes in ("QYX", "IYX"):
        axes = "ZYX"
    if (len(axes) != len(shape) or len(set(axes)) != len(axes)
            or any(a not in "TCZYX" for a in axes) or not {"X", "Y"}.issubset(axes)):
        raise ValueError(f"Unsupported axes {axes!r} for shape {shape}; use a subset of TCZYX")
    return axes


def _bound(nbytes, limit, what="XY plane"):
    if nbytes > limit:
        raise ValueError(f"{what} needs {nbytes} bytes; max_plane_bytes limit is {limit}")


def _plane_bytes(shape, dtype, axes, limit):
    _bound(shape[axes.index("Y")] * shape[axes.index("X")] * np.dtype(dtype).itemsize, limit)


def _selection(axes, z=0):
    # These values are shown in the library tooltip. Match the slice sliders.
    selected = ", ".join(f"{a}={z + 1 if a == 'Z' else 1}" for a in "TCZ" if a in axes)
    layer = "中间层" if z else "首层"
    return f"XY 预览（{selected or '2D'}） · {layer} · 百分位灰度"


def _npy(path, limit, cancel, middle):
    _check_cancel(cancel)
    with path.open("rb") as stream:
        shape, _, dtype = _npy_header(stream, cancel)
    sidecar = path.with_suffix(path.suffix + ".json")
    try:
        metadata = _json(sidecar)
    except FileNotFoundError:
        metadata = {}
    axes = _axes(shape, dtype, metadata.get("axes"))
    _plane_bytes(shape, dtype, axes, limit)
    _check_cancel(cancel)
    data = np.load(path, mmap_mode="r", allow_pickle=False, max_header_size=16384)
    z = shape[axes.index("Z")] // 2 if middle and "Z" in axes else 0
    plane = data[tuple(slice(None) if a in "YX" else z if a=="Z" else 0 for a in axes)]
    if "".join(a for a in axes if a in "YX") == "XY":
        plane = plane.T
    return plane, list(data.shape), str(data.dtype), metadata.get("unit", "px"), axes, _selection(axes,z)


def _npy_header(stream, cancel):
    version = np.lib.format.read_magic(stream)
    readers = {(1, 0): ("<H", np.lib.format.read_array_header_1_0),
               (2, 0): ("<I", np.lib.format.read_array_header_2_0)}
    if version not in readers:
        raise ValueError(f"Unsupported streaming NPY header version {version}")
    encoding, reader = readers[version]
    length = _read_exact(stream, struct.calcsize(encoding), cancel)
    size = struct.unpack(encoding, length)[0]
    _bound(size, 16384, "NPY header")
    # NumPy checks max_header_size only AFTER reading the header. Give its
    # parser an already bounded in-memory header, never the original ZIP.
    header = io.BytesIO(length + _read_exact(stream, size, cancel))
    return reader(header, max_header_size=16384)


def _read_exact(stream, size, cancel):
    data = bytearray(size)
    position = 0
    while position < size:
        _check_cancel(cancel)
        piece = stream.read(min(size - position, 262144))
        if not piece:
            raise ValueError("Truncated NPZ first plane")
        data[position:position + len(piece)] = piece
        position += len(piece)
    return data


def _npz_scalar(archive, name, cancel):
    _check_cancel(cancel)
    try:
        info = archive.getinfo(name + ".npy")
    except KeyError:
        return None
    _bound(info.file_size, _NPZ_METADATA_BYTES, f"NPZ {name} metadata")
    with archive.open(info) as stream:
        shape, _, dtype = _npy_header(stream, cancel)
        if shape != () or dtype.kind not in "US":
            raise ValueError(f"NPZ {name} metadata must be a scalar string")
        _bound(dtype.itemsize, _NPZ_METADATA_BYTES, f"NPZ {name} scalar metadata")
        if dtype.itemsize > info.file_size - stream.tell():
            raise ValueError(f"Truncated NPZ {name} metadata size")
        value = np.frombuffer(_read_exact(stream, dtype.itemsize, cancel), dtype=dtype, count=1).reshape(())
    return _text(value)


def _npz(path, limit, cancel, middle):
    _check_cancel(cancel)
    with zipfile.ZipFile(path) as archive:
        axes = _npz_scalar(archive, "axes", cancel)
        unit = _npz_scalar(archive, "unit", cancel)
        try:
            info = archive.getinfo("data.npy")
        except KeyError:
            raise ValueError("NPZ must contain a 'data' array") from None
        with archive.open(info) as stream:
            _check_cancel(cancel)
            shape, fortran, dtype = _npy_header(stream, cancel)
            axes = _axes(shape, dtype, axes)
            _plane_bytes(shape, dtype, axes, limit)
            if math.prod(shape) * dtype.itemsize > info.file_size - stream.tell():
                raise ValueError("Truncated NPZ data.npy: declared array exceeds member size")
            xy = axes[:2] if fortran else axes[-2:]
            if set(xy) != {"Y", "X"}:
                raise ValueError("NPZ XY plane is not contiguous in its C/Fortran stream; full-volume decompression forbidden")
            sizes = shape[:2] if fortran else shape[-2:]
            buffer = _read_exact(stream, math.prod(sizes) * dtype.itemsize, cancel)
            plane = np.frombuffer(buffer, dtype=dtype).reshape(sizes, order="F" if fortran else "C")
            if xy == "XY":
                plane = plane.T
    return plane, list(shape), str(dtype), unit if unit is not None else "px", axes, _selection(axes) + " · NPZ 流式读取"


def _tiff(path, limit, cancel, middle):
    _check_cancel(cancel)
    with tifffile.TiffFile(path) as handle:
        series = handle.series[0]
        axes = _axes(series.shape, series.dtype, series.axes)
        z = series.shape[axes.index("Z")] // 2 if middle and "Z" in axes else 0
        # Series page order follows all leading dimensions, including C in ZCYX.
        page_number = z * math.prod(series.shape[axes.index("Z")+1:-2]) if z else 0
        page = series.pages[page_number]
        if page is None:
            raise ValueError("TIFF preview page is missing")
        if len(page.shape) != 2 or page.axes not in ("YX", "XY"):
            raise ValueError("TIFF preview requires a single scalar 2D page; volume pages and RGB sample axes unsupported")
        if set(axes[-2:]) != {"Y", "X"} or tuple(series.shape[-2:]) != tuple(page.shape):
            raise ValueError("TIFF XY axes span multiple pages; a bounded single-page XY preview is unsupported")
        _plane_bytes(series.shape, series.dtype, axes, limit)
        _bound(math.prod(page.shape) * page.dtype.itemsize, limit, "TIFF decoded page")
        # tifffile can return a TiffFrame sharing layout but not offsets with its keyframe.
        layout = page.keyframe
        if layout.is_tiled:
            segment = layout.tilewidth * layout.tilelength * layout.tiledepth * layout.samplesperpixel * page.dtype.itemsize
        else:
            segment = min(layout.rowsperstrip, layout.imagelength) * layout.imagewidth * layout.samplesperpixel * page.dtype.itemsize
        _bound(segment, limit, "TIFF decoded tile/strip")
        _bound(sum(page.databytecounts), limit, "TIFF encoded page segments")
        file_size = path.stat().st_size
        if any(offset + count > file_size for offset, count in zip(page.dataoffsets, page.databytecounts)):
            raise ValueError("Truncated TIFF page segments")
        unit = "px"
        if handle.ome_metadata:
            unit = _ome_metadata(handle.ome_metadata).get("unit", "px")
        elif handle.imagej_metadata:
            unit = handle.imagej_metadata.get("unit", "px") or "px"
        _check_cancel(cancel)
        plane = page.asarray(maxworkers=1)
        if axes[-2:] == "XY":
            plane = plane.T
        _check_cancel(cancel)
        return plane, list(series.shape), str(series.dtype), unit, axes, _selection(axes, z) + f" · TIFF 第 {page_number+1} 页"


def _ims_extent(group, fallback):
    pixels = group["Data"]
    if pixels.ndim != 3:
        raise ValueError("Imaris Data must be a 3D ZYX dataset")
    shape = tuple(int(_text(group.attrs.get(f"ImageSize{axis}", fallback.get(axis, size))))
                  for axis, size in zip("ZYX", pixels.shape))
    if any(n <= 0 or n > storage for n, storage in zip(shape, pixels.shape)):
        raise ValueError("Imaris image extent exceeds stored pixels")
    return shape


def _ims(path, limit, cancel, middle):
    import h5py

    _check_cancel(cancel)
    with h5py.File(path, "r", rdcc_nbytes=0) as handle:
        root = handle.get("DataSet/ResolutionLevel 0")
        if root is None:root = handle.get("DataSet/Resolution Level 0")
        if root is None:
            raise ValueError("Unsupported Imaris layout: missing DataSet/ResolutionLevel 0")
        times = sorted((n for n in root if n.startswith("TimePoint ")), key=_natural_key)
        if not times:
            raise ValueError("Imaris image has no time points")
        channels = sorted((n for n in root[times[0]] if n.startswith("Channel ")), key=_natural_key)
        if not channels:
            raise ValueError("Imaris image has no channels")
        first = root[times[0]][channels[0]]
        image = handle.get("DataSetInfo/Image")
        attrs = image.attrs if image is not None else {}
        source_shape = [len(times), len(channels), *_ims_extent(first, attrs)]
        _axes(source_shape, first["Data"].dtype, "TCZYX")
        unit = (_text(attrs["Unit"]) or "px") if ("Unit" in attrs and all(
            f"Ext{edge}{i}" in attrs for edge in ("Min", "Max") for i in range(3))) else "px"
        levels = sorted((n for n in handle["DataSet"] if n.startswith(("ResolutionLevel ","Resolution Level "))),
                        key=lambda n: (int(n.rsplit(' ',1)[1]),n.startswith('ResolutionLevel ')), reverse=True)
        failures = []
        for level in levels:
            _check_cancel(cancel)
            group = handle.get(f"DataSet/{level}/{times[0]}/{channels[0]}")
            if group is None or "Data" not in group:
                continue
            pixels = group["Data"]
            shape = _ims_extent(group, attrs if level in ("ResolutionLevel 0","Resolution Level 0") else {})
            _axes(shape, pixels.dtype, "ZYX")
            if pixels.dtype != first["Data"].dtype:
                raise ValueError("Imaris resolution levels have inconsistent dtypes")
            try:
                _plane_bytes(shape, pixels.dtype, "ZYX", limit)
                if pixels.chunks:
                    _bound(math.prod(pixels.chunks) * pixels.dtype.itemsize, limit, "Imaris decoded chunk")
            except ValueError as exc:
                failures.append(str(exc))
                continue
            _check_cancel(cancel)
            z = shape[0] // 2 if middle else 0
            plane = pixels[z, :shape[1], :shape[2]]
            _check_cancel(cancel)
            return plane, source_shape, str(pixels.dtype), unit, "TCZYX", _selection("TCZYX", z) + f" · IMS {level}"
        raise ValueError("No bounded Imaris 2D preview: " + "; ".join(failures or ["missing resolution data"]))


def _rgb(plane, max_edge, cancel):
    _check_cancel(cancel)
    height, width = plane.shape
    scale = min(1.0, max_edge / max(height, width))
    out_h, out_w = max(1, round(height * scale)), max(1, round(width * scale))
    y = np.linspace(0, height - 1, out_h, dtype=np.intp)
    x = np.linspace(0, width - 1, out_w, dtype=np.intp)
    values = np.asarray(plane[np.ix_(y, x)], dtype=np.float64)
    finite = np.isfinite(values)
    gray = np.zeros(values.shape, dtype=np.uint8)
    if finite.any():
        sample = values[finite]
        # Normalize before subtraction to avoid overflow at extreme float values.
        magnitude = max(float(np.max(np.abs(sample))), 1.0)
        sample = sample / magnitude
        lo, hi = np.percentile(sample, (1, 99.7))
        if hi == lo:
            # Sparse signals can occupy less than a percentile of the field.
            lo, hi = sample.min(), sample.max()
        if hi > lo:
            gray[finite] = (np.clip((values[finite] / magnitude - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
        elif hi != 0:
            gray[finite] = 127
    _check_cancel(cancel)
    return np.repeat(gray[..., None], 3, axis=2)


def thumbnail(path, *, max_edge=192, max_plane_bytes=67108864, cancel=None, middle=False):
    """Read one XY plane, preflighting decoded page/chunk bytes.

    Middle selects Z//2 at the first channel/time for random-access readers.
    NPZ always streams just its first plane so it need not inflate the volume.
    No full-volume fallback, projections, Qt, disk thumbnails or object loading.
    Returned shape describes the source, preview describes the selected plane.
    """
    for name, value in (("max_edge", max_edge), ("max_plane_bytes", max_plane_bytes)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    _check_cancel(cancel)
    path = Path(path).expanduser().resolve()
    project = None
    if path.suffix.lower() == ".weiview":
        project = path
        path = (path.parent / _json(path)["dataset"]).resolve()
    reader = {".npy": _npy, ".npz": _npz, ".tif": _tiff, ".tiff": _tiff, ".ims": _ims}.get(path.suffix.lower())
    if reader is None:
        raise ValueError(f"Unsupported preview dataset format: {path.suffix}")
    plane, shape, dtype, unit, axes, preview = reader(path, max_plane_bytes, cancel, middle)
    rgb = _rgb(plane, int(max_edge), cancel)
    description = f"{path.name} | shape={shape} | {dtype} | {unit} | {preview}"
    if project is not None:
        description = f"{project.name} -> {description}"
    return dict(rgb=rgb, description=description, shape=shape, axes=axes, dtype=dtype, unit=unit, preview=preview)
