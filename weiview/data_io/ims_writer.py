"""标准 HDF5 IMS level 0 体数据写入；输入 TCZYX，校准/原点 XYZ。

仅输出真实度量校准及有限 u8/u16/u32/f32 像素。细节及兼容边界见
docs/IMS_WRITER.md；本模块不依赖 Qt 或 Java。
"""
import math
import os
from pathlib import Path
import stat

import h5py
import numpy as np

__all__ = ["write_ims"]

_MICROMETERS = {"m": 1e6, "cm": 1e4, "mm": 1e3, "um": 1.,
                "µm": 1., "μm": 1., "nm": 1e-3, "pm": 1e-6}


def _attrs(group, **values):
    """IMS 参数是 UTF-8 字节组成的 H5T_C_S1 一维数组。"""
    for key, value in values.items():
        group.attrs[key] = np.frombuffer(str(value).encode("utf-8"), dtype="S1")


def _check(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("IMS 写入已取消")


def _blocks(shape, chunks):
    for z in range(0, shape[0], chunks[0]):
        for y in range(0, shape[1], chunks[1]):
            for x in range(0, shape[2], chunks[2]):
                yield tuple(slice(start, min(start + step, size))
                            for start, step, size in zip((z, y, x), chunks, shape))


def _geometry(dataset, origin_xyz):
    if dataset.unit not in _MICROMETERS:
        raise ValueError("IMS 单位必须为 m/cm/mm/um/µm/μm/nm/pm；像素或任意单位不能作为物理长度")
    scale = _MICROMETERS[dataset.unit]
    try:
        spacing = tuple(float(v) * scale for v in dataset.spacing)
        origin = tuple(float(v) * scale for v in origin_xyz)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("IMS 校准和原点必须是三个有限 XYZ 数值") from exc
    if len(origin) != 3 or not all(math.isfinite(v) for v in origin):
        raise ValueError("IMS 原点必须是三个有限 XYZ 数值")
    if len(spacing) != 3 or not all(math.isfinite(v) and v > 0 for v in spacing):
        raise ValueError("IMS 校准必须是三个有限正数，且可换算为 µm")
    minimum = tuple(o - s / 2 for o, s in zip(origin, spacing))
    maximum = tuple(o + (n - .5) * s for o, s, n in zip(origin, spacing, dataset.shape[2:][::-1]))
    if not all(math.isfinite(lo) and math.isfinite(hi) and hi > lo
               for lo, hi in zip(minimum, maximum)):
        raise ValueError("IMS 物理范围溢出或校准小于原点的浮点分辨率")
    if not all(math.isclose((hi - lo) / n, s)
               for lo, hi, n, s in zip(minimum, maximum, dataset.shape[2:][::-1], spacing)):
        raise ValueError("IMS 物理范围无法以足够精度表达输入校准")
    return minimum, maximum


def _headers(handle, dataset, minimum, maximum, ranges, time_metadata):
    _attrs(handle, ImarisDataSet="ImarisDataSet", FormatVersion="5.5.0",
           ImarisVersion="5.5.0", DataSetDirectoryName="DataSet",
           DataSetInfoDirectoryName="DataSetInfo", ThumbnailDirectoryName="Thumbnail",
           NumberOfDataSets=1)
    info = handle.create_group("DataSetInfo")
    # 写入者与格式版本分开，不冒充由 Imaris 应用程序创建。
    _attrs(info.create_group("ImarisDataSet"), Creator="Weiview", NumberOfImages=1)
    _attrs(info.create_group("Imaris"), ThumbnailMode="thumbnailNone")
    handle.create_group("Thumbnail")
    image = info.create_group("Image")
    _attrs(image, Name=dataset.name, Unit="µm", Noc=dataset.n_channels,
           NumberOfChannels=dataset.n_channels,
           X=dataset.shape[4], Y=dataset.shape[3], Z=dataset.shape[2])
    for i in range(3):
        _attrs(image, **{f"ExtMin{i}": format(minimum[i], ".17g"),
                         f"ExtMax{i}": format(maximum[i], ".17g")})
    _attrs(info.create_group("TimeInfo",track_order=True), FileTimePoints=dataset.n_frames,
           DataSetTimePoints=dataset.n_frames,**time_metadata)
    # 未知时间不伪造日期；完整秒值／原日期由明确命名的扩展保留。
    for c in range(dataset.n_channels):
        lo = min(ranges[t, c][0] for t in range(dataset.n_frames))
        hi = max(ranges[t, c][1] for t in range(dataset.n_frames))
        name = dataset.channel_names[c] if dataset.channel_names else f"通道 {c + 1}"
        _attrs(info.create_group(f"Channel {c}"), Name=name, ColorMode="BaseColor",
               Color="1 1 1", ColorOpacity="1", ColorRange=f"{lo} {hi}")


def write_ims(path, dataset, *, origin_xyz=(0., 0., 0.), cancel=None, progress=None) -> Path:
    """无损写入所有 T/C；输出单位恒为 µm，origin_xyz 使用输入单位。

    仅接受 uint8/uint16/uint32/float32；字节序规范为 little-endian。
    float32 中的 NaN/±Inf 在创建文件前拒绝。已有输出及源文件禁止覆盖。
    cancel() 为真时抛 InterruptedError；progress 接收含 stage/phase、
    completed/total/fraction 的 dict。错误时只删除仍属于本调用的部分文件。
    """
    from weiview.data_io.ims_time import write_ims_time
    time_metadata=write_ims_time(dataset)
    path = Path(path).expanduser().absolute()
    if dataset.source and path.resolve() == Path(dataset.source).expanduser().resolve():
        raise ValueError("IMS 输出不能覆盖源文件")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"IMS 输出已存在：{path}")
    data = dataset.data
    if data.ndim != 5 or any(n < 1 for n in data.shape):
        raise ValueError("IMS 数据必须为非空 TCZYX")
    dtype = data.dtype
    if (dtype.kind, dtype.itemsize) not in {("u", 1), ("u", 2), ("u", 4), ("f", 4)}:
        raise ValueError(f"IMS 不支持数据类型 {dtype}；仅接受 uint8/uint16/uint32/float32")
    minimum, maximum = _geometry(dataset, origin_xyz)
    for value in [dataset.name, *dataset.channel_names]:
        if "\0" in str(value):
            raise ValueError("IMS 名称不能包含 NUL 字符")
    shape = data.shape[2:]
    chunks = tuple(min(n, limit) for n, limit in zip(shape, (16, 128, 128)))
    count = math.prod((n + k - 1) // k for n, k in zip(shape, chunks))
    total = 2 * dataset.n_frames * dataset.n_channels * count
    completed = 0

    def advance(phase, t, c):
        nonlocal completed
        completed += 1
        if progress is not None:
            progress(dict(stage="ims", phase=phase, t=t, c=c, completed=completed,
                          total=total, fraction=completed / total))
        _check(cancel)

    # 第一遍：有界扫描，拒绝非有限 float，并取得各 T/C 的真实范围。
    ranges = {}
    for t in range(dataset.n_frames):
        for c in range(dataset.n_channels):
            lo, hi = None, None
            for slices in _blocks(shape, chunks):
                _check(cancel)
                block = data[t, c, *slices]
                if dtype.kind == "f" and not np.isfinite(block).all():
                    raise ValueError(f"IMS float32 必须全部有限；T={t} C={c} 中含 NaN 或无穷值")
                a, b = block.min().item(), block.max().item()
                lo = a if lo is None else min(lo, a)
                hi = b if hi is None else max(hi, b)
                advance("scan", t, c)
            ranges[t, c] = lo, hi
    _check(cancel)
    # exclusive create 在清理 try 之外：拒绝重试/创建竞争绝不能删掉他人的文件。
    stream = path.open("x+b")
    identity = os.fstat(stream.fileno())
    try:
        with stream:
            with h5py.File(stream, "w") as handle:
                _headers(handle, dataset, minimum, maximum, ranges, time_metadata)
                root = handle.create_group("DataSet/ResolutionLevel 0")
                # BF8.5 缓存按完整 Z chunk 请求，补齐末块；ImageSize* 仍是真实尺寸。
                storage_shape = (((shape[0] + chunks[0] - 1) // chunks[0]) * chunks[0], *shape[1:])
                for t in range(dataset.n_frames):
                    time = root.create_group(f"TimePoint {t}")
                    for c in range(dataset.n_channels):
                        _check(cancel)
                        group = time.create_group(f"Channel {c}")
                        lo, hi = ranges[t, c]
                        _attrs(group, ImageSizeX=shape[2], ImageSizeY=shape[1], ImageSizeZ=shape[0],
                               HistogramMin=lo, HistogramMax=hi)
                        target = group.create_dataset("Data", shape=storage_shape,
                            dtype=dtype.newbyteorder("<"), chunks=chunks, compression="gzip",
                            compression_opts=3, shuffle=True, fillvalue=0)
                        hist = np.zeros(256, dtype="<u8")
                        for slices in _blocks(shape, chunks):
                            _check(cancel)
                            block = np.asarray(data[t, c, *slices], dtype=dtype.newbyteorder("<"))
                            target[slices] = block
                            if lo == hi:
                                hist[0] += block.size
                            else:
                                # float64 统计避免有限 float32 极值相减溢出，不改变输出像素。
                                values = block.astype(np.float64) if dtype.kind == "f" else block
                                counts, _ = np.histogram(values, bins=256, range=(lo, hi))
                                hist += counts.astype("<u8")
                            advance("write", t, c)
                        group.create_dataset("Histogram", data=hist, dtype="<u8")
                _check(cancel)
    except BaseException as exc:
        # with 已关闭 HDF5 与 OS 句柄；只移除 inode 仍相同的本调用新建文件。
        try:
            current = path.stat(follow_symlinks=False)
            if stat.S_ISREG(current.st_mode) and os.path.samestat(identity, current):
                path.unlink()
        except FileNotFoundError:
            pass
        except OSError as cleanup_error:
            exc.add_note(f"IMS 部分文件未能清理：{path}；{cleanup_error}")
        raise
    return path
