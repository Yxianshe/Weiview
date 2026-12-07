"""无 Qt 的格式检查、序列加载及独立转换任务。

后端显式选择；可选 Java/IMS 模块在实际使用时才导入。每次转换保留独立
manifest，失败或取消通过返回记录报告，inspect/load 则抛出原始错误。
"""
from datetime import datetime, timezone
import json
from numbers import Integral
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np


READER_FORMATS = {
    '.tif': 'TIFF / OME-TIFF', '.tiff': 'TIFF / OME-TIFF', '.ims': 'Imaris IMS',
    '.npy': 'NumPy NPY', '.npz': 'NumPy NPZ', '.czi': 'Zeiss CZI',
    '.nd2': 'Nikon ND2', '.lif': 'Leica LIF', '.lsm': 'Zeiss LSM',
    '.oib': 'Olympus OIB', '.oif': 'Olympus OIF', '.vsi': 'Olympus VSI',
    '.ndpi': 'Hamamatsu NDPI', '.zvi': 'Zeiss ZVI',
}
NATIVE = frozenset(('.tif', '.tiff', '.npy', '.npz', '.ims'))


def available_readers(path):
    """Supported routing choices; does not inspect a file or initialize Java."""
    extension = Path(path).suffix.lower()
    if extension in ('.tif', '.tiff', '.ims'):
        return ('native', 'bioformats')
    return ('native',) if extension in NATIVE else ('bioformats',)


def backend_for(path, preferences=None):
    """Resolve an auto request; absent/unsupported preferences keep old defaults."""
    available = available_readers(path)
    preferred = (preferences or {}).get(Path(path).suffix.lower())
    return preferred if preferred in available else available[0]


class ConversionCancelled(InterruptedError):
    """用户取消检查、加载或转换。"""


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise ConversionCancelled("已取消格式转换")


def _options(backend, backend_options):
    if backend not in ("native", "bioformats"):
        raise ValueError("backend 仅接受 native 或 bioformats")
    options = dict(backend_options or {})
    unknown = options.keys() - {"java_path", "jar_path"}
    if unknown:
        raise ValueError("backend_options 仅接受 java_path、jar_path；未知项：" + ", ".join(sorted(unknown)))
    for key, value in options.items():
        if value is not None:
            options[key] = os.fspath(value)
            if not isinstance(options[key], str):
                raise ValueError(f"{key} 必须是字符串路径")
    return options


def _series_index(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError("series_index 必须为非负整数")
    return int(value)


def _progress(callback):
    """将后端事件 dict / 数值进度统一为 (done,total,message)。"""
    if callback is None:
        return None

    def report(done, total=1, message=""):
        if isinstance(done, dict):
            event = done
            stage = event.get("stage", "")
            done = event.get("done", event.get("completed", int(stage.endswith("complete"))))
            total = event.get("total", 1)
            message = event.get("message") or {
                "bioformats_started": "Bio-Formats 开始转换",
                "bioformats_complete": "Bio-Formats 转换完成",
            }.get(stage, stage or "转换进度")
            if stage == "ims" and not event.get("message"):
                message = "IMS 写入" if event.get("phase") == "write" else "IMS 扫描"
        elif isinstance(total, str):
            total, message = 1, total
        callback(done, total, message)

    return report


def _close_mmap(dataset):
    """关闭本函数拥有的数据集映射，包括 reshape/transpose 的 base 链。"""
    node = dataset.data
    while node is not None:
        mapping = getattr(node, "_mmap", None)
        if mapping is not None:
            mapping.close()
            return
        node = getattr(node, "base", None)


def inspect_input(path, workdir, *, backend="native", backend_options=None, cancel=None):
    """返回可序列化的序列元数据列表；默认仅检查原生格式，不自动回退。"""
    options = _options(backend, backend_options)
    _check_cancel(cancel)
    path = Path(path).expanduser().resolve()
    try:
        if backend == "native":
            from weiview.data_io.format_catalog import inspect_native
            rows = inspect_native(path)
        else:
            from weiview.data_io.bioformats_backend import inspect_bioformats
            workdir = Path(workdir).expanduser().resolve()
            workdir.mkdir(parents=True, exist_ok=True)
            rows = inspect_bioformats(path, workdir, cancel=cancel, **options)
        _check_cancel(cancel)
        return rows
    except InterruptedError as exc:
        raise ConversionCancelled(str(exc)) from exc


def load_input(path, series_index, workdir, *, backend="native", backend_options=None,
               cancel=None, progress=None):
    """加载指定序列。Bio-Formats 结果只物化一次，返回后不依赖临时 TIFF。"""
    options = _options(backend, backend_options)
    series_index = _series_index(series_index)
    _check_cancel(cancel)
    path = Path(path).expanduser().resolve()
    rows = inspect_input(path, workdir, backend=backend, backend_options=options, cancel=cancel)
    selected = _select_series(rows, series_index)
    return _load_selected(path, series_index, selected, workdir, backend=backend, options=options,
                          cancel=cancel, progress=progress)


def _select_series(rows, series_index):
    selected = next((row for row in rows if row["index"] == series_index), None)
    if selected is None:
        raise ValueError(f"输入不存在序列 {series_index}")
    return selected


def _verify_pixels(dataset, selected):
    if list(dataset.shape) != list(selected["shape_tczyx"]):
        raise ValueError(f"加载像素形状 {dataset.shape} 与检查到的序列 {selected['shape_tczyx']} 不一致")
    if dataset.data.dtype != np.dtype(selected["dtype"]):
        raise ValueError(f"加载像素 dtype {dataset.data.dtype} 与检查到的 {selected['dtype']} 不一致")


def _load_selected(path, series_index, selected, workdir, *, backend, options, cancel, progress, detach_bioformats=True):
    from weiview.data_io.data import VolumeDataset, load_dataset

    dataset = None
    try:
        if backend == "native":
            callbacks={} if cancel is None and progress is None else dict(cancel=cancel,
                progress=lambda message,done,total:progress(done,total,message) if progress else None)
            dataset = load_dataset(path, series_index=series_index,**callbacks)
            _verify_pixels(dataset, selected)
            dataset = VolumeDataset(dataset.data, spacing=selected["spacing"], unit=selected["unit"],
                                    channel_names=selected["channel_names"], name=selected["name"], source=str(path),
                                    frame_times=dataset.frame_times,time_origin=dataset.time_origin,
                                    spatial_provenance=dataset.spatial_provenance)
        else:
            from weiview.data_io.bioformats_backend import convert_bioformats
            scratch = Path(workdir).expanduser().resolve() / f"bioformats-{uuid4().hex}"
            scratch.mkdir(parents=True, exist_ok=False)
            converted = convert_bioformats(path, series_index, scratch / "converted.ome.tif", scratch,
                                           cancel=cancel, progress=_progress(progress), **options)
            _check_cancel(cancel)
            temporary = load_dataset(converted)
            try:
                _check_cancel(cancel)
                _verify_pixels(temporary, selected)
                pixels=np.array(temporary.data,copy=True,subok=False) if detach_bioformats else temporary.data
                dataset = VolumeDataset(pixels,
                                        spacing=selected["spacing"], unit=selected["unit"],
                                        channel_names=selected["channel_names"], name=selected["name"],
                                        source=str(path),frame_times=temporary.frame_times,time_origin=temporary.time_origin,
                                        spatial_provenance=temporary.spatial_provenance)
            finally:
                # Public opening detaches; conversion transfers this internal
                # backing to its writer and closes it in convert_file.finally.
                if detach_bioformats or dataset is None:_close_mmap(temporary)
        _check_cancel(cancel)
        return dataset
    except BaseException as exc:
        if dataset is not None:
            _close_mmap(dataset)
        if isinstance(exc, InterruptedError):
            raise ConversionCancelled(str(exc)) from exc
        raise


def _stamp(path):
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _verify_inputs(inputs):
    for original in inputs:
        try:
            current = _stamp(Path(original["path"]))
        except OSError as exc:
            raise ValueError(f"转换期间输入发生变化或不可访问：{original['path']}") from exc
        if current != original:
            raise ValueError(f"转换期间输入发生变化：{original['path']}（大小或修改时间不同）")


def _add_inputs(inputs, paths):
    known = {row["path"] for row in inputs}
    for path in paths:
        path = Path(path).expanduser().resolve()
        if str(path) not in known:
            inputs.append(_stamp(path))
            known.add(str(path))


def _initial_inputs(path):
    inputs = [_stamp(path)]
    if path.suffix.lower() == ".npy":
        sidecar = path.with_suffix(path.suffix + ".json")
        if sidecar.exists():
            _add_inputs(inputs, [sidecar])
    return inputs


def _metadata(dataset):
    return {"axes": "TCZYX", "shape_tczyx": list(dataset.shape), "dtype": str(dataset.data.dtype),
            "spacing": list(dataset.spacing), "unit": dataset.unit,
            "channel_names": list(dataset.channel_names), "name": dataset.name, "source": dataset.source,
            "frame_times": dataset.frame_times, "time_origin": dataset.time_origin,
            "spatial_provenance": dataset.spatial_provenance}


def _json_default(value):
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"无法写入转换清单：{type(value).__name__}")


def _write_manifest(record, *, destination=None, exclusive=False):
    target = destination if destination is not None else Path(record['manifest_path'])
    encoded = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False, default=_json_default)
    with target.open('x' if exclusive else 'w', encoding='utf-8') as stream:
        stream.write(encoded)


def _choose_flat_output(root, path, index, extension, record):
    series_suffix = f'-series-{index+1}' if index else ''
    number = 0
    while True:
        suffix = series_suffix + ('' if number == 0 else '-converted' + (f'-{number}' if number > 1 else ''))
        # Leave room for the longest companion name within a Windows filename component.
        tail = suffix + extension + '.conversion.json'
        units = 255 - len(tail.encode('utf-16-le')) // 2
        stem = path.stem.encode('utf-16-le')[:2*units].decode('utf-16-le', errors='ignore')
        output = root / (stem + suffix + extension)
        number += 1
        if any(os.path.lexists(str(output) + extra) for extra in ('', '.json', '.conversion.json')):
            continue
        record['manifest_path'] = str(output) + '.conversion.json'
        try:
            _write_manifest(record, exclusive=True)
        except FileExistsError:
            continue  # A second conversion chose this name first.
        return output


def _publish_conversion(staged, output, record):
    manifest = staged.parent / 'completed.json'
    _write_manifest(record, destination=manifest)
    files = [(staged, output)]
    if output.suffix.lower() == '.npy':
        files.insert(0, (staged.with_suffix('.npy.json'), output.with_suffix('.npy.json')))
    published = []
    try:
        for source, target in files:
            if os.name == 'nt':
                source.rename(target)  # Windows rename refuses an existing destination.
            else:
                os.link(source, target)
            published.append(target)
        manifest.replace(record['manifest_path'])  # Replace this conversion's own record.
    except OSError as error:
        pending = []
        for target in reversed(published):
            try:
                target.unlink(missing_ok=True)
            except OSError:
                pending.append(str(target))
        if pending:
            raise OSError(f'输出发布失败：{error}。需要清理：' + '、'.join(pending)) from error
        raise


def convert_file(path, series_index, output_root, workdir, *, output_format="ome-tiff", backend="native",
                 backend_options=None, cancel=None, progress=None, output_layout="run-directory"):
    """独立转换，返回 ok/failed/cancelled 记录，只有成功记录带输出路径。

    失败和取消保留转换记录。体数据及其校准文件在写完并校验后发布。
    """
    path = Path(path).expanduser().resolve()
    extensions = {"ome-tiff": ".ome.tif", "npy": ".npy", "npz": ".npz", "ims": ".ims"}
    root = Path(output_root).expanduser().resolve()
    if output_layout == "flat":
        index = _series_index(series_index)
        if output_format not in extensions:
            raise ValueError("output_format 仅接受 ome-tiff、npy、npz 或 ims")
        run_dir = root
        run_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = None
    elif output_layout == "run-directory":
        run_dir = root / (f"conversion-{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}-{uuid4().hex}")
        run_dir.mkdir(parents=True, exist_ok=False)
        manifest_path = run_dir / "manifest.json"
    else:
        raise ValueError("output_layout 仅接受 run-directory 或 flat")
    record = {"status": "running", "output_path": None, "run_dir": str(run_dir),
              "manifest_path": str(manifest_path) if manifest_path else None, "source_path": str(path), "input_path": str(path),
              "series_index": None, "series": None, "backend": str(backend),
              "backend_options": {}, "output_format": str(output_format),
              "inputs": [], "dataset_meta": None, "warnings": [], "error": "", "error_type": "",
              "created_at": datetime.now(timezone.utc).isoformat()}
    dataset = None
    manifest_owned = False
    report = _progress(progress)
    try:
        if output_layout == 'flat':
            output = _choose_flat_output(run_dir, path, index, extensions[output_format], record)
        else:
            _write_manifest(record, exclusive=True)
            output = None
        manifest_owned = True
        options = _options(backend, backend_options)
        record["backend_options"] = options
        record["series_index"] = _series_index(series_index)
        if output_format not in extensions:
            raise ValueError("output_format 仅接受 ome-tiff、npy、npz 或 ims")
        _write_manifest(record)
        _check_cancel(cancel)
        record["inputs"] = _initial_inputs(path)
        if report:
            report(0, 3, "检查输入序列")
        rows = inspect_input(path, workdir, backend=backend, backend_options=options, cancel=cancel)
        selected = _select_series(rows, record["series_index"])
        record["series"] = selected
        record["warnings"] = list(selected.get("warnings", []))
        used_files = list(selected.get("used_files", [])) + list(selected.get("dataset_used_files", []))
        _add_inputs(record["inputs"], (Path(item) if Path(item).is_absolute() else path.parent / item for item in used_files))
        _verify_inputs(record["inputs"])
        if selected.get("calibration_complete") is False:
            warning = "空间校准不完整：需要真实 X/Y 校准，多层体数据还需要显式 Z 校准。"
            record["warnings"].append(warning)
            if output_format == "ims":
                raise ValueError("IMS 需要完整物理校准：请补齐真实 X/Y 间距及多层数据的 Z 间距和物理单位。")
        _write_manifest(record)
        dataset = _load_selected(path, record["series_index"], selected, workdir, backend=backend,
                                 options=options, cancel=cancel, progress=progress,detach_bioformats=False)
        record["dataset_meta"] = _metadata(dataset)
        _verify_inputs(record["inputs"])
        if report:
            report(1, 3, "写出完整体数据")
        _check_cancel(cancel)
        if output is None:
            output = run_dir / ("converted" + extensions[output_format])
        with TemporaryDirectory(prefix='.conversion-temp-', dir=run_dir, ignore_cleanup_errors=True) as directory:
            staged = Path(directory) / ('volume' + extensions[output_format])
            if output_format == 'ims':
                from weiview.data_io.ims_writer import write_ims
                write_ims(staged, dataset, cancel=cancel, progress=report)
            else:
                from weiview.data_io.data import save_dataset
                save_dataset(staged, dataset)
            _check_cancel(cancel)
            _verify_inputs(record['inputs'])
            completed = dict(record, status='ok', output_path=str(output), finished_at=datetime.now(timezone.utc).isoformat())
            completed = json.loads(json.dumps(completed, ensure_ascii=False, allow_nan=False, default=_json_default))
            _publish_conversion(staged, output, completed)
        record = completed
    except InterruptedError as exc:
        record.update(status="cancelled", output_path=None, error=str(exc), error_type=type(exc).__name__)
    except Exception as exc:
        record.update(status="failed", output_path=None, error=str(exc), error_type=type(exc).__name__)
    finally:
        if dataset is not None:
            _close_mmap(dataset)
    if record['status'] == 'ok':
        if report:
            report(3, 3, '转换完成')
        return record
    record["finished_at"] = datetime.now(timezone.utc).isoformat()
    # 转为基础 JSON 类型，使调用者直接保存/跨线程传递时不依赖 Path/NumPy。
    try:
        record = json.loads(json.dumps(record, ensure_ascii=False, allow_nan=False, default=_json_default))
        if manifest_owned:
            _write_manifest(record)
    except (OSError, TypeError, ValueError) as exc:
        record.update(status="failed", output_path=None, manifest_error=f"{type(exc).__name__}: {exc}")
        if not record["error"]:
            record.update(error=f"无法保存转换清单：{exc}", error_type=type(exc).__name__)
    return record
