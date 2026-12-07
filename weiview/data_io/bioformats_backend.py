"""可选、无 GUI 的本地 Bio-Formats 8.5.0 后端。

仅发现项目内便携运行时或 PATH 中的 Java，不下载、不写配置。
调用者提供 workdir；每次调用在其中保留独立的进程日志和元数据。
"""

import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_BRIDGE_SOURCE = Path(__file__).parents[1] / "java" / "WeiviewBioFormats.java"
_MAX_LOG_BYTES = 1024 * 1024
_COMPILE_TIMEOUT = 120.0
_INSPECT_TIMEOUT = 120.0
_CONVERT_TIMEOUT = 3600.0


def runtime_status(java_path=None, jar_path=None):
    """返回本地路径可用性；不启动 Java，也不承诺任意指定 JAR 可运行。"""
    if java_path is None:
        base = _PROJECT_ROOT / ".runtime" / "java"
        candidates = [base / "bin" / "java.exe", base / "bin" / "java"]
        if base.is_dir():
            # 仅一层已知便携目录，不搜索磁盘或系统安装目录。
            for child in sorted(base.iterdir(), reverse=True):
                if child.is_dir():
                    candidates.extend([child / "bin" / "java.exe", child / "bin" / "java"])
        java_path = next((p for p in candidates if p.is_file()), None)
        if java_path is None:
            java_path = shutil.which("java")
    if jar_path is None:
        jar_path = _PROJECT_ROOT / ".runtime" / "bioformats" / "8.5.0" / "bioformats_package.jar"
    java = Path(java_path).expanduser().resolve() if java_path else None
    jar = Path(jar_path).expanduser().resolve() if jar_path else None
    missing = []
    if java is None or not java.is_file():
        missing.append("未找到 Java：请提供 java_path（java.exe），或将完整 JDK 放入项目 .runtime/java/<jdk>/bin")
    if jar is None or not jar.is_file():
        missing.append("未找到 Bio-Formats JAR：请提供 jar_path，或放置 .runtime/bioformats/8.5.0/bioformats_package.jar")
    return dict(available=not missing, java_path=str(java) if java else None,
                jar_path=str(jar) if jar else None,
                message="；".join(missing) if missing else "本地 Java 与 Bio-Formats JAR 路径可用（未启动验证）")


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("Bio-Formats 操作已取消")


def _runtime(java_path, jar_path):
    status = runtime_status(java_path=java_path, jar_path=jar_path)
    if not status["available"]:
        raise RuntimeError(status["message"])
    return Path(status["java_path"]), Path(status["jar_path"])


def _workdir(workdir, prefix):
    root = Path(workdir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=root))


def _run(args, workdir, stem, *, cancel=None, timeout=120.0):
    """隐藏窗口运行一个自有进程；持续排空输出，但仅保存有界原始尾部。"""
    _check_cancel(cancel)
    workdir = Path(workdir).resolve()
    log_path = workdir / f"{stem}.log"
    record_path = workdir / f"{stem}.process.json"
    args = [str(arg) for arg in args]
    tail = bytearray()
    dropped = 0
    read_errors = []
    proc = None
    reader = None
    started = time.monotonic()
    record = dict(args=args, status="starting", exit_code=None)

    def drain():
        nonlocal dropped
        try:
            while True:
                chunk = proc.stdout.read(8192)
                if not chunk:
                    break
                tail.extend(chunk)
                excess = len(tail) - _MAX_LOG_BYTES
                if excess > 0:
                    del tail[:excess]
                    dropped += excess
        except OSError as exc:
            read_errors.append(exc)

    env = os.environ.copy()
    env.update(TMP=str(workdir), TEMP=str(workdir), TMPDIR=str(workdir))
    try:
        proc = subprocess.Popen(args, cwd=workdir, env=env, shell=False,
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        record["pid"] = proc.pid
        reader = threading.Thread(target=drain, daemon=True)
        reader.start()
        while proc.poll() is None:
            _check_cancel(cancel)
            if time.monotonic() - started >= timeout:
                raise TimeoutError(f"Bio-Formats {stem} 超时（{timeout:g} 秒）；日志：{log_path}")
            time.sleep(0.05)
        _check_cancel(cancel)
        reader.join(timeout=2)
        if read_errors:
            raise RuntimeError(f"Bio-Formats 日志读取失败：{read_errors[0]}；日志：{log_path}")
        if proc.returncode:
            detail = bytes(tail[-4096:]).decode("utf-8", errors="replace")
            raise RuntimeError(f"Bio-Formats {stem} 退出码 {proc.returncode}；日志：{log_path}\n{detail}")
        record["status"] = "success"
    except InterruptedError:
        record["status"] = "cancelled"
        raise
    except TimeoutError:
        record["status"] = "timeout"
        raise
    except Exception as exc:
        record["status"] = "error"
        record["error"] = str(exc)
        raise
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2)
            record["exit_code"] = proc.returncode
            if reader is not None:
                reader.join(timeout=2)
            if proc.stdout is not None:
                proc.stdout.close()
        record["elapsed_seconds"] = time.monotonic() - started
        record["dropped_log_bytes"] = dropped
        marker = f"[前部日志已截断 {dropped} 字节，仅保留尾部]\n".encode("utf-8") if dropped else b""
        log_path.write_bytes(marker + tail)
        record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return log_path


def _bridge_classes(java, jar, workdir, run_dir, *, cancel=None):
    """在调用者串行使用的 workdir 中复用编译结果；不共享跨任务缓存。"""
    _check_cancel(cancel)
    javac = java.with_name("javac.exe" if java.suffix.lower() == ".exe" else "javac")
    if not javac.is_file():
        raise RuntimeError(f"Bio-Formats 元数据桥需要完整 JDK，未找到编译器：{javac}；请配置包含 javac 的 Java 21 JDK")
    signature = {}
    for name, path in (("source", _BRIDGE_SOURCE), ("jar", jar), ("java", java), ("javac", javac)):
        path = path.resolve()
        stat = path.stat()
        signature[name] = dict(path=str(path), size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    cache = Path(workdir).resolve() / "bioformats-bridge"
    classes = cache / "classes"
    saved_signature = cache / "signature.json"
    if (classes / "WeiviewBioFormats.class").is_file() and saved_signature.is_file():
        if json.loads(saved_signature.read_text(encoding="utf-8")) == signature:
            return classes
    classes.mkdir(parents=True, exist_ok=True)
    _run([javac, "-J-Xmx256m", "-encoding", "UTF-8", "-cp", jar, "-d", classes, _BRIDGE_SOURCE],
         run_dir, "compile", cancel=cancel, timeout=_COMPILE_TIMEOUT)
    saved_signature.write_text(json.dumps(signature, ensure_ascii=False, indent=2), encoding="utf-8")
    return classes


def _apply_source_tiff_calibration(path, descriptors):
    """通用 TIFF 校准由源头声明决定；专用厂商读取器保持其报告值。"""
    generic_readers = {"loci.formats.in.TiffReader", "loci.formats.in.TiffDelegateReader", "loci.formats.in.OMETiffReader"}
    selected = [row for row in descriptors if row["reader_class"] in generic_readers]
    if not selected:
        return descriptors
    import tifffile
    from weiview.data_io.data import _tiff_metadata

    scales_um = {"m": 1e6, "cm": 1e4, "mm": 1e3, "um": 1., "µm": 1., "μm": 1., "nm": 1e-3, "pm": 1e-6}
    with tifffile.TiffFile(path) as handle:
        for row in selected:
            index = row["index"]
            metadata = _tiff_metadata(handle, index)
            physical = [None, None, None]
            if handle.ome_metadata or handle.imagej_metadata:
                # 复用原生头解析的逐轴声明；OME 省略 Unit 时按规范默认 µm。
                unit = metadata.get("unit", "px")
                if unit in scales_um:
                    for axis, size in zip("XYZ", metadata.get("spacing", (1., 1., 1.))):
                        if axis in metadata.get("calibration_axes", []) and math.isfinite(size) and size > 0:
                            physical["XYZ".index(axis)] = size * scales_um[unit]
            else:
                # 普通 TIFF 只有真实度量 ResolutionUnit + 分辨率标签才声明 XY 长度。
                # NONE + 1/1 只是像素比例，不能采用 Bio-Formats 推断的 1 µm。
                tags = handle.series[index].pages[0].tags
                unit_tag = tags.get("ResolutionUnit")
                scale = {2: 25400., 3: 10000.}.get(int(unit_tag.value)) if unit_tag is not None else None
                if scale is not None:
                    for i, name in enumerate(("XResolution", "YResolution")):
                        tag = tags.get(name)
                        if tag is not None:
                            numerator, denominator = tag.value
                            if numerator > 0 and denominator > 0:
                                physical[i] = scale * denominator / numerator
            complete = physical[0] is not None and physical[1] is not None and (row["shape_tczyx"][2] == 1 or physical[2] is not None)
            warnings = []
            if not complete:
                warnings.append("源 TIFF 头未声明完整物理校准（XY 必需，三维还需 Z）；按 (1, 1, 1) px 导入，不采用读取器默认物理间距")
            elif physical[2] is None:
                warnings.append("二维图像源头未声明 Z 间距，spacing[2]=1 仅为单层占位值，不表示已验证的物理 Z 间距")
            row.update(reader_physical_size_um=row["physical_size_um"], physical_size_um=physical,
                       calibration_source="source_tiff_header", calibration_complete=complete,
                       calibration_axes=[axis for axis, size in zip("XYZ", physical) if size is not None],
                       spacing=[physical[0], physical[1], physical[2] if physical[2] is not None else 1.] if complete else [1., 1., 1.],
                       unit="µm" if complete else "px", warnings=warnings)
    return descriptors


def inspect_bioformats(path, workdir, *, java_path=None, jar_path=None, cancel=None):
    """检查逻辑序列，固定 resolution 0；返回同 catalog 契约的 JSON 描述符。"""
    _check_cancel(cancel)
    java, jar = _runtime(java_path, jar_path)
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Bio-Formats 输入文件不存在：{path}")
    run_dir = _workdir(workdir, "bf-inspect-")
    classes = _bridge_classes(java, jar, workdir, run_dir, cancel=cancel)
    metadata = run_dir / "metadata.reader.json"
    _run([java, "-Xmx1024m", "-Djava.awt.headless=true", "-Dfile.encoding=UTF-8", f"-Djava.io.tmpdir={run_dir}",
          "-cp", os.pathsep.join([str(classes), str(jar)]), "WeiviewBioFormats", path, metadata],
         run_dir, "inspect", cancel=cancel, timeout=_INSPECT_TIMEOUT)
    _check_cancel(cancel)
    try:
        descriptors = json.loads(metadata.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Bio-Formats 元数据输出无效：{metadata}；日志：{run_dir / 'inspect.log'}") from exc
    required = {"index", "name", "axes", "shape", "shape_tczyx", "dtype", "spacing", "unit", "channel_names", "warnings", "used_files", "calibration_complete", "reader_class"}
    if not isinstance(descriptors, list) or not descriptors or any(not isinstance(d, dict) or not required.issubset(d) for d in descriptors):
        raise RuntimeError(f"Bio-Formats 元数据描述符不完整：{metadata}")
    descriptors = _apply_source_tiff_calibration(path, descriptors)
    _check_cancel(cancel)
    (run_dir / "metadata.json").write_text(json.dumps(descriptors, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return descriptors


def convert_bioformats(path, series_index, output_path, workdir, *, java_path=None,
                       jar_path=None, cancel=None, progress=None):
    """所选逻辑序列的全部 T/C 转为新 OME-TIFF；不覆盖任何输入或现存输出。"""
    _check_cancel(cancel)
    if isinstance(series_index, bool) or not isinstance(series_index, int) or series_index < 0:
        raise ValueError("Bio-Formats 序列索引必须为非负整数")
    path = Path(path).resolve()
    output = Path(output_path).resolve()
    if output == path:
        raise ValueError("Bio-Formats 输出不能覆盖输入源文件")
    if output.exists():
        raise FileExistsError(f"Bio-Formats 输出已存在：{output}")
    if not output.name.lower().endswith((".ome.tif", ".ome.tiff")) or "%" in str(output):
        raise ValueError("Bio-Formats 输出须为无百分号模板的 .ome.tif 或 .ome.tiff 文件")
    descriptors = inspect_bioformats(path, workdir, java_path=java_path, jar_path=jar_path, cancel=cancel)
    selected = next((d for d in descriptors if d["index"] == series_index), None)
    if selected is None:
        raise ValueError(f"Bio-Formats 序列 {series_index} 不存在（共 {len(descriptors)} 个序列）")
    inputs = {Path(p).resolve() for d in descriptors for p in d.get("dataset_used_files", d["used_files"])}
    inputs.update(Path(p).resolve() for d in descriptors for p in d["used_files"])
    if output in inputs:
        raise ValueError("Bio-Formats 输出不能覆盖输入数据的伴随源文件")
    java, jar = _runtime(java_path, jar_path)
    _check_cancel(cancel)
    output.parent.mkdir(parents=True, exist_ok=True)
    run_dir = _workdir(workdir, "bf-convert-")
    if progress is not None:
        progress(0, 1, "Bio-Formats 正在转换全部时间点与通道")
    _run([java, "-Xmx1024m", "-Djava.awt.headless=true", "-Dfile.encoding=UTF-8", f"-Djava.io.tmpdir={run_dir}",
          "-cp", jar, "loci.formats.tools.ImageConverter", "-no-upgrade", "-noflat", "-series", str(series_index),
          "-nooverwrite", "-nolookup", "-bigtiff", path, output],
         run_dir, "convert", cancel=cancel, timeout=_CONVERT_TIMEOUT)
    _check_cancel(cancel)
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError(f"Bio-Formats 未生成有效输出：{output}；日志：{run_dir / 'convert.log'}")
    if progress is not None:
        progress(1, 1, "Bio-Formats 转换完成")
    return output
