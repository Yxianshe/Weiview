"""Sequential, Qt-free pipeline IO and typed batch history.

Numerical execution, resolved parameters and channels belong to pipeline_core.
Only fully executed and saved files become successful history sources.
"""
import copy
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import time
from uuid import uuid4

import numpy as np

from weiview.data_io.data import load_dataset, load_project, save_project

__all__ = ["run_batch", "load_history", "history_rows"]
_MANIFEST = "batch_manifest.json"


def validate_pipeline(payload):
    from weiview.batch.pipeline_core import validate_pipeline as validate
    return validate(payload)


def execute_pipeline(dataset, pipeline, *, cancel=None, progress=None, reference_loader=None):
    from weiview.batch.pipeline_core import execute_pipeline as execute
    return execute(dataset, pipeline, cancel=cancel, progress=progress,reference_loader=reference_loader)


def _json(value):
    if isinstance(value, np.generic):
        return _json(value.item())
    if isinstance(value, np.ndarray):
        return _json(value.tolist())
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path, value):
    Path(path).write_text(json.dumps(_json(value), ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def _now():
    return datetime.now(timezone.utc).isoformat()


def _short(value):
    # Step IDs remain metadata, never path components.
    return re.sub(r"[^\w.-]+", "-", str(value), flags=re.UNICODE).strip(". -")[:48] or "item"


def _stat(path):
    try:
        value = path.stat()
    except FileNotFoundError:
        return dict(path=str(path), exists=False, size=None, mtime_ns=None)
    return dict(path=str(path), exists=True, size=value.st_size, mtime_ns=value.st_mtime_ns)


def _inputs(path):
    """Track the pixels/calibration actually read, including project snapshots."""
    paths = [path]
    if path.suffix.lower() == ".npy":
        paths.append(path.with_suffix(path.suffix + ".json"))
    if path.suffix.lower() == ".weiview" and path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
        snapshot = (path.parent / payload["dataset"]).resolve()
        paths.append(snapshot)
        if snapshot.suffix.lower() == ".npy":
            paths.append(snapshot.with_suffix(snapshot.suffix + ".json"))
    return [_stat(p) for p in dict.fromkeys(paths)]


def _unchanged(item):
    for before in item["input_files"]:
        after = _stat(Path(before["path"]))
        if before != after:
            raise RuntimeError(f"Input changed (size/mtime): {before['path']}")


def _check(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("Batch cancelled")


def _is_cancelled(exc):
    if isinstance(exc, InterruptedError):
        return True
    # Existing numerical cancellation types are independent of the UI.
    from weiview.colocalization.coloc_core import ColocCancelled as CoreCancelled
    from weiview.colocalization.coloc_workflow import ColocCancelled as WorkflowCancelled
    return isinstance(exc, (CoreCancelled, WorkflowCancelled))


def _write_csv(path, records):
    """CSV stays human-readable; a sidecar distinguishes every scalar type."""
    columns = list(dict.fromkeys(key for row in records for key in row))
    types = []
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for row in records:
            cells, tags = [], []
            for key in columns:
                value = row.get(key)
                if isinstance(value, np.generic):
                    value = value.item()
                if key not in row:
                    tag, cell = "missing", ""
                elif value is None:
                    tag, cell = "null", ""
                elif isinstance(value, bool):
                    tag, cell = "bool", "true" if value else "false"
                elif isinstance(value, int):
                    tag, cell = "int", str(value)
                elif isinstance(value, float):
                    tag, cell = "float", repr(value)
                elif isinstance(value, str):
                    tag, cell = "str", value
                else:
                    raise ValueError(f"CSV records must contain scalars: {key}")
                cells.append(cell)
                tags.append(tag)
            writer.writerow(cells)
            types.append(tags)
    schema = path.with_suffix(".csv.types.json")
    _write_json(schema, dict(version=1, columns=columns, types=types))
    return str(schema)


def _read_csv(path, schema_path):
    try:
        schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            table = list(csv.reader(stream))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read history CSV {path}: {exc}") from exc
    if (schema.get("version") != 1 or not table or table[0] != schema.get("columns")
            or len(table) - 1 != len(schema.get("types", []))):
        raise ValueError(f"CSV type schema does not match {path}")
    rows = []
    for cells, tags in zip(table[1:], schema["types"]):
        if len(cells) != len(table[0]) or len(tags) != len(cells):
            raise ValueError(f"CSV row width does not match {path}")
        row = {}
        for key, cell, tag in zip(table[0], cells, tags):
            if tag == "missing":
                continue
            if tag == "null":
                value = None
            elif tag == "str":
                value = cell
            elif tag == "int":
                value = int(cell)
            elif tag == "float":
                value = float(cell)
            elif tag == "bool" and cell in ("true", "false"):
                value = cell == "true"
            else:
                raise ValueError(f"Unknown CSV scalar type in {path}: {tag}")
            row[key] = value
        rows.append(row)
    return rows


def _save_objects(directory, objects, steps):
    from weiview.filaments.filament_io import ARRAY_KEYS, OPTIONAL_ARRAY_KEYS, SEED_ARRAY_KEYS, SPINE_ARRAY_KEYS
    known_arrays = {"labels", *ARRAY_KEYS, *OPTIONAL_ARRAY_KEYS, *SEED_ARRAY_KEYS, *SPINE_ARRAY_KEYS}
    saved, arrays, coloc_records = [], {}, []
    identities={obj['id']:index for index,obj in enumerate(objects,1) if 'id' in obj}
    reports = {step["id"]: step for step in steps}
    for index, obj in enumerate(objects, 1):
        record = {k: copy.deepcopy(v) for k, v in obj.items() if k != "result"}
        record.update(id=index, scene_uid=uuid4().hex)
        if 'cell_parent' in record:record['cell_parent']=identities[record['cell_parent']]
        record.setdefault("color", [.2, .65, .95])
        record.setdefault("visible", True)
        record.setdefault("label", "")
        for key, value in obj["result"].items():
            if isinstance(value, np.ndarray) or key in known_arrays:
                array = np.asarray(value)
                if array.dtype.hasobject:
                    raise ValueError(f"Object array requires pickle: {key}")
                arrays[f"{index}_{key}"] = array
            else:
                record[key] = copy.deepcopy(value)
        record.setdefault("rows", [])
        saved.append(record)
        if obj["kind"] == "coloc":
            # load_session restores these through the colocalization history,
            # while the binary channel itself lives in the pixel snapshot.
            coloc_record = {k: copy.deepcopy(v) for k, v in obj["result"].items() if not isinstance(v, np.ndarray)}
            details = reports[obj["step_id"]]["details"]
            coloc_record.update(channel=details["output_channel"], name=details["output_channel_name"], step_id=obj["step_id"])
            coloc_records.append(coloc_record)
    sidecar = directory / "result.objects.npz"
    np.savez_compressed(sidecar, **arrays)
    state = dict(objects=saved, objects_file=sidecar.name, coloc_records=coloc_records)
    _write_json(directory / "objects.json", state)
    return state


def _save_item(item):
    for step in item["steps"]:
        _write_json(step["manifest"], step)
    file_manifest = Path(item["directory"]) / "file_manifest.json"
    # Includes surviving partial artifacts for diagnosis, never as a valid project.
    item["outputs"] = sorted(str(p) for p in Path(item["directory"]).rglob("*") if p.is_file())
    if str(file_manifest) not in item["outputs"]:
        item["outputs"].append(str(file_manifest))
        item["outputs"].sort()
    _write_json(file_manifest, item)


def run_batch(inputs, output, pipeline, *, input_root=None, cancel=None, progress=None, stop_on_error=False,
              retry_of=None):
    """Execute explicit inputs sequentially in a fresh run directory.

    Returns a JSON-compatible manifest even when cancelled or individual files
    fail. Invalid pipelines and failure to create/write the run raise normally.
    ``progress`` receives detached dicts after the live manifests are written.
    File and step indices in progress are zero-based.
    """
    pipeline = validate_pipeline(pipeline)
    reference_paths=[]
    for step in pipeline['steps']:
        if not step['enabled']:continue
        values=[]
        if 'flatfield_parameters' in step:values.extend(step['flatfield_parameters'][key] for key in ('flat_path','dark_path'))
        if 'measured_psf_parameters' in step:values.append(step['measured_psf_parameters']['psf_path'])
        for value in values:
            if not value:continue
            path=Path(value).expanduser()
            if not path.is_absolute():raise ValueError('Batch reference paths must be absolute: '+value)
            reference_paths.append(path.resolve())
    reference_inputs=[]
    for path in dict.fromkeys(reference_paths):reference_inputs.extend(_inputs(path))
    reference_cache={}
    def load_reference(value):
        _check(cancel)
        path=Path(value).expanduser().resolve()
        # A run uses the launch-time reference snapshot, including metadata.
        for before in reference_inputs:
            if _stat(Path(before['path']))!=before:raise RuntimeError('Reference changed (size/mtime): '+before['path'])
        if path not in reference_cache:
            if len(reference_cache)>=2:reference_cache.clear()
            if not path.is_file():raise ValueError('Reference file does not exist: '+str(path))
            reference_cache[path]=load_dataset(path,cancel=cancel)
        return reference_cache[path]
    paths = [Path(p).expanduser().resolve() for p in inputs]
    root = Path(input_root).expanduser().resolve() if input_root is not None else None
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    run_id = f"run-{datetime.now(timezone.utc):%Y%m%d-%H%M%S-%f}-{uuid4().hex[:8]}"
    run_dir = output / run_id
    run_dir.mkdir()
    started = time.perf_counter()
    manifest = dict(version=1, kind="weiview_batch", run_id=run_id, run_dir=str(run_dir),
                    status="running", pipeline=copy.deepcopy(pipeline), started_at=_now(),
                    finished_at=None, files=[], summary=[], stop_on_error=bool(stop_on_error))
    if retry_of is not None:
        manifest['retry_of'] = retry_of

    for index, source in enumerate(paths):
        directory = run_dir / f"{index + 1:04d}-{_short(source.stem)}"
        directory.mkdir()
        (directory / "steps").mkdir()
        relative = source.relative_to(root).as_posix() if root is not None and source.is_relative_to(root) else str(source)
        item = dict(index=index, source=str(source), relative=relative, directory=str(directory),
                    status="pending", error=None, outputs=[], project=None, steps=[], elapsed_s=0.,
                    size=None, mtime_ns=None, input_files=[])
        try:
            item["input_files"] = _inputs(source)
            known={entry['path'] for entry in item['input_files']}
            item['input_files'].extend(copy.deepcopy(entry) for entry in reference_inputs if entry['path'] not in known)
            item.update({k: item["input_files"][0][k] for k in ("size", "mtime_ns")})
        except Exception as exc:
            item["input_error"] = f"{type(exc).__name__}: {exc}"
        for step_index, step in enumerate(pipeline["steps"]):
            item["steps"].append(dict(id=step["id"], name=step["name"], kind='cell_model' if 'cell_recipe' in step else step["preset"]["kind"],
                status="pending" if step["enabled"] else "disabled", csv=None, csv_types=None,
                manifest=str(directory / "steps" / f"{step_index + 1:03d}-{_short(step['name'])}.manifest.json")))
        manifest["files"].append(item)
        _save_item(item)

    def persist(item=None):
        if item is not None:
            _save_item(item)
        manifest["summary"] = [dict(source=f["source"], status=f["status"],
            objects=f.get("objects", 0), elapsed_s=f["elapsed_s"]) for f in manifest["files"]]
        _write_json(run_dir / _MANIFEST, manifest)

    def emit(stage, item=None, **extra):
        persist(item)
        if progress is not None:
            event = dict(stage=stage, run_dir=str(run_dir), run_id=run_id, file_count=len(paths))
            if item is not None:
                event.update(file_index=item["index"], source=item["source"], file_status=item["status"])
            event.update(extra)
            progress(copy.deepcopy(event))

    emit("batch_started")
    cancelled = False
    stopped = False
    for item in manifest["files"]:
        if cancel is not None and cancel():
            cancelled = True
            break
        item_started = time.perf_counter()
        item["status"] = "running"
        emit("file_started", item)
        try:
            if "input_error" in item:
                raise ValueError(item["input_error"])
            _unchanged(item)
            source = Path(item["source"])
            ds = (load_project(source, cancel=cancel)[0] if source.suffix.lower() == ".weiview"
                  else load_dataset(source, cancel=cancel))
            _unchanged(item)
            item["dataset"] = dict(shape=list(ds.shape), dtype=str(ds.data.dtype), spacing=list(ds.spacing),
                                   unit=ds.unit, channel_names=list(ds.channel_names))

            def core_progress(event):
                item["progress"] = copy.deepcopy(event)
                step_index = event.get("step_index")
                if isinstance(step_index, int) and 0 <= step_index < len(item["steps"]):
                    for previous in item["steps"][:step_index]:
                        if previous["status"] == "running":
                            previous["status"] = "awaiting_result"
                    current = item["steps"][step_index]
                    if current["status"] != "disabled":
                        current["status"] = "running"
                emit(event.get("stage", "core"), item, **{k: v for k, v in event.items() if k != "stage"})

            extra=dict(reference_loader=load_reference) if reference_paths else {}
            result = execute_pipeline(ds, pipeline, cancel=cancel, progress=core_progress,**extra)
            _check(cancel)
            _unchanged(item)
            returned = result["steps"]
            if [s["id"] for s in returned] != [s["id"] for s in item["steps"]]:
                raise ValueError("Core returned inconsistent ordered steps")
            for target, actual in zip(item["steps"], returned):
                if actual["status"] not in ("ok", "disabled", "skipped"):
                    raise ValueError(f"Core step did not complete: {actual['id']}")
                target.update(copy.deepcopy(actual))
                if target["status"] == "ok":
                    target["status"] = "writing"
                    csv_path = Path(target["manifest"]).with_suffix("").with_suffix(".csv")
                    target["csv_types"] = _write_csv(csv_path, actual["records"])
                    target["csv"] = str(csv_path)
                _check(cancel)
            state = _save_objects(Path(item["directory"]), result["objects"], returned)
            project = Path(item["directory"]) / "result.weiview"
            if pipeline["save_project"]:
                _check(cancel)
                save_project(project, result["dataset"], _json(state))
            # The final output has been written. A late cancellation stops the next file,
            # while this one still needs its source check and success record.
            _unchanged(item)
            for step in item["steps"]:
                if step["status"] == "writing":
                    step["status"] = "ok"
            item.update(status="ok", objects=len(result["objects"]),
                        project=str(project) if pipeline["save_project"] else None)
        except Exception as exc:
            cancelled = _is_cancelled(exc)
            item.update(status="cancelled" if cancelled else "error", error=f"{type(exc).__name__}: {exc}", project=None)
            for step in item["steps"]:
                if step["status"] == "pending":
                    step["status"] = "not_started"
                elif step["status"] in ("running", "awaiting_result", "writing", "ok"):
                    step["status"] = "cancelled" if cancelled else "error"
            stopped = stop_on_error and not cancelled
        item["elapsed_s"] = time.perf_counter() - item_started
        emit("file_finished", item)
        if cancelled or stopped:
            break
    for item in manifest["files"]:
        if item["status"] == "pending":
            item.update(status="not_started", reason="cancelled" if cancelled else "stop_on_error")
            for step in item["steps"]:
                if step["status"] == "pending":
                    step["status"] = "not_started"
            _save_item(item)
    manifest.update(status="cancelled" if cancelled else "error" if any(f["status"] == "error" for f in manifest["files"]) else "ok",
                    finished_at=_now(), elapsed_s=time.perf_counter() - started)
    emit("batch_finished")
    return _json(manifest)


def _relocate_run_outputs(manifest, directory):
    """Resolve outputs beside a moved run manifest. Keep input provenance intact."""
    original = Path(manifest['run_dir'])
    if directory == original or not original.is_absolute():
        return

    def local_path(value):
        if not isinstance(value, str) or not value:
            return None
        relative = Path(value)
        return directory / relative.relative_to(original) if relative.is_relative_to(original) else None

    # A JSON export on its own can still refer to the original output folder.
    # Recognize a relocated run by its per-file output directories.
    files = manifest['files']
    if not any(local is not None and local.is_dir()
               for local in (local_path(item.get('directory')) for item in files)):
        return

    def relocate(value):
        local = local_path(value)
        return str(local) if local is not None else value

    manifest['run_dir'] = str(directory)
    for item in files:
        for key in ('directory', 'project'):
            if key in item:
                item[key] = relocate(item[key])
        item['outputs'] = [relocate(value) for value in item['outputs']]
        for step in item['steps']:
            for key in ('manifest', 'csv', 'csv_types'):
                if key in step:
                    step[key] = relocate(step[key])


def retry_batch_sources(manifest):
    """Return failed, cancelled and unstarted sources from a stopped run."""
    if manifest.get('status') not in ('error', 'cancelled'):
        return ()
    sources = [item['source'] for item in manifest['files']
               if item['status'] in ('error', 'cancelled', 'not_started')]
    if any(not isinstance(source, str) or not Path(source).is_absolute() for source in sources):
        raise ValueError('历史记录缺少绝对输入路径，请从输入页重新加入这些文件。')
    return tuple(dict.fromkeys(sources))


def load_history(path):
    """Read a batch_manifest.json or run directory; malformed histories raise."""
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        path = path / _MANIFEST
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(manifest, dict) or type(manifest.get("version")) is not int
            or manifest["version"] != 1 or manifest.get("kind") != "weiview_batch"
            or manifest.get("status") not in ("running", "ok", "error", "cancelled")
            or not isinstance(manifest.get("files"), list)
            or not all(k in manifest for k in ("run_id", "run_dir", "pipeline", "started_at", "finished_at", "summary"))):
        raise ValueError("Not a valid Weiview batch manifest v1")
    for item in manifest["files"]:
        if (not isinstance(item, dict) or item.get("status") not in ("pending", "running", "ok", "error", "cancelled", "not_started")
                or not all(k in item for k in ("index", "source", "error", "outputs", "project", "steps", "elapsed_s"))
                or not isinstance(item["steps"], list)):
            raise ValueError("Invalid batch file record")
        for step in item["steps"]:
            if not isinstance(step, dict) or not all(k in step for k in ("id", "name", "kind", "status")):
                raise ValueError("Invalid batch step record")
    if path.name.casefold() == _MANIFEST and isinstance(manifest['run_dir'], str):
        _relocate_run_outputs(manifest, path.parent)
    return manifest


def history_rows(manifest):
    """Restore complete scalar CSV rows from successful files, ready for Vantage."""
    rows = []
    source_index = 0
    for item in manifest["files"]:
        for step in item["steps"]:
            index = source_index
            source_index += 1
            if item["status"] != "ok" or step["status"] != "ok":
                continue
            if not step.get("csv") or not step.get("csv_types"):
                raise ValueError(f"Successful step is missing CSV: {step['id']}")
            for row_index, row in enumerate(_read_csv(step["csv"], step["csv_types"])):
                frames = step.get("frames", [])
                frame = row.get("frame", frames[0] if len(frames) == 1 else None)
                kind = step["kind"]
                level = ("track" if frame is None else "observation") if kind == "tracks" else "instance"
                identity = row.get("id", row.get("track_id", row_index + 1))
                unit = step.get("unit", step.get("details", {}).get("unit", item.get("dataset", {}).get("unit")))
                component = f" / {row['component']} · {row['component_name']}" if kind=='cell_model' else ''
                row.update(_source_file=item["source"], _step_id=step["id"],
                    _v_group=f"{item.get('relative', item['source'])} · {step['name']}{component}",
                    _v_frame=frame, _v_unit=unit, _v_kind=kind, _v_source=index,
                    _v_id=identity, _v_level=level, _v_name=step["name"]+component,
                    _v_key=f"{manifest['run_id']}|{item['index']}|{step['id']}|{level}|{identity}|{frame}|{row_index}")
                rows.append(row)
    return rows
