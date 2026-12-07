"""Qt-free stitch staging and durable runs. Pixels TCZYX, physical coordinates XYZ.

Stage each compressed input once, then work exclusively on canonical read-only
NPY snapshots. Source size/mtime checks detect ordinary changes, not tampering.
"""
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from weiview.data_io.data import VolumeDataset, load_dataset, load_project, save_project

__all__ = ["stage_tiles", "save_recipe", "load_recipe", "run_stitch"]

_REGISTRATION = dict(channel=0, frame=0, max_shift=8., downsample=1,
                     min_score=.3, allow_z=False)
_DEFAULTS = dict(registration=None, blend="feather", interpolation="linear",
                 dtype="float64", fill_value=0., block_shape=[8, 256, 256])


def _check(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("Stitch cancelled")


def _emit(progress, stage, **values):
    if progress is not None:
        progress(dict(stage=stage, **values))


def _close_map(array):
    """Close an IO-owned mmap, including one reached through an ndarray view."""
    while array is not None:
        if isinstance(array, np.memmap):
            mapping = getattr(array, "_mmap", None)
            if mapping is not None and not mapping.closed:
                mapping.close()
            return
        array = getattr(array, "base", None)


def _json(value):
    """Convert small numerical metadata; nonfinite diagnostic scores become null."""
    if isinstance(value, np.ndarray):
        return _json(value.tolist())
    if isinstance(value, np.generic):
        return _json(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _stat(path):
    try:
        stat = path.stat()
        return dict(path=str(path), exists=True, size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    except FileNotFoundError:
        return dict(path=str(path), exists=False, size=None, mtime_ns=None)


def _inputs(path):
    paths = [path]
    if path.suffix.lower() == ".weiview":
        payload = json.loads(path.read_text(encoding="utf-8"))
        paths.append((path.parent / payload["dataset"]).resolve())
    for item in list(paths):
        if item.suffix.lower() == ".npy":
            paths.append(item.with_suffix(item.suffix + ".json"))
    return [_stat(p) for p in dict.fromkeys(paths)]


def _unchanged(tile):
    for before in tile["input_files"]:
        if _stat(Path(before["path"])) != before:
            raise RuntimeError(f"Input changed (size/mtime): {before['path']}")


def _positions(value, count):
    if isinstance(value, (str, bytes)):
        raise ValueError("positions_xyz must contain finite XYZ rows")
    try:
        positions = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("positions_xyz must contain finite XYZ rows") from exc
    if positions.shape != (count, 3) or not np.isfinite(positions).all():
        raise ValueError(f"positions_xyz must be finite with shape ({count}, 3)")
    return positions.copy()


def _unit_key(unit):
    if not isinstance(unit, str):
        raise ValueError("Tile unit must be a nonempty string")
    text = unit.strip().replace("μ", "µ")
    aliases = {"um": "µm", "micrometer": "µm", "micrometers": "µm",
               "micrometre": "µm", "micrometres": "µm", "micron": "µm", "microns": "µm",
               "pixel": "px", "pixels": "px", "reference frame": "px"}
    for symbol, root in (("nm", "nano"), ("mm", "milli"), ("cm", "centi"), ("m", ""), ("pm", "pico")):
        for suffix in ("meter", "meters", "metre", "metres"):
            aliases[root + suffix] = symbol
    return aliases.get(text, text)


def _names(values, n_channels=None):
    if not isinstance(values, list):
        raise ValueError("channel_names must be a list of complete unique names, or []")
    names = list(values)
    if names and ((n_channels is not None and len(names) != n_channels)
                  or any(not isinstance(n, str) or not n.strip() for n in names)
                  or len(set(names)) != len(names)):
        raise ValueError("Channel names must be complete and unique, or entirely absent")
    return names


def _compatible(dataset, reference, channel_names=None):
    names = _names(dataset.channel_names, dataset.n_channels)
    if reference is None:
        target = names if channel_names is None else _names(channel_names, dataset.n_channels)
    else:
        if dataset.n_frames != reference.n_frames or dataset.n_channels != reference.n_channels:
            raise ValueError("Tiles must have identical T/C counts")
        if dataset.spacing != reference.spacing:
            raise ValueError("Tiles must have compatible XYZ spacing; no rescaling is performed")
        if not _unit_key(dataset.unit) or _unit_key(dataset.unit) != _unit_key(reference.unit):
            raise ValueError("Tiles must use compatible units; numerical unit conversion is not performed")
        target = reference.channel_names
    if bool(names) != bool(target) or set(names) != set(target):
        raise ValueError("Tile channel names do not match; unnamed/named channels cannot be mixed")
    return [names.index(name) for name in target] if names else list(range(dataset.n_channels))


def _explicit_position(path, dataset):
    if path.suffix.lower() == ".weiview":
        # Pixels have already been loaded once by _stage_one. Read only the
        # project header here; another load_project would decode NPZ again.
        payload = json.loads(path.read_text(encoding="utf-8"))
        state = payload.get("state")
        records = state.get("stitch_records") if isinstance(state, dict) else None
        if records:
            if not isinstance(records, list) or not isinstance(records[-1], dict):
                raise ValueError("Project stitch_records must be a list of metadata records")
            record = records[-1]
            if all(key in record for key in ("origin_xyz", "shape", "spacing", "unit")):
                if (record["shape"] != list(dataset.shape)
                        or record["spacing"] != list(dataset.spacing)
                        or _unit_key(record["unit"]) != _unit_key(dataset.unit)):
                    raise ValueError("Project last stitch record does not match current dataset shape/spacing/unit")
                return (_positions([record["origin_xyz"]], 1)[0].tolist(),
                        "Project state.stitch_records[-1].origin_xyz (first voxel center; shape/spacing/unit verified)")
    if path.suffix.lower() == ".npy":
        sidecar = path.with_suffix(path.suffix + ".json")
        if sidecar.is_file():
            info = json.loads(sidecar.read_text(encoding="utf-8"))
            if "stitch_position_xyz" in info:
                return _positions([info["stitch_position_xyz"]], 1)[0].tolist(), "NPY stitch_position_xyz (first voxel center)"
    if path.suffix.lower() == ".ims":
        import h5py
        from weiview.data_io.data import _text
        with h5py.File(path, "r") as handle:
            image = handle.get("DataSetInfo/Image")
            attrs = image.attrs if image is not None else {}
            # Without complete extents and a declared unit, data.py cannot prove
            # that spacing and ExtMin are expressed in the same coordinates.
            if "Unit" in attrs and all(f"Ext{edge}{i}" in attrs for edge in ("Min", "Max") for i in range(3)):
                low = _positions([[float(_text(attrs[f"ExtMin{i}"])) for i in range(3)]], 1)[0]
                return (low + np.asarray(dataset.spacing) / 2).tolist(), "IMS DataSetInfo/Image ExtMin + spacing/2 (outer edge to first center)"
    return None, None


def _stage_one(path, workdir, reference, cancel, channel_names=None):
    if not path.is_file():
        raise FileNotFoundError(f"Tile must be an existing image/project file: {path}")
    before = _inputs(path)
    dataset = load_project(path)[0] if path.suffix.lower() == ".weiview" else load_dataset(path)
    order = _compatible(dataset, reference, channel_names)
    unit = reference.unit if reference is not None else dataset.unit
    if not _unit_key(unit):
        raise ValueError("Tile unit must not be empty")
    position, position_source = _explicit_position(path, dataset)
    identifier = uuid4().hex
    cache = workdir / f"tile-{identifier}.npy"
    writer = np.lib.format.open_memmap(cache, mode="w+", dtype=dataset.data.dtype, shape=dataset.shape)
    try:
        # Basic channel/Z slicing never makes a fancy-indexed full image copy.
        for t in range(dataset.n_frames):
            for c, source_c in enumerate(order):
                for z in range(0, dataset.shape[2], 16):
                    _check(cancel)
                    writer[t, c, z:z + 16] = dataset.data[t, source_c, z:z + 16]
        writer.flush()
    finally:
        writer._mmap.close()
    names = [dataset.channel_names[c] for c in order] if dataset.channel_names else []
    metadata = dict(axes="TCZYX", spacing=list(dataset.spacing), unit=unit, channel_names=names,
                    name=dataset.name)
    if dataset.frame_times is not None:metadata['frame_times']=list(dataset.frame_times)
    if dataset.time_origin:metadata['time_origin']=dataset.time_origin
    if position is not None:
        metadata["stitch_position_xyz"] = position
    _write_json(cache.with_suffix(".npy.json"), metadata)
    tile = dict(id=identifier, path=str(path), name=dataset.name, shape=list(dataset.shape),
                dtype=str(dataset.data.dtype), spacing=list(dataset.spacing), unit=unit, channel_names=names,
                position_xyz=position, position_source=position_source, cache_path=str(cache),
                input_files=before, channel_order=order)
    _unchanged(tile)
    _check(cancel)
    mapped = VolumeDataset(np.load(cache, mmap_mode="r", allow_pickle=False), spacing=dataset.spacing,
                           unit=unit, channel_names=names, source=str(path), name=dataset.name,
                           frame_times=dataset.frame_times,time_origin=dataset.time_origin)
    return tile, mapped


def stage_tiles(paths, workdir, *, channel_names=None, cancel=None, progress=None):
    """Return ordered tiles/datasets and all explicit positions, or None.

    channel_names fixes the canonical channel namespace, including the first
    tile. None uses the first input; [] requires all inputs to be unnamed.
    Caller owns a unique workdir. Failure returns no partial tileset; partial
    caches remain in that owned directory for the caller's eventual cleanup.
    """
    if channel_names is not None:
        channel_names = _names(channel_names)
    paths = list(dict.fromkeys(Path(p).expanduser().resolve() for p in paths))
    if not paths:
        raise ValueError("At least one tile is required")
    workdir = Path(workdir).expanduser().resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    tiles, datasets = [], []
    try:
        for index, path in enumerate(paths):
            _check(cancel)
            _emit(progress, "stage_loading", index=index, total=len(paths), path=str(path))
            tile, dataset = _stage_one(path, workdir, datasets[0] if datasets else None, cancel, channel_names)
            tiles.append(tile)
            datasets.append(dataset)
            _emit(progress, "stage_cached", index=index, completed=index + 1, total=len(paths), cache_path=tile["cache_path"])
        _check(cancel)
    except Exception:
        for dataset in datasets:
            _close_map(dataset.data)
        raise
    positions = [tile["position_xyz"] for tile in tiles]
    return dict(tiles=tiles, datasets=datasets,
                positions_xyz=positions if all(p is not None for p in positions) else None)


def _integer(value, label, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{label} must be an integer >= {minimum}")


def _params(params):
    if not isinstance(params, dict):
        raise ValueError("params must be a JSON object")
    result = {**_DEFAULTS, **params}
    if result["blend"] not in ("first", "max", "mean", "feather"):
        raise ValueError("Unsupported blend")
    if result["interpolation"] not in ("nearest", "linear"):
        raise ValueError("Unsupported interpolation")
    if result["dtype"] not in ("float32", "float64"):
        raise ValueError("Stitch dtype must be float32 or float64")
    if isinstance(result["fill_value"], bool) or not isinstance(result["fill_value"], (int, float)) or not np.isfinite(result["fill_value"]):
        raise ValueError("fill_value must be finite")
    block = result["block_shape"]
    if not isinstance(block, (list, tuple)) or len(block) != 3:
        raise ValueError("block_shape must contain positive ZYX integers")
    for v in block:
        _integer(v, "block_shape", 1)
    result["block_shape"] = list(block)
    if "layout" in result:
        layout = result["layout"]
        if not isinstance(layout, dict):
            raise ValueError("layout must be a JSON object")
        for key in ("rows", "columns"):
            _integer(layout.get(key), key, 1)
        if layout.get("pattern") not in ("snake_rows", "snake_columns", "rows", "columns"):
            raise ValueError("Invalid layout pattern")
        if layout.get("direction") not in ("right_down", "left_down", "right_up", "left_up"):
            raise ValueError("Invalid layout direction")
        overlap = np.asarray(layout.get("overlap"))
        if (overlap.shape != (2,) or overlap.dtype.kind not in "iuf" or not np.isfinite(overlap).all()
                or np.any(overlap < 0) or np.any(overlap >= 1)):
            raise ValueError("layout overlap must contain XY fractions in [0, 1)")
    registration = result["registration"]
    if registration is not None:
        if not isinstance(registration, dict) or set(registration) - set(_REGISTRATION):
            raise ValueError("registration must contain only the documented core parameters")
        registration = {**_REGISTRATION, **registration}
        for key in ("channel", "frame", "downsample"):
            _integer(registration[key], key, 1 if key == "downsample" else 0)
        for key in ("max_shift", "min_score"):
            value = registration[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or value < 0:
                raise ValueError(f"registration {key} must be finite and nonnegative")
        if registration["min_score"] > 1 or not isinstance(registration["allow_z"], bool):
            raise ValueError("Invalid min_score/allow_z")
        result["registration"] = registration
    return result


def _finite_json(value):
    """Recipes contain JSON metadata only, with no ndarray or nonfinite number."""
    if value is None or isinstance(value, (str, bool, int)):
        return
    if isinstance(value, float) and np.isfinite(value):
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _finite_json(item)
        return
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        for item in value.values():
            _finite_json(item)
        return
    raise ValueError("Recipe must contain finite JSON metadata only (no pixel arrays)")


def _recipe(record):
    if not isinstance(record, dict):
        raise ValueError("Recipe must be a JSON object")
    if set(record) - {"kind", "version", "paths", "positions_xyz", "params", "channel_names"}:
        raise ValueError("Recipe must follow the fixed version-1 metadata schema; no pixel fields")
    _finite_json(record)
    if record.get("kind") != "weiview_stitch_recipe" or type(record.get("version")) is not int or record["version"] != 1:
        raise ValueError("Unsupported stitch recipe kind/version")
    paths = record.get("paths")
    if not isinstance(paths, list) or not paths or any(not isinstance(p, str) or not p.strip() for p in paths):
        raise ValueError("Recipe paths must be a nonempty list of filenames")
    positions = _positions(record.get("positions_xyz"), len(paths))
    params = _params(record.get("params"))
    result = {**record, "positions_xyz": positions.tolist(), "params": params}
    if "channel_names" in record:
        result["channel_names"] = _names(record["channel_names"])
    return result


def save_recipe(path, record):
    """Write version-1 metadata JSON. Validation precedes modifying the file."""
    payload = dict(kind="weiview_stitch_recipe", version=1)
    payload.update(record)
    _write_json(path, _recipe(payload))


def load_recipe(path):
    """Validate finite coordinates, parameters and metadata without loading pixels."""
    return _recipe(json.loads(Path(path).read_text(encoding="utf-8")))


def _edges_csv(path, edges):
    keys = ["i", "j", "accepted", "score", "n_samples", "correction_xyz", "reason", "residual_xyz"]
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        for edge in edges:
            writer.writerow({k: json.dumps(edge[k], ensure_ascii=False) if isinstance(edge.get(k), (list, dict)) else edge.get(k) for k in keys})


def run_stitch(tileset, positions_xyz, output, *, registration=None, blend="feather",
               interpolation="linear", dtype="float64", fill_value=0.,
               block_shape=(8, 256, 256), cancel=None, progress=None):
    """Run real numerical owners into a new directory and persist every outcome.

    Returns a read-only result mmap, metadata record, run_dir, real project path
    and coverage_path. Exceptions propagate after the failure manifest is saved.
    """
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    run_id = "stitch-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:12]
    run_dir = output / run_id
    run_dir.mkdir()
    record = dict(id=run_id, kind="weiview_stitch_run", version=1, status="running",
                  started_at=datetime.now(timezone.utc).isoformat(), run_dir=str(run_dir))
    manifest = dict(version=1, kind="weiview_stitch_manifest", status="running", record=record)
    manifest_path = run_dir / "stitch_manifest.json"

    def persist():
        _write_json(manifest_path, _json(manifest))

    def core_progress(event):
        _check(cancel)
        _emit(progress, event.get("stage", "core"), **{k: v for k, v in event.items() if k != "stage"})

    writer = coverage = result_dataset = None
    persist()
    try:
        tiles, datasets = tileset["tiles"], tileset["datasets"]
        if not tiles or len(tiles) != len(datasets):
            raise ValueError("tiles/datasets must be nonempty and in matching order")
        positions = _positions(positions_xyz, len(tiles))
        params = _params(dict(registration=registration, blend=blend, interpolation=interpolation,
                              dtype=dtype, fill_value=fill_value, block_shape=block_shape))
        record.update(tiles=_json(tiles), paths=[t["path"] for t in tiles],
                      source_positions_xyz=positions.tolist(), params=params)
        persist()
        recipe_path = run_dir / "recipe.json"
        save_recipe(recipe_path, dict(paths=record["paths"], positions_xyz=positions.tolist(),
                                      channel_names=list(datasets[0].channel_names), params=params))
        _check(cancel)
        for tile, dataset in zip(tiles, datasets):
            _unchanged(tile)
            if tuple(tile["shape"]) != dataset.shape:
                raise ValueError("Staged dataset shape does not match tile metadata")
        from weiview.preprocessing.stitch_layout import mosaic_geometry, validate_datasets
        from weiview.preprocessing.stitch_fusion import fuse_tiles
        validate_datasets(datasets)
        reg = params["registration"]
        if reg is not None:
            if reg["channel"] >= datasets[0].n_channels or reg["frame"] >= datasets[0].n_frames:
                raise ValueError("Registration channel/frame outside dataset")
            from weiview.preprocessing.stitch_registration import register_tiles
            _emit(progress, "registration_started", run_dir=str(run_dir))
            registered = register_tiles(datasets, positions.copy(), **reg, cancel=cancel, progress=core_progress)
            positions = _positions(registered["positions_xyz"], len(tiles))
            record["registration"] = _json(registered)
        else:
            record["registration"] = dict(method="disabled", edges=[], components=[[i] for i in range(len(tiles))])
        record["positions_xyz"] = positions.tolist()
        record["edges"] = record["registration"]["edges"]
        _edges_csv(run_dir / "registration_edges.csv", record["edges"])
        persist()
        _check(cancel)
        geometry = mosaic_geometry([ds.shape[2:] for ds in datasets], positions, datasets[0].spacing)
        origin = _positions([geometry["origin_xyz"]], 1)[0].tolist()
        shape = (datasets[0].n_frames, datasets[0].n_channels, *(int(v) for v in geometry["shape_zyx"]))
        record.update(origin_xyz=origin, shape=list(shape), axes="TCZYX", spacing=list(datasets[0].spacing),
                      unit=datasets[0].unit, channel_names=list(datasets[0].channel_names), dtype=params["dtype"])
        persist()
        fused_path, coverage_path = run_dir / "fused.npy", run_dir / "coverage.npy"
        writer = np.lib.format.open_memmap(fused_path, mode="w+", dtype=params["dtype"], shape=shape)
        coverage = np.lib.format.open_memmap(coverage_path, mode="w+", dtype="uint32", shape=shape[2:])
        _emit(progress, "fusion_started", run_dir=str(run_dir))
        fused = fuse_tiles(datasets, positions.copy(), blend=params["blend"], interpolation=params["interpolation"],
                           dtype=params["dtype"], fill_value=params["fill_value"], block_shape=tuple(params["block_shape"]),
                           output=writer, coverage_output=coverage, cancel=cancel, progress=core_progress)
        record["report"] = _json(fused["report"])
        del fused
        writer.flush()
        coverage.flush()
        persist()
        _check(cancel)
        metadata = dict(axes="TCZYX", spacing=record["spacing"], unit=record["unit"],
                        channel_names=record["channel_names"], name="Stitched volume", stitch_position_xyz=origin)
        if datasets[0].frame_times is not None:metadata['frame_times']=list(datasets[0].frame_times)
        if datasets[0].time_origin:metadata['time_origin']=datasets[0].time_origin
        _write_json(fused_path.with_suffix(".npy.json"), metadata)
        result_dataset = VolumeDataset(np.load(fused_path, mmap_mode="r", allow_pickle=False), spacing=record["spacing"],
                                       unit=record["unit"], channel_names=record["channel_names"],
                                       source=str(fused_path), name="Stitched volume",
                                       frame_times=datasets[0].frame_times,time_origin=datasets[0].time_origin)
        project = run_dir / "result.weiview"
        record.update(project=str(project), coverage_path=str(coverage_path), fused_path=str(fused_path),
                      recipe_path=str(recipe_path))
        _emit(progress, "project_writing", run_dir=str(run_dir))
        _check(cancel)
        for tile in tiles:
            _unchanged(tile)
        record.update(status="ok", finished_at=datetime.now(timezone.utc).isoformat())
        save_project(project, result_dataset, dict(stitch_records=[record]))
        # Compression has committed the project. A stop requested during the
        # write leaves that result available once the input check passes.
        for tile in tiles:
            _unchanged(tile)
        manifest["status"] = "ok"
        persist()
        return dict(dataset=result_dataset, record=record, run_dir=str(run_dir), project=str(project), coverage_path=str(coverage_path))
    except Exception as exc:
        if result_dataset is not None:
            _close_map(result_dataset.data)
        status = "cancelled" if isinstance(exc, InterruptedError) else "error"
        record.update(status=status, finished_at=datetime.now(timezone.utc).isoformat(), error=f"{type(exc).__name__}: {exc}")
        manifest.update(status=status, error=record["error"])
        # A completed snapshot may exist if an input changed during compression.
        # Its state must agree with the failure manifest.
        project = run_dir / "result.weiview"
        if project.is_file():
            payload = json.loads(project.read_text(encoding="utf-8"))
            payload["state"]["stitch_records"] = [_json(record)]
            _write_json(project, payload)
        persist()
        raise
    finally:
        for array in (writer, coverage):
            if array is not None:
                array.flush()
                array._mmap.close()
