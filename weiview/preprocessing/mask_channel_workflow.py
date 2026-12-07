"""Qt-free mask-channel composition and staged, output-local export.

Numerical selection, distance transforms and exact casts belong to
``mask_channel_core``. This module owns TCZYX assembly and provenance only.
"""
import json
import os
from pathlib import Path
import shutil
import tempfile
from collections.abc import Mapping

import numpy as np

from weiview.data_io.data import VolumeDataset, save_dataset

_COPY_ELEMENTS = 262144
_OME_DTYPES = {"int8", "uint8", "int16", "uint16", "int32", "uint32", "float32", "float64"}


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("Mask channel cancelled")


def _index(value, limit, role):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or not 0 <= value < limit:
        raise ValueError(f"{role} must be an integer in [0, {limit})")
    return int(value)


def _blocks(array, cancel):
    flat = array.reshape(-1) if array.flags.c_contiguous else array.flat
    for start in range(0, array.size, _COPY_ELEMENTS):
        _check_cancel(cancel)
        yield start, flat[start:start + _COPY_ELEMENTS]


def _json_copy(value):
    # Deliberately no ndarray/NumPy-scalar fallback: records must already be JSON.
    return json.loads(json.dumps(value, ensure_ascii=False, allow_nan=False))


def _ranges(array, cancel):
    low = high = None
    nonfinite = 0
    for _, block in _blocks(array, cancel):
        finite = np.isfinite(block)
        nonfinite += int(block.size - np.count_nonzero(finite))
        values = block[finite]
        if values.size:
            lo, hi = values.min().item(), values.max().item()
            low = lo if low is None else min(low, lo)
            high = hi if high is None else max(high, hi)
    return low, high, nonfinite


def _validate_labels(labels, shape, ids, cancel):
    labels = np.asarray(labels)
    if labels.shape != shape or labels.dtype.kind not in "bui":
        raise ValueError("labels must be matching nonnegative integral/bool ZYX")
    for _, block in _blocks(labels, cancel):
        if labels.dtype.kind == "i" and np.any(block < 0):
            raise ValueError("labels must be nonnegative")
    if ids is not None:
        requested = []
        for value in ids:
            _check_cancel(cancel)
            if (isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer))
                    or not 0 < value <= np.iinfo(np.uint64).max):
                raise ValueError("ids must contain positive exact integers <= uint64")
            requested.append(int(value))
        ids = sorted(set(requested))
    return labels, ids


def _validate_prepared(prepared, parameters, dataset, ids, cancel):
    """Check cache structure/content; source identity is the host's responsibility."""
    from weiview.preprocessing.mask_channel_core import normalize_parameters
    try:
        if not isinstance(prepared, dict) or set(prepared) != {"frame", "result"}:
            raise ValueError("expected frame/result mapping")
        frame = _index(prepared["frame"], dataset.n_frames, "prepared frame")
        result = prepared["result"]
        if not isinstance(result, dict) or set(result) != {"data", "parameters", "summary"}:
            raise ValueError("expected Core result")
        canonical = normalize_parameters(result["parameters"])
        if result["parameters"] != canonical or canonical != parameters:
            raise ValueError("parameters differ from canonical configuration")
        data = result["data"]
        if (not isinstance(data, np.ndarray) or data.shape != dataset.shape[2:]
                or data.dtype.kind not in "buif"):
            raise ValueError("data shape/dtype mismatch")
        if parameters["mode"] != "intensity" and data.dtype != np.dtype(parameters["distance_dtype"]):
            raise ValueError("distance dtype differs from parameters")
        summary = _json_copy(result["summary"])
        if not isinstance(summary, dict) or summary.get("mode") != parameters["mode"] or summary.get("dtype") != data.dtype.name:
            raise ValueError("summary mode/dtype mismatch")
        lo, hi, nonfinite = _ranges(data, cancel)
        if (summary.get("finite_min") != lo or summary.get("finite_max") != hi
                or type(summary.get("nonfinite_count")) is not int
                or summary["nonfinite_count"] != nonfinite):
            raise ValueError("summary range/nonfinite count mismatch")
        count = summary.get("selected_voxel_count")
        if isinstance(count, bool) or not isinstance(count, int) or not 0 <= count <= data.size:
            raise ValueError("summary selected voxel count mismatch")
        selected, missing = summary.get("selected_ids"), summary.get("missing_ids")
        for values in (selected, missing):
            if (not isinstance(values, list)
                    or any(type(value) is not int or not 0 < value <= 2**64 - 1 for value in values)
                    or values != sorted(set(values))):
                raise ValueError("summary IDs must be sorted unique positive integers")
        if set(selected).intersection(missing) or bool(count) != bool(selected) or len(selected) > count:
            raise ValueError("summary selected/missing IDs and voxel count disagree")
        if (ids is not None and sorted(selected + missing) != ids) or (ids is None and missing):
            raise ValueError("summary IDs differ from requested IDs")
        role = "source_intensity" if parameters["mode"] == "intensity" else "physical_distance"
        if (summary.get("unit_role") != role or not isinstance(summary.get("geometry_definition"), str)
                or not summary["geometry_definition"]):
            raise ValueError("summary geometry/unit role mismatch")
        return frame, result
    except (ValueError, TypeError, KeyError, OverflowError) as exc:
        raise ValueError(f"Invalid prepared result: {exc}") from exc


def _common_dtype(arrays, cancel):
    """Ask Core to prove actual values fit, without casting a whole raw channel."""
    from weiview.preprocessing.mask_channel_core import lossless_cast
    kinds = {array.dtype.kind for array in arrays}
    common = np.result_type(*(array.dtype for array in arrays))
    candidates = [common]
    if "f" in kinds:
        candidates.append(np.dtype("float64"))
        candidates = [dtype for dtype in candidates if dtype.kind == "f"]
    else:
        candidates += [np.dtype("int64"), np.dtype("uint64")]
    tried = set()
    for dtype in candidates:
        if dtype.str in tried:
            continue
        tried.add(dtype.str)
        try:
            for array in arrays:
                if array.dtype == dtype:
                    continue  # Identity needs no value-dependent cast proof.
                for _, block in _blocks(array, cancel):
                    lossless_cast(block, dtype, cancel=cancel)
        except ValueError:
            continue
        return dtype
    raise ValueError("No lossless common dtype for append; use standalone export (append=False)")


def _copy_exact(target, source, dtype, cancel):
    from weiview.preprocessing.mask_channel_core import lossless_cast
    flat = target.reshape(-1)
    for start, block in _blocks(source, cancel):
        cast = lossless_cast(block, dtype, cancel=cancel)
        flat[start:start + cast.size] = cast


def build_channel(dataset, labels, parameters, *, frame, ids=None, name="Derived channel",
                  prepared=None, append=True, cancel=None, progress=None):
    """Build one derived channel, retaining source metadata and exact raw values.

    ``progress(completed, total)`` reports filled frames. Object scope leaves
    other derived frames zero; all scope repeats the same labels in every T.
    Prepared intensity is reused only at its frame; distance at any valid T.
    """
    from weiview.preprocessing.mask_channel_core import compute_channel, normalize_parameters
    _check_cancel(cancel)
    if not isinstance(dataset, VolumeDataset):
        raise TypeError("dataset must be a VolumeDataset")
    p = normalize_parameters(parameters)
    frame = _index(frame, dataset.n_frames, "frame")
    channel = _index(p["source_channel"], dataset.n_channels, "source channel")
    if not isinstance(append, bool) or not isinstance(name, str):
        raise ValueError("append must be bool and name must be text")
    if isinstance(labels,Mapping):
        from weiview.spots.spot_mask import _build_spot_channel
        return _build_spot_channel(dataset,labels,p,frame=frame,ids=ids,name=name,prepared=prepared,
                                   append=append,cancel=cancel,progress=progress)
    labels, ids = _validate_labels(labels, dataset.shape[2:], ids, cancel)
    cache_frame, cache = (None, None) if prepared is None else _validate_prepared(prepared, p, dataset, ids, cancel)
    frames = list(range(dataset.n_frames)) if p["frames"] == "all" else [frame]
    distance = p["mode"] != "intensity"
    def numeric_volume(t):
        volume = dataset.volume(t, channel)
        if volume.dtype.kind == "b":
            # Intensity uses logical 0/1 even with noncanonical bool bytes.
            # Distance does not inspect the intensity values, so a view suffices.
            return volume.view(np.uint8) if distance else volume.astype(np.uint8)
        return volume
    reused = False
    results = {}
    if distance:
        reused = cache is not None
        volume = numeric_volume(frame)
        result = cache if reused else compute_channel(volume, labels, dataset.spacing,
                                                       p, ids=ids, cancel=cancel)
        results = dict.fromkeys(frames, result)
    elif append:
        # Fixed geometry gives the same active constants in every T. Proving
        # all raw values plus one result fit therefore covers every later T.
        # Numerical values and casts still come exclusively from Core.
        seed_frame = cache_frame if cache is not None and cache_frame in frames else frames[0]
        reused = cache is not None and seed_frame == cache_frame
        results[seed_frame] = cache if reused else compute_channel(numeric_volume(seed_frame), labels,
                                                                  dataset.spacing, p, ids=ids, cancel=cancel)
    else:
        # Standalone intensity may discard unrepresentable raw values; retain
        # only Core results for exact dtype negotiation, never the raw TC data.
        for t in frames:
            _check_cancel(cancel)
            if cache is not None and t == cache_frame:
                result, reused = cache, True
            else:
                result = compute_channel(numeric_volume(t), labels, dataset.spacing, p, ids=ids, cancel=cancel)
            results[t] = result
    arrays = [result["data"] for index, result in results.items() if not distance or index == frames[0]]
    if append:
        # Views only; the Core cast checks and copies at most _COPY_ELEMENTS.
        arrays = [dataset.volume(t, c) for t in range(dataset.n_frames) for c in range(dataset.n_channels)] + arrays
    dtype = _common_dtype(arrays, cancel)
    del arrays
    _check_cancel(cancel)
    channel_index = dataset.n_channels if append else 0
    shape = (dataset.n_frames, channel_index + 1, *dataset.shape[2:])
    output = np.empty(shape, dtype=dtype)
    output[:, channel_index] = 0
    if append:
        for t in range(dataset.n_frames):
            for c in range(dataset.n_channels):
                _copy_exact(output[t, c], dataset.volume(t, c), dtype, cancel)
    summaries = []
    for completed, t in enumerate(frames, 1):
        _check_cancel(cancel)
        result = results.get(t)
        if result is None:
            result = compute_channel(numeric_volume(t), labels, dataset.spacing, p, ids=ids, cancel=cancel)
        _copy_exact(output[t, channel_index], result["data"], dtype, cancel)
        summaries.append({"frame": t, "summary": _json_copy(result["summary"])})
        if not distance:
            results.pop(t, None)
        if progress is not None:
            progress(completed, len(frames))
    _check_cancel(cancel)
    names = (list(dataset.channel_names) or [f"C{c + 1}" for c in range(dataset.n_channels)]) if append else []
    derived = VolumeDataset(output, dataset.spacing, dataset.unit, names + [name], dataset.source, dataset.name,
                            frame_times=dataset.frame_times,time_origin=dataset.time_origin)
    record = {
        "schema_version": 1, "kind": "mask_channel", "mode": p["mode"], "parameters": p,
        "source": {"source": str(dataset.source), "name": dataset.name, "channel": channel,
                   "channel_name": (dataset.channel_names or [f"C{c + 1}" for c in range(dataset.n_channels)])[channel],
                   "shape": list(dataset.shape), "dtype": dataset.data.dtype.name},
        "object_frame": frame, "frames": frames, "frame_scope": p["frames"],
        "geometry": "same label geometry at every filled frame", "requested_ids": ids,
        "spacing_xyz": list(dataset.spacing), "unit": dataset.unit,
        "value_unit": dataset.unit if distance else "source intensity",
        "value_unit_role": "physical_distance" if distance else "intensity",
        "append": append, "channel_index": channel_index, "channel_name": name,
        "shape": list(output.shape), "dtype": dtype.name, "data_bytes": int(output.nbytes),
        "channel_bytes": int(output[:, channel_index].nbytes), "reused_prepared": reused,
        "frame_summaries": summaries,
    }
    return {"dataset": derived, "record": _json_copy(record)}


def export_channel(path, dataset, record, *, cancel=None):
    """Stage all bytes before publishing; each replace is atomic, not a transaction.

    Before the first replace cancellation preserves all prior files. After that
    boundary a failure/cancellation can leave some published companions; no
    rollback or multi-file atomicity is promised. Only this call's stage is
    removed; a newly created empty output ``temp`` is removed when possible.
    """
    _check_cancel(cancel)
    path = Path(path)
    extension = path.suffix.lower()
    if extension not in (".npy", ".npz", ".tif", ".tiff"):
        raise ValueError(f"Unsupported export format: {extension or '(no extension)'}")
    if not isinstance(dataset, VolumeDataset):
        raise TypeError("dataset must be a VolumeDataset")
    if extension in (".tif", ".tiff") and dataset.data.dtype.name not in _OME_DTYPES:
        raise ValueError(f"OME-TIFF cannot losslessly store {dataset.data.dtype}; use NPY or NPZ")
    encoded = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    # save_dataset's calibration metadata must also serialize before any target
    # or stage creation (including for TIFF, whose metadata encoder differs).
    _json_copy({"spacing": dataset.spacing, "unit": dataset.unit,
                "channel_names": dataset.channel_names, "name": dataset.name})
    if not isinstance(record, dict):
        raise ValueError("record must be a JSON dictionary")
    if not path.parent.is_dir():
        raise ValueError("Export parent directory must already exist")
    targets = [path]
    if extension == ".npy":
        targets.append(Path(str(path) + ".json"))
    targets.append(Path(str(path) + ".mask.json"))
    if any(target.exists() and not target.is_file() for target in targets):
        raise ValueError("Export target/sidecars must be files")
    _check_cancel(cancel)
    temp_root = path.parent / "temp"
    created_temp = False
    stage = None
    try:
        try:
            temp_root.mkdir()
            created_temp = True
        except FileExistsError:
            if not temp_root.is_dir():
                raise ValueError("Export temp path is not a directory")
        stage = Path(tempfile.mkdtemp(prefix="mask-channel-", dir=temp_root))
        staged_path = stage / path.name
        save_dataset(staged_path, dataset)
        (stage / targets[-1].name).write_text(encoded, encoding="utf-8")
        _check_cancel(cancel)
        for target in targets:
            _check_cancel(cancel)
            os.replace(stage / target.name, target)
        return targets
    finally:
        if stage is not None:
            # mkdtemp returned this exact, private child; no shared root walk.
            shutil.rmtree(stage)
        if created_temp:
            try:
                temp_root.rmdir()
            except OSError:
                pass  # Another exporter may have added its own child.
