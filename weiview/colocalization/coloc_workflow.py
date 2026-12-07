"""Qt-free colocalization workflow and portable v1 IO.

Dataset pixels are TCZYX, ROI bounds and block sizes are XYZ. Numerical work is
imported only when a pair is analyzed. See docs/COLOC_WORKFLOW_CORE.md.
"""
import csv
import io
import json
import math
from numbers import Integral, Real
from pathlib import Path

import numpy as np

from weiview.analysis.presets import _unit_key

__all__ = ["ColocCancelled", "AutomaticThresholdError", "validate_parameters", "source_context", "build_coloc",
           "save_parameters", "load_parameters", "resolve_parameters", "export_results"]


class AutomaticThresholdError(ValueError):
    """One frame cannot be estimated; expose its identity to the host UI."""
    def __init__(self,frame,reason):
        self.frame=int(frame);self.reason=str(reason)
        super().__init__(f"Automatic threshold estimation failed at T={frame} (zero-based): {reason}")

_DEFAULTS = dict(threshold_a=0., threshold_b=0., threshold_mode="manual",
    frames="current", frame=0, roi=None, mask_kind="none", mask_channel=0,
    mask_threshold=0., mask_object_id=None, randomizations=0,
    block_xyz=(3, 3, 3), seed=0, max_samples=None, bins=128)
_CORE_FIELDS = ("metrics", "histogram", "edges_a", "edges_b", "automatic", "randomization")


class ColocCancelled(RuntimeError):
    """The entire workflow was cancelled; no partial result is returned."""


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise ColocCancelled("Colocalization workflow cancelled")


def _analyze_pair(*args, **kwargs):
    from weiview.colocalization.coloc_core import ColocCancelled as CoreCancelled, analyze_pair
    try:
        return analyze_pair(*args, **kwargs)
    except CoreCancelled as exc:
        raise ColocCancelled(str(exc)) from exc


def _integer(value, field, minimum=0, maximum=None):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
            or value < minimum or (maximum is not None and value > maximum)):
        raise ValueError(f"{field} must be an integer >= {minimum}"
                         + (f" and <= {maximum}" if maximum is not None else ""))
    return int(value)


def _number(value, field, positive=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{field} must be a finite number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{field} must be a finite number") from exc
    if not math.isfinite(result) or (positive and result <= 0):
        raise ValueError(f"{field} must be finite" + (" and positive" if positive else ""))
    return result


def _sequence(value, field, length):
    if not isinstance(value, (list, tuple, np.ndarray)) or np.ndim(value) == 0 or len(value) != length:
        raise ValueError(f"{field} must contain {length} items")
    return value


def _roi(value):
    if value is None:
        return None
    bounds = []
    for pair in _sequence(value, "roi", 3):
        low, high = [_integer(v, "roi") for v in _sequence(pair, "roi pair", 2)]
        if high < low:
            raise ValueError("roi upper bound must be >= lower bound")
        bounds.append([low, high])
    return bounds


def _parameters(params):
    if not isinstance(params, dict):
        raise ValueError("parameters must be a dict")
    p = {key: params.get(key, default) for key, default in _DEFAULTS.items()}
    for field in ("channel_a", "channel_b"):
        p[field] = _integer(params.get(field), field)
    if p["channel_a"] == p["channel_b"]:
        raise ValueError("channel_a and channel_b must be distinct")
    for field, choices in (("threshold_mode", ("manual", "auto")),
                           ("frames", ("current", "all")),
                           ("mask_kind", ("none", "channel", "object"))):
        if p[field] not in choices:
            raise ValueError(f"{field} must be one of {choices}")
    for field in ("threshold_a", "threshold_b", "mask_threshold"):
        p[field] = _number(p[field], field)
    p["frame"] = _integer(p["frame"], "frame") if p["frames"] == "current" else None
    p["roi"] = _roi(p["roi"])
    p["mask_channel"] = _integer(p["mask_channel"], "mask_channel")
    if p["mask_object_id"] is not None:
        p["mask_object_id"] = _integer(p["mask_object_id"], "mask_object_id", 1)
    if p["mask_kind"] == "object":
        if p["frames"] == "all":
            raise ValueError("object mask supports only the current frame")
        if p["mask_object_id"] is None:
            raise ValueError("mask_object_id is required for object mask")
    p["randomizations"] = _integer(p["randomizations"], "randomizations")
    if 0 < p["randomizations"] < 10:
        raise ValueError("randomizations must be 0 or >= 10")
    p["block_xyz"] = [_integer(v, "block_xyz", 1)
                       for v in _sequence(p["block_xyz"], "block_xyz", 3)]
    p["seed"] = _integer(p["seed"], "seed", 0, 2**32 - 1)
    p["bins"] = _integer(p["bins"], "bins", 1)
    if p["max_samples"] is not None:
        p["max_samples"] = _integer(p["max_samples"], "max_samples", 2)
    return p


def _domain_parameters(p, shape, n_frames, n_channels=None):
    if p["frame"] is not None and p["frame"] >= n_frames:
        raise ValueError("frame is outside dataset time range")
    if n_channels is not None:
        fields = ["channel_a", "channel_b"]
        if p["mask_kind"] == "channel":
            fields.append("mask_channel")
        for field in fields:
            if p[field] >= n_channels:
                raise ValueError(f"{field} is outside dataset channel range")
    if p["roi"] is not None:
        for pair, size in zip(p["roi"], shape[::-1]):
            if pair[1] >= size:
                raise ValueError("roi is outside dataset XYZ shape")


def validate_parameters(dataset, params):
    """Return detached JSON parameters; A/B must be explicitly selected.

    Inactive mask controls are retained, but only an active channel mask is
    checked against dataset channels. Unknown controls are not carried forward.
    """
    p = _parameters(params)
    _domain_parameters(p, dataset.shape[-3:], dataset.n_frames, dataset.n_channels)
    return p


def _dataset_channel(dataset, index):
    name = dataset.channel_names[index] if dataset.channel_names else None
    result = {"index": int(index), "name": name if name and name.strip() else None}
    if result["name"] is not None and dataset.channel_names.count(name) != 1:
        result["ambiguous"] = True
    return result


def source_context(dataset, params):
    """Record geometry and selected identities without tying them to C count."""
    p = validate_parameters(dataset, params)
    return dict(source=str(dataset.source), shapeZYX=[int(v) for v in dataset.shape[-3:]],
        n_frames=int(dataset.n_frames), spacingXYZ=[float(v) for v in dataset.spacing],
        unit=dataset.unit.strip(), channel_a=_dataset_channel(dataset, p["channel_a"]),
        channel_b=_dataset_channel(dataset, p["channel_b"]),
        mask_channel=_dataset_channel(dataset, p["mask_channel"]) if p["mask_kind"] == "channel" else None)


def _object_labels(label_input, p, shape):
    if not isinstance(label_input, dict):
        raise ValueError("label_input must be a captured dict with id, frame and labels")
    identity = _integer(label_input.get("id"), "label_input.id", 1)
    frame = _integer(label_input.get("frame"), "label_input.frame")
    if identity != p["mask_object_id"] or frame != p["frame"]:
        raise ValueError("label_input id/frame does not match the selected object/current frame")
    labels = np.asarray(label_input.get("labels"))
    if labels.shape != tuple(shape) or labels.dtype.kind not in "iu" or np.any(labels < 0):
        raise ValueError("label_input.labels must have full ZYX shape and nonnegative integer IDs")
    return labels


def _frame_seed(seed, frame):
    return int(np.random.SeedSequence([seed, frame]).generate_state(1, dtype=np.uint32)[0])


def build_coloc(dataset, params, *, label_input=None, cancel=None):
    """Calculate a complete TZYX uint8 result without changing dataset or labels.

    Cancellation at workflow/core boundaries raises ColocCancelled. The returned
    frame records retain density/statistics but never a duplicate voxel mask.
    """
    _check_cancel(cancel)
    p = validate_parameters(dataset, params)
    context = source_context(dataset, p)
    shape = tuple(dataset.shape[-3:])
    labels = _object_labels(label_input, p, shape) if p["mask_kind"] == "object" else None
    roi_slices = (tuple(slice(lo, hi + 1) for lo, hi in p["roi"][::-1])
                  if p["roi"] is not None else None)
    times = range(dataset.n_frames) if p["frames"] == "all" else [p["frame"]]
    _check_cancel(cancel)
    coloc = np.zeros((dataset.n_frames, *shape), dtype=np.uint8)
    records = []
    for t in times:
        _check_cancel(cancel)
        a, b = dataset.volume(t, p["channel_a"]), dataset.volume(t, p["channel_b"])
        domain = None
        if roi_slices is not None:
            domain = np.zeros(shape, dtype=bool)
            domain[roi_slices] = True
        if p["mask_kind"] == "channel":
            channel = dataset.volume(t, p["mask_channel"])
            selection = np.isfinite(channel) & (channel > p["mask_threshold"])
            if domain is None:
                domain = selection
            else:
                domain &= selection
        elif labels is not None:
            if domain is None:
                domain = labels > 0
            else:
                domain &= labels > 0
        _check_cancel(cancel)
        seed = _frame_seed(p["seed"], t)
        pair = _analyze_pair(a, b, p["threshold_a"], p["threshold_b"], mask=domain,
            auto=p["threshold_mode"] == "auto", bins=p["bins"],
            randomizations=p["randomizations"], block_shape=tuple(p["block_xyz"][::-1]),
            seed=seed, max_samples=p["max_samples"], cancel=cancel)
        _check_cancel(cancel)
        if p["threshold_mode"] == "auto" and pair["automatic"]["status"] != "ok":
            reason = pair["automatic"].get("reason") or pair["automatic"]["status"]
            raise AutomaticThresholdError(t,reason)
        coloc[t] = pair["mask"]
        records.append(dict(frame=int(t), seed=seed, **{key: pair[key] for key in _CORE_FIELDS}))
    _check_cancel(cancel)
    return dict(context=context, parameters=p, frames=records, coloc=coloc)


def _context_channel(value, field):
    if not isinstance(value, dict):
        raise ValueError(f"context.{field} must contain index and name")
    index = _integer(value.get("index"), f"context.{field}.index")
    name = value.get("name")
    if name is not None and not isinstance(name, str):
        raise ValueError(f"context.{field}.name must be a string or null")
    result = dict(index=index, name=name if name and name.strip() else None)
    if "ambiguous" in value:
        if not isinstance(value["ambiguous"], (bool, np.bool_)):
            raise ValueError(f"context.{field}.ambiguous must be boolean")
        if value["ambiguous"]:
            result["ambiguous"] = True
    return result


def _context(value, p):
    if not isinstance(value, dict):
        raise ValueError("context must be a dict")
    if not isinstance(value.get("source"), str):
        raise ValueError("context.source must be a string")
    unit = value.get("unit")
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("context.unit must be a nonempty string")
    result = dict(source=value["source"], unit=unit.strip(),
        shapeZYX=[_integer(v, "context.shapeZYX", 1)
                  for v in _sequence(value.get("shapeZYX"), "context.shapeZYX", 3)],
        n_frames=_integer(value.get("n_frames"), "context.n_frames", 1),
        spacingXYZ=[_number(v, "context.spacingXYZ", positive=True)
                    for v in _sequence(value.get("spacingXYZ"), "context.spacingXYZ", 3)],
        mask_channel=None)
    for field in ("channel_a", "channel_b", "mask_channel"):
        if field == "mask_channel" and p["mask_kind"] != "channel":
            continue
        result[field] = _context_channel(value.get(field), field)
        if result[field]["index"] != p[field]:
            raise ValueError(f"context.{field}.index does not match parameters.{field}")
    _domain_parameters(p, result["shapeZYX"], result["n_frames"])
    return result


def _payload(payload):
    if not isinstance(payload, dict) or _integer(payload.get("version"), "version", 1, 1) != 1:
        raise ValueError("parameter payload version must be 1")
    if payload.get("kind") != "coloc_workflow":
        raise ValueError("parameter payload kind must be coloc_workflow")
    p = _parameters(payload.get("parameters"))
    return dict(version=1, kind="coloc_workflow", parameters=p,
                context=_context(payload.get("context"), p))


def save_parameters(path, params, context):
    """Validate before writing a UTF-8 v1 payload; return its path as a string."""
    payload = _payload(dict(version=1, kind="coloc_workflow", parameters=params, context=context))
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2)
    Path(path).write_text(text + "\n", encoding="utf-8")
    return str(path)


def load_parameters(path):
    """Read/validate a v1 payload; no saved ROI, time or object is applied here."""
    return _payload(json.loads(Path(path).read_text(encoding="utf-8")))


def _resolve_channel(dataset, ref, field):
    name = ref["name"]
    if ref.get("ambiguous"):
        raise ValueError(f"{field} source channel name {name!r} is ambiguous; reselect explicitly")
    if name is None:
        raise ValueError(f"{field} has no channel name; select a channel explicitly")
    matches = [i for i, candidate in enumerate(dataset.channel_names) if candidate == name]
    if len(matches) != 1:
        reason = "ambiguous" if matches else "missing"
        raise ValueError(f"{field} channel name {name!r} is {reason}; select explicitly")
    return matches[0]


def resolve_parameters(dataset, payload, *, frame=0):
    """Map unique channel names/standard units; clear ROI and use caller time.

    Object IDs are local to a source/geometry. A different or unidentifiable
    source requires explicit reselection; the selected object is never guessed.
    """
    payload = _payload(payload)
    p, old = payload["parameters"], payload["context"]
    if _unit_key(old["unit"]) != _unit_key(dataset.unit.strip()):
        raise ValueError("unit mismatch; convert physical parameters explicitly before reuse")
    for field in ("channel_a", "channel_b", "mask_channel"):
        if field != "mask_channel" or p["mask_kind"] == "channel":
            p[field] = _resolve_channel(dataset, old[field], field)
    p["roi"] = None
    p["frame"] = frame if p["frames"] == "current" else None
    if p["mask_kind"] == "object":
        same_source = (bool(old["source"]) and old["source"] == str(dataset.source)
            and old["shapeZYX"] == list(dataset.shape[-3:])
            and old["n_frames"] == dataset.n_frames
            and old["spacingXYZ"] == list(dataset.spacing))
        if not same_source:
            raise ValueError("mask_object_id belongs to another/unknown source; reselect the object")
    return validate_parameters(dataset, p)


def _json_value(value):
    """Detach NumPy metadata and represent undefined floating values by null."""
    if isinstance(value, np.ndarray):
        return _json_value(value.tolist())
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def export_results(path, result):
    """Write sibling JSON metadata and CSV metrics, returning [json, csv] paths.

    No full voxel mask, histogram or density edges are serialized. Undefined
    numerical metadata becomes JSON null / an empty CSV cell.
    """
    json_path, csv_path = Path(path).with_suffix(".json"), Path(path).with_suffix(".csv")
    frames = []
    for row in result["frames"]:
        frame = {key: row[key] for key in ("frame", "metrics", "automatic", "randomization")}
        frame["seed"] = (row["seed"] if "seed" in row
                         else _frame_seed(result["parameters"]["seed"], row["frame"]))
        frames.append(frame)
    metadata = _json_value(dict(context=result["context"], parameters=result["parameters"], frames=frames))
    text = json.dumps(metadata, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    rows = [dict(row["metrics"], frame=row["frame"], seed=row["seed"]) for row in metadata["frames"]]
    columns = ["frame", "seed"] + list(dict.fromkeys(k for row in rows for k in row if k not in ("frame", "seed")))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v, ensure_ascii=False, allow_nan=False)
                         if isinstance(v, (dict, list)) else v for k, v in row.items()})
    json_path.write_text(text, encoding="utf-8")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        handle.write(stream.getvalue())
    return [str(json_path), str(csv_path)]
