"""Portable v1 cell parameters and borrowed scene references; no GUI or analysis.

Arrays use full dataset ZYX geometry, spot centers use physical XYZ coordinates,
and ROI is only an inert record. Resolution never changes pixels or objects.
"""

import json
import math
from numbers import Integral, Real
from pathlib import Path

import numpy as np

from weiview.data_io.data import sample_range


__all__ = ["default_cell_recipe", "validate_cell_recipe", "save_cell_recipe",
           "load_cell_recipe", "resolve_cell_recipe"]

_MODES = {"body", "body_nuclei", "body_vesicles", "all"}


def _record(value, field, keys):
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be an object")
    unknown = value.keys() - keys
    if unknown:
        raise ValueError(f"unknown {field} fields: {', '.join(sorted(map(str, unknown)))}")
    return value


def _number(value, field, *, minimum=None, positive=False, integer=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{field} must be a finite number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if (not finite or (minimum is not None and value < minimum)
            or (positive and value <= 0)):
        raise ValueError(f"{field} is outside its finite physical range")
    if integer:
        if value != int(value):
            raise ValueError(f"{field} must be an integer")
        return int(value)
    return float(value)


def _index(value, field):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer")
    return int(value)


def _name(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def _channel(value, field):
    value = _record(value, field, {"index", "name"})
    index = _index(value.get("index"), f"{field}.index")
    if "name" not in value:
        raise ValueError(f"{field}.name is required (string or null)")
    name = value["name"]
    if name is not None and not isinstance(name, str):
        raise ValueError(f"{field}.name must be a string or null")
    return {"index": index, "name": name if name and name.strip() else None}


def _import_ref(value, field, kinds):
    if value is None:
        return None
    value = _record(value, field, {"name", "kind"})
    name = _name(value.get("name"), f"{field}.name")
    kind = value.get("kind")
    if not isinstance(kind, str) or kind not in kinds:
        raise ValueError(f"{field}.kind must be one of {', '.join(sorted(kinds))}")
    return {"name": name, "kind": kind}


def _body(value):
    value = _record(value, "body", {"channel", "mode", "threshold", "sigma",
        "background_sigma", "seed_distance", "min_voxels", "import_object"})
    mode = value.get("mode", "cytoplasm")
    if not isinstance(mode, str) or mode not in {"cytoplasm", "membrane"}:
        raise ValueError("body.mode must be cytoplasm or membrane")
    result = {
        "channel": _channel(value.get("channel"), "body.channel"), "mode": mode,
        "threshold": _number(value.get("threshold"), "body.threshold"),
        "sigma": _number(value.get("sigma", 0), "body.sigma", minimum=0),
        "background_sigma": _number(value.get("background_sigma", 0),
                                    "body.background_sigma", minimum=0),
        "seed_distance": _number(value.get("seed_distance", 5),
                                 "body.seed_distance", positive=True),
        "min_voxels": _number(value.get("min_voxels", 20), "body.min_voxels",
                              minimum=0, integer=True),
    }
    if 'import_object' in value:
        result['import_object']=_import_ref(value['import_object'],'body.import_object',{'surface','cells'})
    return result


def _nuclei(value):
    if value is None:
        return None
    value = _record(value, "nuclei", {"channel", "threshold", "sigma",
        "background_sigma", "split_distance", "min_voxels", "import_object"})
    return {
        "channel": _channel(value.get("channel"), "nuclei.channel"),
        "threshold": _number(value.get("threshold"), "nuclei.threshold"),
        "sigma": _number(value.get("sigma", 0), "nuclei.sigma", minimum=0),
        "background_sigma": _number(value.get("background_sigma", 0),
                                    "nuclei.background_sigma", minimum=0),
        "split_distance": _number(value.get("split_distance", 0),
                                  "nuclei.split_distance", minimum=0),
        "min_voxels": _number(value.get("min_voxels", 20), "nuclei.min_voxels",
                              minimum=0, integer=True),
        "import_object": _import_ref(value.get("import_object"),
                                     "nuclei.import_object", {"surface", "cells"}),
    }


def _vesicles(values):
    if not isinstance(values, (list, tuple)):
        raise ValueError("vesicles must be a list")
    result, names = [], set()
    for i, value in enumerate(values):
        field = f"vesicles[{i}]"
        value = _record(value, field, {"name", "channel", "diameter", "threshold",
                                       "background_sigma", "import_object"})
        name = _name(value.get("name"), f"{field}.name").strip()
        if name in names:
            raise ValueError(f"{field}.name must be distinct; duplicate {name!r}")
        names.add(name)
        result.append({
            "name": name, "channel": _channel(value.get("channel"), f"{field}.channel"),
            "diameter": _number(value.get("diameter"), f"{field}.diameter", positive=True),
            "threshold": _number(value.get("threshold"), f"{field}.threshold"),
            "background_sigma": _number(value.get("background_sigma", 0),
                                        f"{field}.background_sigma", minimum=0),
            "import_object": _import_ref(value.get("import_object"),
                                         f"{field}.import_object", {"spots"}),
        })
    return result


def _roi(value):
    if value is None:
        return None
    value = _record(value, "roi", {"bounds", "apply"})
    if value.get("apply") is not False:
        raise ValueError("roi.apply must be false; cropping requires explicit caller opt-in")
    bounds = value.get("bounds")
    if not isinstance(bounds, (list, tuple)) or len(bounds) != 3:
        raise ValueError("roi.bounds must contain three inclusive XYZ pairs")
    result = []
    for pair in bounds:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError("roi.bounds must contain three inclusive XYZ pairs")
        low, high = (_index(v, "roi.bounds") for v in pair)
        if high < low:
            raise ValueError("roi.bounds upper limit must be at least its lower limit")
        result.append([low, high])
    return {"bounds": result, "apply": False}


def validate_cell_recipe(recipe) -> dict:
    """Return a detached JSON-ready v1 recipe, or raise a field-specific ValueError.

    Thresholds, source identities and vesicle diameters are required. Optional
    controls default to the numerical APIs' values, in the declared unit.
    Stored inactive components are validated but are not required by the mode.
    """
    recipe = _record(recipe, "recipe", {"version", "unit", "mode", "body",
                                        "nuclei", "vesicles", "roi"})
    version = recipe.get("version")
    if isinstance(version, bool) or not isinstance(version, Integral) or version != 1:
        raise ValueError("version must be integer 1")
    unit = _name(recipe.get("unit"), "unit").strip()
    mode = recipe.get("mode")
    if not isinstance(mode, str) or mode not in _MODES:
        raise ValueError("mode must be body, body_nuclei, body_vesicles or all")
    body = _body(recipe.get("body"))
    nuclei = _nuclei(recipe.get("nuclei"))
    vesicles = _vesicles(recipe.get("vesicles", []))
    if mode in {"body_nuclei", "all"} and nuclei is None:
        raise ValueError(f"nuclei are required for mode {mode}")
    if mode in {"body_vesicles", "all"} and not vesicles:
        raise ValueError(f"vesicles must contain at least one type for mode {mode}")
    return {"version": 1, "unit": unit, "mode": mode, "body": body,
            "nuclei": nuclei, "vesicles": vesicles, "roi": _roi(recipe.get("roi"))}


def _dataset_channel(dataset, index, field):
    index = _index(index, f"{field}.index")
    if index >= dataset.n_channels:
        raise ValueError(f"{field} index {index} is outside the dataset channel range")
    names = dataset.channel_names
    channel = _channel({"index": index, "name": names[index] if names else None}, field)
    if channel["name"] is not None and names.count(channel["name"]) != 1:
        raise ValueError(f"{field} name {channel['name']!r} is ambiguous")
    return channel


def default_cell_recipe(dataset, body_channel=0) -> dict:
    """Build defaults from a VolumeDataset, sampling frame zero only.

    The caller supplies its current body channel (otherwise zero). Channel one
    supplies nuclei when available; no vesicle type is guessed. Seed distance
    is five times the smallest XYZ spacing; thresholds bisect sampled ranges.
    """
    body_source = _dataset_channel(dataset, body_channel, "body.channel")

    def threshold(channel):
        low, high = sample_range(dataset.volume(0, channel))
        return low * 0.5 + high * 0.5

    nuclei = None
    if dataset.n_channels > 1:
        nuclei = {"channel": _dataset_channel(dataset, 1, "nuclei.channel"),
                  "threshold": threshold(1)}
    return validate_cell_recipe({
        "version": 1, "unit": dataset.unit,
        "mode": "body_nuclei" if nuclei is not None else "body",
        "body": {"channel": body_source, "threshold": threshold(body_source["index"]),
                 "seed_distance": 5 * min(dataset.spacing)},
        "nuclei": nuclei, "vesicles": [], "roi": None,
    })


def save_cell_recipe(path, recipe):
    """Validate before writing UTF-8 JSON. Filesystem errors propagate."""
    text = json.dumps(validate_cell_recipe(recipe), ensure_ascii=False,
                      allow_nan=False, indent=2)
    Path(path).write_text(text + "\n", encoding="utf-8")


def load_cell_recipe(path) -> dict:
    """Read UTF-8 JSON and return the validated recipe."""
    return validate_cell_recipe(json.loads(Path(path).read_text(encoding="utf-8")))


def _unit_key(unit):
    unit = _name(unit, "dataset.unit").strip()
    return {"um": "µm", "μm": "µm", "pixel": "px", "pixels": "px"}.get(unit, unit)


def _resolve_channel(channel, dataset, field):
    name, index = channel["name"], channel["index"]
    if name is not None:
        matches = [i for i, candidate in enumerate(dataset.channel_names) if candidate == name]
        if len(matches) != 1:
            reason = "ambiguous" if matches else "missing"
            raise ValueError(f"{field} name {name!r} is {reason}; select a channel explicitly")
        return matches[0]
    if index >= dataset.n_channels:
        raise ValueError(f"{field} index {index} is outside the dataset channel range")
    return index


def _check_labels(result, shape, field, *, wide_ids=False):
    labels = np.asarray(result.get("labels"))
    if labels.shape != tuple(shape) or labels.dtype.kind not in "iu":
        raise ValueError(f"{field}.labels must have full dataset ZYX shape and integer IDs")
    if labels.min() < 0 or (not wide_ids and int(labels.max()) > np.iinfo(np.uint32).max):
        raise ValueError(f"{field}.labels must contain nonnegative {'integer' if wide_ids else 'uint32-compatible'} IDs")


def _check_spots(result, dataset, field):
    points, radii = np.asarray(result.get("points")), np.asarray(result.get("radii"))
    rows = result.get("rows")
    if (not isinstance(rows, (list, tuple)) or points.shape != (len(rows), 3)
            or radii.shape != (len(rows),) or points.dtype.kind not in "uif"
            or radii.dtype.kind not in "uif"):
        raise ValueError(f"{field} spots points, radii and rows must be aligned")
    maximum = (np.asarray(dataset.shape[-3:][::-1]) - 1) * np.asarray(dataset.spacing)
    if (not np.isfinite(points).all() or np.any(points < 0) or np.any(points > maximum)
            or not np.isfinite(radii).all() or np.any(radii < 0)):
        raise ValueError(f"{field} spots geometry requires in-bounds physical XYZ points and nonnegative radii")
    if 'radii_xyz' in result:
        from weiview.spots.spot_geometry import axes_for_spots
        axes_for_spots(result)
    ids = set()
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"{field} spots rows must be objects")
        instance_id = _index(row.get("id"), f"{field}.rows.id")
        if instance_id == 0 or instance_id in ids:
            raise ValueError(f"{field} spots rows must have distinct positive IDs")
        ids.add(instance_id)
        for key, expected in zip(("x", "y", "z", "radius"), (*points[i], radii[i])):
            if key in row:
                value = _number(row[key], f"{field}.rows.{key}")
                if not math.isclose(value, float(expected), rel_tol=1e-7, abs_tol=1e-8):
                    raise ValueError(f"{field} spots rows must align with points and radii")


def _resolve_object(ref, objects, dataset, frame, channel, field, *, wide_labels=False):
    if ref is None:
        return None
    matching = [obj for obj in objects if obj.get("name") == ref["name"]
                and obj.get("kind") == ref["kind"]]
    if not matching:
        raise ValueError(f"{field} object {ref['name']!r} ({ref['kind']}) is missing")
    current = [obj for obj in matching if obj.get("frame") == frame]
    if not current:
        raise ValueError(f"{field} object {ref['name']!r} does not match current frame {frame}")
    if len(current) != 1:
        raise ValueError(f"{field} object {ref['name']!r} is ambiguous in frame {frame}")
    obj = current[0]
    source = _index(obj.get("channel"), f"{field}.channel")
    if source != channel:
        raise ValueError(f"{field} object channel {source} does not match resolved source channel {channel}")
    result = obj.get("result")
    if not isinstance(result, dict):
        raise ValueError(f"{field}.result must be an object")
    if ref["kind"] == "spots":
        _check_spots(result, dataset, field)
    else:
        _check_labels(result, dataset.shape[-3:], field,wide_ids=wide_labels)
    return obj


def resolve_cell_recipe(recipe, dataset, objects=(), frame=0) -> dict:
    """Resolve enabled inputs against a VolumeDataset and MainWindow dictionaries.

    Named channels never fall back to indices. Imports must be unique by
    name/kind within this frame and match the resolved source channel. Returned
    objects are borrowed, including arrays/rows; treat them as read-only.
    No data is cropped, detected, relabeled or rescaled here.
    """
    recipe = validate_cell_recipe(recipe)
    frame = _index(frame, "frame")
    if frame >= dataset.n_frames:
        raise ValueError(f"frame {frame} is outside the dataset frame range")
    if _unit_key(recipe["unit"]) != _unit_key(dataset.unit):
        raise ValueError(f"unit mismatch: recipe {recipe['unit']!r}, dataset {dataset.unit!r}; "
                         "convert physical parameters explicitly before rebuilding the recipe")
    body_channel = _resolve_channel(recipe["body"]["channel"], dataset, "body.channel")
    objects = tuple(objects)  # Multiple imports may reuse a generator of scene dictionaries.
    body_object=_resolve_object(recipe['body'].get('import_object'),objects,dataset,frame,
                                body_channel,'body.import_object',wide_labels=True)
    nucleus_channel, nucleus_object = None, None
    if recipe["mode"] in {"body_nuclei", "all"}:
        nuclei = recipe["nuclei"]
        nucleus_channel = _resolve_channel(nuclei["channel"], dataset, "nuclei.channel")
        nucleus_object = _resolve_object(nuclei["import_object"], objects, dataset, frame,
                                         nucleus_channel, "nuclei.import_object")
    vesicles = []
    if recipe["mode"] in {"body_vesicles", "all"}:
        for i, entry in enumerate(recipe["vesicles"]):
            channel = _resolve_channel(entry["channel"], dataset, f"vesicles[{i}].channel")
            obj = _resolve_object(entry["import_object"], objects, dataset, frame, channel,
                                  f"vesicles[{i}].import_object")
            vesicles.append({"name": entry["name"], "channel": channel,
                "diameter": entry["diameter"], "threshold": entry["threshold"],
                "background_sigma": entry["background_sigma"], "object": obj})
    roi_bounds = ([pair.copy() for pair in recipe["roi"]["bounds"]]
                  if recipe["roi"] is not None else None)
    result = {"recipe": recipe, "body_channel": body_channel,
            "nucleus_channel": nucleus_channel, "nucleus_object": nucleus_object,
            "vesicles": vesicles, "roi_bounds": roi_bounds}
    if body_object is not None:result['body_object']=body_object
    return result
