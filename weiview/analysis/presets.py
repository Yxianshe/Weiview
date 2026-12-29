"""Portable JSON v1 analysis parameters, independent of Qt and numerical code.

ROI bounds are an inert XYZ-inclusive record: applying them requires a separate
caller opt-in. Channel resolution checks units and identity but changes no data.
"""

import json
import math
from numbers import Integral, Real
from pathlib import Path


__all__ = ["build_preset", "validate_preset", "save_preset", "load_preset",
           "resolve_channels"]

# Defaults follow the numerical APIs. Required parameters are never guessed.
_DEFAULTS = {
    "surface": dict(sigma=0, min_voxels=20, background_sigma=0, split_distance=0),
    "spots": dict(diameter=5, threshold=None,spot_diameter_z=0,spot_ellipsoid=False,spot_background_sigma=0,spot_fit_method='nominal',
                  spot_region_threshold=500,spot_quality_min=-1e12,spot_quality_max=1e12),
    "cells": dict(seed_distance=5, min_voxels=20),
    "filaments": dict(min_voxels=20, allow_loops=True),
    "coloc": {},
    "process": dict(sigma=1, iterations=10),
    "tracks": dict(diameter=5, threshold=None, track_gap=0,
                   track_min_length=1, track_motion="brownian",spot_diameter_z=0,spot_ellipsoid=False,spot_background_sigma=0,
                   spot_quality_min=-1e12,spot_quality_max=1e12),
    "crop": {},
}
_REQUIRED = {"surface": ("threshold",), "cells": ("threshold",),
             "filaments": ("threshold",), "coloc": ("threshold", "threshold_b"),
             "process": ("method",), "tracks": ("track_distance",)}
_METHODS = {"gaussian", "median", "background", "normalize", "deconvolution"}
_MOTIONS = {"brownian", "constant_velocity", "expert", "lineage", "overlap", "connected_components"}
_NONNEGATIVE = {"sigma", "background_sigma", "split_distance", "track_distance","track_intensity_weight","spot_diameter_z","spot_background_sigma","track_overlap_min"}
_POSITIVE = {"diameter", "seed_distance"}
_INTEGERS = {"min_voxels": 0, "iterations": 0, "track_gap": 0, "track_min_length": 1,"track_min_duration":0}
_PARAMETERS = (_NONNEGATIVE | _POSITIVE | _INTEGERS.keys()
               | {"threshold", "threshold_b", "method", "track_motion","spot_fit_method","spot_region_threshold","spot_quality_min","spot_quality_max","track_divisions","track_label_source","spot_ellipsoid"})


def _number(value, field, minimum=None, positive=False, integer=False):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field} must be a finite number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if (not finite or (minimum is not None and value < minimum)
            or (positive and value <= 0)):
        raise ValueError(f"{field} is outside its finite valid range")
    if integer:
        if value != int(value):
            raise ValueError(f"{field} must be an integer")
        return int(value)
    return float(value)


def _index(value, field):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer")
    return int(value)


def _params(kind, values):
    if not isinstance(values, dict):
        raise ValueError("params must be an object")
    params = dict(_DEFAULTS[kind])
    params.update(values)
    if kind=='tracks' and params['track_motion']=='expert':params.setdefault('track_intensity_weight',.5)
    if kind=='tracks' and params['track_motion']=='connected_components':
        params.setdefault('spot_fit_method','nominal');params.setdefault('spot_region_threshold',500)
    for field in _REQUIRED.get(kind, ()):
        if kind=='tracks' and field=='track_distance' and params['track_motion']=='connected_components':continue
        if field not in params:
            raise ValueError(f"params.{field} is required for {kind}")
    for field, value in params.items():
        label = f"params.{field}"
        if field == 'allow_loops' and kind == 'filaments':
            if type(value) is not bool:
                raise ValueError('allow_loops must be boolean')
            continue
        if field=='measure_morphology':
            if kind not in ('surface','cells') or type(value) is not bool:raise ValueError('measure_morphology must be boolean and requires surface/cells')
            continue
        if field == 'classifications' and kind in ('surface', 'spots', 'cells'):
            from weiview.classification.classifications import normalize_config
            params[field] = normalize_config(value, portable=True)
            continue
        if field not in _PARAMETERS:
            raise ValueError(f"unknown {label}")
        if field in ('track_divisions','spot_ellipsoid'):
            if type(value) is not bool:raise ValueError(field+' must be boolean')
        elif field in ("method", "track_motion","spot_fit_method","track_label_source"):
            choices = _METHODS if field == "method" else _MOTIONS if field=='track_motion' else {'detect','scene'} if field=='track_label_source' else {'nominal','volume','border'}
            if not isinstance(value, str) or value not in choices:
                raise ValueError(f"{label} must be one of {', '.join(sorted(choices))}")
        elif field == "threshold" and value is None and kind not in ("surface", "cells", "filaments", "coloc"):
            continue  # Automatic spot threshold, including per-frame tracking.
        else:
            params[field] = _number(
                value, label,
                minimum=_INTEGERS.get(field, 0 if field in _NONNEGATIVE else None),
                positive=field in _POSITIVE, integer=field in _INTEGERS)
    if params.get('track_overlap_min',.5)>1:raise ValueError('track_overlap_min must be between0and1')
    if params.get('track_intensity_weight',.5)>1:raise ValueError('track_intensity_weight must be between 0 and 1')
    if kind in ('spots','tracks') and params.get('spot_quality_min',-1e12)>params.get('spot_quality_max',1e12):
        raise ValueError('spot quality min must not exceed max')
    return params


def _channel(value, field):
    if not isinstance(value, dict) or "index" not in value or "name" not in value:
        raise ValueError(f"{field} must contain index and name")
    index = _index(value["index"], f"{field}.index")
    name = value["name"]
    if name is not None and not isinstance(name, str):
        raise ValueError(f"{field}.name must be a string or null")
    return {"index": index, "name": name if name and name.strip() else None}


def _roi(value):
    if value is None:
        return None
    if not isinstance(value, dict) or value.get("apply") is not False:
        raise ValueError("roi must record bounds with apply=false; application requires explicit opt-in")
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


def validate_preset(payload) -> dict:
    """Return a detached, normalized v1 dict; invalid fields raise ValueError.

    Older parameter dictionaries may omit optional fields or retain inactive
    known controls. Missing required fields and unknown controls are rejected.
    """
    if not isinstance(payload, dict):
        raise ValueError("preset must be an object")
    version = payload.get("version")
    if isinstance(version, bool) or not isinstance(version, Integral) or version != 1:
        raise ValueError("version must be integer 1")
    kind = payload.get("kind")
    if not isinstance(kind, str) or kind not in _DEFAULTS:
        raise ValueError("kind is not a supported analysis kind")
    unit = payload.get("unit")
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("unit must be a nonempty string")
    params = _params(kind, payload.get("params"))
    channel = _channel(payload.get("channel"), "channel")
    second = payload.get("channel_b")
    if kind == "coloc":
        second = _channel(second, "channel_b")
        if (channel["index"] == second["index"]
                or (channel["name"] is not None and channel["name"] == second["name"])):
            raise ValueError("coloc channels must be distinct, not the same channel")
    elif second is not None:
        raise ValueError("channel_b is only valid for coloc")
    result = {"version": 1, "kind": kind, "params": params, "unit": unit.strip(),
            "channel": channel, "channel_b": second, "roi": _roi(payload.get("roi"))}
    if 'time_scope' in payload:
        from weiview.time.temporal_creation import KINDS, normalize_scope
        record=payload['time_scope']
        if (kind not in KINDS or not isinstance(record,dict) or set(record)!= {'scope','apply'} or record.get('apply') is not False):
            raise ValueError('time_scope must be an inert creation-scope record with apply=false')
        result['time_scope']=dict(scope=normalize_scope(record['scope']),apply=False)
    if 'spatial_scope' in payload:
        from weiview.time.temporal_creation import KINDS
        record=payload['spatial_scope']
        if (kind not in KINDS or not isinstance(record,dict) or set(record)!={'final_full_image','apply'}
                or type(record.get('final_full_image')) is not bool or record.get('apply') is not False):
            raise ValueError('spatial_scope must be an inert final_full_image record with apply=false')
        result['spatial_scope']=dict(final_full_image=record['final_full_image'],apply=False)
    return result


def _dataset_channel(dataset, index, field):
    index = _index(index, f"{field}.index")
    if index >= dataset.n_channels:
        raise ValueError(f"{field} index {index} is outside the dataset channel range")
    names = dataset.channel_names
    name = names[index] if names else None
    channel = _channel({"index": index, "name": name}, field)
    if channel["name"] is not None and names.count(channel["name"]) != 1:
        raise ValueError(f"{field} name {name!r} is ambiguous; rename channels explicitly")
    return channel


def build_preset(kind, params, dataset, channel=0, channel_b=None, roi=None,*,time_scope=None,final_full_image=None) -> dict:
    """Build v1 from VolumeDataset metadata and optional XYZ-inclusive ROI pairs.

    The selected named channel must be unique. Unnamed channels record null and
    use checked indices on reuse. No source paths, pixels or display state enter
    the preset. ROI never enables cropping.
    """
    payload = {"version": 1, "kind": kind, "params": params, "unit": dataset.unit,
               "channel": _dataset_channel(dataset, channel, "channel"),
               "channel_b": (_dataset_channel(dataset, channel_b, "channel_b")
                             if channel_b is not None else None),
               "roi": {"bounds": roi, "apply": False} if roi is not None else None}
    if time_scope is not None:payload['time_scope']=dict(scope=time_scope,apply=False)
    if final_full_image is not None:payload['spatial_scope']=dict(final_full_image=final_full_image,apply=False)
    payload = validate_preset(payload)
    if payload["roi"] is not None:
        for pair, size in zip(payload["roi"]["bounds"], dataset.shape[-3:][::-1]):
            if pair[1] >= size:
                raise ValueError("roi.bounds is outside the source dataset XYZ shape")
    return payload


def save_preset(path, payload):
    """Validate before writing UTF-8 JSON; IO errors propagate to the caller."""
    text = json.dumps(validate_preset(payload), ensure_ascii=False, allow_nan=False, indent=2)
    Path(path).write_text(text + "\n", encoding="utf-8")


def load_preset(path) -> dict:
    """Read UTF-8 JSON and validate it before returning reusable parameters."""
    return validate_preset(json.loads(Path(path).read_text(encoding="utf-8")))


def _unit_key(unit):
    aliases = {"um": "µm", "μm": "µm", "pixel": "px", "pixels": "px"}
    return aliases.get(unit, unit)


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


def resolve_channels(payload, dataset) -> tuple[int, int | None]:
    """Resolve source/second indices, rejecting unit or named-identity mismatch.

    Only spelling aliases are equivalent; this function never converts physical
    parameters. A saved name never falls back to an index. ROI is not applied or
    checked against the new image, since it is an inert opt-in record.
    """
    preset = validate_preset(payload)
    target_unit = dataset.unit.strip() if isinstance(dataset.unit, str) else dataset.unit
    if _unit_key(preset["unit"]) != _unit_key(target_unit):
        raise ValueError(f"unit mismatch: preset {preset['unit']!r}, dataset {target_unit!r}; "
                         "convert physical parameters explicitly before rebuilding the preset")
    source = _resolve_channel(preset["channel"], dataset, "channel")
    second = (_resolve_channel(preset["channel_b"], dataset, "channel_b")
              if preset["channel_b"] is not None else None)
    if second == source:
        raise ValueError("coloc channels must resolve to distinct indices, not the same channel")
    return source, second
