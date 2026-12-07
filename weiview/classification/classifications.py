"""Independent numeric/manual object groups; no science, source, Qt or VTK access.

Public contract: normalize_config(config, *, portable=False),
classify_rows(rows, config, *, cancel=None, progress=None),
annotate_result(result, classified), and
classify_result(result, config, *, cancel=None, progress=None).

Classification borrows rows and reads only IDs and enabled rule fields. Only
annotate_result creates final shallow row maps. Callers own snapshot identity
and must recheck it before adopting a worker's result.
"""

from collections.abc import Mapping, Sequence
import json
import math
from numbers import Integral, Real
import re


__all__ = ["normalize_config", "classify_rows", "annotate_result", "classify_result"]
FORMAT = "weiview-classifications-v1"
UINT64_MAX = 2**64 - 1
ANNOTATION_FIELDS = frozenset(("classification", "classification_ids",
                              "classification_names", "classification_count",
                              "classification_color"))
_PORTABLE_FORBIDDEN = ANNOTATION_FIELDS | {"id", "frame", "channel"}


def _keys(value, required, optional, where):
    if not isinstance(value, Mapping):
        raise ValueError(f"{where} must be a mapping")
    missing = required - value.keys()
    extra = value.keys() - required - optional
    if missing or extra:
        raise ValueError(f"{where}: missing keys {sorted(missing)!r}; unknown keys {list(extra)!r}")


def _name(value, where, *, trim=False):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{where} must be a nonempty string")
    return value.strip() if trim else value


def _id(value, where):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{where} must be an exact positive uint64 integer")
    value = int(value)
    if not 1 <= value <= UINT64_MAX:
        raise ValueError(f"{where} must be an exact positive uint64 integer")
    return value


def _number(value, where, *, row=False):
    if value is None and row:
        return None
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{where} must be a real number")
    # Convert NumPy integers BEFORE comparing: NumPy int/float promotion can
    # equate adjacent uint64 values above 2**53. Python int comparisons do not.
    if isinstance(value, Integral):
        return int(value)
    value = float(value)
    if not math.isfinite(value):
        if row:
            return None
        raise ValueError(f"{where} must be finite")
    return value


def normalize_config(config, *, portable=False):
    """Return detached canonical JSON data, preserving exact integer thresholds.

    Unknown/mixed-mode keys are errors. Names are trimmed; IDs/field keys are
    exact strings; colors become uppercase. Only enabled defaults to True.
    Missing min/max means an open bound. portable forbids every manual group
    (including disabled/empty ones), structural fields and generated columns.
    """
    if config is None:
        return {"format": FORMAT, "groups": []}
    _keys(config, {"format", "groups"}, set(), "configuration")
    if config["format"] != FORMAT:
        raise ValueError(f"configuration format must be {FORMAT!r}")
    if not isinstance(config["groups"], list):
        raise ValueError("configuration groups must be a list")
    groups, ids_seen, names_seen = [], set(), set()
    for index, group in enumerate(config["groups"]):
        where = f"group {index}"
        if (not isinstance(group, Mapping) or not isinstance(group.get("mode"), str)
                or group["mode"] not in ("rules", "manual")):
            raise ValueError(f"{where} mode must be 'rules' or 'manual'")
        mode = group["mode"]
        _keys(group, {"id", "name", "color", "mode", "rules" if mode == "rules" else "ids"},
              {"enabled"}, where)
        group_id = _name(group["id"], f"{where} id")
        name = _name(group["name"], f"{where} name", trim=True)
        if group_id in ids_seen or name in names_seen:
            raise ValueError("group ids and trimmed names must each be unique")
        ids_seen.add(group_id)
        names_seen.add(name)
        color = group["color"]
        if not isinstance(color, str) or re.fullmatch(r"#[0-9a-fA-F]{6}", color) is None:
            raise ValueError(f"{where} color must be #RRGGBB")
        enabled = group.get("enabled", True)
        if not isinstance(enabled, bool):
            raise ValueError(f"{where} enabled must be boolean")
        normalized = dict(id=group_id, name=name, color=color.upper(), enabled=enabled, mode=mode)
        if mode == "manual":
            if portable:
                raise ValueError("portable classifications cannot contain manual groups")
            if not isinstance(group["ids"], list):
                raise ValueError(f"{where} ids must be a list")
            normalized["ids"] = sorted({_id(value, f"{where} manual id") for value in group["ids"]})
        else:
            if not isinstance(group["rules"], list):
                raise ValueError(f"{where} rules must be a list")
            rules = []
            for rule in group["rules"]:
                _keys(rule, {"field"}, {"min", "max"}, f"{where} rule")
                field = _name(rule["field"], f"{where} rule field")
                forbidden = _PORTABLE_FORBIDDEN if portable else ANNOTATION_FIELDS
                if field in forbidden:
                    raise ValueError(f"{field!r} cannot be a classification rule field")
                low, high = rule.get("min"), rule.get("max")
                if low is None and high is None:
                    raise ValueError(f"{where} rule {field!r} needs at least one bound")
                if low is not None:
                    low = _number(low, f"{where} rule {field!r} min")
                if high is not None:
                    high = _number(high, f"{where} rule {field!r} max")
                if low is not None and high is not None and low > high:
                    raise ValueError(f"{where} rule {field!r} min exceeds max")
                rules.append(dict(field=field, min=low, max=high))
            normalized["rules"] = rules
        groups.append(normalized)
    return {"format": FORMAT, "groups": groups}


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("Object classifications cancelled")


def _rows(rows):
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes, bytearray)):
        raise ValueError("rows must be a sized sequence of mappings")
    return rows


def classify_rows(rows, config, *, cancel=None, progress=None):
    """Return config,row_ids,memberships,groups,unclassified_ids,report.

    row_ids/memberships/unclassified_ids are tuples. Group ids lists follow
    source order, even for sorted manual definitions. Disabled groups have no
    members; their fields are not read. Unknown manual IDs are reported for
    every manual definition, including disabled groups. report['groups'] has
    id,name,color,enabled,mode,count only (no repeated member arrays).

    cancel is a zero-argument predicate; cancellation raises InterruptedError.
    progress(done,total,message) uses one total, len(rows), from 0 to total.
    Work loops poll cancellation at least every 256 scalar/group/rule visits;
    normalization and individual Python built-ins run synchronously.
    """
    _check_cancel(cancel)
    normalized = normalize_config(config)
    _check_cancel(cancel)
    rows = _rows(rows)
    total = len(rows)
    if progress is not None:
        progress(0, total, "Classifying objects")
    _check_cancel(cancel)

    fields, field_indices, compiled, groups = [], {}, [], []
    visits = 0
    for definition in normalized["groups"]:
        visits += 1
        if visits % 256 == 0:
            _check_cancel(cancel)
        groups.append({key: definition[key] for key in ("id", "name", "color", "enabled", "mode")})
        groups[-1].update(ids=[], count=0)
        if not definition["enabled"]:
            compiled.append(None)
        elif definition["mode"] == "manual":
            compiled.append(set(definition["ids"]))
        else:
            criteria = []
            for rule in definition["rules"]:
                visits += 1
                if visits % 256 == 0:
                    _check_cancel(cancel)
                field = rule["field"]
                if field not in field_indices:
                    field_indices[field] = len(fields)
                    fields.append(field)
                criteria.append((field_indices[field], rule["min"], rule["max"]))
            compiled.append(criteria)

    row_ids, memberships, unclassified, seen = [], [], [], set()
    assignments = 0
    for index, row in enumerate(rows):
        if index % 256 == 0:
            _check_cancel(cancel)
        if not isinstance(row, Mapping):
            raise ValueError(f"row {index} must be a mapping")
        try:
            source_id = _id(row["id"], f"row {index} id")
        except KeyError as exc:
            raise ValueError(f"row {index} is missing id") from exc
        if source_id in seen:
            raise ValueError(f"duplicate row id {source_id}")
        seen.add(source_id)
        row_ids.append(source_id)
        values = []
        # Validate all active fields, even if a prior AND rule fails. Cache each
        # scalar once per row across groups; never enumerate a source row.
        for field in fields:
            visits += 1
            if visits % 256 == 0:
                _check_cancel(cancel)
            try:
                value = row[field] if field != "id" else source_id
            except KeyError as exc:
                raise ValueError(f"row {source_id} is missing rule field {field!r}") from exc
            values.append(_number(value, f"row {source_id} field {field!r}", row=True))
        member = []
        for group, criteria in zip(groups, compiled):
            visits += 1
            if visits % 256 == 0:
                _check_cancel(cancel)
            if criteria is None:
                continue
            if group["mode"] == "manual":
                matches = source_id in criteria
            else:
                matches = True
                for slot, low, high in criteria:
                    visits += 1
                    if visits % 256 == 0:
                        _check_cancel(cancel)
                    value = values[slot]
                    if (value is None or (low is not None and value < low)
                            or (high is not None and value > high)):
                        matches = False
                        break
            if matches:
                member.append(group["id"])
                group["ids"].append(source_id)
                group["count"] += 1
        member = tuple(member)
        assignments += len(member)
        memberships.append(member)
        if not member:
            unclassified.append(source_id)
        if (index + 1) % 256 == 0 and index + 1 < total:
            if progress is not None:
                progress(index + 1, total, "Classifying objects")
            _check_cancel(cancel)

    unknown = {}
    for definition in normalized["groups"]:
        visits += 1
        if visits % 256 == 0:
            _check_cancel(cancel)
        if definition["mode"] == "manual":
            missing = []
            for source_id in definition["ids"]:
                visits += 1
                if visits % 256 == 0:
                    _check_cancel(cancel)
                if source_id not in seen:
                    missing.append(source_id)
            unknown[definition["id"]] = missing
    report = dict(groups=[{key: value for key, value in group.items() if key != "ids"}
                          for group in groups], row_count=total,
                  classified_count=total - len(unclassified), unclassified_count=len(unclassified),
                  assignment_count=assignments, unknown_manual_ids=unknown)
    output = dict(config=normalized, row_ids=tuple(row_ids), memberships=tuple(memberships),
                  groups=groups, unclassified_ids=tuple(unclassified), report=report)
    _check_cancel(cancel)
    if progress is not None:
        progress(total, total, "Classifications complete")
    _check_cancel(cancel)
    return output


def annotate_result(result, classified, *, cancel=None):
    """Copy final row maps, retaining all other result fields/objects by identity.

    Requires exact source row IDs/order. The human column joins names with
    '; '; JSON string columns use compact UTF-8-preserving JSON. Unclassified
    color is empty (renderer supplies neutral gray). Empty configs clear all
    five columns. No params or scientific arrays are created or modified.
    """
    return _annotate_result(result, classified, cancel)


def _annotate_result(result, classified, cancel=None):
    if not isinstance(result, Mapping) or "rows" not in result:
        raise ValueError("result must contain rows")
    rows = _rows(result["rows"])
    row_ids = classified["row_ids"]
    if len(rows) != len(row_ids) or len(classified["memberships"]) != len(rows):
        raise ValueError("result rows do not match classified row IDs/order")
    for index, (row, expected) in enumerate(zip(rows, row_ids)):
        if index % 256 == 0:
            _check_cancel(cancel)
        if not isinstance(row, Mapping) or "id" not in row or _id(row["id"], "row id") != expected:
            raise ValueError("result rows do not match classified row IDs/order")
    by_id = {group["id"]: group for group in classified["groups"]}
    annotated_rows = []
    for index, (row, member) in enumerate(zip(rows, classified["memberships"])):
        if index % 256 == 0:
            _check_cancel(cancel)
        names = [by_id[group_id]["name"] for group_id in member]
        annotated = dict(row)
        annotated.update(classification="; ".join(names),
                         classification_ids=json.dumps(member, ensure_ascii=False, separators=(",", ":")),
                         classification_names=json.dumps(names, ensure_ascii=False, separators=(",", ":")),
                         classification_count=len(member),
                         classification_color=by_id[member[0]]["color"] if member else "")
        annotated_rows.append(annotated)
    output = dict(result)
    output["rows"] = annotated_rows
    output["classification_report"] = classified["report"]
    return output


def classify_result(result, config, *, cancel=None, progress=None):
    """Classify borrowed result rows, then create final shallow annotations."""
    if not isinstance(result, Mapping) or "rows" not in result:
        raise ValueError("result must contain rows")
    classified = classify_rows(result["rows"], config, cancel=cancel, progress=progress)
    _check_cancel(cancel)
    output = _annotate_result(result, classified, cancel)
    _check_cancel(cancel)
    return output
