"""Qt-free, independently owned Spots copies from prepared label memberships."""
from copy import deepcopy
from uuid import uuid4

import numpy as np

from weiview.scene import object_ops
from weiview.colocalization.relation_workflow import _validate_spot_geometry, validate_parameters

_COPY_ROWS = 65536
_PARAMETERS = dict(mode="spots_in_labels", max_distance=0., contacts=False)


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("Spot partition cancelled")


def _integer(value, name, minimum=0, maximum=None):
    return object_ops._integer(value, name, minimum, maximum)


def _validate_context(context):
    a, b = context["a"], context["b"]
    if a["kind"] != "spots" or b["kind"] not in ("surface", "cells"):
        raise ValueError("context must describe Spots to labels")
    frame = _integer(a["frame"], "source frame")
    if frame != _integer(b["frame"], "target frame"):
        raise ValueError("context sources must share the same frame")
    if a["id"] == b["id"] or a.get("scene_uid") and a.get("scene_uid") == b.get("scene_uid"):
        raise ValueError("context sources must differ")
    if not isinstance(a["name"], str) or not isinstance(b["name"], str):
        raise ValueError("context names must be text")


def _group_indices(arrays, row_ids, relation, context, cancel):
    """Validate a prepared record and build row-index lists in one ordered pass.

    Source identity/revision and current target geometry remain host guards:
    neither a live target nor scene objects are accepted by this API.
    """
    try:
        _validate_context(context)
        if (validate_parameters(relation["parameters"]) != _PARAMETERS
                or relation["parameters"] != _PARAMETERS or relation["contacts"] != []):
            raise ValueError("expected canonical spots_in_labels relation")
        points = arrays["points"]
        indices = {}
        group_counts = {}
        previous = 0
        for index, group in enumerate(relation["groups"]):
            if index % _COPY_ROWS == 0:
                _check_cancel(cancel)
            target_id = _integer(group["id_b"], "target ID", 1, 2**64 - 1)
            if target_id <= previous:
                raise ValueError("group IDs must be unique in numeric order")
            previous = target_id
            indices[target_id] = []
            group_counts[target_id] = _integer(group["spot_count"], "group spot count")

        unassigned = []
        current = -1
        declared = observed = 0
        previous_target = 0
        assignment_count = assigned_count = multiple_count = 0
        for number, row in enumerate(relation["rows"]):
            if number % _COPY_ROWS == 0:
                _check_cancel(cancel)
            index = _integer(row["point_index"], "point_index", 0, len(row_ids) - 1)
            count = _integer(row["membership_count"], "membership_count")
            if index != current:
                if index != current + 1 or observed != max(1, declared) and current >= 0:
                    raise ValueError("membership rows must cover the source once in row order")
                current, declared, observed, previous_target = index, count, 0, 0
                assigned_count += count > 0
                multiple_count += count > 1
            if count != declared or _integer(row["id"], "spot ID", 1, 2**64 - 1) != int(row_ids[index]):
                raise ValueError("membership IDs/counts differ from current source")
            coordinates = points[index] if count else (None, None, None)
            if any(row[key] != value for key, value in zip(("a_x", "a_y", "a_z"), coordinates)):
                raise ValueError("membership coordinates differ from current source")
            target_id = row["target_id"]
            if target_id is None:
                if count != 0 or observed != 0 or row["within_distance"] is not False or row["distance"] is not None:
                    raise ValueError("invalid unassigned membership")
                if any(row[key] is not None for key in ("b_x", "b_y", "b_z")):
                    raise ValueError("unassigned witness must be absent")
                unassigned.append(index)
            else:
                target_id = _integer(target_id, "target ID", 1, 2**64 - 1)
                if target_id not in indices or target_id <= previous_target or count == 0:
                    raise ValueError("membership targets must be present, unique and ordered")
                if row["within_distance"] is not True or row["distance"] != 0:
                    raise ValueError("assigned containment witness must have zero length")
                if any(row[key] != value for key, value in zip(("b_x", "b_y", "b_z"), points[index])):
                    raise ValueError("containment witness differs from current source")
                previous_target = target_id
                indices[target_id].append(index)
                assignment_count += 1
            observed += 1
        if current != len(row_ids) - 1 or current >= 0 and observed != max(1, declared):
            raise ValueError("membership rows do not cover the current source")
        if any(group_counts[key] != len(values) for key, values in indices.items()):
            raise ValueError("group counts differ from memberships")
        summary = relation["summary"]
        for key, expected in dict(source_count=len(row_ids), target_count=len(indices),
                                  assignment_count=assignment_count, assigned_count=assigned_count,
                                  unassigned_count=len(unassigned), multiple_assignment_count=multiple_count).items():
            if _integer(summary[key], key) != expected:
                raise ValueError("summary differs from memberships: " + key)
        if not isinstance(summary["geometry_definition"], str) or not summary["geometry_definition"]:
            raise ValueError("missing containment definition")
        return indices, unassigned
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("Invalid prepared spot partition record") from exc


def prepare_group_copies(source, relation, context, *, include_unassigned=False, cancel=None):
    """Return ``[{target_id, result, name}]``; never modify sources or publish.

    ``source`` is the Spots **result**, ``relation`` is build_relations output,
    ``context`` is the relation context with a/b object_context records. Empty
    assigned groups are skipped; an optional nonempty unassigned group is last.
    All copies preserve array dtype, source row order, IDs and measurements.
    """
    _check_cancel(cancel)
    if not isinstance(include_unassigned, (bool, np.bool_)):
        raise ValueError("include_unassigned must be boolean")
    arrays, row_ids = object_ops._result_arrays(source)
    if "points" not in arrays:
        raise ValueError("source must be a Spots result")
    _validate_spot_geometry(source, arrays, cancel)
    indices, unassigned = _group_indices(arrays, row_ids, relation, context, cancel)
    if include_unassigned and unassigned:
        indices[None] = unassigned
    group_uid = str(uuid4())
    group_name = f'{context["a"]["name"]} · {context["b"]["name"]} · 按表面归属'
    prepared = []
    for target_id, selected in indices.items():
        _check_cancel(cancel)
        if not selected:
            continue
        result = {key: deepcopy(value) for key, value in source.items()
                  if key not in arrays and key not in ("rows", "spot_partition")}
        result["rows"] = []
        for key, array in arrays.items():
            result[key] = np.empty((len(selected), *array.shape[1:]), dtype=array.dtype)
        for start in range(0, len(selected), _COPY_ROWS):
            _check_cancel(cancel)
            chunk = selected[start:start + _COPY_ROWS]
            result["rows"].extend(deepcopy(source["rows"][index]) for index in chunk)
            for key, array in arrays.items():
                result[key][start:start + len(chunk)] = array[chunk]
        tag = dict(group_uid=group_uid, group_name=group_name,
                   source=deepcopy(context["a"]), target=deepcopy(context["b"]),
                   context=deepcopy(context), target_id=target_id,
                   definition=relation["summary"]["geometry_definition"])
        if "spot_partition" in source:
            tag["provenance"] = {"spot_partition": deepcopy(source["spot_partition"])}
        result["spot_partition"] = tag
        name = f'{context["a"]["name"]} · {context["b"]["name"]} #{target_id}' if target_id is not None else f'{context["a"]["name"]} · 未归属'
        prepared.append(dict(target_id=target_id, result=result, name=name))
    _check_cancel(cancel)
    return prepared
