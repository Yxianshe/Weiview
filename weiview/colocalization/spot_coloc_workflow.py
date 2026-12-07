"""Qt-free adaptation, detached source subsets and portable colocalization IO.

All distances and combinations belong to :mod:`spot_colocalization`. The host
owns live source identity/revision guards, history records and scene insertion.
"""
from collections.abc import Mapping
from copy import deepcopy
import csv
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from weiview.scene import object_ops; from weiview.colocalization import relation_workflow

__all__ = ['validate_parameters', 'validate_sources', 'build_colocalization',
           'prepare_colocalization_copies', 'save_parameters', 'load_parameters',
           'resolve_parameters', 'export_results']

_COPY_ROWS = 65536
_RESULT_KEYS = ('parameters', 'pairs', 'triples', 'members', 'clusters', 'summary')
_PAIR_COLUMNS = ('source_a', 'source_b', 'id_a', 'id_b', 'index_a', 'index_b',
                 'distance', 'a_x', 'a_y', 'a_z', 'b_x', 'b_y', 'b_z',
                 'in_colocalization', 'cluster_id')
_TRIPLE_COLUMNS = ('id_a', 'id_b', 'id_c', 'index_a', 'index_b', 'index_c',
                   'distance_ab', 'distance_ac', 'distance_bc', 'cluster_id')
_SOURCE_COLUMNS = ('source_index', 'name', 'source_count', 'matched_count', 'unmatched_count')


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise InterruptedError('Spot colocalization cancelled')


def validate_parameters(parameters):
    """Return exactly the two canonical physical parameters (defaults 2, 1.0)."""
    if not isinstance(parameters, Mapping):
        raise ValueError('parameters must be a mapping')
    count = object_ops._integer(parameters.get('source_count', 2), 'source_count', 2, 3)
    try:
        distance = float(object_ops._number(parameters.get('max_distance', 1.), 'max_distance'))
    except OverflowError as exc:
        raise ValueError('max_distance must be finite and nonnegative') from exc
    if not np.isfinite(distance) or distance < 0:
        raise ValueError('max_distance must be finite and nonnegative')
    return dict(source_count=count, max_distance=distance)


def _source_metadata(objects, count, *, with_results):
    """Validate source identity and time without scanning object geometry."""
    if not isinstance(objects, (list, tuple)) or len(objects) != count:
        raise ValueError('expected source_count distinct Spots sources')
    frames, scene_ids, uids, identities = [], set(), set(), set()
    for obj in objects:
        if not isinstance(obj, Mapping) or obj.get('kind') != 'spots':
            raise ValueError('sources must be Spots')
        frame = object_ops._integer(obj.get('frame'), 'source frame')
        scene_id = object_ops._integer(obj.get('id'), 'source id')
        uid = obj.get('scene_uid')
        if id(obj) in identities or scene_id in scene_ids or uid and uid in uids:
            raise ValueError('sources must differ')
        if not isinstance(obj.get('name'), str):
            raise ValueError('source names must be text')
        frames.append(frame)
        scene_ids.add(scene_id)
        identities.add(id(obj))
        if uid:
            uids.add(uid)
        if with_results:
            result = obj.get('result')
            if (not isinstance(result, Mapping) or 'points' not in result
                    or 'labels' in result or 'edges' in result):
                raise ValueError('sources must contain Spots results, without labels or edges')
    if len(set(frames)) != 1:
        raise ValueError('sources must share the same nonnegative integer frame')


def validate_sources(objects, parameters):
    """Validate scene source kinds, distinct identities and a shared frame.

    This is a metadata guard. Build/copy perform the single geometry validation
    per result; the host separately guards current scene mapping and revisions.
    """
    p = validate_parameters(parameters)
    _source_metadata(objects, p['source_count'], with_results=True)


def _validate_results(results, count, cancel):
    if not isinstance(results, (list, tuple)) or len(results) != count:
        raise ValueError('results must contain source_count Spots results')
    validated = []
    for result in results:
        _check_cancel(cancel)
        if not isinstance(result, Mapping) or 'labels' in result or 'edges' in result:
            raise ValueError('expected a Spots result without labels or edges')
        arrays, ids = object_ops._result_arrays(result)
        if 'points' not in arrays:
            raise ValueError('expected a Spots result')
        relation_workflow._validate_spot_geometry(result, arrays, cancel)
        validated.append((arrays, ids))
    return validated


def build_colocalization(results, parameters, *, cancel=None):
    """Validate each source once, then delegate complete geometry to Core.

    Points already use physical XYZ; neither radii nor context spacing rescales
    the threshold. Import Core lazily so detached copy/IO remain usable alone.
    """
    _check_cancel(cancel)
    p = validate_parameters(parameters)
    validated = _validate_results(results, p['source_count'], cancel)
    from weiview.colocalization.spot_colocalization import colocalize_spots
    _check_cancel(cancel)
    numeric = colocalize_spots([arrays['points'] for arrays, _ in validated],
                              [ids for _, ids in validated], p['max_distance'], cancel=cancel)
    _check_cancel(cancel)
    return dict(parameters=p, **numeric)


def _context_sources(context, count):
    try:
        sources = [context[side] for side in 'abc'[:count]]
        _source_metadata(sources, count, with_results=False)
        return sources
    except (KeyError, TypeError) as exc:
        raise ValueError('context must contain a/b and optional c source contexts') from exc


def _member_indices(validated, relation, cancel):
    """Validate membership partitions, without inspecting candidate geometry."""
    try:
        members, summary = relation['members'], relation['summary']
        if len(members) != len(validated):
            raise ValueError('members must contain one entry per source')
        definition = summary['geometry_definition']
        if not isinstance(definition, str) or not definition:
            raise ValueError('missing geometry_definition')
        subsets = []
        counts = dict(source_counts=[], matched_counts=[], unmatched_counts=[])
        for side, ((_, row_ids), member) in enumerate(zip(validated, members)):
            _check_cancel(cancel)
            if object_ops._integer(member['source_index'], 'source_index') != side:
                raise ValueError('members must follow source order')
            selected, seen = {}, set()
            for category in ('matched', 'unmatched'):
                indices, ids = member[category + '_indices'], member[category + '_ids']
                if len(indices) != len(ids):
                    raise ValueError('member IDs and indices must align')
                previous = -1
                selected[category] = []
                for offset, (index, ident) in enumerate(zip(indices, ids)):
                    if offset % _COPY_ROWS == 0:
                        _check_cancel(cancel)
                    index = object_ops._integer(index, 'member index', 0, len(row_ids) - 1)
                    ident = object_ops._integer(ident, 'member id', 1, 2**64 - 1)
                    if index <= previous or index in seen or ident != int(row_ids[index]):
                        raise ValueError('members must match unique source rows in original order')
                    previous = index
                    seen.add(index)
                    selected[category].append(index)
            if len(seen) != len(row_ids):
                raise ValueError('members must cover all source rows')
            subsets.append(selected)
            counts['source_counts'].append(len(row_ids))
            counts['matched_counts'].append(len(selected['matched']))
            counts['unmatched_counts'].append(len(selected['unmatched']))
        for key, expected in counts.items():
            actual = [object_ops._integer(value, key) for value in summary[key]]
            if actual != expected:
                raise ValueError('summary differs from members: ' + key)
        return subsets
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError('invalid prepared colocalization members') from exc


def prepare_colocalization_copies(results, relation, context, *, include_unmatched=False, cancel=None):
    """Return owned ``[{source_index, result, name}, ...]`` in fixed order.

    All nonempty matched A/B/C subsets precede optional unmatched A/B/C.
    Each source/category is selected once, regardless of pair/triple counts.
    Empty results are skipped. No source, relation or context is modified.
    """
    _check_cancel(cancel)
    if not isinstance(include_unmatched, (bool, np.bool_)):
        raise ValueError('include_unmatched must be boolean')
    p = validate_parameters(relation['parameters'])
    sources = _context_sources(context, p['source_count'])
    validated = _validate_results(results, p['source_count'], cancel)
    subsets = _member_indices(validated, relation, cancel)
    group_uid = str(uuid4())
    group_name = ' · '.join(source['name'] for source in sources) + ' · 斑点共定位'
    prepared = []
    for category in (('matched', 'unmatched') if include_unmatched else ('matched',)):
        for side, (source, (arrays, _), selected) in enumerate(zip(results, validated, subsets)):
            _check_cancel(cancel)
            indices = selected[category]
            if not indices:
                continue
            copied = {key: deepcopy(value) for key, value in source.items()
                      if key not in arrays and key not in ('rows', 'spot_colocalization')}
            copied['rows'] = []
            for key, array in arrays.items():
                copied[key] = np.empty((len(indices), *array.shape[1:]), dtype=array.dtype)
            for start in range(0, len(indices), _COPY_ROWS):
                _check_cancel(cancel)
                chunk = indices[start:start + _COPY_ROWS]
                copied['rows'].extend(deepcopy(source['rows'][index]) for index in chunk)
                for key, array in arrays.items():
                    copied[key][start:start + len(chunk)] = array[chunk]
            tag = dict(group_uid=group_uid, group_name=group_name, source_index=side,
                       category=category, parameters=deepcopy(p), context=deepcopy(context),
                       geometry_definition=relation['summary']['geometry_definition'])
            if 'spot_colocalization' in source:
                tag['provenance'] = dict(spot_colocalization=deepcopy(source['spot_colocalization']))
            copied['spot_colocalization'] = tag
            label = '共定位' if category == 'matched' else '未共定位'
            name = f'{sources[side]["name"]} · {"ABC"[side]} · {label}'
            prepared.append(dict(source_index=side, result=copied, name=name))
    _check_cancel(cancel)
    return prepared


def _parameter_payload(payload):
    try:
        if (not isinstance(payload, Mapping) or payload.get('version') != 1
                or payload.get('kind') != 'spot_colocalization'):
            raise ValueError('unsupported spot colocalization parameter file')
        p = validate_parameters(payload['parameters'])
        _context_sources(payload['context'], p['source_count'])
        return dict(payload, parameters=p)
    except (KeyError, TypeError) as exc:
        raise ValueError('invalid spot colocalization parameter file') from exc


def save_parameters(path, parameters, context):
    """Write version 1 parameter IO; history records belong to the host."""
    payload = _parameter_payload(dict(version=1, kind='spot_colocalization',
                                      parameters=validate_parameters(parameters), context=context))
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                                    allow_nan=False, default=relation_workflow._json) + '\n', encoding='utf-8')


def load_parameters(path):
    return _parameter_payload(json.loads(Path(path).read_text(encoding='utf-8-sig')))


def resolve_parameters(objects, payload, unit):
    """Resolve saved UIDs to current scene IDs, checking unit/kind/frame/channel.

    Names and numeric scene IDs may change; neither is an identity fallback.
    Optional context fields remain optional, but recipe reuse requires UIDs.
    """
    from weiview.analysis.presets import _unit_key
    payload = _parameter_payload(payload)
    p, context = payload['parameters'], payload['context']
    if _unit_key(unit) != _unit_key(context['unit']):
        raise ValueError('距离参数单位不同，需明确调整后再应用。')
    chosen = []
    for saved in _context_sources(context, p['source_count']):
        try:
            source = relation_workflow.record_source(objects, saved)
        except (KeyError, TypeError) as exc:
            raise ValueError('invalid source binding context') from exc
        if source is None:
            raise ValueError('无法唯一匹配来源 UID / 类型 / 时间 / 通道。')
        chosen.append(source)
    validate_sources(chosen, p)
    return [obj['id'] for obj in chosen], p


def _write_csv(path, rows, columns, metadata):
    # Fixed fields give identical empty/nonempty headers, preserving exact ints.
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=[*metadata, *columns])
        writer.writeheader()
        for row in rows:
            writer.writerow(dict(metadata, **row))


def export_results(path, result, context):
    """Write JSON/pairs/sources, adding triples CSV only for three sources.

    JSON includes all six fixed result fields, without geometry arrays. Sources
    CSV counts unique source spots, not edges or combinations. Return Paths in
    JSON, pairs, sources, optional triples order.
    """
    p = validate_parameters(result['parameters'])
    sources = _context_sources(context, p['source_count'])
    path = Path(path)
    files = [path.with_suffix('.json'), path.with_name(path.stem + '-pairs.csv'),
             path.with_name(path.stem + '-sources.csv')]
    if p['source_count'] == 3:
        files.append(path.with_name(path.stem + '-triples.csv'))
    payload = dict(version=1, kind='spot_colocalization_result', context=context,
                   **{key: result[key] for key in _RESULT_KEYS})
    payload['parameters'] = p
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False,
                      default=relation_workflow._json) + '\n'
    metadata = dict(frame=sources[0]['frame'])
    metadata.update({'source_' + side + '_name': source['name'] for side, source in zip('abc', sources)})
    metadata.update(length_unit=context['unit'], max_distance=p['max_distance'])
    summary = result['summary']
    source_rows = [dict(source_index=side, name=source['name'],
                        source_count=summary['source_counts'][side],
                        matched_count=summary['matched_counts'][side],
                        unmatched_count=summary['unmatched_counts'][side])
                   for side, source in enumerate(sources)]
    files[0].write_text(text, encoding='utf-8')
    _write_csv(files[1], result['pairs'], _PAIR_COLUMNS, metadata)
    _write_csv(files[2], source_rows, _SOURCE_COLUMNS, metadata)
    if p['source_count'] == 3:
        _write_csv(files[3], result['triples'], _TRIPLE_COLUMNS, metadata)
    return files
