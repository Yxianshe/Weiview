"""Qt-free scene binding, sparse contact composition, whole-track copies and IO.

Scene objects retain label ownership. Geometry/events and graph edits belong to
their existing owners; this module only binds their explicit contracts.
"""
from collections.abc import Mapping
from copy import deepcopy
import csv
import json
from numbers import Integral, Real
from pathlib import Path
from uuid import uuid4

import numpy as np

from weiview.colocalization.relation_workflow import object_context
from weiview.tracking.tracking_graph import normalize_tracks, delete_observations
from weiview.tracking.tracking_workflow import dataset_context, bind_tracks, validate_context

__all__ = ['validate_parameters', 'resolve_sources', 'build_contacts',
           'prepare_contact_track_copies', 'save_parameters', 'load_parameters',
           'resolve_parameters', 'export_results']

_DEFAULTS = dict(method='distance', max_distance=1., min_overlap_fraction=0.,
                 min_samples=1, start_frame=0, end_frame=None, interval=1.,
                 time_unit='frame', tracking='auto', track_min_overlap=.5,
                 allow_divisions=True)
_EVENT_COLUMNS = ('id', 'track_id', 'first_observation_id', 'last_observation_id',
    'start_frame', 'end_frame', 'sample_count', 'start_time', 'end_time',
    'elapsed_duration', 'sampled_duration', 'accepted', 'left_censored',
    'right_censored', 'min_distance', 'max_distance', 'max_overlap_fraction')
_OBSERVATION_COLUMNS = ('id', 'observation_id', 'track_id', 'label_id', 'frame',
    'voxel_count', 'overlap_voxels', 'overlap_fraction', 'distance', 'target_id',
    'within_contact', 'a_x', 'a_y', 'a_z', 'b_x', 'b_y', 'b_z')
_TRACK_COLUMNS = ('id', 'first_frame', 'last_frame', 'observed_samples',
    'known_samples', 'unknown_samples', 'missing_frames', 'contact_samples',
    'contact_percent', 'event_count', 'accepted_event_count',
    'contact_sample_duration', 'accepted_sample_duration', 'max_event_duration',
    'elapsed_duration')
_BLOCK = 65536


def _check(cancel):
    if cancel is not None and cancel():
        raise InterruptedError('Contact analysis cancelled')


def _integer(value, name, minimum=0, maximum=None):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
            or value < minimum or maximum is not None and value > maximum):
        raise ValueError(name + ' must be an integer in range')
    return int(value)


def _real(value, name, minimum=0., maximum=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(name + ' must be a finite real in range')
    try:
        value = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(name + ' must be a finite real in range') from exc
    if not np.isfinite(value) or value < minimum or maximum is not None and value > maximum:
        raise ValueError(name + ' must be a finite real in range')
    return value


def validate_parameters(parameters):
    """Return exactly eleven canonical parameters, with explicit time units."""
    if not isinstance(parameters, Mapping) or set(parameters) - _DEFAULTS.keys():
        raise ValueError('parameters must contain only the eleven contact parameters')
    p = dict(_DEFAULTS, **parameters)
    if not isinstance(p['method'], str) or p['method'] not in ('distance', 'overlap'):
        raise ValueError('method must be distance or overlap')
    if not isinstance(p['tracking'], str) or p['tracking'] not in ('auto', 'existing'):
        raise ValueError('tracking must be auto or existing')
    if not isinstance(p['time_unit'], str) or p['time_unit'] not in ('frame', 's', 'ms', 'min', 'h'):
        raise ValueError('time_unit must be frame/s/ms/min/h')
    for key in ('max_distance', 'interval'):
        p[key] = _real(p[key], key)
    for key in ('min_overlap_fraction', 'track_min_overlap'):
        p[key] = _real(p[key], key, maximum=1.)
    p['min_samples'] = _integer(p['min_samples'], 'min_samples', 1)
    p['start_frame'] = _integer(p['start_frame'], 'start_frame')
    if p['end_frame'] is None:
        if p['start_frame'] != 0:
            raise ValueError('end_frame=None denotes the full time domain starting at 0')
    else:
        p['end_frame'] = _integer(p['end_frame'], 'end_frame', p['start_frame'])
    if p['interval'] <= 0 or p['time_unit'] == 'frame' and p['interval'] != 1.:
        raise ValueError('interval must be positive; frame units require interval=1')
    if not isinstance(p['allow_divisions'], (bool, np.bool_)):
        raise ValueError('allow_divisions must be boolean')
    p['allow_divisions'] = bool(p['allow_divisions'])
    if p['method'] == 'overlap': p['max_distance'] = 0.
    else: p['min_overlap_fraction'] = 0.
    if p['tracking'] == 'existing':
        p.update(track_min_overlap=.5, allow_divisions=False)
    return p


def _frame_range(dataset, p):
    end = dataset.n_frames-1 if p['end_frame'] is None else p['end_frame']
    if not 0 <= p['start_frame'] <= end < dataset.n_frames:
        raise ValueError('analysis frame range exceeds dataset')
    return [p['start_frame'], end]


def _scene_metadata(obj, dataset, *, tracks=False):
    if not isinstance(obj, Mapping):
        raise ValueError('source must be an explicit scene mapping')
    _integer(obj.get('id'), 'scene ID')
    if not isinstance(obj.get('scene_uid'), str) or not obj['scene_uid'].strip():
        raise ValueError('source requires a persistent scene_uid')
    if not isinstance(obj.get('name'), str):
        raise ValueError('source requires a name')
    _integer(obj.get('channel'), 'channel', 0, dataset.n_channels-1)
    # Tracks scene frame=-1 is the host's all-T sentinel; label sources always
    # retain their explicit nonnegative frame. Graph rows are bound separately.
    _integer(obj.get('frame'), 'source frame', -1 if tracks else 0, dataset.n_frames-1)
    if obj.get('kind') not in (('tracks',) if tracks else ('surface', 'cells')):
        raise ValueError('source must be Tracks' if tracks else 'source must be a Surface/Cells label object')
    if not isinstance(obj.get('result'), Mapping):
        raise ValueError('source requires a result mapping')


def _label_source(obj, dataset, cancel):
    _scene_metadata(obj, dataset)
    result = obj['result']
    labels = result.get('labels')
    if ('points' in result or 'edges' in result or not isinstance(labels, np.ndarray)
            or labels.shape != tuple(dataset.shape[-3:]) or labels.dtype.kind not in 'iu'
            or not labels.size):
        raise ValueError('source requires nonempty same-shape 3D integer labels without points/edges')
    if labels.dtype.kind == 'i':
        for start in range(0, labels.size, _BLOCK):
            _check(cancel)
            if np.any(labels.flat[start:start+_BLOCK] < 0):
                raise ValueError('source labels must be nonnegative')


def _sources(dataset, a_inputs, b_inputs, p, tracks, cancel=None):
    """Validate frame maps without retaining or copying voxel data."""
    frame_range = _frame_range(dataset, p)
    groups = []
    for inputs in (a_inputs, b_inputs):
        chosen, scene_ids, uids = {}, set(), set()
        try:
            iterator = iter(inputs)
        except TypeError as exc:
            raise ValueError('source inputs must be explicit scene mappings') from exc
        for obj in iterator:
            _check(cancel)
            _label_source(obj, dataset, cancel)
            if obj['id'] in scene_ids or obj['scene_uid'] in uids:
                raise ValueError('source scene IDs and UIDs must be unique')
            scene_ids.add(obj['id']); uids.add(obj['scene_uid'])
            frame = int(obj['frame'])
            if not frame_range[0] <= frame <= frame_range[1]:
                continue
            if frame in chosen:
                raise ValueError('each role requires exactly one source per frame')
            chosen[frame] = obj
        if len(chosen) != frame_range[1]-frame_range[0]+1:
            raise ValueError('source frame map is incomplete for the closed analysis range')
        ordered = tuple(chosen[f] for f in sorted(chosen))
        if len({obj['channel'] for obj in ordered}) != 1:
            raise ValueError('source role must use one consistent channel')
        groups.append(ordered)
    a, b = groups
    if ({obj['id'] for obj in a} & {obj['id'] for obj in b}
            or {obj['scene_uid'] for obj in a} & {obj['scene_uid'] for obj in b}
            or {id(obj) for obj in a} & {id(obj) for obj in b}):
        raise ValueError('A and B must have distinct scene objects and UIDs')
    if p['tracking'] == 'existing':
        _scene_metadata(tracks, dataset, tracks=True)
        if tracks['channel'] != a[0]['channel']:
            raise ValueError('Tracks channel must match A')
    else:
        tracks = None
    context = dict(source=dataset.source, shape=list(dataset.shape[-3:]),
        spacing=list(map(float, dataset.spacing)), unit=dataset.unit,
        n_frames=int(dataset.n_frames), frame_range=frame_range,
        a=[object_context(obj) for obj in a], b=[object_context(obj) for obj in b],
        track_source=object_context(tracks) if tracks is not None else None,
        time_unit=p['time_unit'], interval=p['interval'])
    return a, b, tracks, context


def resolve_sources(dataset, objects, ids_a, ids_b, parameters, *, track_id=None):
    """Return sorted scene mapping tuples, optional Tracks mapping, and context."""
    p = validate_parameters(parameters)
    objects = tuple(objects)
    def selected(ids):
        try:
            ids = [_integer(i, 'selected scene ID') for i in ids]
        except TypeError as exc:
            raise ValueError('selection must contain scene IDs') from exc
        if len(set(ids)) != len(ids):
            raise ValueError('selected scene IDs must be unique')
        chosen = []
        for ident in ids:
            matches = [obj for obj in objects if obj.get('id') == ident]
            if len(matches) != 1:
                raise ValueError('cannot uniquely resolve selected scene ID')
            chosen.append(matches[0])
        return chosen
    a, b = selected(ids_a), selected(ids_b)
    tracks = selected([track_id])[0] if p['tracking'] == 'existing' else None
    return _sources(dataset, a, b, p, tracks)


def build_contacts(dataset, a_inputs, b_inputs, parameters, *, tracks=None, cancel=None):
    """Compose per-frame surface geometry with sparse tracked observations.

    Existing Tracks must already be dataset-bound. The selected graph is
    detached; its full time span is retained, while measurements cover only
    observations with an exact unique frame/label binding in the closed window.
    Auto association streams the original label arrays through the old owner.
    """
    if cancel is not None and not callable(cancel):
        raise ValueError('cancel must be callable or None')
    _check(cancel)
    p = validate_parameters(parameters)
    a, b, track_obj, context = _sources(dataset, a_inputs, b_inputs, p, tracks, cancel)
    binding = dataset_context(dataset, a[0]['channel'])
    lo, hi = context['frame_range']
    if track_obj is None:
        from weiview.tracking.tracking_lineage import track_label_frames
        def label_frames():
            for obj in a:
                _check(cancel)
                yield obj['result']['labels']
        raw = track_label_frames(label_frames(), spacing=dataset.spacing,
            min_overlap=p['track_min_overlap'], allow_divisions=p['allow_divisions'], cancel=cancel)
        for i, row in enumerate(raw['rows']):
            if i % _BLOCK == 0: _check(cancel)
            row['frame'] += lo
        raw['track_meta'].update(label_source='scene', source_objects=[obj['id'] for obj in a],
                                 source_contexts=deepcopy(context['a']))
    else:
        raw = track_obj['result']
        if not isinstance(raw.get('track_meta', {}).get('dataset'), Mapping):
            raise ValueError('existing Tracks require dataset provenance before contact analysis')
    _check(cancel)
    graph = bind_tracks(raw, binding)
    _check(cancel)
    by_frame, seen, outside = {}, set(), 0
    for i, row in enumerate(graph['rows']):
        if i % _BLOCK == 0: _check(cancel)
        frame = row['frame']
        if not lo <= frame <= hi:
            outside += 1
            continue
        label_id = _integer(row.get('label_id'), 'observation label_id', 1, 2**64-1)
        _integer(row['id'], 'observation ID', 1, 2**64-1)
        _integer(row['track_id'], 'track ID', 1, 2**64-1)
        if (frame, label_id) in seen:
            raise ValueError('each frame/label_id may bind to only one observation')
        seen.add((frame, label_id))
        by_frame.setdefault(frame, []).append(row)
    from weiview.surfaces.surface_contacts import measure_surface_contacts
    from weiview.colocalization.contact_events import contact_episodes
    measurements, source_count = [], 0
    definition = None
    for aa, bb in zip(a, b):
        _check(cancel)
        geometry = measure_surface_contacts(aa['result'], bb['result'], dataset.spacing,
            method=p['method'], max_distance=p['max_distance'],
            min_overlap_fraction=p['min_overlap_fraction'], cancel=cancel)
        _check(cancel)
        source_count += geometry['summary']['source_count']
        definition = geometry['summary']['geometry_definition']
        labels = {r['id']: r for r in geometry['rows']}
        for i, observation in enumerate(by_frame.get(aa['frame'], ())):
            if i % _BLOCK == 0: _check(cancel)
            label_id = observation['label_id']
            if label_id not in labels:
                raise ValueError('observation label_id does not match an actual A label in its frame')
            measured = dict(labels[label_id])
            measured.update(id=observation['id'], observation_id=observation['id'],
                label_id=int(label_id), track_id=observation['track_id'], frame=observation['frame'])
            measurements.append(measured)
        del geometry, labels
    measurements.sort(key=lambda row: (row['track_id'], row['frame']))
    episodes = contact_episodes(measurements, context['frame_range'], min_samples=p['min_samples'],
        interval=p['interval'], time_unit=p['time_unit'], cancel=cancel)
    _check(cancel)
    summary = dict(episodes['summary'], method=p['method'], geometry_definition=definition,
        frame_count=hi-lo+1, source_label_observations=source_count,
        untracked_surface_count=source_count-len(measurements), observations_outside_range=outside)
    context['analysis_uid'] = str(uuid4())
    return dict(parameters=p, context=context, measurements=measurements,
                events=episodes['events'], tracks=episodes['tracks'], summary=summary, graph=graph)


def _json_scalar(value):
    if isinstance(value, np.generic): return value.item()
    raise TypeError('Contact records cannot contain arrays: '+type(value).__name__)


def _payload(payload):
    try:
        if (not isinstance(payload, Mapping) or type(payload.get('version')) is not int
                or payload['version'] != 1 or payload.get('kind') != 'contact_analysis'):
            raise ValueError('unsupported contact analysis parameter file')
        p = validate_parameters(payload['parameters'])
        ctx = payload['context']
        if not isinstance(ctx, Mapping): raise ValueError('missing context')
        n = _integer(ctx['n_frames'], 'n_frames', 1)
        expected = [p['start_frame'], n-1 if p['end_frame'] is None else p['end_frame']]
        if not isinstance(ctx['frame_range'], (list, tuple)) or len(ctx['frame_range']) != 2:
            raise ValueError('context frame_range must be a closed integer pair')
        for frame in ctx['frame_range']: _integer(frame, 'context frame')
        _real(ctx['interval'], 'context interval')
        if (ctx['frame_range'] != expected or expected[1] >= n
                or not isinstance(ctx['time_unit'], str) or ctx['time_unit'] != p['time_unit']
                or ctx['interval'] != p['interval']):
            raise ValueError('parameter context disagrees with range or explicit time settings')
        if not isinstance(ctx['source'], str) or not isinstance(ctx['unit'], str) or not ctx['unit']:
            raise ValueError('source and length unit must be explicit')
        if len(ctx['shape']) != 3 or len(ctx['spacing']) != 3:
            raise ValueError('shape/spacing must have three components')
        for value in ctx['shape']: _integer(value, 'shape', 1)
        for value in ctx['spacing']:
            if _real(value, 'spacing') <= 0: raise ValueError('spacing must be positive')
        for side in ('a', 'b'):
            records = ctx[side]
            if not isinstance(records, (list, tuple)) or len(records) != expected[1]-expected[0]+1:
                raise ValueError('parameter sources require complete frame maps')
            for frame, saved in zip(range(expected[0], expected[1]+1), records):
                if (saved['kind'] not in ('surface', 'cells') or saved['frame'] != frame
                        or not isinstance(saved.get('scene_uid'), str) or not saved['scene_uid']):
                    raise ValueError('parameter source binding requires UID/kind/frame/channel')
                _integer(saved['frame'], 'source frame')
                _integer(saved['channel'], 'source channel')
            if len({r['channel'] for r in records}) != 1:
                raise ValueError('parameter source channel is inconsistent')
        track = ctx['track_source']
        if p['tracking'] == 'existing':
            if (not isinstance(track, Mapping) or track['kind'] != 'tracks'
                    or not isinstance(track.get('scene_uid'), str) or not track['scene_uid']):
                raise ValueError('parameter source requires Tracks UID')
        elif track is not None:
            raise ValueError('auto tracking must have no track source')
        return dict(payload, parameters=p)
    except (KeyError, TypeError) as exc:
        raise ValueError('invalid contact analysis parameter context') from exc


def save_parameters(path, parameters, context):
    payload = _payload(dict(version=1, kind='contact_analysis',
                            parameters=validate_parameters(parameters), context=context))
    Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2,
        allow_nan=False, default=_json_scalar)+'\n', encoding='utf-8')


def load_parameters(path):
    return _payload(json.loads(Path(path).read_text(encoding='utf-8-sig')))


def resolve_parameters(dataset, objects, payload):
    """Rebind UID/kind/frame/channel and dataset provenance, never object names."""
    payload = _payload(payload)
    p, ctx = payload['parameters'], payload['context']
    objects = tuple(objects)
    # Reuse the tracking dataset validator for exact source/shape/channel/unit
    # and the owner's spacing tolerance; time is deliberately tool-owned.
    channel = _integer(ctx['a'][0]['channel'], 'source channel', 0, dataset.n_channels-1)
    current = dataset_context(dataset, channel)
    saved = {k: ctx[k] for k in ('source', 'shape', 'spacing', 'unit', 'n_frames')}
    saved['channel'] = current['channel']
    validate_context(saved, current)
    def match(record):
        matches = [obj for obj in objects if obj.get('scene_uid') == record['scene_uid']]
        if len(matches) != 1 or any(matches[0].get(k) != record.get(k) for k in ('kind', 'frame', 'channel')):
            raise ValueError('cannot uniquely resolve source UID/kind/frame/channel')
        return matches[0]['id']
    a, b = [[match(r) for r in ctx[side]] for side in ('a', 'b')]
    track = match(ctx['track_source']) if ctx['track_source'] is not None else None
    resolve_sources(dataset, objects, a, b, p, track_id=track)
    return a, b, track, p


def prepare_contact_track_copies(result, *, include_unmatched=False, cancel=None):
    """Prepare whole original tracks; only window-observed IDs are eligible."""
    _check(cancel)
    if not isinstance(include_unmatched, (bool, np.bool_)):
        raise ValueError('include_unmatched must be boolean')
    p = validate_parameters(result['parameters'])
    context = result['context']
    lo, hi = context['frame_range']
    eligible = set()
    for i, row in enumerate(result['measurements']):
        if i % _BLOCK == 0: _check(cancel)
        if lo <= row['frame'] <= hi: eligible.add(row['track_id'])
    matched = {e['track_id'] for e in result['events'] if e['accepted']} & eligible
    group_uid = str(uuid4())
    group_name = '表面时序接触 · '+context.get('analysis_uid', group_uid)
    prepared = []
    for category, ids in (('matched', matched), ('unmatched', eligible-matched)):
        _check(cancel)
        if not ids or category == 'unmatched' and not include_unmatched: continue
        graph = result['graph']
        dropped = []
        for i, row in enumerate(graph['rows']):
            if i % _BLOCK == 0: _check(cancel)
            if row['track_id'] not in ids: dropped.append(row['id'])
        # A partial division must become separate roots. Otherwise the graph
        # owner correctly merges its now nonbranching parent/daughter path,
        # which would discard a selected original stable track ID. Select edges
        # once, then let the existing owner perform every graph derivation.
        branch_targets = {}
        for i, (start, end) in enumerate(graph['edges']):
            if i % _BLOCK == 0: _check(cancel)
            if graph['rows'][start]['track_id'] != graph['rows'][end]['track_id']:
                branch_targets.setdefault(int(start), []).append(int(end))
        cut_parents = {start for start, ends in branch_targets.items()
            if graph['rows'][start]['track_id'] not in ids
            or any(graph['rows'][end]['track_id'] not in ids for end in ends)}
        if cut_parents:
            retained_edges = []
            for i, edge in enumerate(graph['edges']):
                if i % _BLOCK == 0: _check(cancel)
                if int(edge[0]) not in cut_parents: retained_edges.append(edge)
            selection = dict(graph, edges=np.asarray(retained_edges, dtype=np.intp).reshape(-1, 2))
        else:
            selection = graph
        copied = delete_observations(selection, dropped)
        _check(cancel)
        tag = dict(group_uid=group_uid, group_name=group_name, category=category,
                   parameters=deepcopy(p), context=deepcopy(context),
                   selected_track_ids=sorted(ids), selected_events=[])
        for i, event in enumerate(result['events']):
            if i % _BLOCK == 0: _check(cancel)
            if event['track_id'] in ids: tag['selected_events'].append(deepcopy(event))
        prior = copied['track_meta'].get('contact_analysis')
        if prior is not None: tag['provenance'] = dict(contact_analysis=deepcopy(prior))
        copied['track_meta']['contact_analysis'] = tag
        label = '接触' if category == 'matched' else '未达接触事件标准'
        prepared.append(dict(name=group_name+' · '+label, result=copied, category=category))
    _check(cancel)
    return prepared


def _write_csv(path, rows, columns, metadata):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=[*metadata, *columns])
        writer.writeheader()
        for row in rows: writer.writerow(dict(metadata, **row))


def export_results(path, result):
    """Write exactly JSON/events/observations/tracks, including rejected events.

    The JSON record is the six scientific result fields, excluding graph. IO has
    no cancel argument and already written files are not transactionally undone.
    """
    p = validate_parameters(result['parameters'])
    context = result['context']
    payload = dict(version=1, kind='contact_analysis_result', **{key: result[key]
        for key in ('parameters', 'context', 'measurements', 'events', 'tracks', 'summary')})
    payload['parameters'] = p
    serialized = json.dumps(payload, ensure_ascii=False, indent=2,
                            allow_nan=False, default=_json_scalar)+'\n'
    path = Path(path)
    files = [path.with_suffix('.json'), *(path.with_name(path.stem+suffix+'.csv')
        for suffix in ('-events', '-observations', '-tracks'))]
    metadata = dict(method=p['method'], length_unit=context['unit'],
        time_unit=p['time_unit'], interval=p['interval'],
        analysis_start_frame=context['frame_range'][0], analysis_end_frame=context['frame_range'][1],
        geometry_definition=result['summary']['geometry_definition'],
        temporal_definition=result['summary'].get('temporal_definition', ''))
    files[0].write_text(serialized, encoding='utf-8')
    for output, key, columns in zip(files[1:], ('events', 'measurements', 'tracks'),
                                    (_EVENT_COLUMNS, _OBSERVATION_COLUMNS, _TRACK_COLUMNS)):
        _write_csv(output, result[key], columns, metadata)
    return files
