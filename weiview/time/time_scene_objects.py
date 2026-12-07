"""Remap explicit current time bindings, borrowing unchanged scene bodies.

The tracking CPU owner alone derives topology, segment IDs and frame metrics.
Historical acquisition records are never searched recursively for frame words.
"""
from numbers import Integral

from weiview.tracking.tracking_graph import delete_observations, normalize_tracks


__all__ = ['remap_time_objects']

_KINDS = {'surface', 'cells', 'spots', 'filaments', 'tracks', 'external'}
# Fields owned by normalize_tracks; all other observation fields are snapshots.
_TRACK_FIELDS = {
    'frame', 'point_index', 'track_id', 'x', 'y', 'z', 'length', 'duration',
    'distance', 'displacement', 'step_distance', 'speed', 'frame_interval',
    'gap', 'missing', 'parent_track_id', 'parent_track_ids', 'lineage_id',
    'daughter_count',
}


def _record(value, path):
    if not isinstance(value, dict):
        raise ValueError(f'{path} must be a metadata dictionary')
    return value


def _index(value, path):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f'{path} must be a nonnegative integer frame index')
    return int(value)


def _frame_record(value, mapping, path):
    record = _record(value, path)
    if 'frame' not in record:
        return record, False
    old = _index(record['frame'], path + '.frame')
    frame = mapping.get(old)
    if frame is None:
        return record, True
    return (record if frame == old else dict(record, frame=frame)), False


def _rows(value, mapping):
    if not isinstance(value, list):
        raise ValueError('result.rows must be a list')
    updated = None
    removed = False
    for position, row in enumerate(value):
        current, missing = _frame_record(row, mapping, 'result.rows')
        removed |= missing
        if current is not row:
            if updated is None:
                updated = list(value)
            updated[position] = current
    return value if updated is None else updated, removed


def _filament(value, mapping):
    meta, removed = _frame_record(value, mapping, 'filament_meta')
    updates = {}
    # The depth workflow also accepts a declared graph source dictionary.
    if isinstance(meta.get('source'), dict):
        source, missing = _frame_record(meta['source'], mapping, 'filament_meta.source')
        removed |= missing
        if source is not meta['source']:
            updates['source'] = source
    for key in ('soma', 'seeds', 'spines'):
        if key not in meta:
            continue
        path = 'filament_meta.' + key
        original = _record(meta[key], path)
        # filament_io also accepts the legacy top-level soma frame.
        extension, missing = (_frame_record(original, mapping, path)
                              if key == 'soma' else (original, False))
        removed |= missing
        if 'source' in extension:
            source, missing = _frame_record(extension['source'], mapping, path + '.source')
            removed |= missing
            if source is not extension['source']:
                extension = dict(extension, source=source)
        if extension is not original:
            updates[key] = extension
    if 'imported_context' in meta:
        context, missing = _frame_record(meta['imported_context'], mapping,
                                         'filament_meta.imported_context')
        # The seed editor uses this fallback only without an explicit source.
        removed |= missing and 'source' not in meta.get('seeds', {})
        if context is not meta['imported_context']:
            updates['imported_context'] = context
    if 'last_depth_path' in meta:
        last = _record(meta['last_depth_path'], 'filament_meta.last_depth_path')
        if isinstance(last.get('source'), dict):
            source, missing = _frame_record(last['source'], mapping,
                                            'filament_meta.last_depth_path.source')
            # This source participates in calibration of new depth operations.
            # Retain pre-existing orphan history without inventing a binding.
            if not missing and source is not last['source']:
                current_last = dict(last, source=source)
                current_last.setdefault('acquisition_source', last['source'])
                updates['last_depth_path'] = current_last
    # parameters/editor_parameters persist channel choices, ROI and classifier
    # training sources, but have no separate current frame binding.
    return (dict(meta, **updates) if updates else meta), removed


def _track_dataset(meta, target):
    dataset = _record(meta.get('dataset', {}), 'track_meta.dataset')
    values = dict(n_frames=int(target['shape'][0]), shape=list(target['shape'][-3:]),
                  spacing=list(target['spacing']), unit=target['unit'], source=target['source'])
    updates = {key: value for key, value in values.items() if dataset.get(key) != value}
    if 'dataset' not in meta or updates:
        return dict(meta, dataset=dict(dataset, **updates))
    return meta


def _tracks(result, mapping, target):
    rows = result.get('rows')
    if not isinstance(rows, list):
        raise ValueError('result.rows must be a list')
    deleted = []
    moved = False
    for row in rows:
        _record(row, 'result.rows')
        frame = _index(row.get('frame'), 'result.rows.frame')
        if frame not in mapping:
            deleted.append(row['id'])
        else:
            moved |= frame != mapping[frame]
    meta = _record(result.get('track_meta', {}), 'track_meta')
    if len(deleted) == len(rows):
        return result, True, False
    graph = result
    if deleted or moved:
        # Delete stable observation IDs through the existing CPU API. It drops
        # incident edges without inventing links across the removed frames.
        retained = delete_observations(result, deleted) if deleted else result
        remapped = [dict(row, frame=mapping[row['frame']]) for row in retained['rows']]
        derived = normalize_tracks(dict(retained, rows=remapped))
        originals = {row['id']: row for row in rows}
        observations = []
        for row in derived['rows']:
            original = originals[row['id']]
            # Reattach raw acquisition values by identity after the CPU owner's
            # JSON detachment. Only its actual derived columns are replaced.
            observations.append(dict(row, **{key: value for key, value in original.items()
                                              if key not in _TRACK_FIELDS}))
        derived_meta = dict(derived['track_meta'], **meta)
        for key in ('version', 'next_observation_id', 'next_track_id'):
            derived_meta[key] = derived['track_meta'][key]
        graph = dict(result, **derived)
        graph['rows'] = observations
        meta = derived_meta
        if not deleted:
            # normalize_tracks owns the summaries but copies its inputs. A pure
            # frame edit leaves physical XYZ and row-index topology unchanged.
            graph['points'] = result['points']
            graph['edges'] = result['edges']
    current_meta = _track_dataset(meta, target)
    if graph is not result or current_meta is not result.get('track_meta'):
        graph = dict(graph, track_meta=current_meta)
    return graph, False, bool(deleted)


def remap_time_objects(objects, mapping, target_metadata):
    """Return objects and ordered removed IDs/UIDs and geometry-changed IDs.

    Mapping keys are surviving old zero-based T indices; values strictly
    increase in old-frame order and belong to the target TCZYX grid. Inputs
    and borrowed snapshots must be treated as read-only. Only surviving tracks
    that lose observations require the host to rebuild their geometric actor.
    """
    target = _record(target_metadata, 'target_metadata')
    shape = target.get('shape')
    if (not isinstance(shape, (list, tuple)) or len(shape) != 5
            or any(isinstance(n, bool) or not isinstance(n, Integral) or n <= 0 for n in shape)):
        raise ValueError('target_metadata.shape must be a nonempty TCZYX shape')
    _record(mapping, 'mapping')
    mapped = {_index(old, 'mapping source'): _index(new, 'mapping target')
              for old, new in mapping.items()}
    ordered = sorted(mapped.items())
    if (any(new >= shape[0] for new in mapped.values())
            or any(a[1] >= b[1] for a, b in zip(ordered, ordered[1:]))):
        raise ValueError('mapping targets must strictly increase within target time frames')
    originals = list(objects)
    candidates, removed, geometry_changed = [], set(), set()
    for obj in originals:
        _record(obj, 'object')
        kind = obj.get('kind')
        if kind not in _KINDS:
            raise ValueError(f'unsupported object.kind: {kind!r}')
        current = dict(obj)
        current['params'] = dict(_record(obj.get('params', {}), 'object.params'))
        result = _record(obj.get('result'), 'object.result')
        frame = obj.get('frame')
        if kind == 'external':
            if isinstance(frame, bool) or frame != -1 or obj.get('channel') != -1:
                raise ValueError('external object.frame and object.channel must be -1')
            candidates.append(current)
            continue
        if not (kind == 'tracks' and isinstance(frame, Integral) and frame == -1):
            frame = _index(frame, 'object.frame')
            if frame not in mapped:
                removed.add(obj['id'])
            else:
                current['frame'] = mapped[frame]
        if kind == 'tracks':
            current['result'], missing, changed = _tracks(result, mapped, target)
            if missing:
                removed.add(obj['id'])
            if changed:
                geometry_changed.add(obj['id'])
        else:
            rows, missing = _rows(result.get('rows', []), mapped)
            updates = {}
            if rows is not result.get('rows'):
                updates['rows'] = rows
            if kind == 'filaments' and 'filament_meta' in result:
                filament, lost = _filament(result['filament_meta'], mapped)
                missing |= lost
                if filament is not result['filament_meta']:
                    updates['filament_meta'] = filament
            if missing:
                removed.add(obj['id'])
            if updates:
                current['result'] = dict(result, **updates)
        if 'cell_metadata' in obj:
            current['cell_metadata'], missing = _frame_record(obj['cell_metadata'], mapped, 'cell_metadata')
            if missing:
                removed.add(obj['id'])
        candidates.append(current)

    families = {}
    for obj in originals:
        if obj.get('cell_model'):
            families.setdefault(obj['id'], set()).add(obj['id'])
        if 'cell_parent' in obj:
            families.setdefault(obj['cell_parent'], set()).update((obj['cell_parent'], obj['id']))
    # An absent parent is not evidence of a deletion: history can pass a single
    # child. Propagate only removals established from the supplied candidates.
    while True:
        before = len(removed)
        for family in families.values():
            if family & removed:
                removed.update(family)
        if len(removed) == before:
            break
    return dict(objects=[obj for obj in candidates if obj['id'] not in removed],
                removed_ids=tuple(obj['id'] for obj in originals if obj['id'] in removed),
                removed_uids=tuple(obj['scene_uid'] for obj in originals
                                   if obj['id'] in removed and obj.get('scene_uid') is not None),
                geometry_changed_ids=tuple(obj['id'] for obj in originals
                                           if obj['id'] in geometry_changed and obj['id'] not in removed))
