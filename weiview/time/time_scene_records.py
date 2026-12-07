"""Metadata-only time retention for scene records; no scientific recomputation.

Stable source resolution and schema checks share the channel record mapper.
Only explicit current frame bindings change. See docs/TIME_SCENE_RECORDS.md.
"""
from collections.abc import Mapping

from weiview.channels.channel_scene_records import _Bindings, _FIELDS, _VANTAGE_KINDS, _RemovedDependency, _context, _dict, _index, _metadata, _one, _parameters, _unsupported, _relation as _channel_relation, _vantage as _channel_vantage


__all__ = ['remap_time_records']


class _TimeBindings(_Bindings):
    def __init__(self, mapping, target_metadata, old_objects, new_objects):
        self.target = target_metadata
        shape = target_metadata.get('shape')
        if not isinstance(shape, (list, tuple)) or len(shape) != 5:
            _unsupported('target TCZYX shape')
        for n in shape:
            if not _index(n, 'target shape'):
                _unsupported('target shape')
        self.count = int(shape[0])
        if not isinstance(mapping, Mapping) or not mapping:
            _unsupported('time mapping (no surviving frames)')
        self.mapping = dict(sorted((_index(a, 'mapping source'), _index(b, 'mapping target'))
                                   for a, b in mapping.items()))
        targets = list(self.mapping.values())
        if (any(b <= a for a, b in zip(targets, targets[1:]))
                or targets[-1] >= self.count):
            _unsupported('time mapping must preserve order within target frames')
        self.old, self.new = tuple(old_objects), tuple(new_objects)
        self.old_ids, self.old_uids = self._indices(self.old)
        self.new_ids, self.new_uids = self._indices(self.new)
        self.old_catalog = [obj for obj in self.old if obj.get('kind') in _VANTAGE_KINDS]
        self.new_positions = {id(obj): i for i, obj in enumerate(
            obj for obj in self.new if obj.get('kind') in _VANTAGE_KINDS)}
        self.removed_ids, self.removed_uids = set(), set()
        for obj in self.old:
            try:
                self.current(obj)
            except _RemovedDependency:
                if 'id' in obj:
                    self.removed_ids.add(obj['id'])
                if obj.get('scene_uid'):
                    self.removed_uids.add(obj['scene_uid'])

    def frame(self, value, field):
        frame = _index(value, field)
        if frame not in self.mapping:
            raise _RemovedDependency()
        return self.mapping[frame]

    def current(self, old):
        uid = old.get('scene_uid')
        current = (_one(self.new_uids, uid, 'object UID') if uid
                   else _one(self.new_ids, old.get('id'), 'object ID'))
        expected = -1 if old.get('frame') == -1 else self.frame(old.get('frame'), 'object.frame')
        if current is None:
            raise _RemovedDependency()
        if (current.get('frame') != expected
                or any(current.get(k) != old.get(k) for k in ('kind', 'channel'))):
            _unsupported('new object metadata disagrees with time mapping')
        return current


def _history(result, record, binding, fields=()):
    """Keep one original calculation snapshot and compose its frame mapping."""
    history = record.get('time_remap_history', ())
    if history:
        entry = dict(history[0])
        mapping = entry['mapping']
        # Also collapse histories created by the earlier append-only mapper.
        for step in [item['mapping'] for item in history[1:]] + [binding.mapping]:
            mapping = {original: step[current] for original, current in mapping.items()
                       if current in step}
        entry['mapping'] = mapping
    else:
        entry = dict(mapping=dict(binding.mapping),
                     context=record.get('context'), parameters=record.get('parameters'))
        entry.update({key: record[key] for key in fields if key in record})
    result['time_remap_history'] = [entry]
    return result


def _measurement(record, binding):
    return dict(record, frame=binding.frame(record.get('frame'), 'measurement.frame'))


def _keyframe(record, binding):
    result = dict(record)
    if 'source_frame' in record:
        frame = _index(record['source_frame'], 'keyframe.source_frame')
        nearest = min(binding.mapping, key=lambda old: (abs(old-frame), old))
        result['source_frame'] = binding.mapping[nearest]
    for key in ('position', 'focal', 'up', 'rotation_center', 'scene_text', 'channels'):
        if key in result:
            result[key] = _metadata(result[key])
    if 'visibility' in record:
        removed = {str(identity) for identity in binding.removed_ids}
        result['visibility'] = {key: value for key, value in
            _dict(record['visibility'], 'keyframe.visibility').items() if str(key) not in removed}
    for key in ('object_appearance', 'object_palette_blends'):
        if key in record:
            result[key] = {uid: _metadata(style) for uid, style in
                _dict(record[key], 'keyframe.'+key).items() if uid not in binding.removed_uids}
    return result


def _relation(record, binding):
    return _history(_channel_relation(record, binding), record, binding)


def _vantage(record, binding):
    result = _channel_vantage(record, binding)
    resolved = any(binding.source(source, 'vantage.source')[1] is not None
                   for source in record['context']['sources'])
    if resolved and result['parameters'].get('frame') is not None:
        result['parameters']['frame'] = binding.frame(result['parameters']['frame'], 'vantage.frame')
    return _history(result, record, binding)


def _coloc(record, binding):
    result, p, context = dict(record), _parameters(record), _context(record)
    if p.get('frames') not in ('current', 'all'):
        _unsupported('coloc.frames')
    if p.get('mask_kind') not in ('none', 'channel', 'object'):
        _unsupported('coloc.mask_kind')
    if p['frames'] == 'current':
        p['frame'] = binding.frame(p.get('frame'), 'coloc.parameters.frame')
    elif p.get('frame') is not None:
        _unsupported('coloc all-frame selector')
    if p['mask_kind'] == 'object':
        p['mask_object_id'] = binding.object_id(p.get('mask_object_id'))
    frames = record.get('frames')
    if not isinstance(frames, (list, tuple)):
        _unsupported('coloc frame records')
    kept = []
    for row in frames:
        row = _dict(row, 'coloc frame record')
        frame = _index(row.get('frame'), 'coloc.frame')
        if frame in binding.mapping:
            kept.append(dict(row, frame=binding.mapping[frame]))
    if not kept:
        raise _RemovedDependency()
    context['n_frames'] = binding.count
    result.update(parameters=p, context=context, frames=kept)
    return _history(result, record, binding, ('frames',))


def _rows(records, columns, binding, field):
    if not isinstance(records, (list, tuple)):
        _unsupported(field)
    result = []
    for record in records:
        row = _dict(record, field)
        for column in columns:
            row[column] = binding.frame(row.get(column), field+'.'+column)
        result.append(row)
    return result


def _contact(record, binding):
    result, p, context = dict(record), _parameters(record), _context(record)
    if p.get('tracking') not in ('auto', 'existing'):
        _unsupported('contact.tracking')
    window = context.get('frame_range')
    if not isinstance(window, (list, tuple)) or len(window) != 2:
        _unsupported('contact.context.frame_range')
    lo, hi = (_index(frame, 'contact.frame_range') for frame in window)
    if hi < lo:
        _unsupported('contact.frame_range order')
    # The complete closed interval is a dependency, including unknown/missing
    # observations. Deleting one sample changes censoring and event duration.
    mapped_lo = binding.frame(lo, 'contact.frame_range')
    mapped_hi = binding.frame(hi, 'contact.frame_range')
    for frame in range(lo, hi+1):
        if binding.frame(frame, 'contact.frame_range') != mapped_lo+frame-lo:
            _unsupported('contact surviving interval requires a contiguous shift')
    for side in ('a', 'b'):
        sources = context.get(side)
        if not isinstance(sources, (list, tuple)) or not sources:
            _unsupported('contact.context.'+side)
        context[side] = [binding.source(source, 'contact.context.'+side)[0] for source in sources]
    if p['tracking'] == 'existing':
        context['track_source'], _, _ = binding.source(context.get('track_source'), 'contact.track_source')
    elif context.get('track_source') is not None:
        _unsupported('contact auto tracking with a track_source')
    context.update(frame_range=[mapped_lo, mapped_hi], n_frames=binding.count)
    p.update(start_frame=mapped_lo, end_frame=mapped_hi)
    result.update(parameters=p, context=context)
    for field, columns in (('measurements', ('frame',)),
                           ('events', ('start_frame', 'end_frame')),
                           ('tracks', ('first_frame', 'last_frame'))):
        result[field] = _rows(record.get(field), columns, binding, 'contact.'+field)
    # Absolute start/end_time and every duration stay historical. The graph's
    # numerical bodies also remain historical; the object owner maps live tracks.
    return _history(result, record, binding, ('measurements', 'events', 'tracks'))


def _mask(record, binding):
    if record.get('kind') != 'mask_channel' or record.get('schema_version') != 1:
        _unsupported('mask_channel schema')
    result, p = dict(record), _parameters(record)
    if p.get('mode') not in ('intensity', 'outside_distance', 'inside_distance', 'signed_distance'):
        _unsupported('mask_channel.mode')
    if p.get('frames') not in ('object', 'all'):
        _unsupported('mask_channel.frames')
    result['object_frame'] = binding.frame(record.get('object_frame'), 'mask_channel.object_frame')
    frames = record.get('frames')
    if not isinstance(frames, (list, tuple)):
        _unsupported('mask_channel current frames')
    result['frames'] = [binding.mapping[frame] for frame in
        (_index(frame, 'mask_channel.frames') for frame in frames) if frame in binding.mapping]
    if not result['frames']:
        raise _RemovedDependency()
    if p.get('frame') is not None:
        p['frame'] = binding.frame(p['frame'], 'mask_channel.parameters.frame')
    if 'source_object' in record:
        result['source_object'], _, _ = binding.source(record['source_object'], 'mask_channel.source_object')
    result['parameters'] = p
    return _history(result, record, binding, ('object_frame', 'frames'))


def remap_time_records(state, mapping, target_metadata, old_objects, new_objects):
    """Return updated record collections and removal counts without mutations.

    ``mapping`` is surviving old zero-based T -> new T, strictly increasing.
    ``target_metadata`` follows object_import.dataset_metadata (TCZYX). Objects
    may contain metadata alone. Missing source records already orphaned before
    this edit remain history. Unsupported current schemas raise ValueError.
    """
    binding = _TimeBindings(mapping, target_metadata, old_objects, new_objects)
    result = dict(state)
    counts = dict.fromkeys(_FIELDS, 0)
    remappers = dict(measurement_records=_measurement, keyframes=_keyframe,
        coloc_records=_coloc, relation_records=_relation, contact_records=_contact,
        vantage_records=_vantage, mask_channel_records=_mask)
    for field in _FIELDS:
        if field not in state:
            continue
        records = []
        for record in state[field]:
            try:
                mapped = remappers[field](_dict(record, field), binding)
            except _RemovedDependency:
                counts[field] += 1
            else:
                records.append(mapped)
        result[field] = records
    result['removed_counts'] = counts
    return result
