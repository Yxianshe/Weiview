"""Metadata-only channel retention for the seven scene record collections.

The caller supplies dataset/object metadata and applies the returned state only
after this function succeeds. Numerical results and acquisition provenance are
borrowed, never inspected, serialized, or copied. See CHANNEL_SCENE_RECORDS.md.
"""
from collections.abc import Mapping
from numbers import Integral


__all__ = ['remap_record_state']

_FIELDS = ('measurement_records', 'keyframes', 'coloc_records', 'relation_records',
           'contact_records', 'vantage_records', 'mask_channel_records')
_VANTAGE_KINDS = {'spots', 'surface', 'cells', 'filaments', 'tracks'}
_OBJECT_FIELDS = ('id', 'scene_uid', 'name', 'kind', 'frame', 'channel')


class _RemovedDependency(Exception):
    pass


def _unsupported(field):
    raise ValueError('Unsupported current record binding: '+field)


def _dict(value, field):
    if not isinstance(value, Mapping):
        _unsupported(field)
    return dict(value)


def _index(value, field):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        _unsupported(field)
    return int(value)


def _metadata(value):
    """Own a known small metadata subtree; opaque array leaves stay borrowed."""
    if isinstance(value, dict):
        return {key: _metadata(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_metadata(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_metadata(item) for item in value)
    return value


def _parameters(record):
    p = _dict(record.get('parameters'), 'parameters')
    for key in ('selected', 'roi', 'block_xyz'):
        if key in p:
            p[key] = _metadata(p[key])
    return p


def _context(record):
    context = _dict(record.get('context'), 'context')
    for key in ('shape', 'shapeZYX', 'spacing', 'spacingXYZ', 'frame_range'):
        if key in context:
            context[key] = _metadata(context[key])
    return context


def _one(index, key, field):
    matches = index.get(key, ())
    if len(matches) > 1:
        _unsupported(field+' (ambiguous stable identity)')
    return matches[0] if matches else None


class _Bindings:
    def __init__(self, mapping, target_metadata, old_objects, new_objects):
        self.target = target_metadata
        self.count = _index(target_metadata['shape'][1], 'target channel count')
        if not self.count:
            _unsupported('target channel count')
        self.mapping = {_index(a, 'mapping source'): _index(b, 'mapping target')
                        for a, b in mapping.items()}
        if (len(set(self.mapping.values())) != len(self.mapping)
                or any(c >= self.count for c in self.mapping.values())):
            _unsupported('mapping target')
        self.old = tuple(old_objects)
        self.new = tuple(new_objects)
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

    @staticmethod
    def _indices(objects):
        ids, uids = {}, {}
        for obj in objects:
            if 'id' in obj:
                ids.setdefault(obj['id'], []).append(obj)
            if obj.get('scene_uid'):
                uids.setdefault(obj['scene_uid'], []).append(obj)
        return ids, uids

    def channel(self, value, field):
        index = _index(value, field)
        if index not in self.mapping:
            raise _RemovedDependency()
        return self.mapping[index]

    def current(self, old):
        uid = old.get('scene_uid')
        current = (_one(self.new_uids, uid, 'object UID') if uid
                   else _one(self.new_ids, old.get('id'), 'object ID'))
        if current is None:
            raise _RemovedDependency()
        old_channel = old.get('channel')
        expected = -1 if old_channel == -1 else self.channel(old_channel, 'object.channel')
        if (current.get('channel') != expected
                or any(current.get(k) != old.get(k) for k in ('kind', 'frame'))):
            _unsupported('new object metadata disagrees with mapping')
        return current

    def source(self, saved, field):
        ref = _dict(saved, field)
        if not {'kind', 'frame', 'channel'} <= ref.keys():
            _unsupported(field)
        uid = ref.get('scene_uid')
        if uid:
            old = _one(self.old_uids, uid, field)
        elif 'id' in ref:
            _index(ref['id'], field+'.id')
            old = _one(self.old_ids, ref['id'], field)
        else:
            _unsupported(field+' (missing stable identity)')
        # Already-unresolved history is not a dependency lost by this edit.
        if old is None or any(old.get(k) != ref[k] for k in ('kind', 'frame', 'channel')):
            return ref, None, None
        current = self.current(old)
        for key in _OBJECT_FIELDS:
            if key in current:
                ref[key] = current[key]
        return ref, current, old

    def object_id(self, identity):
        _index(identity, 'mask_object_id')
        old = _one(self.old_ids, identity, 'mask_object_id')
        return identity if old is None else self.current(old)['id']

    def descriptor(self, saved, old_channel, field):
        ref = _dict(saved, field)
        if ref.get('index') != old_channel:
            _unsupported(field+'.index disagrees with parameters')
        index = self.channel(old_channel, field)
        names = self.target.get('channel_names', ())
        name = names[index] if names else None
        ref.update(index=index, name=name if name and name.strip() else None)
        ref.pop('ambiguous', None)
        if ref['name'] is not None and names.count(name) != 1:
            ref['ambiguous'] = True
        return ref


def _measurement(record, binding):
    result = dict(record)
    result['channels'] = [binding.channel(c, 'measurement.channels') for c in record['channels']]
    if any(a != b for a, b in binding.mapping.items()):
        result['source_n_channels'] = binding.count
    return result


def _keyframe(record, binding, added_states):
    result = dict(record)
    for key in ('position', 'focal', 'up', 'rotation_center', 'scene_text'):
        if key in result:
            result[key] = _metadata(result[key])
    if 'channels' in record:
        old = record['channels']
        channels = [None]*binding.count
        for source, target in binding.mapping.items():
            if source >= len(old):
                _unsupported('keyframe.channels count')
            channels[target] = _metadata(old[source])
        vacant = [i for i, state in enumerate(channels) if state is None]
        if len(vacant) != len(added_states):
            _unsupported('keyframe added_states count')
        for index, state in zip(vacant, added_states):
            channels[index] = _metadata(state)
            channels[index]['visible'] = False
        result['channels'] = channels
    if 'visibility' in record:
        removed = {str(identity) for identity in binding.removed_ids}
        result['visibility'] = {key: value for key, value in record['visibility'].items()
                                if str(key) not in removed}
    for key in ('object_appearance', 'object_palette_blends'):
        if key in record:
            result[key] = {uid: _metadata(style) for uid, style in record[key].items()
                           if uid not in binding.removed_uids}
    return result


def _coloc(record, binding):
    result, p, context = dict(record), _parameters(record), _context(record)
    if p.get('mask_kind') not in ('none', 'channel', 'object'):
        _unsupported('coloc.mask_kind')
    fields = ['channel_a', 'channel_b']
    if p['mask_kind'] == 'channel':
        fields.append('mask_channel')
    for field in fields:
        old = p[field]
        p[field] = binding.channel(old, 'coloc.'+field)
        context[field] = binding.descriptor(context.get(field), old, 'coloc.context.'+field)
    if p['mask_kind'] == 'object':
        p['mask_object_id'] = binding.object_id(p['mask_object_id'])
    if 'channel' in record:
        result['channel'] = binding.channel(record['channel'], 'coloc.output')
    result.update(parameters=p, context=context)
    return result


def _relation(record, binding):
    result, p, context = dict(record), _parameters(record), _context(record)
    kind = record.get('kind')
    if kind == 'spot_colocalization':
        if p.get('source_count') not in (2, 3):
            _unsupported('spot_colocalization.source_count')
        sides = 'abc'[:p['source_count']]
    elif kind in (None, 'object_relations', 'object_relations_result'):
        if p.get('mode') not in ('center', 'boundary', 'spots_in_labels',
                                  'filament_centerline', 'filament_boundary'):
            _unsupported('relation.mode')
        sides = 'ab'
    else:
        _unsupported('relation.kind')
    for side in sides:
        context[side], _, _ = binding.source(context.get(side), 'relation.context.'+side)
    result.update(parameters=p, context=context)
    return result


def _contact(record, binding):
    result, p, context = dict(record), _parameters(record), _context(record)
    if p.get('tracking') not in ('auto', 'existing'):
        _unsupported('contact.tracking')
    for side in ('a', 'b'):
        sources = context.get(side)
        if not isinstance(sources, (list, tuple)) or not sources:
            _unsupported('contact.context.'+side)
        context[side] = [binding.source(source, 'contact.context.'+side)[0] for source in sources]
    if p['tracking'] == 'existing':
        context['track_source'], _, _ = binding.source(context.get('track_source'), 'contact.track_source')
    elif context.get('track_source') is not None:
        _unsupported('contact auto tracking with a track_source')
    result.update(parameters=p, context=context)
    return result


def _vantage(record, binding):
    result, p, context = dict(record), _parameters(record), _context(record)
    if p.get('mode') not in ('1d', '2d', 'time', 'spatial', 'objects'):
        _unsupported('vantage.mode')
    sources = context.get('sources')
    if not isinstance(sources, (list, tuple)):
        _unsupported('vantage.context.sources')
    indices, mapped_sources, aligned = {}, [], True
    for source in sources:
        index = _index(source.get('index'), 'vantage.source.index')
        if index in indices:
            _unsupported('vantage duplicate source index')
        ref, current, old = binding.source(source, 'vantage.source')
        aligned = aligned and index < len(binding.old_catalog) and binding.old_catalog[index] is old
        if current is not None:
            if id(current) not in binding.new_positions:
                _unsupported('vantage source kind')
            ref['index'] = binding.new_positions[id(current)]
        indices[index] = ref['index']
        mapped_sources.append(ref)
    selected = p.get('selected')
    if not isinstance(selected, (list, tuple)) or any(i not in indices for i in selected):
        _unsupported('vantage.selected missing source context')
    p['selected'] = [indices[i] for i in selected]
    for key in ('spatial_a', 'spatial_b'):
        index = p.get(key)
        if index is None:
            continue
        index = _index(index, 'vantage.'+key)
        if index in indices:
            p[key] = indices[index]
        elif aligned and index < len(binding.old_catalog):
            try:
                current = binding.current(binding.old_catalog[index])
            except _RemovedDependency:
                if p['mode'] == 'spatial':
                    raise
            else:
                p[key] = binding.new_positions[id(current)]
        elif p['mode'] == 'spatial':
            # The dialog can retain old catalog slots. Without an aligned
            # source context, its unrecorded role index cannot be guessed.
            _unsupported('vantage.'+key+' lacks an identifiable source context')
    context['sources'] = mapped_sources
    result.update(parameters=p, context=context)
    return result


def _mask(record, binding):
    if record.get('kind') != 'mask_channel' or record.get('schema_version') != 1:
        _unsupported('mask_channel schema')
    result, p = dict(record), _parameters(record)
    if p.get('mode') not in ('intensity', 'outside_distance', 'inside_distance', 'signed_distance'):
        _unsupported('mask_channel.mode')
    p['source_channel'] = binding.channel(p['source_channel'], 'mask_channel.source_channel')
    for field in ('channel', 'channel_index'):
        if field in record:
            result[field] = binding.channel(record[field], 'mask_channel.'+field)
    if 'source_object' in record:
        result['source_object'], _, _ = binding.source(record['source_object'], 'mask_channel.source_object')
    result['parameters'] = p
    # source, shape/dtype/byte counts, frame_summaries and spot_geometry describe
    # acquisition/calculation, not current selectors. Keep them exactly borrowed.
    return result


def remap_record_state(state, mapping, target_metadata, old_objects, new_objects, added_states=()):
    """Return fresh record metadata plus per-collection removal counts.

    ``mapping`` contains surviving old zero-based C -> new C entries. Missing
    entries denote deleted channels. ``target_metadata`` follows
    object_import.dataset_metadata. Objects may be metadata-only references.
    Exceptions leave every input unchanged; the caller owns applying the result.
    """
    binding = _Bindings(mapping, target_metadata, old_objects, new_objects)
    result = dict(state)
    counts = {field: 0 for field in _FIELDS}
    remappers = dict(measurement_records=_measurement, coloc_records=_coloc,
                     relation_records=_relation, contact_records=_contact,
                     vantage_records=_vantage, mask_channel_records=_mask)
    added_states = tuple(added_states)
    for field in _FIELDS:
        if field not in state:
            continue
        records = []
        for record in state[field]:
            try:
                mapped = (_keyframe(record, binding, added_states) if field == 'keyframes'
                          else remappers[field](record, binding))
            except _RemovedDependency:
                counts[field] += 1
            else:
                records.append(mapped)
        result[field] = records
    result['removed_counts'] = counts
    return result
