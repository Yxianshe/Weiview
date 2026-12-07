"""Remap current scene bindings without reading or copying scientific bodies.

Only the explicit binding paths below are interpreted. Other metadata, raw
tables, provenance, geometry and unchanged statistics are borrowed read-only.
"""
from numbers import Integral


__all__ = ['remap_objects']

_KINDS = {'surface', 'cells', 'spots', 'filaments', 'tracks', 'external'}


def _record(value, path):
    if not isinstance(value, dict):
        raise ValueError(f'{path} must be a metadata dictionary')
    return value


def _index(value, path):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f'{path} must be a nonnegative integer channel index')
    return int(value)


def _channel(value, mapping, path):
    return mapping.get(_index(value, path))


def _binding(value, mapping, names, path, *, resolve_name=False):
    """Descriptors and the CPU owners' legacy scalar accessory channels."""
    if isinstance(value, dict):
        index = _channel(value.get('index'), mapping, path + '.index')
        name = value.get('name')
        if name is not None and not isinstance(name, str):
            raise ValueError(f'{path}.name must be a string or null')
        # cell_recipe._resolve_channel gives an explicit name precedence over
        # its portable saved index. Only surviving old channels may match.
        if resolve_name and name is not None and names:
            matches = [i for i, candidate in enumerate(names) if candidate == name and i in mapping.values()]
            if len(matches) > 1:
                raise ValueError(f'{path}.name is ambiguous')
            index = matches[0] if matches else None
        if index is None:
            return dict(value), True
        return dict(value, index=index, name=names[index] if names else None), False
    index = _channel(value, mapping, path)
    return (value, True) if index is None else (index, False)


def _source(value, mapping, target, path):
    source = dict(_record(value, path))
    removed = False
    if 'channel' in source:
        source['channel'], removed = _binding(source['channel'], mapping, target['channel_names'], path + '.channel')
    for key in ('source', 'unit'):
        if key in source:
            source[key] = target[key]
    return source, removed


def _rows(rows, mapping):
    if not isinstance(rows, list):
        raise ValueError('result.rows must be a list')
    updated = None
    removed = False
    for position, row in enumerate(rows):
        _record(row, 'result.rows')
        if 'channel' not in row:
            continue
        channel = _channel(row['channel'], mapping, 'result.rows.channel')
        if channel is None:
            removed = True
        elif channel != row['channel']:
            if updated is None:
                updated = list(rows)
            updated[position] = dict(row, channel=channel)
    return rows if updated is None else updated, removed


def _cell_recipe(value, mapping, names):
    recipe = dict(_record(value, 'cell_recipe'))
    mode = recipe.get('mode')
    if mode not in ('body', 'body_nuclei', 'body_vesicles', 'all'):
        raise ValueError('unsupported cell_recipe.mode')
    removed = False
    references = []

    def component(value, active, path):
        nonlocal removed
        part = dict(_record(value, path))
        part['channel'], missing = _binding(part.get('channel'), mapping, names, path + '.channel', resolve_name=True)
        if missing and not active:
            return None
        if active:
            removed |= missing
            reference = part.get('import_object')
            if reference is not None:
                _record(reference, path + '.import_object')
                if not isinstance(reference.get('name'), str) or not isinstance(reference.get('kind'), str):
                    raise ValueError(f'{path}.import_object needs name and kind')
                original_channel = value['channel']
                source_channel = original_channel.get('index') if isinstance(original_channel, dict) else original_channel
                if not missing:
                    new_channel = part['channel'].get('index') if isinstance(part['channel'], dict) else part['channel']
                    source_channel = next(old for old, new in mapping.items() if new == new_channel)
                references.append((reference, source_channel))
        return part

    recipe['body'] = component(recipe.get('body'), True, 'cell_recipe.body')
    nuclei_active = mode in ('body_nuclei', 'all')
    nuclei = recipe.get('nuclei')
    if nuclei is not None or nuclei_active:
        recipe['nuclei'] = component(nuclei, nuclei_active, 'cell_recipe.nuclei')
    vesicles = recipe.get('vesicles', [])
    if not isinstance(vesicles, (list, tuple)):
        raise ValueError('cell_recipe.vesicles must be a list')
    recipe['vesicles'] = [part for item in vesicles
                         if (part := component(item, mode in ('body_vesicles', 'all'), 'cell_recipe.vesicles')) is not None]
    return recipe, removed, references


def _cell_metadata(value, mapping):
    meta = dict(_record(value, 'cell_metadata'))
    removed = False
    for key in ('body_channel', 'nucleus_channel'):
        if key in meta and meta[key] is not None:
            channel = _channel(meta[key], mapping, 'cell_metadata.' + key)
            removed |= channel is None
            if channel is not None:
                meta[key] = channel
    if 'vesicle_channels' in meta:
        if not isinstance(meta['vesicle_channels'], (list, tuple)):
            raise ValueError('cell_metadata.vesicle_channels must be a list')
        channels = []
        for value in meta['vesicle_channels']:
            channel = _channel(value, mapping, 'cell_metadata.vesicle_channels')
            removed |= channel is None
            channels.append(value if channel is None else channel)
        meta['vesicle_channels'] = channels
    return meta, removed


def _filament(value, mapping, target):
    meta = dict(_record(value, 'filament_meta'))
    removed = False
    for key in ('soma', 'seeds', 'spines'):
        if key not in meta:
            continue
        extension = dict(_record(meta[key], 'filament_meta.' + key))
        if 'source' in extension:
            extension['source'], missing = _source(extension['source'], mapping, target, f'filament_meta.{key}.source')
            removed |= missing
        # filament_io._check_soma also accepts the older top-level binding.
        if key == 'soma' and 'channel' in extension:
            extension['channel'], missing = _binding(extension['channel'], mapping, target['channel_names'], 'filament_meta.soma.channel')
            removed |= missing
        meta[key] = extension
    # The seed editor uses this context when no explicit seed source exists.
    if 'imported_context' in meta and 'source' not in meta.get('seeds', {}):
        meta['imported_context'], missing = _source(meta['imported_context'], mapping, target, 'filament_meta.imported_context')
        removed |= missing
    parameter_key = 'editor_parameters' if 'editor_parameters' in meta else 'parameters'
    if parameter_key in meta:
        parameters = dict(_record(meta[parameter_key], 'filament_meta.' + parameter_key))
        for key in ('soma', 'spines'):
            if key not in parameters:
                continue
            settings = dict(_record(parameters[key], f'filament_meta.{parameter_key}.{key}'))
            if settings.get('channel_index') is not None:
                channel = _channel(settings['channel_index'], mapping, f'filament_meta.{parameter_key}.{key}.channel_index')
                settings['channel_index'] = channel
                if channel is not None:
                    settings['channel_name'] = target['channel_names'][channel] if target['channel_names'] else None
                # An unused editor choice is disabled, not a scientific input.
            parameters[key] = settings
        meta[parameter_key] = parameters
    return meta, removed


def _tracks(value, channel, mapping, target):
    meta = dict(_record(value, 'track_meta'))
    dataset = dict(_record(meta.get('dataset', {}), 'track_meta.dataset'))
    removed = False
    descriptor = {}
    if 'channel' in dataset:
        binding, removed = _binding(dataset['channel'], mapping, target['channel_names'], 'track_meta.dataset.channel')
        if not removed:
            bound_channel = binding['index'] if isinstance(binding, dict) else binding
            if channel is not None and bound_channel != channel:
                raise ValueError('track_meta.dataset.channel conflicts with object.channel')
        if isinstance(binding, dict):
            descriptor = binding
    dataset.update(source=target['source'], shape=list(target['shape'][-3:]),
                   spacing=list(target['spacing']), unit=target['unit'], n_frames=target['shape'][0])
    if channel is not None:
        dataset['channel'] = dict(descriptor, index=channel, name=target['channel_names'][channel] if target['channel_names'] else None)
    meta['dataset'] = dataset
    return meta, removed


def remap_objects(objects, mapping, target_metadata):
    """Return fresh object dictionaries and ordered removed IDs/UIDs.

    ``mapping`` contains surviving old zero-based channels. ``target_metadata``
    follows object_import.dataset_metadata. Inputs are never changed, including
    when a later unsupported binding raises ValueError. Bodies and unchanged
    rows are borrowed; callers must continue treating them as read-only.
    """
    target = _record(target_metadata, 'target_metadata')
    shape = target['shape']
    names = target['channel_names']
    if len(shape) != 5 or (names and len(names) != shape[1]):
        raise ValueError('target_metadata needs TCZYX shape and aligned channel_names')
    mapped = {_index(old, 'mapping source'): _index(new, 'mapping target') for old, new in mapping.items()}
    if any(new >= shape[1] for new in mapped.values()) or len(set(mapped.values())) != len(mapped):
        raise ValueError('mapping targets must be distinct existing target channels')
    originals = list(objects)
    candidates, removed, references = [], set(), {}
    for obj in originals:
        _record(obj, 'object')
        kind = obj.get('kind')
        if kind not in _KINDS:
            raise ValueError(f'unsupported object kind: {kind!r}')
        current = dict(obj)
        current['params'] = dict(_record(obj.get('params', {}), 'object.params'))
        result = _record(obj['result'], 'object.result')
        if kind == 'external':
            if obj['channel'] != -1:
                raise ValueError('external object.channel must be -1')
            candidates.append(current)
            continue
        channel = _channel(obj['channel'], mapped, 'object.channel')
        missing = channel is None
        if channel is not None:
            current['channel'] = channel
        rows, lost_rows = _rows(result.get('rows', []), mapped)
        missing |= lost_rows
        result_updates = {}
        if rows is not result.get('rows'):
            result_updates['rows'] = rows
        if 'cell_recipe' in obj:
            current['cell_recipe'], lost, refs = _cell_recipe(obj['cell_recipe'], mapped, names)
            missing |= lost
            references[obj['id']] = refs
        if 'cell_metadata' in obj:
            current['cell_metadata'], lost = _cell_metadata(obj['cell_metadata'], mapped)
            missing |= lost
        if kind == 'filaments' and 'filament_meta' in result:
            result_updates['filament_meta'], lost = _filament(result['filament_meta'], mapped, target)
            missing |= lost
        if kind == 'tracks':
            result_updates['track_meta'], lost = _tracks(result.get('track_meta', {}), channel, mapped, target)
            missing |= lost
        if result_updates:
            current['result'] = dict(result, **result_updates)
        if missing:
            removed.add(obj['id'])
        candidates.append(current)

    families = {}
    for obj in originals:
        if obj.get('cell_model'):
            families.setdefault(obj['id'], set()).add(obj['id'])
        if 'cell_parent' in obj:
            families.setdefault(obj['cell_parent'], set()).update((obj['cell_parent'], obj['id']))
    # Only actual, uniquely resolved recipe imports can propagate a removal.
    imported_ids = {}
    for obj in originals:
        resolved = []
        for reference, channel in references.get(obj['id'], ()):
            matches = [source for source in originals if source.get('name') == reference['name']
                       and source.get('kind') == reference['kind'] and source.get('frame') == obj.get('frame')
                       and source.get('channel') == channel]
            if len(matches) == 1:
                resolved.append(matches[0]['id'])
        imported_ids[obj['id']] = resolved
    while True:
        before = len(removed)
        for family in families.values():
            if family & removed:
                removed.update(family)
        for key, sources in imported_ids.items():
            if any(source in removed for source in sources):
                removed.add(key)
        if len(removed) == before:
            break
    return dict(objects=[obj for obj in candidates if obj['id'] not in removed],
                removed_ids=tuple(obj['id'] for obj in originals if obj['id'] in removed),
                removed_uids=tuple(obj['scene_uid'] for obj in originals
                                   if obj['id'] in removed and obj.get('scene_uid') is not None))
