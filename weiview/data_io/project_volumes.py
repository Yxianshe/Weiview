"""Save visited workspace volumes and reopen their snapshots on demand."""

from copy import deepcopy

import numpy as np

from weiview.data_io.data import VolumeDataset, _metadata


def encode_retained_volumes(state, arrays, entries, active_dataset):
    from weiview.data_io.project_io import ArchivedVolumeArrays
    from weiview.data_io.project_scene import encode_project_scene

    entries_by_id = {entry['id']: entry for entry in entries}
    for record in state['volume_sources']:
        entry = entries_by_id[record['id']]
        dataset = entry['dataset']
        if dataset is active_dataset:
            continue
        saved = entry.get('scene')
        prefix = f'volume_{record["id"]}__'
        if saved is not None:
            scene, prepared, scalar, groups = saved
            local_state = dict(scene)
            for key in ('volume_sources', 'active_volume_id', 'objects_file'):
                local_state.pop(key, None)
            local_state, members = encode_project_scene(dataset, local_state,
                (result for _, result in prepared), scalar[0] if scalar else None)
            metadata = _metadata(dataset)
            metadata.pop('axes')  # The archive already stores canonical TCZYX.
            record['snapshot'] = dict(prefix=prefix, dataset=dict(metadata, source=dataset.source),
                                      state=local_state, source_groups=deepcopy(groups))
            arrays[prefix + 'pixels'] = dataset.data
            arrays.update({prefix + key: value for key, value in members.items()})
        elif 'project_snapshot' in entry:
            _, archive, snapshot = entry['project_snapshot']
            record['snapshot'] = dict(deepcopy(snapshot), prefix=prefix)
            arrays[prefix] = ArchivedVolumeArrays(archive, snapshot['prefix'])


def rebase_retained_volumes(entries, state, project, archive):
    """Use the newly saved archive for volumes still unopened after Save As."""
    snapshots = {record['id']: record['snapshot'] for record in state['volume_sources'] if 'snapshot' in record}
    for entry in entries:
        if 'project_snapshot' in entry and entry['id'] in snapshots:
            entry['project_snapshot'] = (project, archive, snapshots[entry['id']])


def read_workspace_volume(entry, *, cancel, restore_scene=True, discard_scalar=None):
    """Return pixels and any archived scene, without mutating the workspace."""
    from weiview.data_io.multiple_data import read_source

    if cancel():
        raise InterruptedError('已取消读取。')
    if entry['dataset'] is not None:
        return entry['dataset'], None
    if 'project_snapshot' not in entry:
        return read_source(entry['paths'], cancel=cancel), None

    project, archive, snapshot = entry['project_snapshot']
    prefix = snapshot['prefix']
    with np.load(archive, allow_pickle=False) as source:
        data = source[prefix + 'pixels']
        dataset = VolumeDataset(data, **snapshot['dataset'])
        if cancel():
            raise InterruptedError('已取消读取。')
        if not restore_scene:
            return dataset, None
        from weiview.data_io.project_scene import decode_project_scene
        state = deepcopy(snapshot['state'])
        scalar = state.get('scalar_display')
        excluded = {prefix + 'pixels'}
        if scalar and discard_scalar and discard_scalar(scalar):
            state.pop('scalar_display')
            if scalar.get('array_key'):
                excluded.add(prefix + scalar['array_key'])
        members = {}
        for key in source.files:
            if key.startswith(prefix) and key not in excluded:
                if cancel():
                    raise InterruptedError('已取消读取。')
                members[key[len(prefix):]] = source[key]
        _, state, prepared, scalar = decode_project_scene(dataset, state, members, project.parent, cancel=cancel)
    return dataset, (state, prepared, scalar, deepcopy(snapshot['source_groups']))
