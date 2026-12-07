"""CPU-only selection of stable graph IDs in a fixed result snapshot.

Canonical geometry is borrowed, not copied. Geometry replacements need a new
index; metadata-only replacements may fork structural work with_annotations.
Callers treat cached rows and membership dictionaries as read-only.
"""
from collections import defaultdict
from copy import copy
from numbers import Integral

import numpy as np

from weiview.filaments import filament_graph; from weiview.tracking import tracking_graph

FILAMENT_LEVELS = ('node', 'edge', 'branch', 'filament', 'soma', 'seed', 'spine_head')
_ACCESSORY_PREFIXES = dict(soma='soma', seed='seed', spine_head='spine_seed')

__all__ = ['FILAMENT_LEVELS', 'GraphSelectionIndex', 'delete_selection']


def _id(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError('selection IDs must be exact integers')
    return int(value)


def _ordered(values):
    return tuple(sorted(set(values)))


def _context(rows, keys):
    """Only carry attributes known and identical on every contributing row."""
    first, *others = rows
    return {key: first[key] for key in keys if key in first
            and all(key in row and row[key] == first[key] for row in others)}


def _same_array_owners(previous,result):
    return (all(result.get(key) is value for key,value in previous.items() if isinstance(value,np.ndarray))
            and all(previous.get(key) is value for key,value in result.items() if isinstance(value,np.ndarray)))


class GraphSelectionIndex:
    """Index one canonical filament/track snapshot, normalizing legacy tracks once.

    Level IDs follow source array/row order. Membership unions and ambiguous
    primitive resolutions are deduplicated in increasing Python-integer order.
    Unknown selected IDs raise ValueError; unknown picked primitives resolve to
    (). Row caches belong to this snapshot; structural caches may be borrowed
    by a verified annotation fork.
    """

    def __init__(self, kind, result):
        if kind not in ('filaments', 'tracks'):
            raise ValueError('kind must be filaments or tracks')
        self.kind = kind
        if kind == 'tracks' and result.get('track_meta', {}).get('version') != 1:
            result = tracking_graph.normalize_tracks(result)
        self.result = result
        self.points, self.edges = result['points'], result['edges']
        self.node_ids = tuple(map(int, result['node_ids'])) if kind == 'filaments' else tuple(
            int(row['id']) for row in result['rows'])
        self.edge_ids = tuple(map(int, result.get('edge_ids', ())))
        self._node_index = {value: i for i, value in enumerate(self.node_ids)}
        self._edge_index = {value: i for i, value in enumerate(self.edge_ids)}
        self._rows = {}
        self._last_members = {}
        self._groups = {}
        self._adjacency = None
        self._component_context = None
        if kind == 'filaments':
            self.levels = FILAMENT_LEVELS
            self._filaments()
        else:
            self.levels = ('observation', 'track')
            self._tracks()

    def with_annotations(self,result):
        """Fork fresh statistics onto unchanged geometry; mismatch returns None.

        Array identity is a metadata-only contract, not an in-place mutation
        detector. Geometry edits must continue through full registration.
        """
        if result is self.result:return self
        if not _same_array_owners(self.result,result):return None
        try:
            rows=result['rows']
            if self.kind=='filaments':
                if tuple(_id(row['id']) for row in rows)!=self._ids['filament']:return None
                branches=result['branches']
                if tuple(_id(row['id']) for row in branches)!=self._ids['branch']:return None
                if branches is not self.result['branches']:
                    for before,after in zip(self.result['branches'],branches):
                        for field in ('node_ids','edge_ids'):
                            if after[field] is not before[field] and tuple(map(_id,after[field]))!=tuple(map(_id,before[field])):return None
            else:
                structural=lambda data:tuple((_id(row['id']),_id(row['track_id']),_id(row['frame'])) for row in data)
                if rows is not self.result['rows'] and structural(rows)!=structural(self.result['rows']):return None
                if tuple(_id(row['track_id']) for row in result['summary'])!=self._ids['track']:return None
        except (KeyError,TypeError,ValueError):return None
        fork=copy(self);fork.result=result;fork._rows={};fork._component_context=None
        if self.kind=='filaments':
            if rows is not self.result['rows']:fork._component_rows=dict(zip(self._ids['filament'],rows))
            if branches is not self.result['branches']:fork._branch_rows=dict(zip(self._ids['branch'],branches))
        elif result['summary'] is not self.result['summary']:fork._track_rows=dict(zip(self._ids['track'],result['summary']))
        return fork

    def _filaments(self):
        result = self.result
        self._branch_rows = {int(row['id']): row for row in result['branches']}
        self._component_rows = {int(row['id']): row for row in result['rows']}
        self._ids = dict(node=self.node_ids, edge=self.edge_ids,
                         branch=tuple(self._branch_rows), filament=tuple(self._component_rows))
        self._accessory_indices = {}
        self._accessory_geometry = {}
        self._last_geometry = {}
        for level, prefix in _ACCESSORY_PREFIXES.items():
            ids = tuple(_id(value) for value in result.get(prefix+'_ids', ()))
            self._ids[level] = ids
            self._accessory_indices[level] = {value: i for i, value in enumerate(ids)}
            geometry = dict(ids=ids)
            for name, shape in (('points', (0, 3)), ('radii', (0,))):
                if prefix+'_'+name in result:
                    geometry[name] = result[prefix+'_'+name]
                else:
                    geometry[name] = np.empty(shape, dtype=np.float64)
                    geometry[name].setflags(write=False)
            self._accessory_geometry[level] = geometry

    def _tracks(self):
        self._track_rows = {int(row['track_id']): row for row in self.result['summary']}
        self._ids = dict(observation=self.node_ids,
                         track=tuple(self._track_rows))

    def _membership(self, level):
        """Group only the aggregate level actually queried, once per snapshot."""
        if level not in self._groups:
            if level == 'track':
                groups = defaultdict(list)
                for i, row in enumerate(self.result['rows']):
                    groups[int(row['track_id'])].append(i)
            else:
                groups = {cid: ([], []) for cid in self._component_rows}
                components = self.result['node_component_ids']
                for node, cid in zip(self.node_ids, components):
                    groups[int(cid)][0].append(node)
                for eid, (a, _) in zip(self.edge_ids, self.edges):
                    groups[int(components[a])][1].append(eid)
            self._groups[level] = groups
        return self._groups[level]

    def _incident(self, position):
        """Lazy compact row-index lookup; no Python container per graph node."""
        if self._adjacency is None:
            offsets = np.empty(len(self.node_ids)+1, dtype=np.intp)
            offsets[0] = 0
            np.cumsum(self.result['node_degrees'], out=offsets[1:])
            incident = np.argsort(self.edges.ravel(), kind='stable')
            incident //= 2
            self._adjacency = offsets, incident
        offsets, incident = self._adjacency
        return incident[offsets[position]:offsets[position+1]]

    def _node_links(self, position):
        incident = self._incident(position)
        return (_ordered(self.edge_ids[i] for i in incident),
                _ordered(int(self._branch_rows[int(self.result['segment_ids'][i])]['id'])
                         for i in incident))

    def _level(self, level):
        if level not in self._ids:
            raise ValueError(f'unknown {self.kind} selection level: {level}')

    def level_ids(self, level):
        self._level(level)
        return self._ids[level]

    def rows(self, level):
        """Return complete cached rows; new statistics never write source rows."""
        self._level(level)
        if level not in self._rows:
            if level in ('node', 'edge') and self._component_context is None:
                self._component_context = {
                    cid: {key: row[key] for key in ('unit', 'channel', 'frame') if key in row}
                    for cid, row in self._component_rows.items()}
            if level == 'soma':
                originals = {int(row['id']): row for row in self.result.get('somas', ())}
                rows = [dict(originals[identity], id=identity) for identity in self._ids[level]]
            elif level == 'seed':
                from weiview.filaments.filament_seeds import seed_rows
                rows = seed_rows(self.result)
            elif level == 'spine_head':
                from weiview.filaments.filament_spines import spine_rows
                rows = spine_rows(self.result)
            elif level in ('branch', 'filament', 'observation'):
                key = 'branches' if level == 'branch' else 'rows'
                rows = [dict(row, id=int(row['id'])) for row in self.result[key]]
            elif level == 'track':
                rows = []
                groups = self._membership('track')
                for original in self.result['summary']:
                    tid = int(original['track_id'])
                    positions = groups[tid]
                    center = self.points[positions].mean(axis=0)
                    rows.append(dict(original, id=tid, track_id=tid,
                                     x=float(center[0]), y=float(center[1]), z=float(center[2]),
                                     center_definition='observation_arithmetic_mean',
                                     **_context([self.result['rows'][i] for i in positions],
                                                ('unit', 'channel'))))
            elif level == 'node':
                rows = []
                for i, (node, point) in enumerate(zip(self.node_ids, self.points)):
                    cid = int(self._component_rows[int(self.result['node_component_ids'][i])]['id'])
                    edges, branches = self._node_links(i)
                    rows.append(dict(self._component_context[cid], id=node,
                                     x=float(point[0]), y=float(point[1]), z=float(point[2]),
                                     radius=float(self.result['radii'][i]),
                                     degree=int(self.result['node_degrees'][i]),
                                     component_id=cid, edge_ids=edges, branch_ids=branches))
            else:
                rows = []
                node_rows = self._rows.get('node')
                for i, (eid, (a, b)) in enumerate(zip(self.edge_ids, self.edges)):
                    start, end = self.points[a], self.points[b]
                    center = (start + end) / 2
                    if node_rows is None:
                        xyz0, xyz1 = tuple(map(float, start)), tuple(map(float, end))
                        r0, r1 = float(self.result['radii'][a]), float(self.result['radii'][b])
                    else:
                        xyz0 = tuple(node_rows[a][key] for key in ('x', 'y', 'z'))
                        xyz1 = tuple(node_rows[b][key] for key in ('x', 'y', 'z'))
                        r0, r1 = node_rows[a]['radius'], node_rows[b]['radius']
                    length = float(np.linalg.norm(end-start))
                    bid = int(self._branch_rows[int(self.result['segment_ids'][i])]['id'])
                    cid = int(self._component_rows[int(self.result['node_component_ids'][a])]['id'])
                    rows.append(dict(self._component_context[int(self.result['node_component_ids'][a])],
                        id=eid, x=float(center[0]), y=float(center[1]), z=float(center[2]),
                        start_node_id=self.node_ids[a], end_node_id=self.node_ids[b],
                        start_x=xyz0[0], start_y=xyz0[1], start_z=xyz0[2],
                        end_x=xyz1[0], end_y=xyz1[1], end_z=xyz1[2],
                        start_radius=r0, end_radius=r1, mean_radius=(r0+r1)/2,
                        length=length, tube_volume=float(np.pi*length*(r0*r0+r0*r1+r1*r1)/3),
                        branch_id=bid, segment_id=bid, component_id=cid,
                        edge_type=int(self.result['edge_types'][i])))
            if self.kind=='filaments' and level in ('node','edge','branch','soma'):
                from weiview.filaments.filament_annotations import custom_rows
                rows=custom_rows(rows,self.result,level)
            self._rows[level] = rows
        return self._rows[level]

    def label_visible(self,level,identity,visibility):
        """Query source-sized masks retained by the actual renderer factory.

        No VTK cells, expanded tube vertices or full statistics are traversed.
        """
        self._level(level)
        if self.kind=='tracks':
            if level=='observation':return bool(visibility['nodes'][self._node_index[identity]])
            return any(visibility['nodes'][i] for i in self._membership('track')[identity])
        if level=='soma':return visibility['soma']
        if level in ('seed','spine_head'):
            mask=visibility[level]
            return mask is not None and bool(mask[self._accessory_indices[level][identity]])
        if level=='node':
            position=self._node_index[identity]
            if self.result['node_degrees'][position]==0:return visibility['show_isolated']
            nodes=visibility['nodes'];i=np.searchsorted(nodes,position)
            return bool(i<len(nodes) and nodes[i]==position)
        if level=='edge':return bool(visibility['edges'][self._edge_index[identity]])
        members=self.members(level,(identity,))['edge_ids']
        if any(visibility['edges'][self._edge_index[eid]] for eid in members):return True
        if level=='filament' and visibility['show_isolated']:
            return any(self.result['node_degrees'][self._node_index[nid]]==0 for nid in self.members(level,(identity,))['node_ids'])
        return False

    def iter_label_rows(self,level,ids=None,*,text_only=False):
        """Lazy, minimal label rows, without building full node/edge statistics."""
        self._level(level)
        metadata=self.result.get('filament_meta',{})
        namespaces=dict(node='nodes',edge='edges',branch='branches',soma='soma',seed='seeds',spine_head='spines')
        labels=metadata.get(namespaces.get(level,''),{}).get('custom_labels',{})
        for value in self.level_ids(level) if ids is None else ids:
            identity=_id(value);row={};positions=None
            if level in ('node','observation'):
                if identity not in self._node_index:continue
                position=self._node_index[identity]
                if level=='observation':row=self.result['rows'][position]
            elif level=='edge':
                if identity not in self._edge_index:continue
                position=self._edge_index[identity]
            elif level in ('branch','filament'):
                row=(self._branch_rows if level=='branch' else self._component_rows).get(identity)
                if row is None:continue
            elif level in _ACCESSORY_PREFIXES:
                if identity not in self._accessory_indices[level]:continue
                position=self._accessory_indices[level][identity]
            else:
                if identity not in self._track_rows:continue
                positions=self._membership('track')[identity]
                first=self.result['rows'][positions[0]].get('label','')
                row={'label':first if all(self.result['rows'][i].get('label','')==first for i in positions) else ''}
            text=labels.get(str(identity),row.get('custom_label',row.get('label','')))
            text=text if isinstance(text,str) else ''
            if text_only and not text:continue
            if level in ('node','observation'):point=self.points[position]
            elif level=='edge':
                a,b=self.edges[position];point=(self.points[a]+self.points[b])*.5
            elif level in _ACCESSORY_PREFIXES:point=self._accessory_geometry[level]['points'][position]
            elif level=='track':point=self.points[positions].mean(axis=0)
            else:point=tuple(row.get(axis,float('nan')) for axis in ('x','y','z'))
            yield dict(id=identity,label=text,x=point[0],y=point[1],z=point[2])

    def accessory_geometry(self, level, ids=None):
        """Borrow full physical XYZ/radii, or cache the last small sorted subset.

        Callers treat returned dictionaries and owned subset arrays as read-only.
        Canonical source flags are never changed, even for writable input arrays.
        """
        self._level(level)
        if self.kind != 'filaments' or level not in _ACCESSORY_PREFIXES:
            raise ValueError(f'not an accessory selection level: {level}')
        geometry = self._accessory_geometry[level]
        if ids is None:
            return geometry
        selected = _ordered(_id(value) for value in ids)
        positions = self._accessory_indices[level]
        if any(value not in positions for value in selected):
            raise ValueError(f'unknown {level} selection IDs')
        cached = self._last_geometry.get(level)
        if cached is not None and cached[0] == selected:
            return cached[1]
        rows = [positions[value] for value in selected]
        result = dict(ids=selected, points=geometry['points'][rows], radii=geometry['radii'][rows])
        self._last_geometry[level] = (selected, result)
        return result

    def members(self, level, ids):
        """Expand stable IDs without graph scans; cache the last union per level."""
        self._level(level)
        selected = _ordered(_id(value) for value in ids)
        if level in ('node', 'observation'):
            existing = self._node_index
        elif level == 'edge':
            existing = self._edge_index
        elif level == 'branch':
            existing = self._branch_rows
        elif level == 'filament':
            existing = self._component_rows
        elif level in _ACCESSORY_PREFIXES:
            existing = self._accessory_indices[level]
        else:
            existing = self._track_rows
        if any(value not in existing for value in selected):
            raise ValueError(f'unknown {level} selection IDs')
        cached = self._last_members.get(level)
        if cached is not None and cached[0] == selected:
            return cached[1]
        if level in _ACCESSORY_PREFIXES:
            result = dict(node_ids=(), edge_ids=())
        elif level in ('node', 'observation'):
            result = dict(node_ids=selected, edge_ids=())
        else:
            nodes, edges = set(), set()
            if level == 'edge':
                edges.update(selected)
                for eid in selected:
                    nodes.update(self.node_ids[i] for i in self.edges[self._edge_index[eid]])
            elif level == 'branch':
                for bid in selected:
                    row = self._branch_rows[bid]
                    nodes.update(row['node_ids'])
                    edges.update(row['edge_ids'])
            elif selected:
                groups = self._membership(level)
                for value in selected:
                    if level == 'track':
                        nodes.update(self.node_ids[i] for i in groups[value])
                    else:
                        node_ids, edge_ids = groups[value]
                        nodes.update(node_ids)
                        edges.update(edge_ids)
            result = dict(node_ids=tuple(sorted(nodes)), edge_ids=tuple(sorted(edges)))
        self._last_members[level] = (selected, result)
        return result

    def resolve(self, level, *, node_id=None, edge_id=None, accessory_id=None):
        """Resolve real primitive IDs; a supplied unknown preferred ID is a miss."""
        self._level(level)
        if level in _ACCESSORY_PREFIXES:
            try:
                value = _id(accessory_id)
            except ValueError:
                return ()
            return (value,) if value in self._accessory_indices[level] else ()
        point_level = 'node' if self.kind == 'filaments' else 'observation'
        if level == point_level and node_id is not None:
            try:
                value = _id(node_id)
            except ValueError:
                return ()
            return (value,) if value in self._node_index else ()
        if edge_id is not None:
            try:
                value = _id(edge_id)
            except ValueError:
                return ()
            position = self._edge_index.get(value)
            if position is None:
                return ()
            if level == point_level:
                a, b = self.edges[position]
                return _ordered((self.node_ids[a], self.node_ids[b]))
            if self.kind == 'tracks':
                a, b = self.edges[position]
                return _ordered((int(self.result['rows'][a]['track_id']),
                                 int(self.result['rows'][b]['track_id'])))
            if level == 'edge':
                return (value,)
            if level == 'branch':
                return (int(self.result['segment_ids'][position]),)
            return (int(self.result['node_component_ids'][self.edges[position, 0]]),)
        if node_id is not None:
            try:
                value = _id(node_id)
            except ValueError:
                return ()
            position = self._node_index.get(value)
            if position is None:
                return ()
            if self.kind == 'tracks':
                return (int(self.result['rows'][position]['track_id']),)
            if level == 'filament':
                return (int(self.result['node_component_ids'][position]),)
            incident = self._incident(position)
            if level == 'edge':
                return _ordered(self.edge_ids[i] for i in incident)
            return _ordered(int(self.result['segment_ids'][i]) for i in incident)
        return ()


def delete_selection(index, level, ids, *, spacing=(1, 1, 1), volume=None):
    """Delete typed primitives through their existing immutable edit APIs."""
    if index.kind == 'filaments' and level in _ACCESSORY_PREFIXES:
        selected = _ordered(_id(value) for value in ids)
        index.members(level, selected)
        if not selected:
            return index.result
        if level == 'soma':
            from weiview.filaments.filament_soma import delete_somas
            return delete_somas(index.result, selected)
        if level == 'seed':
            from weiview.filaments.filament_seeds import remove_seeds
            return remove_seeds(index.result, selected)
        from weiview.filaments.filament_spines import remove_spine_heads
        return remove_spine_heads(index.result, selected)
    members = index.members(level, ids)
    if index.kind == 'tracks':
        return tracking_graph.delete_observations(index.result, members['node_ids'])
    if level in ('edge', 'branch'):
        return filament_graph.delete_edges(index.result, members['edge_ids'],
                                           spacing=spacing, volume=volume)
    return filament_graph.delete_nodes(index.result, members['node_ids'],
                                       spacing=spacing, volume=volume)
