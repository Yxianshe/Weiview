"""Stream adjacent-frame physical sphere/Z-spheroid interiors, without Qt/VTK."""
import numpy as np
from scipy.spatial import cKDTree

from weiview.tracking.tracking_graph import _integer, _keep_rows, normalize_tracks

__all__ = ['track_connected']


def _spheres(values):
    try:
        points, radii = values
        points, radii = np.asarray(points), np.asarray(radii)
        if (points.ndim != 2 or points.shape[1] != 3 or points.dtype.kind not in 'iuf'
                or radii.dtype.kind not in 'iuf'
                or radii.shape not in ((), (len(points),))):
            raise ValueError
        points = np.asarray(points, dtype=float)
        radii = np.asarray(radii, dtype=float)
        if not np.isfinite(radii).all() or np.any(radii <= 0):
            raise ValueError
        radii = np.broadcast_to(radii, (len(points),))
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError('each frame requires real Nx3 XYZ points and finite positive scalar/N radii') from exc
    indices = np.flatnonzero(np.isfinite(points).all(axis=1))
    return points[indices], radii[indices], indices


def _geometry(values):
    try:parts=tuple(values)
    except TypeError as exc:raise ValueError('each frame requires points, radii and optional XYZ axes') from exc
    if len(parts)==2:return (*_spheres(parts),None)
    if len(parts)!=3:raise ValueError('each frame requires points, radii and optional XYZ axes')
    from weiview.spots.spot_geometry import axes_for_spots
    points,radii=np.asarray(parts[0]),np.asarray(parts[1])
    if (points.ndim!=2 or points.shape[1]!=3 or points.dtype.kind not in 'iuf'
            or radii.dtype.kind not in 'iuf' or radii.shape not in ((),(len(points),))):
        raise ValueError('each frame requires real Nx3 XYZ points and scalar/N radii')
    if not np.isfinite(radii).all() or np.any(radii<0):
        raise ValueError('explicit axes require finite nonnegative radii')
    points=np.asarray(points,dtype=float);radii=np.broadcast_to(np.asarray(radii,dtype=float),(len(points),))
    axes=axes_for_spots(dict(radii=radii,radii_xyz=parts[2]))
    indices=np.flatnonzero(np.isfinite(points).all(axis=1))
    return points[indices],radii[indices],indices,axes[indices]


def _axis_groups(axes):
    positive=np.flatnonzero(axes[:,0]>0);bands=np.frexp(axes[positive][:,(0,2)])[1]
    for band in np.unique(bands,axis=0):
        indices=positive[np.all(bands==band,axis=1)]
        yield indices,axes[indices].max(axis=0)


def _spheroid_edges(old_points,old_axes,points,axes,check):
    """Shape-conditioned KD bands; count before bounded candidate expansion."""
    from weiview.spots.spot_geometry import spheroid_overlap
    result=[];pending_a=[];pending_b=[]
    def flush():
        if not pending_a:return
        check();ii=np.array(pending_a,np.intp);jj=np.array(pending_b,np.intp)
        hit=spheroid_overlap(old_points[ii],old_axes[ii],points[jj],axes[jj])
        result.extend((int(i),int(j)) for i,j in zip(ii[hit],jj[hit]));pending_a.clear();pending_b.clear()
    targets=list(_axis_groups(axes))
    for sources,source_max in _axis_groups(old_axes):
        for target_ids,target_max in targets:
            check();scale=np.maximum(source_max,target_max);origin=old_points[sources[0]]
            with np.errstate(over='ignore',invalid='ignore'):
                target_positions=(points[target_ids]-origin)/scale;queries=(old_points[sources]-origin)/scale
            if np.isfinite(target_positions).all() and np.isfinite(queries).all():
                radius=np.max(old_axes[sources]/scale+target_max/scale,axis=1)
                # Subtraction/division may round large translated coordinates.
                # Enclose both transformed endpoints; the final original-XYZ
                # predicate, rather than this outward candidate bound, connects.
                eps=4*np.finfo(float).eps
                error=np.max(eps*np.abs(queries)+eps*np.max(np.abs(target_positions),axis=0),axis=1)
                radius=radius+eps*radius+error
            else:
                # Huge position/axis ratios need no lossy rescaling. The exact
                # AABB and geometric predicate still decide every coarse hit.
                target_positions=points[target_ids];queries=old_points[sources]
                radius=old_axes[sources].max(axis=1)+float(target_max.max())
            tree=cKDTree(target_positions)
            radius=np.nextafter(radius,np.inf)
            for offset in range(0,len(sources),256):
                pending=[(offset,min(offset+256,len(sources)))]
                while pending:
                    check();first,last=pending.pop();qs=queries[first:last];rs=radius[first:last]
                    lengths=tree.query_ball_point(qs,rs,p=np.inf,return_length=True)
                    check()
                    if not np.any(lengths):continue
                    if int(np.sum(lengths))>4096 and last-first>1:
                        middle=(first+last)//2;pending.extend([(middle,last),(first,middle)]);continue
                    neighbors=tree.query_ball_point(qs,rs,p=np.inf,return_sorted=True)
                    ii=np.repeat(sources[first:last],[len(row) for row in neighbors])
                    jj=target_ids[np.asarray([j for row in neighbors for j in row],np.intp)]
                    half=old_axes[ii];other=axes[jj];delta=np.nextafter(np.abs(points[jj]-old_points[ii]),0)
                    within=np.all(delta-np.maximum(half,other)<=np.minimum(half,other),axis=1);ii=ii[within];jj=jj[within]
                    for start in range(0,len(ii),256):
                        check();part_a=ii[start:start+256];part=jj[start:start+256]
                        while len(part):
                            take=min(256-len(pending_a),len(part));pending_a.extend(map(int,part_a[:take]));pending_b.extend(map(int,part[:take]))
                            part_a=part_a[take:];part=part[take:]
                            if len(pending_a)==256:flush()
    flush();result.sort();return result


def track_connected(frames, *, min_length=1, min_duration=0, cancel=None):
    """Keep every positive-volume sphere/Z-spheroid overlap between frames.

    Frames yield (physical XYZ Nx3, scalar-or-N physical radii). Nonfinite
    positions are omitted with original point_index retained; all supplied
    radii must be finite and strictly positive. Pure tangency does not connect.
    Optional third Nx3 XYZ half-axes must match radii in XY; positive Z is
    independent. Explicit all-zero points remain observations but never connect.
    Empty frames break connections. Multiple parents and children are allowed.

    min_length counts observations in a whole weak component, min_duration is
    its last minus first frame. Both inclusive filters remove complete groups,
    not short constituent segments; observation IDs/counters are not reused.
    Cancellation is checked before source iteration/reads and bounded candidate
    batches. Complete edges can themselves be dense; no result cap is applied.
    """
    min_length = _integer(min_length, 'min_length')
    min_duration = _integer(min_duration, 'min_duration', 0)

    def check():
        if cancel is not None and cancel():
            raise InterruptedError('Connected-components tracking cancelled')

    check()
    try:
        source = iter(frames)
    except TypeError as exc:
        raise ValueError('frames must yield (XYZ points, radii)') from exc
    rows, positions, edges = [], [], []
    previous = None
    previous_start = 0
    frame_index = 0;explicit_axes=False
    while True:
        check()
        try:
            values = next(source)
        except StopIteration:
            break
        points, radii, original, axes = _geometry(values)
        explicit_axes |= axes is not None
        check()
        start = len(rows)
        for index,(point, radius, point_index) in enumerate(zip(points, radii, original)):
            row=dict(id=len(rows)+1,frame=frame_index,point_index=int(point_index),radius=float(radius))
            if axes is not None:row['radius_z']=float(axes[index,2])
            rows.append(row)
            positions.append(point.tolist())
        if previous is not None and len(points) and len(previous[0]):
            old_points, old_radii, old_axes = previous
            if axes is not None or old_axes is not None:
                aa=np.broadcast_to(old_radii[:,None],(len(old_radii),3)) if old_axes is None else old_axes
                bb=np.broadcast_to(radii[:,None],(len(radii),3)) if axes is None else axes
                edges.extend((previous_start+i,start+j) for i,j in _spheroid_edges(old_points,aa,points,bb,check))
            else:
                edges.extend((previous_start+i,start+j) for i,j in _sphere_edges(old_points,old_radii,points,radii,check))
        previous, previous_start = (points, radii, axes), start
        frame_index += 1
        del values
    check()
    graph = normalize_tracks(dict(rows=rows,
        points=np.asarray(positions, dtype=float).reshape(-1, 3),
        edges=np.asarray(edges, dtype=np.intp).reshape(-1, 2),
        track_meta=dict(topology='overlap_network', method='connected_components',
                        frame_count=frame_index, overlap='positive_volume_z_spheroids' if explicit_axes else 'positive_volume_spheres',
                        filter_scope='weak_component')))
    if min_length != 1 or min_duration:
        groups = {}
        for row in graph['rows']:
            group = groups.setdefault(row['lineage_id'], [0, row['frame'], row['frame']])
            group[0] += 1
            group[1] = min(group[1], row['frame'])
            group[2] = max(group[2], row['frame'])
        accepted = {key for key, (count, first, last) in groups.items()
                    if count >= min_length and last-first >= min_duration}
        keep = np.array([row['lineage_id'] in accepted for row in graph['rows']], dtype=bool)
        if not keep.all():
            graph = _keep_rows(graph, keep)
    check()
    return graph


def _sphere_edges(old_points,old_radii,points,radii,check):
    # Original sphere predicate and dyadic scalar bands, including edge order.
    bands=np.frexp(radii)[1];trees=[]
    for band in np.unique(bands):
        check();indices=np.flatnonzero(bands==band)
        trees.append((indices,cKDTree(points[indices]),float(radii[indices].max())))
    for offset in range(0,len(old_points),256):
        check();batch=old_points[offset:offset+256];batch_edges=[]
        for indices,tree,maximum_radius in trees:
            check();neighbors=tree.query_ball_point(batch,old_radii[offset:offset+256]+maximum_radius,p=np.inf,return_sorted=True)
            for local,candidates in enumerate(neighbors):
                if not candidates:continue
                i=offset+local;candidates=indices[np.asarray(candidates,dtype=np.intp)]
                distances=np.hypot.reduce(points[candidates]-old_points[i],axis=1)
                matched=candidates[distances<radii[candidates]+old_radii[i]]
                batch_edges.extend((i,int(j)) for j in matched)
        if len(trees)>1:batch_edges.sort()
        yield from batch_edges
