"""Vectorized physical slice-slab geometry, independent of UI and graph editing."""
import numpy as np


AXES={'XY':(0,1,2),'XZ':(0,2,1),'YZ':(1,2,0)}


def _point_segment_squared(points,start,end):
    delta=end-start;length=np.sum(delta*delta,axis=-1)
    numerator=np.sum((points-start)*delta,axis=-1);fraction=np.zeros_like(numerator,dtype=float)
    np.divide(numerator,length,out=fraction,where=length>0)
    distance=points-(start+np.clip(fraction,0,1)[...,None]*delta)
    return np.sum(distance*distance,axis=-1)


def swept_indices(geometry,start,end,radius):
    """Indices of 2D points/segments touching a finite swept closed disk.

    Geometry is Nx2 or Nx2x2 in one coordinate system (screen pixels for UI).
    Nonfinite candidates are ignored. No IDs, image data or Qt objects are read.
    """
    geometry=np.asarray(geometry,dtype=float);start=np.asarray(start,dtype=float);end=np.asarray(end,dtype=float)
    radius=float(radius)
    if start.shape!=(2,) or end.shape!=(2,) or not np.isfinite([*start,*end,radius]).all() or radius<0:
        raise ValueError('finite 2D endpoints and nonnegative radius required')
    points=geometry.ndim==2 and geometry.shape[1:]==(2,)
    if not points and not (geometry.ndim==3 and geometry.shape[1:]==(2,2)):
        raise ValueError('geometry must be Nx2 points or Nx2x2 segments')
    if not len(geometry):return np.empty(0,dtype=np.intp)
    low,high=(geometry,geometry) if points else (geometry.min(axis=1),geometry.max(axis=1))
    finite=np.isfinite(geometry).all(axis=tuple(range(1,geometry.ndim)))
    candidates=np.flatnonzero(finite & np.all(high>=np.minimum(start,end)-radius,axis=1) & np.all(low<=np.maximum(start,end)+radius,axis=1))
    selected=geometry[candidates]
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
        if points:distance=_point_segment_squared(selected,start,end)
        else:
            a,b=selected[:,0],selected[:,1]
            distance=np.minimum.reduce([_point_segment_squared(a,start,end),_point_segment_squared(b,start,end),
                                        _point_segment_squared(start,a,b),_point_segment_squared(end,a,b)])
            stroke=end-start;edge=b-a;offset=a-start
            cross=lambda p,q:p[...,0]*q[...,1]-p[...,1]*q[...,0]
            denominator=cross(stroke,edge);t=np.zeros(len(a));u=np.zeros(len(a))
            np.divide(cross(offset,edge),denominator,out=t,where=denominator!=0)
            np.divide(cross(offset,stroke),denominator,out=u,where=denominator!=0)
            crossing=(denominator!=0)&(t>=0)&(t<=1)&(u>=0)&(u<=1)
            distance[crossing]=0
    return candidates[distance<=radius*radius]


def clipped_edges(points,edges,plane,index,spacing):
    a,b,normal=AXES[plane];points=np.asarray(points);edges=np.asarray(edges)
    ends=points[edges];delta=ends[:,1]-ends[:,0]
    center=index*spacing[normal];low=center-spacing[normal]*.5;high=center+spacing[normal]*.5
    parallel=delta[:,normal]==0
    first=np.zeros(len(edges));last=np.ones(len(edges))
    np.divide(low-ends[:,0,normal],delta[:,normal],out=first,where=~parallel)
    np.divide(high-ends[:,0,normal],delta[:,normal],out=last,where=~parallel)
    begin=np.maximum(0,np.minimum(first,last));end=np.minimum(1,np.maximum(first,last))
    inside=(end>=begin)&(~parallel|((ends[:,0,normal]>=low)&(ends[:,0,normal]<=high)))
    indices=np.flatnonzero(inside)
    clipped=ends[inside,0,None,:]+np.stack((begin[inside],end[inside]),axis=1)[...,None]*delta[inside,None,:]
    return clipped[:,:,[a,b]],indices


def nearest_edge(lines,indices,point,tolerance):
    lines=np.asarray(lines)
    if len(lines)==0:return None
    point=np.asarray(point);delta=lines[:,1]-lines[:,0];length=np.sum(delta*delta,axis=1)
    fraction=np.zeros(len(lines));np.divide(np.sum((point-lines[:,0])*delta,axis=1),length,out=fraction,where=length>0)
    closest=lines[:,0]+np.clip(fraction,0,1)[:,None]*delta
    distances=np.linalg.norm(closest-point,axis=1);selected=int(np.argmin(distances))
    return int(indices[selected]) if distances[selected]<=tolerance else None
