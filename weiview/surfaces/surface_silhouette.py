"""Prepared exact surface contours; local VTK remains the polygon-normal oracle.

The oriented-edge, last-face, border and strict sign rules follow VTK's
vtkPolyDataSilhouette. Arrays replace its repeated map scans, not its geometry.
Only the current highlight owns this cache; no scientific arrays are written.
"""
import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy,numpy_to_vtkIdTypeArray
from vtkmodules.util.vtkAlgorithm import VTKPythonAlgorithmBase


def _simple_normals(coordinates,corners):
    """Inspected VTK 9.7 triangle/quad arithmetic, in bounded face batches.

    Subtraction occurs in the point scalar type, then accumulates in double.
    A zero first edge needs VTK's later-common-point search and stays native.
    """
    with np.errstate(all='ignore'):
        first=coordinates[corners[:,0]]
        a=(coordinates[corners[:,1]]-first).astype(np.float64)
        valid=((a[:,0]*a[:,0]+a[:,1]*a[:,1])+a[:,2]*a[:,2])>0
        normals=np.zeros_like(a)
        for vertex in range(2,corners.shape[1]):
            b=(coordinates[corners[:,vertex]]-first).astype(np.float64)
            normals[:,0]+=a[:,1]*b[:,2]-a[:,2]*b[:,1]
            normals[:,1]+=a[:,2]*b[:,0]-a[:,0]*b[:,2]
            normals[:,2]+=a[:,0]*b[:,1]-a[:,1]*b[:,0]
            a=b
        length=np.sqrt((normals[:,0]*normals[:,0]+normals[:,1]*normals[:,1])+normals[:,2]*normals[:,2])
        np.divide(normals,length[:,None],out=normals,where=length[:,None]!=0)
    return normals,valid


def _polygon_normals(points,offsets,ids):
    """Batch Python integer conversion while keeping native VTK arithmetic.

    Bound both face records and temporary connection integers. A single giant
    polygon uses its original array view, so the batching budget is not a cap
    on supported geometry.
    """
    normals=np.zeros((len(offsets),3),dtype=np.float64)
    compute=vtk.vtkPolygon.ComputeNormal
    # Other supported VTK minors retain their own native arithmetic. Do not
    # silently assume the inspected 9.7 implementation matches older/newer VTK.
    coordinates=(vtk_to_numpy(points.GetData()) if
                 vtk.vtkVersion.GetVTKMajorVersion()==9 and vtk.vtkVersion.GetVTKMinorVersion()==7 else None)
    if coordinates is not None and coordinates.dtype not in (np.dtype('float32'),np.dtype('float64')):
        coordinates=None
    first=0
    while first<len(offsets)-1:
        stop=min(first+16384,len(offsets)-1)
        base=int(offsets[first])
        if offsets[stop]-base>65536:
            stop=max(first+1,int(np.searchsorted(offsets,base+65536,side='right'))-1)
        end=int(offsets[stop])
        if end-base>65536:
            normal=[0.,0.,0.]
            compute(points,end-base,ids[base:end],normal)
            normals[first]=normal
        else:
            done=np.zeros(stop-first,dtype=bool)
            if coordinates is not None:
                sizes=np.diff(offsets[first:stop+1])
                for size in (3,4):
                    rows=np.flatnonzero(sizes==size)
                    if len(rows):
                        corners=ids[offsets[first+rows,None]+np.arange(size)]
                        values,valid=_simple_normals(coordinates,corners)
                        normals[first+rows[valid]]=values[valid]
                        done[rows[valid]]=True
            remaining=np.flatnonzero(~done)
            if len(remaining):
                connections=ids[base:end].tolist()
                block=(offsets[first:stop+1]-base).tolist()
                for row in remaining:
                    start,finish=block[row],block[row+1]
                    normal=[0.,0.,0.]
                    compute(points,finish-start,connections[start:finish],normal)
                    normals[first+row]=normal
        first=stop
    return normals


class PreparedEdges:
    """One geometry snapshot, sorted edge IDs and read-only face metadata."""
    def __init__(self,mesh):
        source_points=mesh.GetPoints()
        self.output=vtk.vtkPolyData();self.output.SetPoints(source_points)
        self._active_edges=None
        cells=mesh.GetPolys()
        offsets=vtk_to_numpy(cells.GetOffsetsArray())
        ids=vtk_to_numpy(cells.GetConnectivityArray())
        sizes=np.diff(offsets)
        if not len(ids):
            self.edges=np.empty((0,2),dtype=np.int64)
            self._normals=np.empty((2,3,0),dtype=np.float64)
            self._midpoints=np.empty((3,0),dtype=np.float64)
            self._winged=np.empty(0,dtype=bool)
        else:
            normals=_polygon_normals(source_points,offsets,ids)
            next_id=np.arange(len(ids))+1
            next_id[offsets[1:][sizes>0]-1]=offsets[:-1][sizes>0]
            other=ids[next_id]
            low=np.minimum(ids,other);high=np.maximum(ids,other);right=ids>=other
            order=np.lexsort((right,high,low))
            low=low[order];high=high[order];right=right[order]
            changes=(low[1:]!=low[:-1])|(high[1:]!=high[:-1])
            starts=np.r_[True,changes]
            groups=np.cumsum(starts)-1
            tails=np.r_[changes|(right[:-1]!=right[1:]),True]
            self.edges=np.ascontiguousarray(np.column_stack((low[starts],high[starts])),dtype=np.int64)
            sides=np.full((len(self.edges),2),-1,dtype=np.int64)
            faces=np.repeat(np.arange(len(sizes),dtype=np.int64),sizes)
            # Stable lexicographic order keeps the last original face on each
            # oriented side, including repeated/non-manifold incident faces.
            sides[groups[tails],right[tails].astype(np.intp)]=faces[order[tails]]
            self._normals=np.ascontiguousarray(normals[sides].transpose(1,2,0))
            squared=self._normals*self._normals
            self._winged=np.all(np.sqrt((squared[:,0]+squared[:,1])+squared[:,2])>.5,axis=0)
            # Borders are always kept. Equal oriented normals produce equal
            # dot products, whose square is never strictly negative. Keep the
            # original arithmetic only for edges that can change with pose.
            active=np.flatnonzero(self._winged & np.any(self._normals[0]!=self._normals[1],axis=0))
            # Packing must save more normal/midpoint bytes than its index costs.
            if active.nbytes<(len(self.edges)-len(active))*72:
                self._active_edges=active
                self._normals=np.take(self._normals,active,axis=2)
                pose_edges=self.edges[active]
            else:pose_edges=self.edges
            if len(pose_edges):
                points=vtk_to_numpy(source_points.GetData()).astype(np.float64)
                self._midpoints=np.ascontiguousarray(((points[pose_edges[:,0]]+points[pose_edges[:,1]])*.5).T)
            else:self._midpoints=np.empty((3,0),dtype=np.float64)
        self.nbytes=sum(array.nbytes for array in (self.edges,self._normals,self._winged,self._midpoints))
        if self._active_edges is not None:self.nbytes+=self._active_edges.nbytes

    def update(self,*,origin=None,vector=None):
        """Return lines in VTK edge order, borrowing unchanged source points.

        Supply either the local perspective origin or a parallel direction.
        Keep subtraction and dot-product order; reassociation can change
        strict tangent-edge decisions near zero.
        """
        flags=np.empty(len(self.edges),dtype=bool) if self._active_edges is None else ~self._winged
        for start in range(0,self._normals.shape[2],16384):
            end=start+16384
            normals=self._normals[:,:,start:end]
            delta=(np.asarray(origin)[:,None]-self._midpoints[:,start:end]
                   if origin is not None else np.asarray(vector)[:,None])
            left=(normals[0,0]*delta[0]+normals[0,1]*delta[1])+normals[0,2]*delta[2]
            right=(normals[1,0]*delta[0]+normals[1,1]*delta[1])+normals[1,2]*delta[2]
            if self._active_edges is None:flags[start:end]=~self._winged[start:end]|(left*right<0)
            else:flags[self._active_edges[start:end]]=left*right<0
        selected=np.ascontiguousarray(self.edges[flags])
        cells=vtk.vtkCellArray()
        cells.SetData(numpy_to_vtkIdTypeArray(np.arange(0,selected.size+1,2,dtype=np.int64),deep=True),
                      numpy_to_vtkIdTypeArray(selected.ravel(),deep=True))
        self.output.SetLines(cells)
        return self.output


class SurfaceSilhouette(VTKPythonAlgorithmBase):
    """VTK pipeline adapter; SceneSelection synchronizes pose before rendering."""
    def __init__(self,mesh):
        super().__init__(nInputPorts=1,inputType='vtkPolyData',nOutputPorts=1,outputType='vtkPolyData')
        self.SetInputDataObject(0,mesh)
        self._view=None
        self._prepared=None
        self._geometry=None
        self._last_view=None

    def GetInput(self):
        return self.GetInputDataObject(0,0)

    def GetOutput(self):
        return self.GetOutputDataObject(0)

    def set_view(self,camera,actor):
        matrix=actor.GetMatrix()
        if camera.GetParallelProjection():
            linear=np.array([[matrix.GetElement(i,j) for j in range(3)] for i in range(3)])
            direction=np.linalg.solve(linear,np.asarray(camera.GetDirectionOfProjection()))
            direction/=np.linalg.norm(direction)
            zero=np.abs(direction)<=1e-12
            direction[zero]=(1e-7*np.array([.61803398875,1.,.41421356237]))[zero]
            view=('vector',tuple(direction))
        else:
            transform=vtk.vtkTransform();transform.SetMatrix(matrix);transform.Inverse()
            view=('origin',tuple(transform.TransformPoint(camera.GetPosition())))
        if view!=self._view:
            self._view=view
            self.Modified()

    def RequestData(self,request,in_info,out_info):
        mesh=vtk.vtkPolyData.GetData(in_info[0])
        points=mesh.GetPoints();polys=mesh.GetPolys()
        geometry=(mesh.__this__,points.__this__ if points is not None else None,
                  points.GetMTime() if points is not None else 0,polys.__this__,polys.GetMTime(),
                  polys.GetOffsetsArray().GetMTime(),polys.GetConnectivityArray().GetMTime())
        if geometry!=self._geometry:
            self._prepared=PreparedEdges(mesh)
            self._geometry=geometry
            self._last_view=None
        if self._last_view!=self._view:
            self._prepared.update(**{self._view[0]:self._view[1]})
            self._last_view=self._view
        vtk.vtkPolyData.GetData(out_info).ShallowCopy(self._prepared.output)
        return 1
