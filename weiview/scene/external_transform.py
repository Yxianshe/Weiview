"""Source-relative External gesture math. No Qt, VTK or mesh traversal."""
import numpy as np
from weiview.scene.external_objects import normalize_placement, place_external


def _vector(value,size=3):
    if any(isinstance(v,(bool,np.bool_)) for v in value):raise ValueError('手柄参数需要有限数值。')
    value=np.asarray(value,dtype=float)
    if value.shape!=(size,) or not np.isfinite(value).all():raise ValueError('手柄参数维度或数值无效。')
    return value


def _rotation(angles):
    x,y,z=np.deg2rad(angles);cx,sx=np.cos(x),np.sin(x);cy,sy=np.cos(y),np.sin(y);cz,sz=np.cos(z),np.sin(z)
    return np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])@np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])@np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])


def scale_placement(result,factors,anchor):
    factors=_vector(factors);anchor=_vector(anchor)
    if np.any(factors<=0):raise ValueError('手柄缩放比例必须大于零。')
    value=normalize_placement(result['external_meta']['placement']);scale=np.asarray(value['scale'])
    center=np.asarray(result['_external_center']);rotation=_rotation(value['rotation'])
    translation=np.asarray(value['translation'])+rotation@((scale-scale*factors)*(anchor-center))
    return place_external(result,dict(value,translation=translation.tolist(),scale=(scale*factors).tolist()))


def translate_placement(result,delta):
    delta=_vector(delta);value=normalize_placement(result['external_meta']['placement'])
    return place_external(result,dict(value,translation=(np.asarray(value['translation'])+delta).tolist()))


def rotate_placement(result,axis,angle):
    axis=_vector(axis);length=np.hypot.reduce(axis)
    if length==0 or isinstance(angle,(bool,np.bool_)) or not np.isfinite(angle):raise ValueError('旋转轴和角度无效。')
    value=normalize_placement(result['external_meta']['placement'])
    if angle==0:return place_external(result,value)
    axis=axis/length;x,y,z=axis;cross=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    delta=np.eye(3)+np.sin(angle)*cross+(1-np.cos(angle))*(cross@cross)
    matrix=delta@_rotation(value['rotation']);horizontal=np.hypot(matrix[0,0],matrix[1,0])
    y=np.arctan2(-matrix[2,0],horizontal)
    if horizontal>1e-12:x=np.arctan2(matrix[2,1],matrix[2,2]);z=np.arctan2(matrix[1,0],matrix[0,0])
    else:x=np.arctan2(-matrix[1,2],matrix[1,1]);z=0.
    return place_external(result,dict(value,rotation=np.rad2deg([x,y,z]).tolist()))


def _projection(matrix,size):
    matrix=np.asarray(matrix,dtype=float);size=_vector(size,2)
    if matrix.shape!=(4,4) or not np.isfinite(matrix).all() or np.any(size<=0):raise ValueError('视口投影参数无效。')
    return matrix,size


def project(points,matrix,size):
    matrix,size=_projection(matrix,size);points=np.asarray(points,dtype=float)
    if points.ndim!=2 or points.shape[1]!=3:raise ValueError('投影坐标需要N×3数组。')
    clip=np.c_[points,np.ones(len(points))]@matrix.T
    visible=(clip[:,3]>0)&np.isfinite(clip).all(axis=1);ndc=np.full((len(points),3),np.nan)
    np.divide(clip[:,:3],clip[:,3,None],out=ndc,where=visible[:,None])
    visible&=(ndc[:,2]>=-1)&(ndc[:,2]<=1)
    return (ndc[:,:2]*[1,-1]+1)*size/2,ndc[:,2],visible


def unproject(xy,depth,matrix,size):
    matrix,size=_projection(matrix,size);xy=np.asarray(xy,dtype=float);depth=np.asarray(depth,dtype=float)
    if xy.ndim!=2 or xy.shape[1]!=2 or depth.shape!=(len(xy),) or not np.isfinite(xy).all() or not np.isfinite(depth).all():raise ValueError('反投影坐标无效。')
    homogeneous=np.c_[(2*xy/size-1)*[1,-1],depth,np.ones(len(xy))]@np.linalg.inv(matrix).T
    if np.any(homogeneous[:,3]==0):raise ValueError('鼠标位置不能反投影。')
    result=homogeneous[:,:3]/homogeneous[:,3,None]
    if not np.isfinite(result).all():raise ValueError('反投影不是有限坐标。')
    return result


def scale_factor(point,anchor,xy,matrix,size):
    """Solve projected anchor+s*(point-anchor); perspective screen ratios differ."""
    point=_vector(point);anchor=_vector(anchor);xy=_vector(xy,2);matrix,size=_projection(matrix,size)
    target=(2*xy/size-1)*[1,-1]
    base=matrix@np.r_[anchor,1.];direction=matrix@np.r_[point-anchor,0.]
    a=direction[:2]-target*direction[3];b=target*base[3]-base[:2];denominator=a@a
    if denominator<1e-24:raise ValueError('缩放方向接近视线，无法确定比例。')
    factor=float(a@b/denominator)
    if not np.isfinite(factor) or base[3]+factor*direction[3]<=0:raise ValueError('缩放后手柄位于相机后方。')
    return factor


def _ball_vectors(start,end,center,radius,basis):
    start=_vector(start,2);end=_vector(end,2);center=_vector(center,2)
    if not np.isfinite(radius) or radius<=0:raise ValueError('旋转球半径无效。')
    def sphere(point):
        x,y=(point-center)/radius;y=-y;square=x*x+y*y
        return np.array([x,y,np.sqrt(1-square)]) if square<=1 else np.array([x,y,0.])/np.sqrt(square)
    basis=np.asarray(basis,dtype=float)
    if basis.shape!=(3,3) or not np.isfinite(basis).all():raise ValueError('相机基底无效。')
    return basis@sphere(start),basis@sphere(end)


def arcball(start,end,center,radius,basis):
    a,b=_ball_vectors(start,end,center,radius,basis);axis=np.cross(a,b);length=np.hypot.reduce(axis);dot=np.clip(a@b,-1,1)
    angle=float(np.arctan2(length,dot))
    if length<1e-15:
        if dot>0:return np.array([0.,0.,1.]),0.
        axis=np.cross(a,np.eye(3)[np.argmin(np.abs(a))]);length=np.linalg.norm(axis)
    return axis/length,angle


def constrained_arcball(start,end,center,radius,basis,axis):
    a,b=_ball_vectors(start,end,center,radius,basis);axis=_vector(axis);length=np.hypot.reduce(axis)
    if not length:raise ValueError('旋转轴不能为零。')
    axis=axis/length;a=a-axis*(a@axis);b=b-axis*(b@axis)
    if min(np.linalg.norm(a),np.linalg.norm(b))<1e-12:return 0.
    return float(np.arctan2(axis@np.cross(a,b),a@b))
