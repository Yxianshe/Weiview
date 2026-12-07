"""Axis-aligned Z-spheroids in physical XYZ, with a legacy sphere fast path.

No image resampling, rendering, IO or PSF deconvolution. Closed-solid distances
are Euclidean distances, not distances in a normalized ellipsoid metric.
"""
from numbers import Integral
from math import log, log1p, sqrt, hypot
import numpy as np


def _vectors(value, name):
    array = np.asarray(value)
    if array.ndim < 1 or array.shape[-1] != 3 or array.dtype.kind not in 'uif':
        raise ValueError(f'{name} must have numeric final XYZ dimension 3')
    array = np.asarray(array, dtype=float)
    if not np.isfinite(array).all():
        raise ValueError(f'{name} must be finite')
    return array


def _axes(value):
    axes = _vectors(value, 'axes')
    if (np.any(axes[..., 0] != axes[..., 1]) or
            not np.all(np.all(axes > 0, axis=-1) | np.all(axes == 0, axis=-1))):
        raise ValueError('Z-spheroids require equal positive XY axes and positive Z, or a zero-radius point')
    return axes


def axes_for_spots(result):
    """Borrow aligned XYZ half-axes without modifying source values or flags.

    ``radii`` remains the XY radius. Missing ``radii_xyz`` means a legacy sphere;
    explicit axes must agree with radii. The returned view is read-only.
    """
    radii = np.asarray(result['radii'])
    if (radii.ndim != 1 or radii.dtype.kind not in 'uif' or
            not np.isfinite(radii).all() or np.any(radii < 0)):
        raise ValueError('spot radii must be a finite nonnegative vector')
    if 'radii_xyz' not in result:
        return np.broadcast_to(radii[:, None], (len(radii), 3))
    supplied = np.asarray(result['radii_xyz'])
    axes = _axes(supplied)
    if axes.shape != (len(radii), 3) or not np.array_equal(axes[:, 0], radii):
        raise ValueError('spot XYZ axes must be row-aligned and match XY radii')
    if 'rows' in result and (not isinstance(result['rows'], (list, tuple)) or len(result['rows']) != len(radii)):
        raise ValueError('spot XYZ axes and statistical rows must be aligned')
    if 'points' in result and np.asarray(result['points']).shape != (len(radii), 3):
        raise ValueError('spot XYZ axes and points must be aligned')
    # Preserve the caller's storage dtype and writeable flag.
    borrowed = supplied.view()
    borrowed.setflags(write=False)
    return borrowed


def ellipsoid_section(center, axes, normal, coordinate):
    """Return (in-plane center, half-axes), or None outside a physical plane.

    Normal 0/1/2 gives YZ/XZ/XY respectively. A tangent has zero half-axes.
    """
    center = _vectors(center, 'center'); axes = _axes(axes)
    if center.shape != (3,) or axes.shape != (3,):
        raise ValueError('a section requires one center and one set of axes')
    if isinstance(normal, (bool, np.bool_)) or not isinstance(normal, Integral) or not 0 <= normal < 3:
        raise ValueError('plane normal must be XYZ axis 0, 1 or 2')
    coordinate = float(coordinate)
    if not np.isfinite(coordinate):
        raise ValueError('plane coordinate must be finite')
    offset = coordinate - center[normal]
    if axes[normal] == 0:
        if offset != 0: return None
        factor = 0.
    else:
        fraction = abs(offset / axes[normal])
        if fraction > 1: return None
        factor = np.sqrt(max(0., 1 - fraction*fraction))
    plane = [i for i in range(3) if i != normal]
    return center[plane], axes[plane] * factor


def _support(a, c, nx, nz):
    denominator = np.hypot(a*nx, c*nz)
    x = np.divide(a*(a*nx), denominator, out=np.zeros_like(denominator), where=denominator != 0)
    z = np.divide(c*(c*nz), denominator, out=np.zeros_like(denominator), where=denominator != 0)
    return x, z


def _normal_supports(x, y, ar, az, br, bz):
    """Common-normal supports on validated normalized meridian arrays."""
    low = np.full(x.shape, -740.); high = np.full(x.shape, 740.)
    # A log-slope avoids losing near-axis normals to cos(pi/2) rounding.
    for _ in range(64):
        slope = (low+high)/2
        ratio = np.exp(-np.abs(slope)); length = np.hypot(1., ratio)
        nx = np.where(slope >= 0, ratio, 1.)/length
        nz = np.where(slope >= 0, 1., ratio)/length
        qx, qz = _support(ar, az, nx, nz); rx, rz = _support(br, bz, nx, nz)
        cross = (x-qx-rx)*nz - (y-qz-rz)*nx
        low = np.where(cross < 0, slope, low); high = np.where(cross >= 0, slope, high)
    slope = (low+high)/2
    ratio = np.exp(-np.abs(slope)); length = np.hypot(1., ratio)
    nx = np.where(slope >= 0, ratio, 1.)/length; nz = np.where(slope >= 0, 1., ratio)/length
    qx, qz = _support(ar, az, nx, nz); rx, rz = _support(br, bz, nx, nz)
    return qx, qz, rx, rz, nx, nz


def _contact_roundoff(a, c, b, d):
    # The smallest nonzero feature controls contact rounding; a large unrelated
    # axis must not swallow a real gap next to a tiny neighbor.
    feature=np.minimum(np.where(a>0,np.minimum(a,c),np.inf),np.where(b>0,np.minimum(b,d),np.inf))
    return 16*np.finfo(float).eps*np.where(np.isfinite(feature),feature,0.)


def _overlap_exact(ca,aa,cb,ab):
    """Boundary-only rational PW85 certificate for the actual binary64 inputs.

    Positive overlap iff the contact cubic has no root in (0,1). Sturm's
    sequence counts double roots too, so tangency is excluded without epsilon.
    """
    from fractions import Fraction as F
    delta=[F(float(y))-F(float(x)) for x,y in zip(ca,cb)]
    a,c,b,d=[F(float(v))**2 for v in (aa[0],aa[2],ab[0],ab[2])]
    h=delta[0]**2+delta[1]**2;z=delta[2]**2
    u=b-a;v=d-c;first=h*c+z*a;second=h*v+z*u
    def trim(p):
        while p and p[-1]==0:p.pop()
        return p
    p=trim([a*c,a*v+c*u-first,u*v+first-second,second])
    derivative=trim([i*p[i] for i in range(1,len(p))]);sequence=[p]
    if derivative:sequence.append(derivative)
    while len(sequence)>1:
        remainder=sequence[-2].copy();divisor=sequence[-1]
        while remainder and len(remainder)>=len(divisor):
            offset=len(remainder)-len(divisor);factor=remainder[-1]/divisor[-1]
            for j,value in enumerate(divisor):remainder[offset+j]-=factor*value
            trim(remainder)
        if not remainder:break
        sequence.append([-value for value in remainder])
    def variations(end):
        signs=[]
        for polynomial in sequence:
            value=sum(polynomial) if end else polynomial[0]
            if value:signs.append(value>0)
        return sum(left!=right for left,right in zip(signs,signs[1:]))
    return variations(0)==variations(1)


def spheroid_overlap(centers_a,axes_a,centers_b,axes_b):
    """Broadcast positive-volume intersections; external tangency is false.

    A zero-radius point has no volume, including when inside a solid. This is
    a signed support predicate, not unsigned distance==0 (which includes touch).
    """
    ca,aa,cb,ab=np.broadcast_arrays(_vectors(centers_a,'center A'),_axes(axes_a),
                                   _vectors(centers_b,'center B'),_axes(axes_b))
    delta=cb-ca;h=np.hypot(delta[...,0],delta[...,1]);z=np.abs(delta[...,2])
    if not np.isfinite(h).all() or not np.isfinite(z).all():raise ValueError('physical separation exceeds floating-point range')
    a,c,b,d=aa[...,0],aa[...,2],ab[...,0],ab[...,2]
    positive=(a>0)&(b>0);result=np.zeros(h.shape,bool);uncertain=np.zeros(h.shape,bool)
    positive &= (np.nextafter(h,0)-np.maximum(a,b)<=np.minimum(a,b))&(np.nextafter(z,0)-np.maximum(c,d)<=np.minimum(c,d))
    spheres=positive&(a==c)&(b==d);horizontal=positive&(z==0);vertical=positive&(h==0)
    same=positive&np.all(aa==ab,axis=-1)
    eps=64*np.finfo(float).eps
    for active,value,left,right in ((spheres,np.hypot(h,z),a,b),(horizontal,h,a,b),(vertical,z,c,d)):
        gap=(value-np.maximum(left,right))-np.minimum(left,right)
        result[active]=(gap<0)[active];uncertain[active]=(np.abs(gap)<=eps*np.maximum(value,np.maximum(left,right)))[active]
    identical=same&~(spheres|horizontal|vertical)
    if np.any(identical):
        gap=np.hypot(h[identical]/a[identical],z[identical]/c[identical])-2
        result[identical]=gap<0;uncertain[identical]=np.abs(gap)<=eps
    work=positive&~(spheres|horizontal|vertical|same)
    if np.any(work):
        x,y,ar,az,br,bz=[v[work] for v in (h,z,a,c,b,d)]
        # Interior intersection is invariant under separate radial/Z scaling.
        # This avoids squaring an e.g. 2**-600 radial axis next to a unit Z.
        radial=np.maximum(ar,br);axial=np.maximum(az,bz)
        x,ar,br=x/radial,ar/radial,br/radial;y,az,bz=y/axial,az/axial,bz/axial
        qx,qz,rx,rz,nx,nz=_normal_supports(x,y,ar,az,br,bz)
        gap=(x-qx-rx)*nx+(y-qz-rz)*nz
        result[work]=gap<0;uncertain[work]=(np.abs(gap)<=eps)|(ar==0)|(az==0)|(br==0)|(bz==0)
    for flat in np.flatnonzero(uncertain):
        index=np.unravel_index(flat,result.shape);result[index]=_overlap_exact(ca[index],aa[index],cb[index],ab[index])
    return result


def spheroid_distance(centers_a, axes_a, centers_b, axes_b):
    """Broadcast unsigned closed-solid distances between Z-axis spheroids.

    XY rotation symmetry reduces separation to a meridian plane. The support
    point of the Minkowski sum is the sum of the two ellipse support points.
    A closest boundary residual is parallel to their common outward normal.
    Bisect that normal's log-slope; the positive residual is the distance,
    while interior stationary residuals are nonpositive. No meshes or pairs
    matrix are materialized. Sphere/axis-aligned separations avoid iteration.
    """
    ca, aa, cb, ab = np.broadcast_arrays(_vectors(centers_a, 'center A'), _axes(axes_a),
                                        _vectors(centers_b, 'center B'), _axes(axes_b))
    delta = cb - ca
    h = np.hypot(delta[..., 0], delta[..., 1]); z = np.abs(delta[..., 2])
    if not np.isfinite(h).all() or not np.isfinite(z).all():
        raise ValueError('physical separation exceeds floating-point range')
    raw_h, raw_z = h, z
    a, c, b, d = aa[..., 0], aa[..., 2], ab[..., 0], ab[..., 2]
    scale = np.maximum.reduce([h, z, a, c, b, d])
    scale = np.where(scale == 0, 1., scale)
    h, z, a, c, b, d = [value/scale for value in (h, z, a, c, b, d)]
    result = np.zeros(h.shape, dtype=float)
    spheres = (a == c) & (b == d)
    horizontal = z == 0; vertical = h == 0
    work = ~(spheres | horizontal | vertical)
    if np.any(work):
        x, y, ar, az, br, bz = [value[work] for value in (h, z, a, c, b, d)]
        qx, qz, rx, rz, nx, nz = _normal_supports(x, y, ar, az, br, bz)
        gap = (x-qx-rx)*nx+(y-qz-rz)*nz
        # A tangency residual can be positive by a few normalized ulps.
        result[work] = np.where(gap <= _contact_roundoff(ar,az,br,bz), 0., gap)
    result *= scale
    # Axis/sphere subtraction in original physical units preserves inclusive
    # thresholds such as 11-10 == 1; normalizing first can add an extra ulp.
    result[spheres] = np.maximum(np.hypot(raw_h[spheres],raw_z[spheres])-aa[...,0][spheres]-ab[...,0][spheres],0.)
    result[horizontal] = np.maximum(raw_h[horizontal]-aa[...,0][horizontal]-ab[...,0][horizontal],0.)
    result[vertical] = np.maximum(raw_z[vertical]-aa[...,2][vertical]-ab[...,2][vertical],0.)
    return float(result) if result.ndim == 0 else result


def _common_meridian(h, z, a, c, b, d):
    """One shared point by maximizing the concave sum of vertical heights."""
    if h == 0: return 0., (max(0., z-d)+min(z, c))*.5
    low, high = max(0., h-b), min(h, a)
    if low>high:return None
    def derivative(radius, height, fraction):
        if fraction <= 0: return -np.inf
        if fraction >= 1: return np.inf
        return log(height)-log(radius)+log(fraction)-.5*log1p(-fraction*fraction)
    for _ in range(64):
        x = (low+high)*.5
        if derivative(a, c, x/a) > derivative(b, d, (h-x)/b): high = x
        else: low = x
    x = (low+high)*.5
    ah = c*sqrt(max(0., 1-(x/a)**2)); bh = d*sqrt(max(0., 1-((h-x)/b)**2))
    bottom,top=max(0.,z-bh),min(z,ah)
    if bottom>top+16*np.finfo(float).eps*min(c,d):return None
    return x, (bottom+top)*.5


def spheroid_closest_points(centers_a, axes_a, centers_b, axes_b):
    """Broadcast attaining XYZ endpoints on closed Z-axis spheroids.

    Disjoint endpoints use the shared support-normal solver. Intersections
    return one real shared point twice, including off-center long/flat pairs.
    This does not sample meshes, read images or change caller arrays.
    """
    ca, aa, cb, ab = np.broadcast_arrays(_vectors(centers_a, 'center A'), _axes(axes_a),
                                        _vectors(centers_b, 'center B'), _axes(axes_b))
    delta = cb-ca; horizontal = np.hypot(delta[..., 0], delta[..., 1]); vertical = np.abs(delta[..., 2])
    if not np.isfinite(horizontal).all() or not np.isfinite(vertical).all():
        raise ValueError('physical separation exceeds floating-point range')
    scale = np.maximum.reduce([horizontal, vertical, aa[..., 0], aa[..., 2], ab[..., 0], ab[..., 2]])
    scale = np.where(scale == 0, 1., scale)
    h, z, a, c, b, d = [value/scale for value in (horizontal, vertical, aa[..., 0], aa[..., 2], ab[..., 0], ab[..., 2])]
    length = np.hypot(h, z)
    nx = np.divide(h, length, out=np.ones_like(h), where=length != 0)
    nz = np.divide(z, length, out=np.zeros_like(z), where=length != 0)
    qx, qz = _support(a, c, nx, nz); rx, rz = _support(b, d, nx, nz)
    work = (h != 0) & (z != 0) & ~((a == c) & (b == d))
    if np.any(work):
        values = _normal_supports(*[value[work] for value in (h, z, a, c, b, d)])
        for array, value in zip((qx, qz, rx, rz, nx, nz), values): array[work] = value
    signed = (h-qx-rx)*nx+(z-qz-rz)*nz
    ux = np.divide(delta[..., 0], horizontal, out=np.zeros_like(h), where=horizontal != 0)
    uy = np.divide(delta[..., 1], horizontal, out=np.zeros_like(h), where=horizontal != 0)
    uz = np.sign(delta[..., 2])
    pa = ca+np.stack((qx*ux, qx*uy, qz*uz), axis=-1)*scale[..., None]
    pb = cb-np.stack((rx*ux, rx*uy, rz*uz), axis=-1)*scale[..., None]
    overlap=np.asarray(signed<=_contact_roundoff(a,c,b,d))
    spheres=(a==c)&(b==d)
    overlap[spheres]=(np.hypot(horizontal[spheres],vertical[spheres])-aa[...,0][spheres]-ab[...,0][spheres])<=0
    along_xy=z==0;along_z=h==0
    overlap[along_xy]=(horizontal[along_xy]-aa[...,0][along_xy]-ab[...,0][along_xy])<=0
    overlap[along_z]=(vertical[along_z]-aa[...,2][along_z]-ab[...,2][along_z])<=0
    for index in np.flatnonzero(overlap.reshape(-1)):
        ac, bc = ca.reshape(-1, 3)[index], cb.reshape(-1, 3)[index]
        ar, az, br, bz = [float(value.reshape(-1)[index]) for value in (a, c, b, d)]
        if ar == 0: common = ac.copy()
        elif br == 0: common = bc.copy()
        else:
            section=_common_meridian(float(h.reshape(-1)[index]), float(z.reshape(-1)[index]), ar, az, br, bz)
            if section is None:continue
            x,zz=section
            direction = np.array([ux.reshape(-1)[index], uy.reshape(-1)[index], uz.reshape(-1)[index]])
            common = ac+np.array([x, x, zz])*direction*scale.reshape(-1)[index]
        pa.reshape(-1, 3)[index] = common; pb.reshape(-1, 3)[index] = common
    return pa, pb


def project_point_to_spheroid(point, center, axes):
    """One closest point and unsigned distance, for repeated scalar searches.

    Solve the monotone Lagrange multiplier equation with bracketed Brent,
    avoiding a nested 64-step normal search for every Filament parameter.
    SciPy is an existing dependency, imported only by this scalar operation.
    """
    p=_vectors(point,'point');origin=_vectors(center,'center');half=_axes(axes)
    if p.shape!=(3,) or origin.shape!=(3,) or half.shape!=(3,):
        raise ValueError('scalar projection needs one XYZ point, center and axes')
    q,distance=_project_spheroid(p-origin,half)
    return origin+q,distance


def _project_spheroid(delta, half):
    """Validated, center-relative scalar kernel for continuous curve searches."""
    origin=np.zeros(3);h=hypot(float(delta[0]),float(delta[1]));z=abs(float(delta[2]))
    if not np.isfinite(h) or not np.isfinite(z):raise ValueError('projection separation exceeds floating-point range')
    a,c=float(half[0]),float(half[2])
    if a==0:return origin.copy(),hypot(h,z)
    if hypot(h/a,z/c)<=1:return delta.copy(),0.
    if h==0:
        q=origin.copy();q[2]+=np.copysign(c,delta[2]);return q,max(0.,z-c)
    if z==0:
        q=origin.copy();q[:2]+=delta[:2]*(a/h);return q,max(0.,h-a)
    if a==c:
        length=hypot(h,z);return origin+delta*(a/length),max(0.,length-a)
    from scipy.optimize import brentq
    scale=max(h,z,a,c);ar,az,x,y=a/scale,c/scale,h/scale,z/scale
    if ar==0 or az==0:raise ValueError('projection axes exceed floating-point scale range')
    def equation(value):return hypot(x/(ar+value/ar),y/(az+value/az))-1
    upper=hypot(ar*x,az*y)
    multiplier=brentq(equation,0.,upper,xtol=np.nextafter(0.,1.),rtol=4*np.finfo(float).eps,maxiter=128)
    qh=a*(x/(ar+multiplier/ar));qz=c*(y/(az+multiplier/az))
    q=origin+np.array([qh*(float(delta[0])/h),qh*(float(delta[1])/h),np.copysign(qz,delta[2])])
    return q,hypot(h-qh,z-qz)


def distance_to_ellipsoid(points, centers, axes):
    """Euclidean point-to-closed-spheroid distance; interior points give zero."""
    return spheroid_distance(points, np.zeros(3), centers, axes)


def spheroid_box_distance(centers, axes, lo, hi):
    """Distance to closed XYZ boxes, without replacing ellipsoids by spheres.

    For these axis-aligned, reflection-symmetric solids the nearest box corner
    relative to the ellipsoid center is its coordinate-wise clamp into the box.
    Coordinates whose intervals contain the center contribute zero.
    """
    center, axes, lower, upper = np.broadcast_arrays(_vectors(centers, 'center'), _axes(axes),
                                                    _vectors(lo, 'box lower'), _vectors(hi, 'box upper'))
    if np.any(lower > upper): raise ValueError('box lower limits exceed upper limits')
    nearest = np.maximum(lower, np.minimum(center, upper))
    return distance_to_ellipsoid(nearest, center, axes)


def _intensity_statistics(values):
    """Finite observed samples; preserve direct sums unless they overflow."""
    values = np.asarray(values, dtype=float)
    if not values.size:
        return dict(mean_intensity=None, peak_intensity=None, sum_intensity=0.)
    with np.errstate(over='ignore', invalid='ignore'):
        total = float(values.sum())
        mean = total/values.size
        if not np.isfinite(total):
            scale = float(np.max(np.abs(values)))
            scaled_sum = float((values/scale).sum())
            total = scaled_sum*scale
            mean = (scaled_sum/values.size)*scale
    if not np.isfinite(total) or not np.isfinite(mean):
        raise ValueError('spot intensity statistics exceed floating-point range')
    return dict(mean_intensity=mean, peak_intensity=float(values.max()), sum_intensity=total)


def _ellipsoid_volume(axes):
    half = _axes(axes)
    if half.shape != (3,): raise ValueError('fitted volume requires one set of XYZ axes')
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        volume = float((4*np.pi/3)*np.prod(half))
    if not np.isfinite(volume) or (np.any(half) and volume <= 0):
        raise ValueError('fitted volume exceeds floating-point range')
    return volume


def _ellipsoid_crop(raw, steps, center, half):
    """Validated physical geometry → borrowed crop, closed mask, ZYX offsets.

    Shared by measurement and centroid search, so voxel boundary rules agree.
    No finite scan or conversion of the complete input volume.
    """
    dimensions = np.array(raw.shape[::-1])
    # Multiplying an integer voxel location by decimal calibration and dividing
    # it back can miss an exact boundary by several ulps. Keep a conservative
    # rounding allowance in both candidate bounds and the closed-body test.
    eps = np.finfo(float).eps
    index_error = 4*eps*((np.abs(center)+half)/steps+1)
    lower = np.clip(np.ceil((center-half)/steps-index_error), 0, dimensions).astype(np.intp)
    upper = np.clip(np.floor((center+half)/steps+index_error)+1, 0, dimensions).astype(np.intp)
    crop_slice = tuple(slice(int(a), int(b)) for a, b in zip(lower[::-1], upper[::-1]))
    crop = raw[crop_slice]
    offsets = [(np.arange(a, b)*step-origin) for a, b, step, origin in zip(lower, upper, steps, center)]
    x, y, z = offsets
    if np.any(half):
        relative_error = 4*eps*(np.abs(center)/half+1)
        # Bound each absolute coordinate error before summing squares. A
        # coincident (zero-offset) Z plane must not relax XY exclusions.
        nx = np.maximum(np.abs(x/half[0])-relative_error[0], 0.)
        ny = np.maximum(np.abs(y/half[1])-relative_error[1], 0.)
        nz = np.maximum(np.abs(z/half[2])-relative_error[2], 0.)
        inside = nz[:,None,None]**2 + ny[None,:,None]**2 + nx[None,None,:]**2 <= 1+8*eps
    else:
        inside = (z[:,None,None] == 0) & (y[None,:,None] == 0) & (x[None,None,:] == 0)
    return crop, inside, (z, y, x), crop_slice


def measure_ellipsoid(volume, spacing, point, axes, *, valid=None):
    """Measure finite original voxel centers; sampled and fitted volume differ."""
    raw = np.asarray(volume); steps = _vectors(spacing, 'spacing')
    center = _vectors(point, 'point'); half = _axes(axes)
    if raw.ndim != 3 or raw.dtype.kind not in 'buif':
        raise ValueError('volume must be a numeric ZYX array')
    if steps.shape != (3,) or np.any(steps <= 0) or center.shape != (3,) or half.shape != (3,):
        raise ValueError('measurement requires positive XYZ spacing and single XYZ geometry')
    if valid is not None:
        valid = np.asarray(valid)
        if valid.shape != raw.shape or valid.dtype.kind != 'b':
            raise ValueError('valid must be a row-aligned boolean ZYX mask')
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        voxel_volume = float(np.prod(steps))
    fitted_volume = _ellipsoid_volume(half)
    if not np.isfinite(voxel_volume) or voxel_volume <= 0:
        raise ValueError('physical volume exceeds floating-point range')
    crop, inside, _, crop_slice = _ellipsoid_crop(raw, steps, center, half)
    inside &= np.isfinite(crop)
    if valid is not None: inside &= valid[crop_slice]
    values = crop[inside]
    measured_volume = len(values)*voxel_volume
    if not np.isfinite(measured_volume): raise ValueError('sampled volume exceeds floating-point range')
    return dict(voxel_count=len(values), volume=float(measured_volume),
                fitted_ellipsoid_volume=fitted_volume, **_intensity_statistics(values))
