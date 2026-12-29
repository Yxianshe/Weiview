"""Small, GUI-independent numerical operations on ZYX volumes.

Spacing is XYZ; coordinates are voxel indices times spacing (index zero is the
origin), lengths are physical and volumes are in cubic physical units. Thresholds
are strict ``>``. Inputs are never modified. NaN/Inf voxels are excluded from
objects and paired statistics, and replaced by zero before filtering. Externally
supplied labels retain geometry; their intensity statistics use
finite samples only, with None when no finite samples exist. Components
use 26-connectivity. Undefined correlation/ratios are returned as None.

Optimization baseline: label filtering uses a bincount/lookup table; object
measurements use sparse foreground reductions or dense ndimage reductions. These take a
fixed number of O(V) passes and O(V + K) storage for V voxels and K objects, rather
than K full-volume masks/scans. Spot measurements use bounded local sphere crops;
peak suppression uses a KDTree; skeleton edges use 13 sorted-node neighbor passes,
without an integer lookup volume or float64 threshold-image copies.
Tracking uses a dense Hungarian cost matrix, O(min(P,C) * (P+C)) storage for
adjacent frame counts P and C. No full-volume coordinate grids or per-object volume copies
are needed for object statistics. This is an implementation baseline, not a claim
of parity with proprietary algorithms.
"""

from itertools import product

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from skimage.morphology import skeletonize
from skimage.segmentation import watershed


__all__ = ["surface_response", "segment_surface", "detect_spots", "prepare_spots", "segment_cells", "trace_filaments",
           "colocalization", "preprocess", "link_tracks", "measure_labels"]

_CONNECTIVITY = np.ones((3, 3, 3), dtype=bool)


def _volume(volume):
    array = np.asarray(volume)
    if array.ndim != 3 or array.dtype.kind not in "buif":
        raise ValueError("volume must be a real numeric ZYX array")
    valid = np.isfinite(array)
    data = np.array(array, dtype=np.float64, copy=True)
    data[~valid] = 0
    return data, valid


def _spacing(spacing):
    result = np.asarray(spacing, dtype=float)
    if result.shape != (3,) or not np.isfinite(result).all() or np.any(result <= 0):
        raise ValueError("spacing must contain three finite positive XYZ values")
    return result


def _number(value, name, minimum=None, positive=False):
    value = float(value)
    if not np.isfinite(value) or (minimum is not None and value < minimum) or (positive and value <= 0):
        raise ValueError(f"invalid {name}")
    return value


def _integer(value, name, minimum=0):
    value = _number(value, name, minimum)
    if not value.is_integer():
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _objects(labels, data, min_voxels, spacing):
    """Filter/relabel once and measure all labels together, not one volume per ID."""
    # Coordinate lists are cheap for sparse microscopy foreground. On dense
    # masks retain whole-volume reductions rather than materializing 3 large
    # coordinate arrays plus their per-voxel indices and values.
    sparse = np.count_nonzero(labels)*8 < labels.size
    if sparse:
        flat = np.flatnonzero(labels)
        original_ids = labels.ravel()[flat]
        counts = np.bincount(original_ids, minlength=1)
    else:
        counts = np.bincount(labels.ravel(), minlength=1)
    keep = np.flatnonzero(counts >= max(1, min_voxels))
    keep = keep[keep != 0]
    lookup = np.zeros(len(counts), dtype=np.uint32)
    lookup[keep] = np.arange(1, len(keep) + 1, dtype=np.uint32)
    labels = lookup[labels]
    if not len(keep):
        return {"labels": labels, "rows": []}
    ids = np.arange(1, len(keep) + 1)
    maxima = np.full(len(keep) + 1, -np.inf)
    if sparse:
        measured_ids = lookup[original_ids]
        retained = measured_ids > 0
        flat = flat[retained]
        measured_ids = measured_ids[retained]
        samples = np.asarray(data).ravel()[flat].astype(np.float64, copy=False)
        sums = np.bincount(measured_ids, weights=samples, minlength=len(keep)+1)[1:]
        np.fmax.at(maxima, measured_ids, samples)
        coordinates = np.unravel_index(flat, labels.shape)
        centers = np.column_stack([np.bincount(measured_ids, weights=axis, minlength=len(keep)+1)[1:]/counts[keep]
                                   for axis in coordinates[::-1]]) * spacing
    else:
        values = np.asarray(data, dtype=np.float64)
        sums = ndi.sum_labels(values, labels, ids)
        np.fmax.at(maxima, labels.ravel(), values.ravel())
        centers = np.asarray(ndi.center_of_mass(labels > 0, labels, ids))[:, ::-1] * spacing
    voxel_volume = float(np.prod(spacing))
    rows = [dict(id=int(i), x=float(p[0]), y=float(p[1]), z=float(p[2]),
                 volume=int(n) * voxel_volume, voxel_count=int(n),
                 mean_intensity=float(total / n), max_intensity=float(peak),
                 sum_intensity=float(total))
            for i, p, n, total, peak in zip(ids, centers, counts[keep], sums, maxima[1:])]
    return {"labels": labels, "rows": rows}


def measure_labels(labels, volume, spacing=(1,1,1), *, cancel=None):
    """Measure supplied IDs, retaining geometry while excluding invalid intensities.

    Labels and geometric counts/centers are preserved even at NaN/Inf intensity.
    A label with no finite samples has None mean/max/sum, matching cell tables.
    Exact uint64 IDs use compact per-ID reductions, never maximum-ID bins.
    Output labels are detached uint32 (small IDs) or uint64; bounded temporary
    blocks avoid a full float64/valid/compact-label stack. Cancellation between
    blocks raises InterruptedError without partial return or input mutation.
    """
    from weiview.scene.label_contacts import _chunks
    def check():
        if cancel is not None and cancel():raise InterruptedError('标签测量已取消')
    check();labels=np.asarray(labels);raw=np.asarray(volume);spacing=_spacing(spacing)
    if raw.ndim!=3 or raw.dtype.kind not in 'buif':raise ValueError('volume must be a real numeric ZYX array')
    if labels.shape != raw.shape or labels.dtype.kind not in 'bui':
        raise ValueError("labels must be a nonnegative integer array matching the volume")
    found=set()
    for values in _chunks(labels):
        check();values=np.asarray(values)
        if values.dtype.kind=='i' and np.any(values<0):raise ValueError('label IDs must be nonnegative')
        unique=np.unique(values);found.update(unique[unique>0].tolist())
    ids=np.array(sorted(found),dtype=np.uint64);k=len(ids)
    counts=np.zeros(k,np.int64);finite_counts=np.zeros(k,np.int64);centers=np.zeros((k,3),float)
    sums=np.zeros(k,float);maxima=np.full(k,-np.inf);offset=0;_,ny,nx=labels.shape
    for values,intensities in _chunks(labels,raw):
        check();values=np.asarray(values);intensities=np.asarray(intensities)
        present=np.flatnonzero(values);positions=offset+present;offset+=len(values)
        if not len(present):continue
        local,inverse,n=np.unique(values[present].astype(np.uint64,copy=False),return_inverse=True,return_counts=True)
        index=np.searchsorted(ids,local);m=len(local);counts[index]+=n
        for axis,coordinate in enumerate((positions%nx,(positions//nx)%ny,positions//(nx*ny))):
            centers[index,axis]+=np.bincount(inverse,weights=coordinate,minlength=m)
        samples=intensities[present];finite=np.isfinite(samples);groups=inverse[finite];samples=samples[finite].astype(float,copy=False)
        finite_counts[index]+=np.bincount(groups,minlength=m);sums[index]+=np.bincount(groups,weights=samples,minlength=m)
        peaks=np.full(m,-np.inf);np.maximum.at(peaks,groups,samples);maxima[index]=np.maximum(maxima[index],peaks)
    rows=[];voxel_volume=float(np.prod(spacing))
    for i,identity in enumerate(ids):
        check();p=centers[i]/counts[i]*spacing;n=int(finite_counts[i])
        rows.append(dict(id=int(identity),x=float(p[0]),y=float(p[1]),z=float(p[2]),volume=int(counts[i])*voxel_volume,voxel_count=int(counts[i]),
            mean_intensity=float(sums[i]/n) if n else None,max_intensity=float(maxima[i]) if n else None,sum_intensity=float(sums[i]) if n else None))
    check();dtype=np.uint64 if k and int(ids[-1])>np.iinfo(np.uint32).max else np.uint32
    detached=np.array(labels,dtype=dtype,copy=True);check()
    return dict(labels=detached,rows=rows)


def _peaks(response, eligible, spacing, separation, groups=None):
    """One representative per connected maximum plateau, then physical NMS."""
    maxima = eligible & (response > 0) & (response == ndi.maximum_filter(response, size=3))
    plateaus, count = ndi.label(maxima, structure=_CONNECTIVITY)
    if not count:
        return np.empty((0, 3), dtype=np.intp)
    flat = np.flatnonzero(maxima)
    first = np.full(count + 1, response.size, dtype=np.intp)
    np.minimum.at(first, plateaus.ravel()[flat], flat)
    coords = np.column_stack(np.unravel_index(first[1:], response.shape))
    points = coords[:, ::-1] * spacing
    tree = cKDTree(points)
    order = np.argsort(-response[tuple(coords.T)], kind="stable")
    group_ids = groups[tuple(coords.T)] if groups is not None else np.zeros(len(coords), dtype=int)
    suppressed = np.zeros(len(coords), dtype=bool)
    selected = []
    for i in order:
        if suppressed[i]:
            continue
        selected.append(i)
        neighbors = np.asarray(tree.query_ball_point(points[i], separation), dtype=np.intp)
        close = np.linalg.norm(points[neighbors] - points[i], axis=1) < separation
        suppressed[neighbors[close & (group_ids[neighbors] == group_ids[i])]] = True
    return coords[selected]


def _split_mask(mask, spacing, separation):
    """Label components, optionally splitting with physical EDT peaks/watershed."""
    components, _ = ndi.label(mask, structure=_CONNECTIVITY)
    if not separation or not mask.any():
        return components
    distance = ndi.distance_transform_edt(np.pad(mask, 1), sampling=spacing[::-1])[1:-1, 1:-1, 1:-1]
    coords = _peaks(distance, mask, spacing, separation, groups=components)
    markers = np.zeros(mask.shape, dtype=np.int32)
    markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)
    return watershed(-distance, markers, mask=mask, connectivity=_CONNECTIVITY)


def surface_response(volume, sigma=0, spacing=(1, 1, 1), *, background_sigma=0):
    """Return an owned float64 ZYX response and the original finite-voxel mask.

    Lengths are physical; XYZ spacing is reversed for ZYX Gaussian filtering.
    Nonfinite inputs become zero before filtering but remain invalid. Smoothing
    uses reflect boundaries. A positive background_sigma subtracts a Gaussian
    background from the smoothed response and clips negatives to zero; zero
    disables subtraction. No normalization, downsampling or float32 conversion.
    """
    response, valid = _volume(volume)
    spacing = _spacing(spacing)
    sigma = _number(sigma, "sigma", 0)
    background_sigma = _number(background_sigma, "background_sigma", 0)
    if response.size:
        if sigma:
            ndi.gaussian_filter(response, sigma / spacing[::-1], output=response)
        if background_sigma:
            background = ndi.gaussian_filter(response, background_sigma / spacing[::-1])
            response -= background
            np.maximum(response, 0, out=response)
    return response, valid


def segment_surface(volume, threshold: float, sigma: float = 0, min_voxels: int = 20,
                    spacing=(1, 1, 1), *, background_sigma=0, split_distance=0) -> dict:
    """Strictly threshold surface_response; measure original finite intensities.

    Returns compact uint32 ZYX labels (zero background) and geometric-centroid
    rows with id/x/y/z/volume/voxel_count/mean_intensity/max_intensity/sum_intensity.
    min_voxels is an inclusive voxel-count cutoff, independent of calibration.
    Positive split_distance enables physical EDT/watershed splitting with that
    minimum seed separation within each connected object. Zero disables it.
    """
    spacing = _spacing(spacing)
    threshold = _number(threshold, "threshold")
    min_voxels = _integer(min_voxels, "min_voxels")
    split_distance = _number(split_distance, "split_distance", 0)
    response, valid = surface_response(volume, sigma, spacing, background_sigma=background_sigma)
    labels = _split_mask(valid & (response > threshold), spacing, split_distance)
    # Invalid voxels have label zero, so raw reductions exclude them. Matching
    # the float64 accumulator dtype also avoids slow mixed-dtype indexed maxima.
    return _objects(labels, np.asarray(volume, dtype=np.float64), min_voxels, spacing)


def _spot_model(value):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError('ellipsoid must be a boolean')
    return bool(value)


class SpotPreparation:
    """Owned full-frame response and one threshold's peaks; no result aliasing."""
    def __init__(self,volume,diameter,spacing,diameter_z,background_sigma,*,ellipsoid=False):
        self._ellipsoid=_spot_model(ellipsoid)
        self._source=np.asarray(volume)
        self._data,self._valid=_volume(self._source)
        self._spacing=np.array(_spacing(spacing),copy=True)
        self._diameter=_number(diameter,'diameter',positive=True)
        self._diameter_z=self._diameter if diameter_z is None else _number(diameter_z,'diameter_z',positive=True)
        self._background_sigma=_number(background_sigma,'background_sigma',0)
        self._axis_ratio=1.;self._metric_spacing=self._spacing
        if self._ellipsoid:
            self._axis_ratio=_number(self._diameter_z/self._diameter,'ellipsoid axis ratio',positive=True)
            self._metric_spacing=self._spacing.copy();self._metric_spacing[2]/=self._axis_ratio
            if not np.isfinite(self._metric_spacing).all() or np.any(self._metric_spacing<=0):
                raise ValueError('ellipsoid metric exceeds floating-point range')
            self._metric_spacing.setflags(write=False)
        self._signature=self._layout(self._source)
        values=self._data[self._valid]
        self._empty=not values.size or values.max()==values.min()
        self._smooth=None;self._auto_threshold=None;self._peak_threshold=None;self._coords=None
        if not self._empty:
            sigma=np.array([self._diameter_z,self._diameter,self._diameter])/(2*np.sqrt(3))/self._spacing[::-1]
            self._smooth=ndi.gaussian_filter(self._data,sigma)
            if self._background_sigma:
                self._smooth-=ndi.gaussian_filter(self._data,self._background_sigma/self._spacing[::-1])
                np.maximum(self._smooth,0,out=self._smooth)
            self._smooth.setflags(write=False)
        for value in (self._data,self._valid,self._spacing):value.setflags(write=False)

    @staticmethod
    def _layout(value):return (value.shape,value.dtype.str,value.strides,value.ctypes.data)

    def matches(self,volume,diameter,spacing,*,diameter_z=None,background_sigma=0,ellipsoid=False):
        xy=_number(diameter,'diameter',positive=True);z=xy if diameter_z is None else _number(diameter_z,'diameter_z',positive=True)
        bg=_number(background_sigma,'background_sigma',0)
        return (self._layout(np.asarray(volume))==self._signature and np.array_equal(_spacing(spacing),self._spacing)
            and (xy,z,bg,_spot_model(ellipsoid))==(self._diameter,self._diameter_z,self._background_sigma,self._ellipsoid))

    def fit(self,threshold=None,*,fit_method='nominal',region_threshold=None):
        return _fit_spots(self,threshold,fit_method,region_threshold)

    def _peaks_for(self,threshold):
        if threshold is None:
            if self._auto_threshold is None:
                values=self._data[self._valid];self._auto_threshold=float(values.mean()+values.std())
            threshold=self._auto_threshold
        if self._coords is None or self._peak_threshold!=threshold:
            self._coords=_peaks(self._smooth,self._valid&(self._data>threshold),self._metric_spacing,self._diameter/2)
            self._coords.setflags(write=False);self._peak_threshold=threshold
        return threshold,self._coords


def prepare_spots(volume,diameter=5,spacing=(1,1,1),*,diameter_z=None,background_sigma=0,ellipsoid=False):
    """Prepare one owned response; callers discard/rebuild after in-place writes."""
    return SpotPreparation(volume,diameter,spacing,diameter_z,background_sigma,ellipsoid=ellipsoid)


def _spot_fit_options(threshold,fit_method,region_threshold):
    if fit_method not in ('nominal','volume','border'):raise ValueError(f'unknown spot fit method: {fit_method}')
    if threshold is not None:threshold=_number(threshold,'threshold')
    if region_threshold is not None:region_threshold=_number(region_threshold,'region_threshold')
    return threshold,region_threshold


def detect_spots(volume, diameter: float = 5, threshold: float | None = None,
                 spacing=(1, 1, 1), *, diameter_z=None, background_sigma=0,
                 fit_method='nominal', region_threshold=None,prepared=None,ellipsoid=False) -> dict:
    """Detect physical Gaussian maxima, optionally fitting seeded response regions.

    XY sigma is diameter/(2*sqrt(3)); diameter_z supplies the physical Z diameter
    (None uses XY). All sigmas are divided by axis spacing. background_sigma=0
    disables subtraction; positive values subtract a Gaussian of the RAW data
    from the smoothed response, clamping negatives to zero. quality is response
    at the peak. Centers closer than diameter/2 are suppressed in physical XYZ.
    threshold tests ORIGINAL center intensity; None uses finite raw mean + std.
    Constant images have no spots; a maximum plateau contributes one voxel.

    nominal keeps diameter/2 radii and independent finite raw sphere statistics.
    volume/border watershed finite response > region_threshold (None uses the
    resolved threshold), seeded by eligible peaks inside that mask. Seedless
    components are ignored. volume gives equivalent-volume sphere radii; border
    uses padded physical region EDT at the peak, including exterior background.
    Rows measure raw region intensities, not fitted spheres. volume is sampled
    voxel volume; fitted_sphere_volume is analytic 4*pi*r**3/3 in every mode.
    Returns only points (Nx3 XYZ), radii (N) and aligned rows, never labels.
    Optional prepared response must match the original NumPy view and geometry.
    The default remains stateless; direct in-place pixel writes require rebuilding.

    ellipsoid=True explicitly enables a Z-spheroid model. Z separation/EDT use
    spacing_z/(diameter_z/diameter); output radii remain XY, with detached XYZ
    half-axes in radii_xyz. Nominal intensity uses the clipped original ellipsoid;
    region fits retain raw region statistics and the requested Z/XY aspect ratio.
    New rows expose radius_z/diameter_z/fitted_ellipsoid_volume, not a mislabeled
    fitted_sphere_volume. False preserves the former formulas and result schema,
    including legacy independent Z smoothing. This is not PSF deconvolution.
    """
    threshold,region_threshold=_spot_fit_options(threshold,fit_method,region_threshold)
    if prepared is None:prepared=prepare_spots(volume,diameter,spacing,diameter_z=diameter_z,background_sigma=background_sigma,ellipsoid=ellipsoid)
    elif not isinstance(prepared,SpotPreparation) or not prepared.matches(volume,diameter,spacing,diameter_z=diameter_z,background_sigma=background_sigma,ellipsoid=ellipsoid):raise ValueError('prepared Spots response does not match source view or geometry')
    return prepared.fit(threshold,fit_method=fit_method,region_threshold=region_threshold)


def _fit_spots(prepared,threshold,fit_method,region_threshold):
    threshold,region_threshold=_spot_fit_options(threshold,fit_method,region_threshold)
    data,valid,spacing,diameter=prepared._data,prepared._valid,prepared._spacing,prepared._diameter
    empty = {"points": np.empty((0, 3)), "radii": np.empty(0), "rows": []}
    model=prepared._ellipsoid;ratio=prepared._axis_ratio
    if model:
        from weiview.spots.spot_geometry import measure_ellipsoid, _intensity_statistics, _ellipsoid_volume
        empty['radii_xyz']=np.empty((0,3))
    if prepared._empty:return empty
    radius = diameter / 2
    smooth=prepared._smooth;threshold,coords=prepared._peaks_for(threshold)
    if fit_method != "nominal":
        cutoff = threshold if region_threshold is None else region_threshold
        mask = valid & (smooth > cutoff)
        coords = coords[mask[tuple(coords.T)]]
        if not len(coords):
            return empty
        markers = np.zeros(data.shape, dtype=np.int32)
        markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)
        regions = watershed(-smooth, markers, mask=mask, connectivity=_CONNECTIVITY)
        # One count and bounding-box pass for all seeds. Per-region intensity
        # selection and EDT below operate only on each region's bounding crop.
        counts = np.bincount(regions.ravel(), minlength=len(coords) + 1)
        bounds = ndi.find_objects(regions, max_label=len(coords))
    points = coords[:, ::-1] * spacing
    rows = []
    radii = []
    axes_xyz=[] if model else None
    voxel_volume = float(np.prod(spacing))
    extent = np.ceil(radius / spacing[::-1]).astype(int)
    for i, (coord, point) in enumerate(zip(coords, points), 1):
        if fit_method == "nominal":
            if model:
                measured=measure_ellipsoid(data,spacing,point,[radius,radius,radius*ratio],valid=valid)
            else:
                low = np.maximum(coord - extent, 0)
                high = np.minimum(coord + extent + 1, data.shape)
                slices = tuple(slice(int(lo), int(hi)) for lo, hi in zip(low, high))
                axes = [(np.arange(lo, hi) - center) * step
                        for lo, hi, center, step in zip(low, high, coord, spacing[::-1])]
                z, y, x = axes
                sphere = (z[:, None, None]**2 + y[None, :, None]**2 + x[None, None, :]**2 <= radius**2)
                values = data[slices][sphere & valid[slices]]
                count = int(values.size)
        else:
            slices = bounds[i - 1]
            region = regions[slices] == i
            values = data[slices][region]
            count = int(counts[i])
            if fit_method == "volume":
                radius = float(np.cbrt(3 * count * voxel_volume / (4 * np.pi)))
                if model:radius/=np.cbrt(ratio)
            else:
                distance = ndi.distance_transform_edt(np.pad(region, 1), sampling=prepared._metric_spacing[::-1])
                local_peak = tuple(int(c - s.start + 1) for c, s in zip(coord, slices))
                radius = float(distance[local_peak])
        radii.append(radius)
        if model:
            half=[radius,radius,radius*ratio];axes_xyz.append(half)
            if fit_method!='nominal':
                measured=dict(voxel_count=count,volume=float(count*voxel_volume),
                              fitted_ellipsoid_volume=_ellipsoid_volume(half),**_intensity_statistics(values))
            rows.append(dict(id=i,x=float(point[0]),y=float(point[1]),z=float(point[2]),
                             radius=float(radius),diameter=float(2*radius),radius_z=float(half[2]),diameter_z=float(2*half[2]),
                             quality=float(smooth[tuple(coord)]),**measured))
        else:rows.append(dict(id=i, x=float(point[0]), y=float(point[1]), z=float(point[2]),
                         radius=radius, diameter=2 * radius, voxel_count=count,
                         volume=float(count * voxel_volume),
                         fitted_sphere_volume=float(4 * np.pi * radius**3 / 3),
                         quality=float(smooth[tuple(coord)]),
                         mean_intensity=float(values.mean()), peak_intensity=float(values.max())))
    result={"points": points, "radii": np.asarray(radii), "rows": rows}
    if model:result['radii_xyz']=np.asarray(axes_xyz).reshape(-1,3)
    return result


def segment_cells(volume, threshold, seed_distance: float = 5, min_voxels=20,
                  spacing=(1, 1, 1)) -> dict:
    """Watershed of the negative physical EDT inside the threshold mask.

    Seed separation is physical and enforced only within each connected object.
    The exterior of the image is background for the EDT, including full masks.
    Output/statistics follow segment_surface; min_voxels filters watershed cells.
    """
    data, valid = _volume(volume)
    spacing = _spacing(spacing)
    threshold = _number(threshold, "threshold")
    seed_distance = _number(seed_distance, "seed_distance", positive=True)
    min_voxels = _integer(min_voxels, "min_voxels")
    mask = valid & (data > threshold)
    labels = _split_mask(mask, spacing, seed_distance)
    return _objects(labels, data, min_voxels, spacing)


def trace_filaments(volume, threshold, min_voxels=20, spacing=(1, 1, 1), *, allow_loops=True) -> dict:
    """Lee skeleton of size-filtered components, with a 26-neighbor lattice graph.

    Return physical XYZ points, integer Mx2 undirected edges (each exactly once),
    and component rows including length, node_count, edge_count and raw object
    stats. Length sums physical Euclidean graph edges. Skeletonization is on the
    voxel lattice, not an isotropic resampling or subvoxel curve fit; junction
    diagonals are retained by default. With allow_loops=False each connected
    skeleton keeps its minimum spanning tree weighted by physical edge length.
    Components thinned away have zero nodes/length.
    """
    data = np.asarray(volume)
    if data.ndim != 3 or data.dtype.kind not in "buif":
        raise ValueError("volume must be a real numeric ZYX array")
    spacing = _spacing(spacing)
    threshold = _number(threshold, "threshold")
    min_voxels = _integer(min_voxels, "min_voxels")
    # No filtering is requested here: preserve the raw dtype and avoid full
    # float64 response/measurement copies merely to perform a comparison.
    mask = data > threshold
    if data.dtype.kind == "f":
        mask &= np.isfinite(data)
    components, _ = ndi.label(mask, structure=_CONNECTIVITY)
    result = _objects(components, data, min_voxels, spacing)
    labels, rows = result["labels"], result["rows"]
    skeleton = skeletonize(labels > 0, method="lee") if labels.any() else labels > 0
    coords = np.argwhere(skeleton)
    points = coords[:, ::-1] * spacing
    node_labels = labels[tuple(coords.T)]
    # argwhere/flatnonzero share lexicographic ZYX order. Look up only actual
    # skeleton nodes instead of allocating an intp index for every voxel.
    flat = np.flatnonzero(skeleton)
    chunks = []
    for offset in product((-1, 0, 1), repeat=3):
        if offset <= (0, 0, 0):
            continue
        neighbors = coords + offset
        inside = np.all((neighbors >= 0) & (neighbors < labels.shape), axis=1)
        source = np.flatnonzero(inside)
        candidate = flat[source] + offset[0]*labels.shape[1]*labels.shape[2] + offset[1]*labels.shape[2] + offset[2]
        target = np.searchsorted(flat, candidate)
        present = target < len(flat)
        present[present] &= flat[target[present]] == candidate[present]
        chunks.append(np.column_stack((source[present], target[present])))
    edges = np.concatenate(chunks, axis=0) if chunks else np.empty((0, 2), dtype=np.intp)
    lengths = np.linalg.norm(points[edges[:, 1]] - points[edges[:, 0]], axis=1)
    if not isinstance(allow_loops, (bool, np.bool_)):
        raise ValueError("allow_loops must be boolean")
    if not allow_loops and len(edges):
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import minimum_spanning_tree

        # 只存每条无向边一次。用稀疏输入保留单位很小的标定长度。
        graph = csr_matrix((lengths, (edges[:, 0], edges[:, 1])), shape=(len(points), len(points)))
        tree = minimum_spanning_tree(graph).tocoo()
        edges = np.column_stack((tree.row, tree.col)).astype(np.intp, copy=False)
        lengths = tree.data
    edge_labels = node_labels[edges[:, 0]]
    total_lengths = np.bincount(edge_labels, weights=lengths, minlength=len(rows) + 1)
    node_counts = np.bincount(node_labels, minlength=len(rows) + 1)
    edge_counts = np.bincount(edge_labels, minlength=len(rows) + 1)
    for row in rows:
        i = row["id"]
        row.update(length=float(total_lengths[i]), node_count=int(node_counts[i]),
                   edge_count=int(edge_counts[i]))
    return {"points": points, "edges": edges, "rows": rows}


def colocalization(a, b, threshold_a, threshold_b) -> dict:
    """Pearson on ALL finite pairs and thresholded Manders coefficients.

    On finite pairs define SA=(A>threshold_a), SB=(B>threshold_b), A+=max(A,0)
    and B+=max(B,0). tM1 = sum(A+ * SA * SB)/sum(A+ * SA); tM2 swaps A/B.
    Negative background contributes zero intensity to Manders sums; thresholds
    and selected counts use original intensities. Zero denominator -> None.
    Pearson is None for fewer than two pairs or either constant channel.
    Counts are over the joint finite domain; thresholds do not mask Pearson.
    """
    a, valid_a = _volume(a)
    b, valid_b = _volume(b)
    if a.shape != b.shape:
        raise ValueError("colocalization requires equal ZYX shapes")
    threshold_a = _number(threshold_a, "threshold_a")
    threshold_b = _number(threshold_b, "threshold_b")
    valid = valid_a & valid_b
    a, b = a[valid], b[valid]
    sa, sb = a > threshold_a, b > threshold_b
    pearson = None
    if a.size >= 2 and np.ptp(a) > 0 and np.ptp(b) > 0:
        # Scaling before centering avoids squared-intensity overflow.
        ac, bc = a / np.max(np.abs(a)), b / np.max(np.abs(b))
        ac, bc = ac - ac.mean(), bc - bc.mean()
        pearson = float(np.clip(np.dot(ac / np.linalg.norm(ac), bc / np.linalg.norm(bc)), -1, 1))
    wa, wb = np.maximum(a, 0), np.maximum(b, 0)
    if wa.size:
        wa = wa / max(float(wa.max()), np.finfo(float).tiny)
        wb = wb / max(float(wb.max()), np.finfo(float).tiny)
    denominator_a, denominator_b = wa[sa].sum(), wb[sb].sum()
    overlap = sa & sb
    return dict(pearson=pearson,
                manders_m1=float(wa[overlap].sum() / denominator_a) if denominator_a else None,
                manders_m2=float(wb[overlap].sum() / denominator_b) if denominator_b else None,
                total_voxels=int(valid.size), valid_voxels=int(a.size),
                selected_a=int(sa.sum()), selected_b=int(sb.sum()), selected_both=int(overlap.sum()))


def preprocess(volume, method, sigma=1, iterations=10) -> np.ndarray:
    """Return a fresh float64 array with nonfinite input samples replaced by zero.

    This API has no spacing: sigma is in VOXELS. gaussian uses a reflect-boundary
    Gaussian; median uses radius ceil(sigma); background subtracts that Gaussian
    and clips negatives. normalize maps the finite input min/max to [0,1], with
    constants/invalid samples mapped to zero. deconvolution is Richardson-Lucy
    with an implicit normalized Gaussian PSF and reflect boundaries; negative
    observations are clipped to zero, intensities are not clipped to [0,1].
    sigma=0 is identity filtering (background becomes zero); zero RL iterations
    returns the nonnegative observation. Arrays of any empty ZYX shape are valid.
    """
    from weiview.preprocessing.image_process_core import process_volume

    sigma = _number(sigma, "sigma", 0)
    # Keep legacy bool-as-0/1 semantics without rounding integer counts first.
    if isinstance(iterations, (bool, np.bool_)):iterations = int(iterations)
    elif isinstance(iterations, str):
        from fractions import Fraction
        iterations = Fraction(iterations)
    return process_volume(volume, dict(method=method, sigma_xyz=[sigma] * 3,
                                       iterations=iterations))['data']


def link_tracks(frames: list[np.ndarray], max_distance: float) -> list[dict]:
    """Link consecutive frames of physical XYZ points, without gap closing.

    Hungarian assignment maximizes the number of valid pairs, then minimizes
    their total Euclidean distance. Invalid pairs cannot displace valid matches.
    IDs start at 1; births have step_distance=0. Nonfinite point rows are omitted;
    empty frames end all active tracks. Each row retains its actual frame index
    and original point_index. Coordinates must already share physical units.
    """
    max_distance = _number(max_distance, "max_distance", 0)
    rows = []
    previous = np.empty((0, 3))
    previous_ids = np.empty(0, dtype=int)
    next_id = 1
    for frame, values in enumerate(frames):
        points = np.asarray(values, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("each frame must be an Nx3 XYZ array")
        indices = np.flatnonzero(np.isfinite(points).all(axis=1))
        points = points[indices]
        ids = np.zeros(len(points), dtype=int)
        steps = np.zeros(len(points))
        if len(previous) and len(points):
            # Put the smaller frame on the row axis so dummy columns do not
            # require a P-by-P allocation when many tracks disappear at once.
            transposed = len(previous) > len(points)
            distances = cdist(points, previous) if transposed else cdist(previous, points)
            valid = distances <= max_distance
            small, large = distances.shape
            # One dummy per row allows any unmatched subset.
            # Each valid cost <=1; the dummy penalty makes cardinality primary.
            penalty = small + 1.
            costs = np.full((small, large + small), penalty)
            costs[:, :large] = np.where(valid, distances / (max_distance or 1), 2 * penalty)
            left, right = linear_sum_assignment(costs)
            real = right < large
            left, right = left[real], right[real]
            source, target = (right, left) if transposed else (left, right)
            ids[target] = previous_ids[source]
            steps[target] = distances[left, right]
        for j, (point, index) in enumerate(zip(points, indices)):
            if not ids[j]:
                ids[j] = next_id
                next_id += 1
            rows.append(dict(track_id=int(ids[j]), frame=frame, point_index=int(index),
                             x=float(point[0]), y=float(point[1]), z=float(point[2]),
                             step_distance=float(steps[j])))
        previous, previous_ids = points, ids
    return rows
