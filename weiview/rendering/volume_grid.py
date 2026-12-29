"""Memory-bounded display grids for ordinary (unpaired) intensity channels."""
from math import ceil, prod

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk

_NATIVE = tuple(map(np.dtype, ('uint8', 'uint16', 'int16', 'float32')))


def texture_dtype(volumes):
    dtype = np.result_type(*(volume.dtype for volume in volumes))
    return dtype if dtype in _NATIVE else np.dtype('float32')


def _strides(shape, limit):
    """Keep both faces of thin axes and prefer the original Z samples."""
    if prod(shape) <= limit:
        return (1, 1, 1)
    z, y, x = shape
    limit = max(limit, prod(min(2, n) for n in shape))
    step = max(2, ceil((prod(shape) / limit) ** (1. / 3.)))
    while True:
        sy, sx = min(step, max(1, y - 1)), min(step, max(1, x - 1))
        planes = limit // (ceil(y / sy) * ceil(x / sx))
        if planes >= min(z, 2) and ceil(z / planes) <= step:
            return ceil(z / planes), sy, sx
        step += 1


def _reduce_volume(source, out, strides, peak):
    """Visit all raw voxels, including odd trailing slices, with plane-sized scratch."""
    z, y, x = source.shape
    sz, sy, sx = strides
    rows = np.arange(0, y, sy)
    cols = np.arange(0, x, sx)
    pairs = sx == sy == 2 and x % 2 == y % 2 == 0
    if not peak:
        counts = 4 if pairs else np.diff(np.append(rows, y))[:, None] * np.diff(np.append(cols, x))
    op = np.maximum if peak else np.add

    def reduce_xy(plane):
        if pairs:
            merged = op(plane[::2], plane[1::2])
            return op(merged[:, ::2], merged[:, 1::2])
        if sx > 1:
            plane = op.reduceat(plane, cols, axis=1)
        if sy > 1:
            plane = op.reduceat(plane, rows, axis=0)
        return plane

    for i, first in enumerate(range(0, z, sz)):
        slab = source[first:first + sz]
        valid = np.isfinite(slab) if source.dtype.kind == 'f' else None
        missing = valid is not None and not valid.all()
        if missing:
            slab = np.where(valid, slab, -np.inf if peak else 0.)
        if peak:
            plane = slab[0] if len(slab) == 1 else np.max(slab, axis=0)
            plane = reduce_xy(plane)
        else:
            plane = reduce_xy(np.sum(slab, axis=0, dtype=np.float64))
            if missing:
                total = reduce_xy(valid.sum(axis=0))
                np.divide(plane, total, where=total > 0, out=plane)
                plane[total == 0] = np.nan
            else:
                plane /= counts * len(slab)
            if out.dtype.kind in 'iu':
                np.rint(plane, out=plane)
        out[i] = plane


class VolumeGrid:
    """Keep a stable VTK image while switching reductions or inspecting a local crop."""

    def __init__(self, volumes, spacing, max_voxels):
        self.volumes = tuple(volumes)
        self.full = tuple((0, n - 1) for n in volumes[0].shape[::-1])
        self.spacing = spacing
        self.limit = max(1, max_voxels // len(volumes))
        self.dtype = texture_dtype(volumes)
        self.image = vtk.vtkImageData()
        self._overview = {}
        self._key = None

    def _array(self, bounds, strides, peak):
        region = tuple(slice(lo, hi + 1) for lo, hi in reversed(bounds))
        sources = [volume[region] for volume in self.volumes]
        if max(strides) == 1:
            owner = (np.ascontiguousarray(sources[0], dtype=self.dtype) if len(sources) == 1 else
                     np.ascontiguousarray(np.stack(sources, axis=-1, dtype=self.dtype, casting='unsafe')))
        else:
            shape = tuple(ceil(n / stride) for n, stride in zip(sources[0].shape, strides))
            dtype = self.dtype
            if not peak and prod(shape) * 4 <= self.limit * dtype.itemsize:
                dtype = np.dtype('float32')
            owner = np.empty((*shape, len(sources)), dtype=dtype)
            for i, source in enumerate(sources):
                _reduce_volume(source, owner[..., i], strides, peak)
            if len(sources) == 1:
                owner = owner[..., 0]
        if owner.dtype.kind == 'f' and not np.isfinite(owner).all():
            # Never amplify an invalid sample into a bright point. A native
            # single-channel buffer may be a read-only view of the source.
            if max(strides) == 1 and len(sources) == 1:
                owner = owner.copy()
            for c in range(len(sources)):
                channel = owner if len(sources) == 1 else owner[..., c]
                valid = np.isfinite(channel)
                channel[~valid] = np.min(channel, where=valid, initial=0.)
        return owner

    def select(self, mode, crop=None):
        bounds = self.full
        if crop is not None:
            from weiview.scene.roi_box_core import indices_from_world
            bounds = indices_from_world(crop, self.volumes[0].shape, self.spacing)
        shape = tuple(hi - lo + 1 for lo, hi in reversed(bounds))
        # Thin ROIs use two display samples across the selected voxel so VTK
        # can intersect a ray with that slab. Include this in the texture cap.
        budget_shape = tuple(max(2, n) for n in shape) if bounds != self.full else shape
        strides = _strides(budget_shape, self.limit)
        peak = mode == 'mip' and max(strides) > 1
        key = (bounds, peak)
        if key == self._key:
            return False
        owner = self._overview.get(peak) if bounds == self.full else None
        if owner is None:
            owner = self._array(bounds, strides, peak)
            if bounds == self.full:
                self._overview[peak] = owner
        pitch = tuple(float(s) * stride for s, stride in zip(self.spacing, reversed(strides)))
        origin = [((a + b) * raw - (count - 1) * s) / 2
                  for (a, b), raw, count, s in zip(bounds, self.spacing, owner.shape[2::-1], pitch)]
        if bounds != self.full:
            for axis, count in enumerate(owner.shape[:3]):
                if count == 1:
                    owner = np.repeat(owner, 2, axis=axis)
                    origin[2 - axis] -= pitch[2 - axis] / 2
        self.image.GetPointData().Initialize()
        self.image.SetDimensions(*owner.shape[2::-1])
        self.image.SetSpacing(*pitch)
        self.image.SetOrigin(*origin)
        components = len(self.volumes)
        array = numpy_to_vtk(owner.reshape(-1, components) if components > 1 else owner.ravel(), deep=False)
        array.SetName('intensity')
        self.image.GetPointData().SetScalars(array)
        self.image.Modified()
        self.owner, self._key = owner, key
        self.strides = strides[::-1]
        self.cropped = bounds != self.full
        return True
