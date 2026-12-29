"""GPU MIP input with independent intensity ordering and voxel display color."""
from math import ceil, sqrt

import numpy as np

MIP_TEXTURE_VOXELS = 64 * 1024**2  # RGBA16 uses 512 MiB at the limit.


def mip_xy_step(shape):
    depth, height, width = shape
    limit = max(depth, MIP_TEXTURE_VOXELS)
    step = max(1, ceil(sqrt(depth * height * width / limit)))
    while depth * ceil(height / step) * ceil(width / step) > limit:
        step += 1
    return step


def _block_peaks(signal, values, valid, step):
    """Pick one valid pair per XY block. Ties keep the first in Y/X order."""
    h, w = signal.shape
    ny, nx = ceil(h / step), ceil(w / step)
    # Valid intensities are strictly positive. Fill empty blocks and partial
    # edges with zero, comparing in the *source* dtype before any display LUT.
    sy, sx = min(step, h), min(step, w)
    scores = np.zeros((ny * sy, nx * sx), dtype=signal.dtype)
    np.copyto(scores[:h, :w], signal, where=valid)
    blocks = scores.reshape(ny, sy, nx, sx).transpose(0, 2, 1, 3).reshape(ny, nx, -1)
    offsets = blocks.argmax(axis=2)
    y = np.arange(ny)[:, None] * sy + offsets // sx
    x = np.arange(nx) * sx + offsets % sx
    return scores[y, x], values[y, x]


def _pack_plane(target, color, key):
    target[..., 0] = color[..., 0] | (color[..., 3].astype(np.uint16) << 8)
    target[..., 1] = color[..., 1] | (color[..., 2].astype(np.uint16) << 8)
    if key is not None:
        # Positive float32 bit order preserves numeric order even at saturation.
        words = np.asarray(key, dtype=np.float32).view(np.uint32)
        target[..., 2] = words >> 16
        target[..., 3] = words & 65535


def _rank_keys(voxels, signal):
    # Larger integers and float64 may have distinct intensities separated by
    # less than one float32 ULP. Use *global* ranks so Z planes are comparable.
    # Map one plane at a time to avoid a full-volume int64 inverse array.
    levels = np.unique(signal[voxels[..., 0] >= 256])
    for target, plane in zip(voxels, signal):
        rank = np.searchsorted(levels, plane)
        target[..., 2] = rank >> 16
        target[..., 3] = rank & 65535


def _mip_texture(result, bounds, step):
    """Stream Z planes, retaining raw peak keys and their same-voxel colors."""
    from weiview.scalar.lifetime_display import _valid, map_display_samples

    signal, values = result['mip_source']
    config = result['config']
    (x0, x1), (y0, y1), (first, last) = bounds
    region = (slice(y0, y1 + 1), slice(x0, x1 + 1))
    shape = last - first + 1, ceil((y1 - y0 + 1) / step), ceil((x1 - x0 + 1) / step)
    voxels = np.empty((*shape, 4), dtype=np.uint16)
    direct = signal.dtype.itemsize <= 2 or signal.dtype == np.float32
    if not direct:
        ranks = np.empty(shape, dtype=signal.dtype) if step > 1 else signal[(slice(first, last + 1), *region)]
    reuse = step == result['step_xy'] == 1
    exclusion = result['exclusion']
    for i, target in enumerate(voxels):
        z = first + i
        source = signal[z][region]
        tau = values[z][region]
        if reuse:
            rgba = result['rgba'][z - config['z_range'][0]][region]
        else:
            if step > 1:
                valid = _valid(source, tau, config['threshold'], config['positive_only'])
                if exclusion is not None:
                    exclusion.exclude(valid, z, region)
                source, tau = _block_peaks(source, tau, valid, step)
                if not direct:
                    ranks[i] = source
            rgba = map_display_samples(source, tau, config, z * result['source_spacing'][2])
            if step == 1 and exclusion is not None:
                exclusion.exclude(rgba, z, region)
        _pack_plane(target, rgba, source if direct else None)
    if not direct:
        _rank_keys(voxels, ranks)
    return voxels


def mip_bounds(result):
    _, h, w = result['mip_source'][0].shape
    first, stop = result['config']['z_range']
    return (0, w - 1), (0, h - 1), (first, stop - 1)


def mip_volume_input(result):
    if 'mip_voxels' not in result:
        result['mip_voxels'] = _mip_texture(result, mip_bounds(result), result['mip_step_xy'])
    return result['mip_voxels']


def mip_roi(result, planes):
    """A reduced full scene can switch to a finer texture inside a committed ROI."""
    from weiview.scene.roi_box_core import indices_from_world

    shape = result['mip_source'][0].shape
    full = mip_bounds(result)
    roi = indices_from_world(planes, shape, result['source_spacing'])
    bounds = tuple((max(a, lo), min(b, hi)) for (a, b), (lo, hi) in zip(roi, full))
    # Let VTK clip away a disjoint Z slab as usual.
    if bounds == full or any(lo > hi for lo, hi in bounds):
        return None
    return bounds


def mip_grid(result, roi=None):
    """Return the display texture and its physical frame, keeping the original Z pitch."""
    if roi is None:
        bounds = mip_bounds(result)
        step = result['mip_step_xy']
        pixels = mip_volume_input(result)
    else:
        bounds = roi
        step = mip_xy_step(tuple(hi - lo + 1 for lo, hi in reversed(bounds)))
        if step == 1:
            # VTK ends rays at the centers of the outermost samples. Include
            # one neighbor for ray coverage, never as a candidate peak.
            halo = tuple((max(a, lo - 1), min(b, hi + 1))
                         for (a, b), (lo, hi) in zip(mip_bounds(result), roi))
            if mip_xy_step(tuple(hi - lo + 1 for lo, hi in reversed(halo))) == 1:
                bounds = halo
        pixels = _mip_texture(result, bounds, step)
    x, y, z = result['source_spacing']
    spacing = (x * step, y * step, z)
    # Center each reduced grid in its original field of view. Never move the
    # source labels, ROI coordinates or the frame when switching resolutions.
    origin = [((lo + hi) * pitch - (count - 1) * stride) / 2
              for (lo, hi), pitch, count, stride in zip(bounds, (x, y, z), pixels.shape[2::-1], spacing)]
    if roi is not None:
        # A single plane has no ray length. Give a thin cut its physical voxel
        # thickness for display, leaving the source and projection untouched.
        for axis, count in enumerate(pixels.shape[:3]):
            if count == 1:
                pixels = np.repeat(pixels, 2, axis=axis)
                origin[2 - axis] -= spacing[2 - axis] / 2
    return pixels, spacing, tuple(origin), step


# Keep VTK's ray setup, clipping and cropping. Select by the raw intensity key,
# then soften only display opacity across the grid when voxels are magnified.
MIP_SHADER = {
    '//VTK::Shading::Dec': '''
        uvec4 wvPeakVoxel;
        float wvCloseup;
        float wvFilteredOpacity;
        int wvDepthAxis;

        float wvOpacityAt(ivec3 index)
        {
          ivec3 inside = clamp(index, ivec3(wvCropLow), ivec3(wvCropHigh));
          uint packedRA = uint(round(texelFetch(in_volume[0], inside, 0).r * 65535.0));
          return float(packedRA >> 8u) / 255.0;
        }

        float wvFilterOpacity(vec3 point, ivec3 voxel)
        {
          ivec3 base = ivec3(floor(point));
          vec3 fraction = fract(point);
          base[wvDepthAxis] = voxel[wvDepthAxis];
          int u = wvDepthAxis == 0 ? 1 : 0;
          int v = wvDepthAxis == 2 ? 1 : 2;
          ivec3 du = ivec3(0), dv = ivec3(0);
          du[u] = 1;
          dv[v] = 1;
          float a = mix(wvOpacityAt(base), wvOpacityAt(base + du), fraction[u]);
          float b = mix(wvOpacityAt(base + dv), wvOpacityAt(base + du + dv), fraction[u]);
          return mix(a, b, fraction[v]);
        }
    ''',
    '//VTK::Shading::Init': '''
        wvPeakVoxel = uvec4(0u);
        wvFilteredOpacity = 0.0;
        vec3 dimensions = vec3(textureSize(in_volume[0], 0));
        vec3 grid = g_dataPos * dimensions;
        float voxelPerPixel = max(length(dFdx(grid)), length(dFdy(grid)));
        wvCloseup = 1.0 - smoothstep(0.65, 1.0, voxelPerPixel);
        vec3 axes = abs(g_dirStep * dimensions);
        wvDepthAxis = axes.x >= max(axes.y, axes.z) ? 0 : (axes.y >= axes.z ? 1 : 2);
    ''',
    '//VTK::Shading::Impl': '''
        ivec3 dims = textureSize(in_volume[0], 0);
        ivec3 ijk = clamp(ivec3(g_dataPos * vec3(dims)), ivec3(0), dims - 1);
        if (!g_skip && all(greaterThanEqual(ijk, ivec3(wvCropLow))) && all(lessThanEqual(ijk, ivec3(wvCropHigh))))
        {
          uvec4 voxel = uvec4(round(texelFetch(in_volume[0], ijk, 0) * 65535.0));
          bool stronger = voxel.z > wvPeakVoxel.z ||
            (voxel.z == wvPeakVoxel.z && voxel.w > wvPeakVoxel.w);
          if (voxel.x >= 256u && (wvPeakVoxel.x < 256u || stronger))
            wvPeakVoxel = voxel;
          // Project the filtered display weight along the ray separately.
          // Filtering around only the winner dims isolated peaks at their winning depth.
          if (wvCloseup > 0.0 && wvFilteredOpacity < 1.0)
            wvFilteredOpacity = max(wvFilteredOpacity,
              wvFilterOpacity(g_dataPos * vec3(dims) - 0.5, ijk));
        }
    ''',
    '//VTK::Shading::Exit': '''
        uint ra = uint(wvPeakVoxel.x);
        uint gb = uint(wvPeakVoxel.y);
        vec3 rgb = vec3(ra & 255u, gb & 255u, gb >> 8u) / 255.0;
        float opacity = float(ra >> 8u) / 255.0;
        if (opacity > 0.0)
          opacity = mix(opacity, wvFilteredOpacity, wvCloseup);
        g_fragColor = vec4(rgb * opacity, opacity);
    ''',
}
