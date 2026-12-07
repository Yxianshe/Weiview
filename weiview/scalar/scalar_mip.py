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


def pack_mip_voxels(intensity, rgba):
    """Pack RGBA bytes and the two words of an intensity key into RGBA16."""
    voxels = np.empty(rgba.shape, dtype=np.uint16)
    direct = intensity.dtype.itemsize <= 2 or intensity.dtype == np.float32
    for source, color, target in zip(intensity, rgba, voxels):
        target[..., 0] = color[..., 0] | (color[..., 3].astype(np.uint16) << 8)
        target[..., 1] = color[..., 1] | (color[..., 2].astype(np.uint16) << 8)
        if direct:
            # Visible intensity is positive. IEEE float32 bit order then
            # matches numeric order, including values that share display Alpha.
            key = np.asarray(source, dtype=np.float32).view(np.uint32)
            target[..., 2] = key >> 16
            target[..., 3] = key & 65535
    if not direct:
        # Rank in the original dtype before uploading. Adjacent float64 or
        # large integer intensities can collapse if converted to float32 first.
        visible = rgba[..., 3] > 0
        _, rank = np.unique(intensity[visible], return_inverse=True)
        voxels[..., 2:] = 0
        voxels[..., 2][visible] = rank >> 16
        voxels[..., 3][visible] = rank & 65535
    return voxels


def mip_volume_input(result):
    if 'mip_voxels' not in result:
        from weiview.scalar.lifetime_display import map_volume_rgba

        intensity,lifetime=result['mip_source']
        config=result['config']
        first,last=config['z_range']
        step=result['mip_step_xy']
        grid=intensity[first:last,::step,::step]
        rgba=result['rgba'] if step==result['step_xy'] else map_volume_rgba(
            intensity,lifetime,config,result['source_spacing'][2],step,result['exclusion'])
        result['mip_voxels']=pack_mip_voxels(grid,rgba)
    return result['mip_voxels']


# Keep VTK's ray setup, clipping and cropping. Select by the raw intensity key,
# then soften only display opacity across the grid when voxels are magnified.
MIP_SHADER = {
    '//VTK::Shading::Dec': '''
        uvec4 wvPeakVoxel;
        float wvCloseup;
        float wvFilteredOpacity;
        int wvDepthAxis;

        float wvOpacityAt(ivec3 index, ivec3 dims)
        {
          uint packedRA = uint(round(texelFetch(in_volume[0], clamp(index, ivec3(0), dims - 1), 0).r * 65535.0));
          return float(packedRA >> 8u) / 255.0;
        }

        float wvFilterOpacity(vec3 point, ivec3 voxel, ivec3 dims)
        {
          ivec3 base = ivec3(floor(point));
          vec3 fraction = fract(point);
          base[wvDepthAxis] = voxel[wvDepthAxis];
          int u = wvDepthAxis == 0 ? 1 : 0;
          int v = wvDepthAxis == 2 ? 1 : 2;
          ivec3 du = ivec3(0), dv = ivec3(0);
          du[u] = 1;
          dv[v] = 1;
          float a = mix(wvOpacityAt(base, dims), wvOpacityAt(base + du, dims), fraction[u]);
          float b = mix(wvOpacityAt(base + dv, dims), wvOpacityAt(base + du + dv, dims), fraction[u]);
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
        if (!g_skip)
        {
          ivec3 dims = textureSize(in_volume[0], 0);
          ivec3 ijk = clamp(ivec3(g_dataPos * vec3(dims)), ivec3(0), dims - 1);
          uvec4 voxel = uvec4(round(texelFetch(in_volume[0], ijk, 0) * 65535.0));
          bool stronger = voxel.z > wvPeakVoxel.z ||
            (voxel.z == wvPeakVoxel.z && voxel.w > wvPeakVoxel.w);
          if (voxel.x >= 256u && (wvPeakVoxel.x < 256u || stronger))
            wvPeakVoxel = voxel;
          // Project the filtered display weight along the ray separately.
          // Filtering around only the winner dims isolated peaks at their winning depth.
          if (wvCloseup > 0.0 && wvFilteredOpacity < 1.0)
            wvFilteredOpacity = max(wvFilteredOpacity,
              wvFilterOpacity(g_dataPos * vec3(dims) - 0.5, ijk, dims));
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
