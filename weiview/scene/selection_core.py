"""纯 NumPy 三维选择几何；输入坐标为物理坐标，输出索引为输入行号。"""

from numbers import Integral

import numpy as np

__all__ = ["ray_sphere_hits", "ray_ellipsoid_hits", "project_points", "circle_indices", "combine_ids"]


def _coordinates(values, width, name, *, finite=False):
    array = np.asarray(values, dtype=np.float64)
    if array.shape == (0,):
        array = array.reshape(0, width)
    if array.ndim != 2 or array.shape[1] != width:
        raise ValueError(f"{name} 必须是 N×{width} 数组")
    if finite and not np.isfinite(array).all():
        raise ValueError(f"{name} 必须全部有限")
    return array


def _vector(values, width, name):
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (width,) or not np.isfinite(array).all():
        raise ValueError(f"{name} 必须是 {width} 个有限数值")
    return array


def ray_sphere_hits(points, radii, origin, direction, *, near=0., far=np.inf):
    """返回每球在 [near, far] 内最近的真实球面交点，距离为物理长度。

    方向内部单位化；球内相机或入口被裁剪时取出口，绝不生成裁剪平面。
    同距离保留输入顺序。radii 可为非负标量或 (N,) 数组。
    求交 O(N)，命中排序 O(H log H)，空间 O(N)，不修改任何输入。
    """
    points = _coordinates(points, 3, "points", finite=True)
    origin = _vector(origin, 3, "origin")
    direction = _vector(direction, 3, "direction")
    direction_scale = np.max(np.abs(direction))
    if direction_scale == 0:
        raise ValueError("direction 不能为零向量")
    scaled_direction = direction / direction_scale
    direction_length = np.hypot.reduce(scaled_direction)
    unit_direction = scaled_direction / direction_length
    radii = np.asarray(radii, dtype=np.float64)
    if radii.ndim == 0:
        radii = np.broadcast_to(radii, (len(points),))
    if radii.shape != (len(points),) or not np.isfinite(radii).all() or np.any(radii < 0):
        raise ValueError("radii 必须为非负有限标量或 (N,) 数组")
    near, far = float(near), float(far)
    if not np.isfinite(near) or near < 0 or np.isnan(far) or far < near:
        raise ValueError("裁剪区间需要 0 ≤ near ≤ far，near 有限")

    with np.errstate(over="ignore", invalid="ignore"):
        relative = points - origin
        # 叉积避免 |c|² - (c·d)² 在远处小球上发生大数消减。
        # 先对方向按最大分量缩放，可保留 (1,1,0) 等射线的精确共线消减。
        cross = np.cross(relative, scaled_direction) / direction_length
        perpendicular = np.hypot.reduce(cross, axis=1)
        along = np.einsum("ij,j->i", relative, unit_direction)

    rows = np.flatnonzero(perpendicular <= radii)
    radius = radii[rows]
    perpendicular = perpendicular[rows]
    fraction = np.zeros(len(rows), dtype=np.float64)
    np.divide(perpendicular, radius, out=fraction, where=radius > 0)
    gap = np.zeros(len(rows), dtype=np.float64)
    np.divide(radius - perpendicular, radius, out=gap, where=radius > 0)
    # 不先平方半径：1e±200 的几何仍有可表示的弦长。
    half_chord = radius * (np.sqrt(gap) * np.sqrt(1 + fraction))
    with np.errstate(over="ignore", invalid="ignore"):
        entry = along[rows] - half_chord
        exit_ = along[rows] + half_chord
    # 一根远小于另一根时，以两根之积 / 大根恢复小根，避免相近大数相减。
    close = np.minimum(np.abs(entry), np.abs(exit_)) < 1e-6 * np.maximum(np.abs(along[rows]), half_chord)
    if np.any(close):
        local = relative[rows[close]]
        scale = np.maximum(np.max(np.abs(local), axis=1), radius[close])
        local = local / scale[:, None]
        scaled_radius = radius[close] / scale
        dominant = np.argmax(np.abs(local), axis=1)
        local_rows = np.arange(len(local))
        largest = np.abs(local[local_rows, dominant])
        terms = local * local
        # |c|²-r²：将最大坐标对应项因式分解，保留其余小分量的平方。
        terms[local_rows, dominant] = (largest - scaled_radius) * (largest + scaled_radius)
        along_scaled = along[rows[close]] / scale
        chord_scaled = half_chord[close] / scale
        forward = along_scaled >= 0
        large_root = along_scaled + np.where(forward, chord_scaled, -chord_scaled)
        small_root = (terms.sum(axis=1) / large_root) * scale
        entry[close] = np.where(forward, small_root, entry[close])
        exit_[close] = np.where(forward, exit_[close], small_root)
    distance = np.where(entry >= near, entry, exit_)
    valid = np.isfinite(distance) & (distance >= near) & (distance <= far)
    rows, distance = rows[valid], distance[valid]
    order = np.argsort(distance, kind="stable")
    return rows[order], distance[order]


def _extended_ellipsoid_hits(points, axes, origin, direction, near, far):
    """Rare axis ratios outside float64's normal precision range.

    Keep the ordinary batch path vectorized. Decimal is used only for these
    extreme rows, with enough precision for the squared full float64 range
    (relative-coordinate / smallest-subnormal axis spans <1300 decimal places).
    """
    from decimal import Decimal, localcontext
    rows, distances = [], []
    with localcontext() as context:
        context.prec = 1400
        convert = lambda values: [Decimal.from_float(float(v)) for v in values]
        source, ray = convert(origin), convert(direction)
        length = sum(v*v for v in ray).sqrt()
        for i, (center, half) in enumerate(zip(points, axes)):
            center, half = convert(center), convert(half)
            offset = [(o-c)/a for o, c, a in zip(source, center, half)]
            vector = [d/a for d, a in zip(ray, half)]
            a = sum(v*v for v in vector)
            b = 2*sum(o*d for o, d in zip(offset, vector))
            c = sum(o*o for o in offset)-1
            discriminant = b*b-4*a*c
            if discriminant < 0:
                continue
            root = discriminant.sqrt()
            q = -(b+(root if b >= 0 else -root))/2
            roots = [Decimal(0)] if not q else sorted((q/a, c/q))
            for parameter in roots:
                # The public distance and clipping interval use float64.
                # Round once before comparison, so a Decimal sqrt's last
                # digit cannot exclude an exact representable endpoint.
                physical = float(parameter*length)
                if np.isfinite(physical) and near <= physical <= far:
                    rows.append(i); distances.append(physical)
                    break
    return np.asarray(rows, dtype=np.intp), np.asarray(distances, dtype=float)


def ray_ellipsoid_hits(points, axes, origin, direction, *, near=0., far=np.inf):
    """Axis-aligned XYZ half-axes; nearest real surface in physical ray length.

    Positive axes or all-zero legacy points are accepted. One shared ray is
    intersected in O(N), with a stable O(H log H) hit sort; inputs stay borrowed.
    Spherical rows use the existing robust sphere path unchanged.
    """
    points = _coordinates(points, 3, "points", finite=True)
    origin = _vector(origin, 3, "origin")
    direction = _vector(direction, 3, "direction")
    maximum = np.max(np.abs(direction))
    if maximum == 0:
        raise ValueError("direction 不能为零向量")
    scaled_direction = direction / maximum
    direction_length = np.hypot.reduce(scaled_direction)
    axes = np.asarray(axes, dtype=np.float64)
    if axes.shape == (3,):
        axes = np.broadcast_to(axes, points.shape)
    if (axes.shape != points.shape or not np.isfinite(axes).all()
            or not np.all(np.all(axes > 0, axis=1) | np.all(axes == 0, axis=1))):
        raise ValueError("axes 需要正有限 N×3 半轴或全零点")
    near, far = float(near), float(far)
    if not np.isfinite(near) or near < 0 or np.isnan(far) or far < near:
        raise ValueError("裁剪区间需要 0 ≤ near ≤ far，near 有限")
    sphere = (axes[:, 0] == axes[:, 1]) & (axes[:, 0] == axes[:, 2])
    sphere_rows = np.flatnonzero(sphere)
    hits, distances = ray_sphere_hits(points[sphere], axes[sphere, 0], origin, direction, near=near, far=far)
    sphere_hits = sphere_rows[hits]
    rows = np.flatnonzero(~sphere)
    half = axes[rows]
    radius = half.min(axis=1)
    ratio = radius[:, None] / half
    extended = np.any(ratio < np.finfo(float).tiny, axis=1)
    extra_hits = np.empty(0, dtype=np.intp)
    extra_distance = np.empty(0, dtype=float)
    if np.any(extended):
        hits, extra_distance = _extended_ellipsoid_hits(points[rows[extended]], half[extended], origin, direction, near, far)
        extra_hits = rows[extended][hits]
        rows, radius, ratio = rows[~extended], radius[~extended], ratio[~extended]
    ray = scaled_direction * ratio
    ray_length = np.hypot.reduce(ray, axis=1)
    factor = ray_length / direction_length
    with np.errstate(over="ignore", invalid="ignore"):
        relative = points[rows] - origin
        local = relative * ratio
        along = np.einsum('ij,ij->i', local, ray / ray_length[:, None])
        # Cofactor identity: form the physical cross product BEFORE anisotropic
        # scaling, preserving exact cancellation on distant collinear rays.
        physical_cross = np.cross(relative, scaled_direction)
        first, second = ratio[:, [1, 2, 0]], ratio[:, [2, 0, 1]]
        cofactor = first*second
        cross = physical_cross*cofactor
        tiny = np.finfo(float).tiny
        extreme = np.any((cofactor < tiny) | ((np.abs(cross) < tiny) & (physical_cross != 0)), axis=1)
        cross /= ray_length[:, None]
        if np.any(extreme):
            # Apply both cofactor weights and the ray divisor in one binary
            # exponent operation; an intermediate tiny product must not turn
            # an off-axis ray into a false center-line intersection.
            mc, ec = np.frexp(physical_cross[extreme])
            ma, ea = np.frexp(first[extreme])
            mb, eb = np.frexp(second[extreme])
            md, ed = np.frexp(ray_length[extreme, None])
            cross[extreme] = np.ldexp(mc*ma*mb/md, ec+ea+eb-ed)
        perpendicular = np.hypot.reduce(cross, axis=1)
    candidates = np.flatnonzero(perpendicular <= radius)
    local = local[candidates]
    along = along[candidates]
    radius = radius[candidates]
    perpendicular = perpendicular[candidates]
    factor = factor[candidates]
    chord = radius * (np.sqrt((radius-perpendicular)/radius) * np.sqrt(1+perpendicular/radius))
    entry, exit_ = along-chord, along+chord
    close = np.minimum(np.abs(entry), np.abs(exit_)) < 1e-6*np.maximum(np.abs(along), chord)
    if np.any(close):
        scale = np.maximum(np.max(np.abs(local[close]), axis=1), radius[close])
        normalized = local[close] / scale[:, None]
        r = radius[close]/scale
        dominant = np.argmax(np.abs(normalized), axis=1)
        ii = np.arange(len(normalized))
        largest = np.abs(normalized[ii, dominant])
        terms = normalized*normalized
        terms[ii, dominant] = (largest-r)*(largest+r)
        forward = along[close] >= 0
        large_root = (along[close]+np.where(forward, chord[close], -chord[close]))/scale
        small_root = terms.sum(axis=1)/large_root*scale
        entry[close] = np.where(forward, small_root, entry[close])
        exit_[close] = np.where(forward, exit_[close], small_root)
    with np.errstate(over='ignore', invalid='ignore'):
        entry, exit_ = entry/factor, exit_/factor
    distance = np.where(entry >= near, entry, exit_)
    valid = np.isfinite(distance) & (distance >= near) & (distance <= far)
    rows = np.concatenate((sphere_hits, extra_hits, rows[candidates[valid]]))
    distance = np.concatenate((distances, extra_distance, distance[valid]))
    # Restore source order before the stable distance sort, including mixed
    # sphere/ellipsoid ties (the two paths were evaluated separately).
    order = np.argsort(rows, kind='stable')
    rows, distance = rows[order], distance[order]
    order = np.argsort(distance, kind='stable')
    return rows[order], distance[order]


def project_points(points, matrix, viewport):
    """批量 world→clip→显示像素；左下原点，depth=(clip_z/w+1)/2。

    matrix 为 OpenGL/VTK 的 world→clip 4×4；viewport=(x,y,w,h)。
    visible 要求正 w、有限投影且三轴均在闭合裁剪体内。
    非法投影（含相机后方）返回 NaN；有限但超出裁剪体仍保留投影值。
    """
    points = _coordinates(points, 3, "points")
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        raise ValueError("matrix 必须是有限 4×4 world→clip 矩阵")
    viewport = _vector(viewport, 4, "viewport")
    if np.any(viewport[2:] <= 0):
        raise ValueError("viewport 宽度和高度必须为正")
    homogeneous = np.empty((len(points), 4), dtype=np.float64)
    homogeneous[:, :3] = points
    homogeneous[:, 3] = 1.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        clip = homogeneous @ matrix.T
        valid = np.isfinite(clip).all(axis=1) & (clip[:, 3] > 0)
        ndc = np.full((len(points), 3), np.nan, dtype=np.float64)
        np.divide(clip[:, :3], clip[:, 3, None], out=ndc, where=valid[:, None])
        xy = viewport[:2] + (ndc[:, :2] + 1.) * (.5 * viewport[2:])
        depth = .5 * (ndc[:, 2] + 1.)
    visible = valid & np.isfinite(ndc).all(axis=1) & (np.abs(ndc) <= 1.).all(axis=1)
    return xy, depth, visible


def circle_indices(xy, visible, center, radius):
    """返回可见且中心投影落在闭圆内的输入行号；支持穿透选择。"""
    xy = _coordinates(xy, 2, "xy")
    visible = np.asarray(visible, dtype=bool)
    if visible.shape != (len(xy),):
        raise ValueError("visible 必须是 (N,) 数组")
    center = _vector(center, 2, "center")
    radius = float(radius)
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("radius 必须是非负有限数值")
    with np.errstate(over="ignore", invalid="ignore"):
        delta = xy - center
        distance = np.hypot(delta[:, 0], delta[:, 1])
    return np.flatnonzero(visible & np.isfinite(xy).all(axis=1) & (distance <= radius))


def _positive_ids(values):
    result = []
    for value in values:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
            raise TypeError("实例 ID 必须为正整数，不能为 bool 或浮点数")
        if value <= 0:
            raise ValueError("实例 ID 必须大于零")
        result.append(int(value))
    return result


def combine_ids(current, incoming, mode='replace'):
    """按 replace/add/subtract 保序去重，返回精确 Python 正整数 tuple。"""
    if mode not in ("replace", "add", "subtract"):
        raise ValueError("mode 必须为 replace、add 或 subtract")
    current, incoming = _positive_ids(current), _positive_ids(incoming)
    if mode == "replace":
        values = incoming
    elif mode == "add":
        values = current + incoming
    else:
        removed = set(incoming)
        values = (value for value in current if value not in removed)
    return tuple(dict.fromkeys(values))
