"""CPU-only display colors and projections for paired intensity/scalar data.

Inputs are borrowed read-only. Processing uses one Z plane at a time, with
YX-sized temporaries rather than converted or masked copies of full stacks.
"""

import math
from numbers import Integral, Real

import numpy as np
from matplotlib import colormaps
from weiview.app.color_palettes import SCALAR_PALETTES


def _arrays(intensity, lifetime, dimensions):
    intensity, lifetime = np.asarray(intensity), np.asarray(lifetime)
    if (intensity.ndim not in dimensions or intensity.shape != lifetime.shape
            or intensity.size == 0):
        raise ValueError("Intensity and lifetime must have equal nonempty spatial shapes.")
    if intensity.dtype.kind not in "iuf" or lifetime.dtype.kind not in "iuf":
        raise TypeError("Intensity and lifetime must contain real numeric, nonboolean values.")
    return intensity, lifetime


def _finite_scalar(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a finite real scalar.")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    return value


def _range(value, name):
    try:
        low, high = value
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain two ordered finite bounds.") from error
    low, high = _finite_scalar(low, name), _finite_scalar(high, name)
    if low >= high:
        raise ValueError(f"{name} lower bound must be less than its upper bound.")
    return low, high


def _threshold(value):
    value = _finite_scalar(value, "threshold")
    if value < 0:
        raise ValueError("threshold must be nonnegative.")
    return value


def _positive_only(value):
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError("positive_only must be boolean.")
    return value


def _valid(intensity, lifetime, threshold, positive_only):
    valid = np.isfinite(intensity) & (intensity > threshold) & np.isfinite(lifetime)
    if positive_only:
        valid &= lifetime > 0
    return valid


def _unit_interval(values, bounds):
    low, high = bounds
    values = np.clip(np.asarray(values, dtype=np.float64), low, high)
    width = high - low
    if not math.isfinite(width):
        # Finite endpoints can still have a width larger than float64.
        scale = max(abs(low), abs(high))
        values /= scale
        low, width = low / scale, high / scale - low / scale
    values -= low
    values /= width
    np.clip(values, 0, 1, out=values)
    return values


def map_rgba(intensity, lifetime, *, lifetime_range, intensity_range,
             threshold=0, gamma=1, opacity=.65, palette="turbo", reverse=False,
             positive_only=True, brightness_rgb=True, slice_display=False):
    """Return contiguous uint8 RGBA with scalar color and intensity brightness.

    Finite intensity > threshold paired with a finite scalar is required.
    The default positive_only=True additionally requires scalar > 0, retaining
    lifetime semantics. False allows zero and negative scalars without a transform.
    Invalid voxels are transparent black. Colors use Matplotlib's canonical
    supported colormap (its canonical reversed map if requested).
    Brightness is clipped linear intensity raised to 1/gamma; alpha is
    brightness * opacity. All channels use np.rint before uint8 conversion.
    brightness_rgb=True also modulates RGB by brightness, preserving the default
    display style. False retains full canonical RGB and only modulates alpha.
    A flat slice composited by Qt uses intensity once. When it is already
    in RGB, only the user opacity is applied to nonzero brightness in alpha.
    """
    intensity, lifetime = _arrays(intensity, lifetime, (2, 3))
    lifetime_range = _range(lifetime_range, "lifetime_range")
    intensity_range = _range(intensity_range, "intensity_range")
    threshold = _threshold(threshold)
    positive_only = _positive_only(positive_only)
    if not isinstance(brightness_rgb, (bool, np.bool_)):
        raise TypeError("brightness_rgb must be boolean.")
    gamma, opacity = _finite_scalar(gamma, "gamma"), _finite_scalar(opacity, "opacity")
    if gamma <= 0:
        raise ValueError("gamma must be positive.")
    if not 0 <= opacity <= 1:
        raise ValueError("opacity must be between 0 and 1.")
    if palette not in SCALAR_PALETTES:
        raise ValueError("Unsupported scalar palette: "+str(palette))
    cmap = colormaps[palette + ("_r" if reverse else "")]
    result = np.zeros(intensity.shape + (4,), dtype=np.uint8)
    planes = range(intensity.shape[0]) if intensity.ndim == 3 else (None,)
    for z in planes:
        image = intensity if z is None else intensity[z]
        tau = lifetime if z is None else lifetime[z]
        output = result if z is None else result[z]
        valid = _valid(image, tau, threshold, positive_only)
        if not valid.any():
            continue
        brightness = _unit_interval(image[valid], intensity_range)
        np.power(brightness, 1 / gamma, out=brightness)
        colors = cmap(_unit_interval(tau[valid], lifetime_range))
        if brightness_rgb:
            colors[:, :3] *= brightness[:, None]
        if slice_display and brightness_rgb:
            colors[:, 3] = (brightness > 0) * opacity
        else:
            colors[:, 3] = brightness * opacity
        output[valid] = np.rint(colors * 255).astype(np.uint8)
    return result


def map_display_samples(signal, values, config, depth):
    """Color already paired samples at their absolute source Z positions."""
    kwargs = {key: config[key] for key in ('lifetime_range', 'intensity_range', 'threshold', 'gamma',
                                          'opacity', 'palette', 'reverse', 'positive_only', 'brightness_rgb')}
    if config['color_mode'] == 'scalar_depth':
        from weiview.scalar.scalar_depth import scalar_depth_rgba
        return scalar_depth_rgba(signal, values, depth, depth_range=config['depth_range'], **kwargs)
    return map_rgba(signal, values, **kwargs)


def map_volume_rgba(intensity, lifetime, config, spacing_z, step, exclusion):
    """Map the preview grid used for translucent and illuminated volumes."""
    first, last = config['z_range']
    grid = (slice(first, last), slice(None, None, step), slice(None, None, step))
    depths = (np.arange(first, last) * spacing_z)[:, None, None]
    rgba = map_display_samples(intensity[grid], lifetime[grid], config, depths)
    if exclusion is not None:
        exclusion.clear_volume(rgba, first, step)
    return rgba


def project_lifetime(intensity, lifetime, *, method="brightest", z_range=None,
                     threshold=0, positive_only=True, exclusion=None):
    """Project paired ZYX arrays into lifetime/intensity/valid/source_z YX maps.

    The optional slab is an exact integer half-open [start, stop) range.
    Brightest selects the first valid maximum and its same-voxel lifetime;
    source_z is the absolute input Z. Weighted returns sum(I*tau)/sum(I) over
    valid voxels, with the valid maximum intensity and source_z=-1.
    Empty columns return lifetime NaN, intensity 0, valid False, source_z=-1.
    positive_only=True excludes nonpositive scalars by default. False accepts
    finite zero and negative scalars; intensity must still exceed threshold.
    The historical 'lifetime' result key also holds generic scalar projections.
    """
    intensity, lifetime = _arrays(intensity, lifetime, (3,))
    threshold = _threshold(threshold)
    positive_only = _positive_only(positive_only)
    if method not in ("brightest", "weighted"):
        raise ValueError("method must be brightest or weighted.")
    if z_range is None:
        start, stop = 0, intensity.shape[0]
    else:
        try:
            start, stop = z_range
        except (TypeError, ValueError) as error:
            raise ValueError("z_range must contain two exact integer bounds.") from error
        if any(isinstance(bound, (bool, np.bool_)) or not isinstance(bound, Integral)
               for bound in (start, stop)):
            raise TypeError("z_range bounds must be exact integers.")
        if not 0 <= start < stop <= intensity.shape[0]:
            raise ValueError("z_range must satisfy 0 <= start < stop <= Z.")

    shape = intensity.shape[1:]
    projected = np.full(shape, np.nan, dtype=np.float64)
    valid_output = np.zeros(shape, dtype=bool)
    source_z = np.full(shape, -1, dtype=np.int64)
    # Keep native integer precision while selecting the winning voxel.
    maximum = np.zeros(shape, dtype=intensity.dtype)
    if method == "weighted":
        weight_sum = np.zeros(shape, dtype=np.float64)
        weighted_sum = np.zeros(shape, dtype=np.float64)

    for z in range(start, stop):
        image, tau = intensity[z], lifetime[z]
        valid = _valid(image, tau, threshold, positive_only)
        if exclusion is not None:
            exclusion.exclude(valid, z)
        better = valid & (image > maximum)
        maximum[better] = image[better]
        valid_output |= valid
        if method == "brightest":
            projected[better] = tau[better]
            source_z[better] = z
        else:
            weights = np.asarray(image[valid], dtype=np.float64)
            weight_sum[valid] += weights
            weighted_sum[valid] += weights * np.asarray(tau[valid], dtype=np.float64)

    if method == "weighted":
        np.divide(weighted_sum, weight_sum, out=projected, where=valid_output)
    return dict(lifetime=projected, intensity=maximum.astype(np.float64),
                valid=valid_output, source_z=source_z)
