"""Image-driven 2D contours in raw XY pixels, independent of editor state."""

from fractions import Fraction
import math
from numbers import Integral, Real

import numpy as np
from scipy import ndimage
from skimage.draw import polygon
from skimage.measure import find_contours


_FOUR_CONNECTED = ndimage.generate_binary_structure(2, 1)


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise InterruptedError('Contour image operation cancelled.')


def _real_scalar(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f'{name} must be a finite real number.')
    if isinstance(value, Integral):
        return int(value)
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f'{name} must be a finite real number.')
    return value


def _percentage(value, name, minimum):
    value = _real_scalar(value, name)
    if not minimum <= value <= 100:
        raise ValueError(f'{name} must be between {minimum} and 100.')
    return float(value)


def volume_range(volume, *, cancel=None):
    """Return exact raw min/max, checking cancellation between axis-0 slices."""
    _check_cancel(cancel)
    data = np.asarray(volume)
    if data.ndim not in (2, 3) or not data.size or data.dtype.kind not in 'iuf':
        raise ValueError('Source must be nonempty real 2D or 3D data.')
    low = high = None
    for slab in data:
        _check_cancel(cancel)
        if not np.isfinite(slab).all():
            raise ValueError('Source pixels must be finite.')
        slab_low, slab_high = slab.min().item(), slab.max().item()
        low = slab_low if low is None else min(low, slab_low)
        high = slab_high if high is None else max(high, slab_high)
    _check_cancel(cancel)
    return low, high


def _wand_bounds(seed, limits, tolerance, integer):
    """Scalar fractions preserve integer low bits and avoid float-span overflow."""
    floor, ceiling = map(Fraction, limits)
    center = Fraction(seed)
    radius = (ceiling - floor) * Fraction(tolerance) / 100
    low, high = max(floor, center - radius), min(ceiling, center + radius)
    if integer:
        return math.ceil(low), math.floor(high)
    return float(low), float(high)


class PreparedContourImage:
    """Borrow and validate a 2D source once; the caller keeps its pixels fixed.

    ``intensity_range`` may be the exact range of the full source volume.
    Every preview owns its returned arrays, including each XY contour loop.
    """

    def __init__(self, image, *, intensity_range=None, cancel=None):
        _check_cancel(cancel)
        image = np.asarray(image)
        if image.ndim != 2:
            raise ValueError('Contour image must be two-dimensional.')
        raw_low, raw_high = volume_range(image, cancel=cancel)
        if intensity_range is None:
            limits = (raw_low, raw_high)
        else:
            try:
                low, high = intensity_range
            except (TypeError, ValueError):
                raise ValueError('Intensity range must contain min and max.') from None
            low = _real_scalar(low, 'Range minimum')
            high = _real_scalar(high, 'Range maximum')
            if not low <= raw_low <= raw_high <= high:
                raise ValueError('Intensity range must enclose the source pixels.')
            limits = (low, high)
        _check_cancel(cancel)
        self._image = image
        self.shape = image.shape
        self.intensity_range = limits

    def preview(self, seed, *, method='isoline', tolerance=10., density=100.,
                detect_holes=False, cancel=None):
        """Select a 4-connected raw-intensity component and return owned geometry.

        Density 100 preserves the selected/fill-hole mask exactly. Lower
        densities rasterize the reduced existing vertices with even-odd XOR.
        """
        _check_cancel(cancel)
        if method not in ('isoline', 'wand'):
            raise ValueError('Method must be isoline or wand.')
        tolerance = _percentage(tolerance, 'Tolerance', 0)
        density = _percentage(density, 'Density', 1)
        if not isinstance(detect_holes, (bool, np.bool_)):
            raise ValueError('Detect holes must be boolean.')
        detect_holes = bool(detect_holes)
        try:
            x, y = seed
        except (TypeError, ValueError):
            raise ValueError('Seed must contain integer (x, y) pixels.') from None
        if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral)
               for v in (x, y)):
            raise ValueError('Seed must contain integer (x, y) pixels.')
        x, y = int(x), int(y)
        if not (0 <= x < self.shape[1] and 0 <= y < self.shape[0]):
            raise ValueError('Seed must lie inside the source image.')

        image = self._image
        seed_intensity = image[y, x].item()
        integer = image.dtype.kind in 'iu'
        if method == 'isoline':
            low, high = seed_intensity, self.intensity_range[1]
            eligible = image >= image.dtype.type(seed_intensity)
        else:
            low, high = _wand_bounds(seed_intensity, self.intensity_range,
                                     tolerance, integer)
            if integer:
                # Typed integer comparisons also avoid mixed uint64/float
                # promotion; a supplied volume range can exceed this dtype.
                limits = np.iinfo(image.dtype)
                compare_low = image.dtype.type(max(limits.min, low))
                compare_high = image.dtype.type(min(limits.max, high))
            else:
                compare_low, compare_high = low, high
            eligible = (image >= compare_low) & (image <= compare_high)
        _check_cancel(cancel)
        labels, _ = ndimage.label(eligible, structure=_FOUR_CONNECTED)
        _check_cancel(cancel)
        component = labels == labels[y, x]
        source_pixel_count = int(np.count_nonzero(component))
        if not detect_holes:
            component = ndimage.binary_fill_holes(component, structure=_FOUR_CONNECTED)
        _check_cancel(cancel)

        padded = np.pad(component, 1, mode='constant', constant_values=False)
        boundaries = find_contours(padded, .5, fully_connected='low')
        _check_cancel(cancel)
        contours = []
        for boundary in boundaries:
            _check_cancel(cancel)
            # False padding closes even image-edge components. Closure is
            # implicit in the returned loops, with no duplicate endpoint.
            if np.array_equal(boundary[0], boundary[-1]):
                boundary = boundary[:-1]
            xy = np.array(boundary[:, ::-1] - 1, dtype=float, copy=True)
            count = max(3, math.ceil(len(xy) * density / 100))
            if count < len(xy):
                indices = np.arange(count, dtype=np.intp) * len(xy) // count
                xy = xy[indices].copy()
            contours.append(xy)

        if density == 100:
            mask = np.array(component, dtype=bool, copy=True)
        else:
            mask = np.zeros(self.shape, dtype=bool)
            for loop in contours:
                _check_cancel(cancel)
                rows, columns = polygon(loop[:, 1], loop[:, 0], shape=self.shape)
                mask[rows, columns] ^= True
        _check_cancel(cancel)
        return dict(mask=mask, contours=contours, seed=(x, y),
                    seed_intensity=seed_intensity, low=low, high=high,
                    method=method, tolerance=tolerance, density=density,
                    detect_holes=detect_holes, source_pixel_count=source_pixel_count,
                    pixel_count=int(np.count_nonzero(mask)),
                    n_vertices=sum(len(loop) for loop in contours))
