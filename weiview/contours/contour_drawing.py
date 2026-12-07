"""Portable XY contour sampling in pixels, with physical spacing parameters."""

import math
from numbers import Integral, Real

import numpy as np


_MAX_POINTS = 8192


def _number(value, name, *, positive=False):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not math.isfinite(result) or (positive and result <= 0):
        raise ValueError(f"{name} must be {'positive and ' if positive else ''}finite")
    return result


def _pair(value, name, *, positive=False):
    try:
        x, y = value
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must contain exactly two numbers") from exc
    return (_number(x, name, positive=positive),
            _number(y, name, positive=positive))


class TraceSampler:
    """Sample click, time or physical-distance vertices along cursor events.

    ``add`` returns a fresh list containing only newly stored XY pixel tuples.
    Timestamps are finite milliseconds, monotonically nondecreasing across all
    accepted events, including those which insert nothing. A forced distinct
    endpoint bypasses sampling and restarts the interval/distance anchor.
    """

    def __init__(self, style="click", *, spacing=(1., 1.), interval_ms=50.,
                 vertex_spacing=1.):
        if style not in ("click", "time", "distance"):
            raise ValueError("style must be click, time or distance")
        self._style = style
        self._spacing = _pair(spacing, "spacing", positive=True)
        self._interval_ms = _number(interval_ms, "interval_ms", positive=True)
        self._vertex_spacing = _number(vertex_spacing, "vertex_spacing", positive=True)
        self._points = []
        self._last_event = None
        self._last_timestamp = None
        self._inserted_timestamp = None
        self._residual = 0.

    @property
    def points(self):
        """Return a detached N by 2 float array, including shape (0, 2)."""
        return np.array(self._points, dtype=float).reshape(-1, 2)

    def add(self, point, timestamp_ms, *, force=False):
        """Validate, stage new vertices, then commit the whole accepted event.

        Invalid inputs, backwards timestamps and batches exceeding 8192 stored
        vertices raise ValueError without advancing any part of the trace.
        """
        point = _pair(point, "point")
        timestamp = _number(timestamp_ms, "timestamp_ms")
        if self._last_timestamp is not None and timestamp < self._last_timestamp:
            raise ValueError("timestamp_ms must not go backwards")

        inserted = []
        residual = self._residual
        if not self._points:
            inserted = [point]
        elif force:
            if point != self._points[-1]:
                inserted = [point]
                residual = 0.
        elif self._style == "click":
            if point != self._points[-1]:
                inserted = [point]
        elif self._style == "time":
            if (point != self._points[-1]
                    and timestamp - self._inserted_timestamp >= self._interval_ms):
                inserted = [point]
        elif point != self._last_event:
            inserted, residual = self._distance_vertices(point)

        if len(self._points) + len(inserted) > _MAX_POINTS:
            raise ValueError("trace exceeds 8192 stored points")
        self._points.extend(inserted)
        self._last_event = point
        self._last_timestamp = timestamp
        self._residual = residual
        if inserted:
            self._inserted_timestamp = timestamp
        return inserted

    def _distance_vertices(self, point):
        start = self._last_event
        dx, dy = point[0] - start[0], point[1] - start[1]
        length = math.hypot(dx * self._spacing[0], dy * self._spacing[1])
        total = self._residual + length
        crossings = total / self._vertex_spacing
        if not math.isfinite(crossings):
            raise ValueError("distance event exceeds finite sampling range")
        count = math.floor(crossings)
        if not count:
            return [], total

        first = self._vertex_spacing - self._residual

        def vertex(index):
            distance = first + index * self._vertex_spacing
            if distance == length:
                return point
            fraction = distance / length
            return (start[0] + dx * fraction, start[1] + dy * fraction)

        # A retraced path may cross the previous stored vertex first. Account
        # for that duplicate before checking the batch, without allocating it.
        first_vertex = vertex(0)
        skip_first = first_vertex == self._points[-1]
        if len(self._points) + count - int(skip_first) > _MAX_POINTS:
            raise ValueError("trace exceeds 8192 stored points")
        inserted = []
        previous = self._points[-1]
        for index in range(count):
            current = first_vertex if index == 0 else vertex(index)
            if current != previous:
                inserted.append(current)
                previous = current
        return inserted, max(0., total - count * self._vertex_spacing)


def circle_points(center, radius, count=64, *, spacing=(1., 1.)):
    """Return count XY pixels on an implicitly closed regular physical circle.

    The first vertex lies on +X; subsequent vertices increase image Y. Radius
    and XY spacing share physical units. No clipping or input mutation occurs.
    """
    center = _pair(center, "center")
    radius = _number(radius, "radius", positive=True)
    spacing = _pair(spacing, "spacing", positive=True)
    if (isinstance(count, (bool, np.bool_)) or not isinstance(count, Integral)
            or not 3 <= count <= 4096):
        raise ValueError("count must be an integer from 3 through 4096")
    rx, ry = radius / spacing[0], radius / spacing[1]
    if not math.isfinite(rx) or not math.isfinite(ry):
        raise ValueError("circle radius exceeds finite pixel range")
    angles = np.arange(int(count), dtype=float) * (math.tau / int(count))
    points = np.column_stack((center[0] + rx * np.cos(angles),
                              center[1] + ry * np.sin(angles)))
    if not np.isfinite(points).all():
        raise ValueError("circle coordinates exceed finite pixel range")
    return points
