"""Sparse temporal episodes from generic, read-only contact measurements.

No geometry, Qt, interpolation, or identity inference is performed here.
See docs/CONTACT_ANALYSIS_PLAN.md for the public row schemas.
"""

from collections.abc import Mapping
import math
from numbers import Integral, Real


__all__ = ["contact_episodes"]

_UINT64_MAX = 2**64 - 1
_TEMPORAL_DEFINITION = (
    "Maximal consecutive integer-frame True samples; False, unknown and missing "
    "frames break events; no interpolation. Sample support is N*interval; elapsed "
    "duration is (end_frame-start_frame)*interval. Only an immediately adjacent "
    "known False sample removes censoring; neither duration establishes the true "
    "continuous contact onset or end."
)


def _check_cancel(cancel):
    if cancel is not None and cancel():
        raise InterruptedError("Contact episode analysis cancelled")


def _integer(value, name, *, minimum=0, maximum=None):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if value < minimum or (maximum is not None and value > maximum):
        raise ValueError(f"{name} is outside the permitted range")
    return value


def _real(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    try:
        value = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be finite") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def _time(samples, interval):
    # Subtract integer frames before scaling, preserving small high-frame spans.
    try:
        value = samples * interval
    except OverflowError as exc:
        raise ValueError("Derived contact time overflows") from exc
    if not math.isfinite(value):
        raise ValueError("Derived contact time must be finite")
    return value


def _make_event(samples, first, last, track_id, event_id, minimum, interval, cancel):
    start_frame, first_id = samples[first][:2]
    end_frame, last_id = samples[last][:2]
    count = last - first + 1
    min_distance = max_distance = None
    max_overlap = 0.
    for index in range(first, last + 1):
        if (index - first) % 256 == 0:
            _check_cancel(cancel)
        distance, overlap = samples[index][3:]
        if distance is not None:
            min_distance = distance if min_distance is None else min(min_distance, distance)
            max_distance = distance if max_distance is None else max(max_distance, distance)
        max_overlap = max(max_overlap, overlap)
    left_known_false = (first > 0 and samples[first - 1][0] == start_frame - 1
                        and samples[first - 1][2] is False)
    right_known_false = (last + 1 < len(samples)
                         and samples[last + 1][0] == end_frame + 1
                         and samples[last + 1][2] is False)
    return dict(
        id=event_id, track_id=track_id, first_observation_id=first_id,
        last_observation_id=last_id, start_frame=start_frame, end_frame=end_frame,
        sample_count=count, start_time=_time(start_frame, interval),
        end_time=_time(end_frame, interval),
        elapsed_duration=_time(end_frame - start_frame, interval),
        sampled_duration=_time(count, interval), accepted=count >= minimum,
        left_censored=not left_known_false, right_censored=not right_known_false,
        min_distance=min_distance, max_distance=max_distance,
        max_overlap_fraction=max_overlap,
    )


def contact_episodes(rows, frame_range, *, min_samples=1, interval=1.,
                     time_unit='frame', cancel=None):
    """Return ``events``, ``tracks`` and ``summary`` without changing input rows.

    IDs are exact positive uint64-range integers. Frames are nonnegative integers
    in the inclusive analysis window. Required measurement fields are id,
    track_id, label_id, frame, within_contact, distance and overlap_fraction.
    Extra fields are ignored. Cancellation raises InterruptedError with no
    partial result. Invalid data or nonfinite derived times raise ValueError.
    """
    _check_cancel(cancel)
    try:
        window_start, window_end = frame_range
    except (TypeError, ValueError) as exc:
        raise ValueError("frame_range must contain exactly two integers") from exc
    window_start = _integer(window_start, "frame_range start")
    window_end = _integer(window_end, "frame_range end", minimum=window_start)
    min_samples = _integer(min_samples, "min_samples", minimum=1)
    interval = _real(interval, "interval")
    if interval <= 0:
        raise ValueError("interval must be positive")
    if not isinstance(time_unit, str) or time_unit not in ("frame", "s", "ms", "min", "h"):
        raise ValueError("Unsupported time_unit")
    if time_unit == "frame" and interval != 1.:
        raise ValueError("Frame units require interval=1")

    grouped = {}
    observation_ids = set()
    try:
        iterator = iter(rows)
    except TypeError as exc:
        raise ValueError("rows must be an iterable of measurement mappings") from exc
    for index, row in enumerate(iterator):
        if index % 256 == 0:
            _check_cancel(cancel)
        if not isinstance(row, Mapping):
            raise ValueError("Each measurement row must be a mapping")
        try:
            observation_id = _integer(row["id"], "id", minimum=1, maximum=_UINT64_MAX)
            track_id = _integer(row["track_id"], "track_id", minimum=1, maximum=_UINT64_MAX)
            _integer(row["label_id"], "label_id", minimum=1, maximum=_UINT64_MAX)
            frame = _integer(row["frame"], "frame", minimum=window_start,
                             maximum=window_end)
            status = row["within_contact"]
            distance = row["distance"]
            overlap = _real(row["overlap_fraction"], "overlap_fraction")
        except KeyError as exc:
            raise ValueError(f"Missing measurement field: {exc.args[0]}") from exc
        if status is not None and type(status) is not bool:
            raise ValueError("within_contact must be strictly bool or None")
        if distance is not None:
            distance = _real(distance, "distance")
            if distance < 0:
                raise ValueError("distance must be nonnegative")
        if not 0. <= overlap <= 1.:
            raise ValueError("overlap_fraction must be in [0, 1]")
        if observation_id in observation_ids:
            raise ValueError("Observation id must be globally unique")
        observation_ids.add(observation_id)
        grouped.setdefault(track_id, []).append((frame, observation_id, status, distance, overlap))

    _check_cancel(cancel)
    events, tracks = [], []
    total_known = total_unknown = total_contact = total_accepted_samples = 0
    total_accepted_events = 0
    for track_id in sorted(grouped):
        _check_cancel(cancel)
        samples = grouped[track_id]
        samples.sort(key=lambda sample: sample[0])
        known = contact = accepted_samples = accepted_count = event_count = 0
        max_duration = 0.
        run_first = None
        for index, sample in enumerate(samples):
            if index % 256 == 0:
                _check_cancel(cancel)
            frame, _, status, _, _ = sample
            if index > 0 and frame == samples[index - 1][0]:
                raise ValueError("Each track/frame must have at most one observation")
            known += status is not None
            contact += status is True
            if status is not True:
                continue
            if run_first is None:
                run_first = index
            if (index + 1 < len(samples) and samples[index + 1][0] == frame + 1
                    and samples[index + 1][2] is True):
                continue
            event = _make_event(samples, run_first, index, track_id, len(events) + 1,
                                min_samples, interval, cancel)
            events.append(event)
            event_count += 1
            if event["accepted"]:
                accepted_count += 1
                accepted_samples += event["sample_count"]
                max_duration = max(max_duration, event["sampled_duration"])
            run_first = None

        first_frame, last_frame = samples[0][0], samples[-1][0]
        observed = len(samples)
        unknown = observed - known
        tracks.append(dict(
            id=track_id, first_frame=first_frame, last_frame=last_frame,
            observed_samples=observed, known_samples=known, unknown_samples=unknown,
            missing_frames=last_frame - first_frame + 1 - observed,
            contact_samples=contact, contact_percent=100. * contact / known if known else None,
            event_count=event_count, accepted_event_count=accepted_count,
            contact_sample_duration=_time(contact, interval),
            accepted_sample_duration=_time(accepted_samples, interval),
            max_event_duration=max_duration,
            elapsed_duration=_time(last_frame - first_frame, interval),
        ))
        total_known += known
        total_unknown += unknown
        total_contact += contact
        total_accepted_samples += accepted_samples
        total_accepted_events += accepted_count

    summary = dict(
        track_count=len(tracks), observation_count=len(observation_ids),
        known_observations=total_known, unknown_observations=total_unknown,
        contact_observations=total_contact, event_count=len(events),
        accepted_event_count=total_accepted_events,
        sampled_contact_duration=_time(total_contact, interval),
        accepted_contact_duration=_time(total_accepted_samples, interval),
        min_samples=min_samples, interval=interval, time_unit=time_unit,
        temporal_definition=_TEMPORAL_DEFINITION,
    )
    _check_cancel(cancel)
    return dict(events=events, tracks=tracks, summary=summary)
