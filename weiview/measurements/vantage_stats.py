"""Pure NumPy/SciPy Vantage statistics; see docs/VANTAGE_STATS.md."""
from numbers import Integral, Real
import math
import statistics
import warnings

import numpy as np
from scipy import stats

__all__ = ["summarize", "time_summary", "compare_groups"]


def _value(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        return None
    try:
        value = float(value)
    except (OverflowError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _group(row, key):
    value = row.get(key)
    if value is None or (isinstance(value, Real) and not np.isfinite(value)):
        raise ValueError(f"missing or nonfinite group label: {key}")
    try:
        hash(value)
    except TypeError as exc:
        raise ValueError(f"group label must be hashable: {key}") from exc
    return value


def _groups(rows, key):
    groups = {}
    for row in rows:
        groups.setdefault(_group(row, key), []).append(row)
    return groups


def _mean(values):
    try:
        return math.fsum(values) / len(values)
    except OverflowError:
        # Exact-ratio accumulation avoids overflow before cancellation/division.
        return float(statistics.mean(values))


def _description(values):
    if not values:
        return dict(mean=None, median=None, sd=None, min=None, max=None)
    array = np.asarray(values, dtype=float)
    # Scale squared deviations only: scaling before order statistics or summing
    # could erase small finite values when mixed magnitudes subsequently cancel.
    scale = float(np.max(np.abs(array))) or 1.
    normalized = array / scale
    sd = None
    if len(array) > 1:
        with np.errstate(over="ignore"):
            candidate = float(np.std(normalized, ddof=1) * scale)
        sd = candidate if np.isfinite(candidate) else None
    middle = len(array) // 2
    if len(array) % 2:
        median = float(np.partition(array, middle)[middle])
    else:
        ordered = np.partition(array, (middle - 1, middle))
        median = _mean(ordered[middle - 1:middle + 1])
    return dict(mean=_mean(values), median=median, sd=sd,
                min=float(array.min()), max=float(array.max()))


def _values(rows, key):
    return [value for row in rows if (value := _value(row.get(key))) is not None]


def _frame(row, required=False):
    frame = row.get("_v_frame")
    if frame is None and not required:
        return None
    if (isinstance(frame, (bool, np.bool_)) or not isinstance(frame, Integral)
            or frame < 0):
        raise ValueError("_v_frame must be a nonnegative integer frame")
    return int(frame)


def _source_ids(rows, group_by, *, exclusive):
    """Catalog indices are identities; source names never merge samples."""
    metadata, labels, persistent = {}, {}, {}
    identities = []
    for row in rows:
        source = row.get("_v_source")
        if (isinstance(source, (bool, np.bool_)) or not isinstance(source, Integral)
                or source < 0):
            raise ValueError("_v_source must be a nonnegative catalog source index")
        source = int(source)
        label = _group(row, group_by)
        if exclusive and source in labels and labels[source] != label:
            raise ValueError("one source cannot belong to multiple comparison groups")
        labels[source] = label
        known = metadata.setdefault(source, {})
        for name in ("_v_kind", "_v_unit", "scene_uid"):
            value = row.get(name)
            if value is not None:
                if name in known and known[name] != value:
                    raise ValueError(f"conflicting source metadata: {source}, {name}")
                known[name] = value
        key = row.get("_v_key")
        if key is not None:
            identity = (source, row.get("_v_level"), row.get("_v_id"))
            try:
                if key in persistent and persistent[key] != identity:
                    raise ValueError("persistent _v_key has conflicting source/row identity")
                persistent[key] = identity
            except TypeError as exc:
                raise ValueError("_v_key must be hashable and opaque") from exc
        identities.append(source)
    return identities


def _track_ids(rows, sources, *, observations_only=False):
    identities, seen, levels = [], set(), {}
    for row, source in zip(rows, sources):
        level = row.get("_v_level")
        allowed = ("observation",) if observations_only else ("observation", "track")
        if row.get("_v_kind") != "tracks" or level not in allowed:
            raise ValueError("tracks require tracks observation or track summary rows")
        tid = row.get("track_id")
        if tid is None and level == "track":
            tid = row.get("_v_id")
        if (isinstance(tid, (bool, np.bool_)) or
                not ((isinstance(tid, Integral) and tid >= 0)
                     or (isinstance(tid, str) and tid))):
            raise ValueError("track identity requires a track_id (summary may use _v_id)")
        if level == "track" and row.get("_v_id", tid) != tid:
            raise ValueError("track summary _v_id and track_id conflict")
        identity = (source, tid)
        if identity in levels and levels[identity] != level:
            raise ValueError("cannot mix track summary and observations for one track")
        levels[identity] = level
        frame = _frame(row, required=True) if level == "observation" else None
        unique = (identity, frame)
        if unique in seen:
            raise ValueError("duplicate track observation frame or duplicate track summary")
        seen.add(unique)
        identities.append(identity)
    return identities


def summarize(rows, key, *, group_by='_v_group'):
    """Describe finite real values per group, retaining total and valid counts."""
    output = []
    for label, members in _groups(rows, group_by).items():
        values = _values(members, key)
        output.append(dict(_v_group=label, total=len(members), valid=len(values),
                           **_description(values)))
    return output


def time_summary(rows, key, *, group_by='_v_group', trajectories=False):
    """Aggregate actual zero-based T, or emit separate source/track curves."""
    rows = list(rows)
    if trajectories:
        sources = _source_ids(rows, group_by, exclusive=False)
        identities = _track_ids(rows, sources, observations_only=True)
        labels = {}
        for row, identity in zip(rows, identities):
            label = _group(row, group_by)
            if identity in labels and labels[identity] != label:
                raise ValueError("one track cannot belong to multiple trajectory groups")
            labels[identity] = label
    else:
        identities = [None] * len(rows)
    curves = {}
    for row, identity in zip(rows, identities):
        label, frame = _group(row, group_by), _frame(row)
        if frame is None:
            continue
        curves.setdefault((label, identity), {}).setdefault(frame, []).append(row)
    output = []
    for (label, identity), frames in curves.items():
        for frame, members in sorted(frames.items()):
            values = _values(members, key)
            description = _description(values)
            result = dict(_v_group=label, _v_frame=frame,
                          value=description["mean"], sd=description["sd"], count=len(values))
            if trajectories:
                result.update(_v_source=identity[0], track_id=identity[1])
            output.append(result)
    return output


def compare_groups(rows, key, group_a, group_b, *, test='welch', sample_unit='sources', group_by='_v_group'):
    """Two-sided, unadjusted SciPy comparison with an explicit sampling unit."""
    if test not in ("welch", "mannwhitney", "ks"):
        raise ValueError("test must be 'welch', 'mannwhitney', or 'ks'")
    if sample_unit not in ("sources", "rows", "tracks"):
        raise ValueError("sample_unit must be 'sources', 'rows', or 'tracks'")
    if group_a == group_b:
        raise ValueError("comparison groups must be distinct")
    rows = [row for row in rows if _group(row, group_by) in (group_a, group_b)]
    if sample_unit == "rows":
        identities = list(range(len(rows)))
    else:
        # Track-level groups may split a source, but never split a single track.
        sources = _source_ids(rows, group_by, exclusive=sample_unit == "sources")
        identities = (_track_ids(rows, sources) if sample_unit == "tracks" else sources)
        if sample_unit == "sources":
            tracks = [(row, source) for row, source in zip(rows, sources)
                      if row.get("_v_kind") == "tracks"]
            if tracks:
                _track_ids([item[0] for item in tracks], [item[1] for item in tracks])
    buckets, ownership = {group_a: {}, group_b: {}}, {}
    counts = {group_a: [0, 0], group_b: [0, 0]}
    for row, identity in zip(rows, identities):
        label = _group(row, group_by)
        if identity in ownership and ownership[identity] != label:
            raise ValueError("one sample unit cannot belong to multiple comparison groups")
        ownership[identity] = label
        bucket = buckets[label].setdefault(identity, [])
        value = _value(row.get(key))
        counts[label][0] += 1
        if value is not None:
            bucket.append(value)
            counts[label][1] += 1
    a, b = ([ _description(values)["mean"] for values in buckets[label].values() if values]
            for label in (group_a, group_b))
    unit_definition = {
        "sources": "Each catalog source contributes its mean of finite rows, with equal source weight.",
        "rows": "Each finite row contributes one value; this is an explicitly exploratory unit.",
        "tracks": "Each (catalog source, track_id) contributes its mean of finite observations or one summary value.",
    }[sample_unit]
    test_definition = {
        "welch": "Welch two-sided t-test of means, equal_var=False; sample variances use ddof=1.",
        "mannwhitney": "Two-sided Mann-Whitney U of sample A, asymptotic normal approximation, tie correction and continuity correction enabled; compares distributions, not automatically medians.",
        "ks": "Two-sided two-sample Kolmogorov-Smirnov empirical CDF distance, method=asymp. Its calibration assumes continuous distributions; ties/discrete data limit that calibration.",
    }[test]
    result = dict(status="insufficient", reason=None, test=test, sample_unit=sample_unit,
                  group_a=group_a, group_b=group_b, n_a=len(a), n_b=len(b),
                  statistic=None, p_value=None, warnings=[],
                  means=dict(a=_description(a)["mean"], b=_description(b)["mean"]),
                  ties=len(set(a + b)) < len(a) + len(b),
                  definition=f"{unit_definition} {test_definition} Independence is an analysis assumption, not inferred biological independence. P-values are unadjusted; no automatic multiple-comparison correction.")
    for suffix, label in (("a", group_a), ("b", group_b)):
        total, valid = counts[label]
        result.update({f"total_{suffix}": total, f"valid_{suffix}": valid,
                       f"excluded_{suffix}": total - valid,
                       f"units_total_{suffix}": len(buckets[label])})
    minimum = 2 if test == "welch" else 1
    if len(a) < minimum or len(b) < minimum:
        result["reason"] = f"{test} requires at least {minimum} finite sample unit(s) per group"
        return result
    if test == "welch":
        if len(set(a)) == len(set(b)) == 1:
            result.update(status="undefined", reason="Welch is undefined when both sample variances are zero")
            return result
        # A common positive scale leaves Welch's t and p invariant and prevents
        # squaring huge raw values from overflowing SciPy's variance calculation.
        scale = max(map(abs, a + b)) or 1.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                oracle = stats.ttest_ind(np.asarray(a) / scale, np.asarray(b) / scale,
                                         equal_var=False, alternative="two-sided")
        result["warnings"] = [str(item.message) for item in caught]
    elif test == "mannwhitney":
        oracle = stats.mannwhitneyu(a, b, alternative="two-sided",
                                   method="asymptotic", use_continuity=True)
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            oracle = stats.ks_2samp(a, b, alternative="two-sided", method="asymp")
    if not np.isfinite(oracle.statistic) or not np.isfinite(oracle.pvalue):
        result.update(status="undefined", reason="SciPy returned a nonfinite statistic or p-value")
        return result
    result.update(status="ok", reason=None, statistic=float(oracle.statistic),
                  p_value=float(oracle.pvalue))
    return result
