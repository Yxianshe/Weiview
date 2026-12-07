"""No-pickle track graph archives, JSON provenance and stable-ID CSV tables."""
import csv
import json
from pathlib import Path

import numpy as np

from weiview.tracking.tracking_graph import _json_copy, normalize_tracks

__all__ = ["save_tracks", "load_tracks", "track_export_paths"]

_RECORD_KEYS = ("rows", "summary", "lineage", "track_meta")
_LINEAGE_FIELDS = ("parent_track_id", "child_track_id", "parent_observation_id",
                   "child_observation_id", "frame")


def _context(value):
    context = _json_copy({} if value is None else value)
    if not isinstance(context, dict):
        raise ValueError("track context must be a JSON-compatible dictionary")
    return context


def _table(path, rows, fields):
    columns = list(dict.fromkeys([*fields, *(key for row in rows for key in row)]))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, allow_nan=False)
                             if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})


def track_export_paths(path):
    archive = Path(path)
    if archive.suffix.lower() != '.npz':
        archive = Path(str(archive) + '.npz')
    stem = archive.with_suffix('')
    tables = tuple(Path(f'{stem}.{name}.csv') for name in ('points', 'edges', 'segments', 'lineage'))
    return archive, archive.with_suffix('.json'), *tables


def save_tracks(path, result, context=None):
    """Save a canonical snapshot and return the six written pathlib.Paths.

    Append .npz when absent. The archive contains float64 points, integer
    row-index edges and a Unicode JSON scalar named metadata (no object arrays).
    A .json manifest and .points/.edges/.segments/.lineage.csv tables accompany
    it. Edge tables use stable observation IDs. Context and track_meta.source
    are independent provenance records; callers bind them to the active dataset.
    """
    graph = normalize_tracks(result)
    metadata = dict(format="weiview.tracks", version=1, context=_context(context),
                    records={key: graph[key] for key in _RECORD_KEYS})
    text = json.dumps(metadata, ensure_ascii=False, allow_nan=False, indent=2)
    path, manifest, points_csv, edges_csv, segments_csv, lineage_csv = track_export_paths(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as stream:
        np.savez_compressed(stream, points=graph["points"], edges=graph["edges"], metadata=np.array(text))
    manifest.write_text(text, encoding="utf-8")
    files = [path, manifest]
    rows, points = graph["rows"], graph["points"]
    network=graph['track_meta'].get('topology')=='overlap_network'
    if network:
        outgoing=np.bincount(graph['edges'][:,0],minlength=len(rows))
        incoming=np.bincount(graph['edges'][:,1],minlength=len(rows))
    links = []
    for a, b in graph["edges"]:
        source, target = rows[a], rows[b]
        links.append(dict(source_observation_id=source["id"],
                          target_observation_id=target["id"],
                          source_track_id=source["track_id"],
                          target_track_id=target["track_id"],
                          source_frame=source["frame"], target_frame=target["frame"],
                          frame_interval=target["frame"]-source["frame"],
                          distance=float(np.hypot.reduce(points[b]-points[a])),
                          division=bool(outgoing[a]>1) if network else source["track_id"] != target["track_id"]))
        if network:
            merge=bool(incoming[b]>1)
            links[-1].update(merge=merge,link_type=3 if merge else 2 if outgoing[a]>1 else 1)
    for output, records, fields in (
            (points_csv, rows, ("id", "track_id", "frame", "point_index", "x", "y", "z")),
            (edges_csv, links, ("source_observation_id", "target_observation_id",
                              "source_track_id", "target_track_id", "source_frame",
                              "target_frame", "frame_interval", "distance", "division")),
            (segments_csv, graph["summary"], ("track_id", "length", "duration", "start_frame",
                                           "end_frame", "distance", "displacement", "missing", "speed",
                                           "parent_track_id", "lineage_id", "daughter_count")),
            (lineage_csv, graph["lineage"], _LINEAGE_FIELDS)):
        _table(output, records, fields)
        files.append(output)
    return files


def load_tracks(path):
    """Load our version-1 NPZ with allow_pickle=False, then validate topology.

    Returns {result, context}. Derived records are rebuilt from points, frames
    and edges; saved ID counters, source and display metadata survive unchanged.
    """
    try:
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(archive["metadata"].item())
            if (not isinstance(metadata, dict)
                    or metadata.get("format") != "weiview.tracks"
                    or isinstance(metadata.get("version"), bool)
                    or metadata.get("version") != 1):
                raise ValueError("unsupported tracking archive format or version")
            records = metadata["records"]
            result = {key: records[key] for key in _RECORD_KEYS}
            result.update(points=archive["points"], edges=archive["edges"])
            context = _context(metadata["context"])
    except (KeyError, TypeError, AttributeError, json.JSONDecodeError) as exc:
        raise ValueError("tracking archive is missing valid arrays, JSON records or context") from exc
    return dict(result=normalize_tracks(result), context=context)
