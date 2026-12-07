"""Sparse scalar metadata over borrowed contact-measurement rows."""

from bisect import bisect_left, bisect_right


class ContactIndex:
    """Index valid generated rows once; retain row identity and input ordering.

    Indexed id/track_id/frame fields must remain unchanged for this index's
    lifetime. Rebuild when measurements change; other payloads stay borrowed.
    """

    def __init__(self, rows):
        by_frame, self._by_id, tracks = {}, {}, {}
        for position, row in enumerate(rows):
            frame, track = row['frame'], row['track_id']
            by_frame.setdefault(frame, []).append(row)
            self._by_id[row['id']] = row
            tracks.setdefault(track, []).append((frame, position, row))
        self._by_frame = {frame: tuple(group) for frame, group in by_frame.items()}
        self._tracks = {}
        for track, samples in tracks.items():
            samples.sort(key=lambda sample: (sample[0], sample[1]))
            self._tracks[track] = (
                tuple(frame for frame, _, _ in samples),
                tuple((position, row) for _, position, row in samples),
            )

    def frame_rows(self, frame):
        """Return original rows at this exact frame, in original input order."""
        return self._by_frame.get(frame, ())

    def observation(self, identity):
        """Return the borrowed row with this exact observation ID, or None."""
        return self._by_id.get(identity)

    def track_rows(self, ids):
        """Return the union of selected tracks in original input order."""
        matches = []
        for track in set(ids):
            samples = self._tracks.get(track)
            if samples is not None:
                matches.extend(samples[1])
        matches.sort(key=lambda sample: sample[0])
        return [row for _, row in matches]

    def event_rows(self, events):
        """Return selected inclusive event intervals, unioned per track."""
        intervals = {}
        for event in events:
            intervals.setdefault(event['track_id'], []).append(
                (event['start_frame'], event['end_frame']))
        matches = []
        for track, ranges in intervals.items():
            samples = self._tracks.get(track)
            if samples is None:
                continue
            merged = []
            for start, end in sorted(ranges):
                if merged and start <= merged[-1][1] + 1:
                    merged[-1] = (merged[-1][0], max(merged[-1][1], end))
                else:
                    merged.append((start, end))
            frames, positioned_rows = samples
            for start, end in merged:
                first = bisect_left(frames, start)
                stop = bisect_right(frames, end)
                matches.extend(positioned_rows[first:stop])
        matches.sort(key=lambda sample: sample[0])
        return [row for _, row in matches]