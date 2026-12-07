"""Bounded source references and edited PNG previews in host-owned QSettings."""
import base64
import binascii
import json
import math
import os
from pathlib import Path
import time

import numpy as np
from PyQt5 import QtCore, QtGui


_SETTINGS_KEY = 'arena/history'
_ENTRY_LIMIT = 24
_PREVIEW_EDGE = 192
_PNG_BYTES = 131072
_METADATA_CHARS = 16384
_SETTINGS_CHARS = 5 * 1024 * 1024
FLIM_TIME_FOLDER_LABEL = 'FLIM 时间文件夹'


def arena_source_key(path, series_key=''):
    """Case-normalized absolute source and explicit series identity; no hashing."""
    return os.path.normcase(str(Path(path).expanduser().resolve())), _series(series_key)


def flim_time_value_source(entry):
    binding = entry['display_metadata'].get('scalar_display')
    if isinstance(binding, dict) and binding.get('time_series'):
        source = binding.get('value_source')
        if isinstance(source, str):
            return source
    return ''


def _series(value):
    if not isinstance(value, (str, int)) or isinstance(value, bool):
        raise TypeError('series_key must be a string or integer')
    value = str(value)
    if len(value) > 256:
        raise ValueError('series_key exceeds 256 characters')
    return value


def _metadata(value):
    if not isinstance(value, dict):
        raise TypeError('display_metadata must be a JSON object, without scientific arrays')
    serialized = json.dumps(value, ensure_ascii=False, allow_nan=False)
    if len(serialized) > _METADATA_CHARS:
        raise ValueError('display_metadata exceeds 16384 characters')
    # Detach nested colors/channel lists from the host's mutable display state.
    return json.loads(serialized)


def _kind(path):
    if path.is_dir():
        return 'folder'
    return 'project' if path.suffix.lower() == '.weiview' else 'dataset'


def _encode_preview(rgb):
    array = np.asarray(rgb)
    if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3 or not all(array.shape):
        raise ValueError('rgb must be a nonempty H x W x 3 uint8 display snapshot')
    # Subsample before making a contiguous copy: never retain/copy a full volume
    # or even a large display snapshot into the persistent-preview working set.
    stride = max(1, math.ceil(max(array.shape[:2]) / _PREVIEW_EDGE))
    pixels = np.ascontiguousarray(array[::stride, ::stride])
    height, width = pixels.shape[:2]
    image = QtGui.QImage(pixels.data, width, height, pixels.strides[0], QtGui.QImage.Format_RGB888)
    target = QtCore.QSize(array.shape[1], array.shape[0]).scaled(
        _PREVIEW_EDGE, _PREVIEW_EDGE, QtCore.Qt.KeepAspectRatio)
    if max(array.shape[:2]) > _PREVIEW_EDGE:
        image = image.scaled(target, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
    data = QtCore.QByteArray()
    buffer = QtCore.QBuffer(data)
    buffer.open(QtCore.QIODevice.WriteOnly)
    if not image.save(buffer, 'PNG'):
        raise ValueError('Could not encode edited preview as PNG')
    if data.size() > _PNG_BYTES:
        raise ValueError('Edited preview exceeds 128 KiB')
    return base64.b64encode(bytes(data)).decode('ascii')


def arena_preview_image(encoded):
    """Read a small PNG; corrupt or oversized previews leave the source intact."""
    if not isinstance(encoded, str) or not encoded or len(encoded) > 4 * math.ceil(_PNG_BYTES / 3):
        return QtGui.QImage()
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        return QtGui.QImage()
    data = QtCore.QByteArray(raw)
    buffer = QtCore.QBuffer(data)
    buffer.open(QtCore.QIODevice.ReadOnly)
    reader = QtGui.QImageReader(buffer, b'PNG')
    size = reader.size()
    if not size.isValid() or size.isEmpty() or max(size.width(), size.height()) > _PREVIEW_EDGE:
        return QtGui.QImage()
    return reader.read()


class ArenaHistory:
    """Small JSON entries plus base64 PNGs; never opens scientific source pixels.

    Call from the browser's GUI thread. The host owns settings and snapshots.
    Ordering records successful opens; a display edit changes only that entry.
    """
    def __init__(self, settings, *, max_entries=24):
        self.settings = settings
        self.max_entries = max(1, min(_ENTRY_LIMIT, int(max_entries)))
        self.entries = []
        raw = settings.value(_SETTINGS_KEY, '')
        if not isinstance(raw, str) or len(raw) > _SETTINGS_CHARS:
            return
        try:
            payload = json.loads(raw)
        except (ValueError, RecursionError):
            return
        if not isinstance(payload, list):
            return
        seen = set()
        for value in payload:
            try:
                if not isinstance(value, dict) or not isinstance(value.get('path'), str):
                    continue
                if not value['path'] or len(value['path']) > 4096:
                    continue
                path = Path(value['path']).expanduser().resolve()
                series_key = _series(value.get('series_key', ''))
                key = arena_source_key(path, series_key)
                if key in seen:
                    continue
                metadata = _metadata(value.get('display_metadata', {}))
                kind = value.get('kind')
                if kind not in ('dataset', 'folder', 'project'):
                    kind = _kind(path)
                encoded = value.get('preview_png', '')
                if arena_preview_image(encoded).isNull():
                    encoded = ''
                updated = value.get('updated_ns', 0)
                self.entries.append(dict(path=str(path), series_key=series_key, kind=kind,
                                         display_metadata=metadata, preview_png=encoded,
                                         updated_ns=updated if isinstance(updated, int) else 0))
                seen.add(key)
            except (OSError, TypeError, ValueError, RecursionError):
                # Preferences are an external boundary. A broken row must not
                # hide another valid source or prevent the next successful open.
                continue
            if len(self.entries) == self.max_entries:
                break

    def _find(self, path, series_key):
        key = arena_source_key(path, series_key)
        return next((entry for entry in self.entries
                     if arena_source_key(entry['path'], entry['series_key']) == key), None)

    def flim_time_series_key(self, intensity_path, lifetime_path):
        intensity = arena_source_key(intensity_path)[0]
        lifetime = arena_source_key(lifetime_path)[0]
        used = set()
        for entry in self.entries:
            if os.path.normcase(entry['path']) != intensity:
                continue
            key = entry['series_key']
            used.add(key)
            previous = flim_time_value_source(entry)
            if previous and arena_source_key(previous)[0] == lifetime:
                return key
        key = FLIM_TIME_FOLDER_LABEL
        index = 2
        while key in used:
            key = f'{FLIM_TIME_FOLDER_LABEL} · {index}'
            index += 1
        return key

    def _save(self):
        self.settings.setValue(_SETTINGS_KEY, json.dumps(self.entries, ensure_ascii=False, allow_nan=False))
        self.settings.sync()
        if self.settings.status() != QtCore.QSettings.NoError:
            raise OSError('Could not save Arena recent-source preferences')

    def remember_opened(self, path, display_metadata=None, rgb=None, *, series_key=''):
        path = Path(path).expanduser().resolve()
        series_key = _series(series_key)
        previous = self._find(path, series_key)
        metadata = _metadata(display_metadata) if display_metadata is not None else (
            previous['display_metadata'] if previous else {})
        encoded, stamp = (previous['preview_png'], previous['updated_ns']) if previous else ('', 0)
        if rgb is not None:
            try:
                encoded = _encode_preview(rgb)
            except (TypeError, ValueError):
                pass
            else:
                stamp = time.time_ns()
        entry = dict(path=str(path), series_key=series_key, kind=_kind(path), display_metadata=metadata,
                     preview_png=encoded, updated_ns=stamp)
        if previous is not None:
            self.entries.remove(previous)
        self.entries.insert(0, entry)
        del self.entries[self.max_entries:]
        self._save()
        return True

    def update_preview(self, path, rgb, display_metadata=None, *, series_key=''):
        entry = self._find(path, series_key)
        if entry is None:
            return False
        metadata = _metadata(display_metadata) if display_metadata is not None else entry['display_metadata']
        encoded = _encode_preview(rgb)
        entry.update(display_metadata=metadata, preview_png=encoded, updated_ns=time.time_ns())
        self._save()
        return True
