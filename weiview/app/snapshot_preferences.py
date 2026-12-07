"""Snapshot preference metadata; no rendering, persistence, or filesystem IO."""
from collections.abc import Mapping, Sequence
from numbers import Integral
from pathlib import Path


def _integer(value, name, maximum=None):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError(f'{name} must be an integer')
    value = int(value)
    if value < 1 or (maximum is not None and value > maximum):
        raise ValueError(f'{name} is outside its supported range')
    return value


def normalize_preferences(mapping=None):
    """Return a fresh canonical version-1 profile, rejecting invalid metadata."""
    profile = {
        'version': 1,
        'size_mode': 'window',
        'width': 1920,
        'height': 1080,
        'dpi': 300,
        'format': 'tiff',
        'transparent': False,
        'auto_open': False,
        'remember_directory': False,
        'directory': '',
    }
    if mapping is not None:
        if not isinstance(mapping, Mapping):
            raise TypeError('preferences must be a mapping or None')
        unknown = mapping.keys() - profile.keys()
        if unknown:
            raise ValueError(f'unknown preference fields: {unknown!r}')
        profile.update(mapping)

    profile['version'] = _integer(profile['version'], 'version')
    if profile['version'] != 1:
        raise ValueError('unsupported snapshot preference version')
    if not isinstance(profile['size_mode'], str):
        raise TypeError('size_mode must be a string')
    if profile['size_mode'] not in ('window', 'fixed'):
        raise ValueError('size_mode must be window or fixed')
    for name in ('width', 'height'):
        profile[name] = _integer(profile[name], name)
    if not isinstance(profile['format'], str):
        raise TypeError('format must be a string')
    if profile['format'] not in ('tiff', 'png', 'jpeg'):
        raise ValueError('format must be tiff, png or jpeg')
    profile['dpi'] = _integer(profile['dpi'], 'dpi', maximum=9600)
    for name in ('transparent', 'auto_open', 'remember_directory'):
        if type(profile[name]) is not bool:
            raise TypeError(f'{name} must be a bool')
    if not isinstance(profile['directory'], str):
        raise TypeError('directory must be a string')
    profile['directory'] = profile['directory'].strip()
    if profile['remember_directory']:
        if not profile['directory'] or not Path(profile['directory']).is_absolute():
            raise ValueError('remembered directory must be a nonempty absolute path')
    return profile


def resolve_size(profile, window_size):
    """Return positive Python integer pixels from window metadata or custom draft.

    Both window dimensions are validated even when the fixed size is selected.
    The caller supplies physical pixels; this function does no DPR scaling.
    """
    profile = normalize_preferences(profile)
    if isinstance(window_size, (str, bytes, bytearray)) or not isinstance(window_size, Sequence):
        raise TypeError('window_size must be a sequence of two integers')
    if len(window_size) != 2:
        raise ValueError('window_size must contain width and height')
    width = _integer(window_size[0], 'window width')
    height = _integer(window_size[1], 'window height')
    if profile['size_mode'] == 'window':
        return width, height
    return profile['width'], profile['height']
