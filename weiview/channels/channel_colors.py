"""Conventional display colors from explicitly named channel dyes."""

import re


_ALEXA = r'(?:alexa(?:[\s_-]*fluor)?|af)[\s_-]*'
_COLOR_RULES = (
    (rf'e?gfp|fitc|{_ALEXA}488', (0.0, 1.0, 0.0)),
    (rf'tritc|cy[\s_-]*3|{_ALEXA}561', (1.0, 0.5, 0.0)),
    (rf'rfp|mcherry|texas[\s_-]*red|{_ALEXA}(?:568|594)', (1.0, 0.0, 0.0)),
    (r'dapi|hoechst(?:[\s_-]*(?:33258|33342|34580))?', (0.0, 0.0, 1.0)),
    (r'e?cfp', (0.0, 1.0, 1.0)),
    (r'e?yfp', (1.0, 1.0, 0.0)),
    (rf'cy[\s_-]*5|{_ALEXA}647', (1.0, 0.0, 1.0)),
)
_COLOR_PATTERNS = tuple(
    (re.compile(rf'(?<![a-z0-9])(?:{dyes})(?![a-z0-9]|\.\d)', re.IGNORECASE), rgb)
    for dyes, rgb in _COLOR_RULES
)


def channel_color(
    name: str | None,
    fallback: tuple[float, float, float] | list[float],
) -> tuple[float, float, float] | list[float]:
    """Return a display RGB tuple for a named dye, or the original fallback.

    Matching ignores case and requires delimited dye names. Missing, unknown
    or conflicting dye labels retain ``fallback`` without copying or mutation.
    Call only when initializing channel colors, using actual channel metadata;
    saved project colors and manual display choices belong to the caller.
    """
    if not name:
        return fallback

    selected = None
    for pattern, rgb in _COLOR_PATTERNS:
        if pattern.search(name):
            if selected is not None and selected != rgb:
                return fallback
            selected = rgb
    return selected if selected is not None else fallback
