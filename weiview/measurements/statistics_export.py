"""Portable scientific tables; no Qt, COM, or changes to scientific inputs.

See docs/STATISTICS_EXPORT.md for the typed XML v1 and cell encodings.
"""
from collections.abc import Mapping, Sequence
import csv
import json
import math
import os
from pathlib import Path
import re
import tempfile
import xml.etree.ElementTree as ET

import numpy as np


_LIMITS = {'xls': (65536, 256), 'xlsx': (1048576, 16384)}
_BAD_XML = re.compile('[^\x09\x0a\x0d\x20-\ud7ff\ue000-\ufffd\U00010000-\U0010ffff]')


def _scalar(value):
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f'unsupported value type {type(value).__name__}')


def _json_value(value):
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, dict):
        if any(not isinstance(k, str) for k in value):
            raise TypeError('metadata object keys must be strings')
        return {k: _json_value(v) for k, v in value.items()}
    return _scalar(value)


def _cell(value):
    if isinstance(value, (list, tuple, dict)):
        return 'json', json.dumps(_json_value(value), ensure_ascii=False,
                                 separators=(',', ':'), allow_nan=False)
    value = _scalar(value)
    if value is None:
        return 'null', None
    if isinstance(value, bool):
        return 'bool', value
    if isinstance(value, int):
        return 'int', value
    if isinstance(value, float):
        return 'float', value
    return 'str', value


def _text_check(value, fmt):
    # Encoding explicitly catches unpaired surrogates before opening any output.
    value.encode('utf-8')
    if fmt != 'csv' and _BAD_XML.search(value):
        raise ValueError('text contains a character outside the XML 1.0 repertoire')
    if fmt in _LIMITS and len(value.encode('utf-16-le')) // 2 > 32767:
        raise ValueError('Excel cell text exceeds 32767 UTF-16 characters')


def _preflight(rows, fmt):
    if fmt in _LIMITS and len(rows) + 1 > _LIMITS[fmt][0]:
        raise ValueError(f'{fmt} row limit {_LIMITS[fmt][0]} includes the header row')
    columns = {}
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f'row {index + 1} must be a mapping')
        for key, value in row.items():
            if not isinstance(key, str):
                raise TypeError(f'row {index + 1} field names must be strings')
            if key not in columns:
                _text_check(key, fmt)
                columns[key] = None
                if fmt in _LIMITS and len(columns) > _LIMITS[fmt][1]:
                    raise ValueError(f'{fmt} column limit {_LIMITS[fmt][1]} exceeded')
            try:
                _, converted = _cell(value)
                if isinstance(converted, str):
                    _text_check(converted, fmt)
            except (TypeError, ValueError, RecursionError) as exc:
                raise ValueError(f'row {index + 1}, column {key!r}: {exc}') from exc
    return list(columns)


def _tabular(value, *, excel=False):
    kind, converted = _cell(value)
    if not excel:
        # csv's legacy scalar formatting calls str on the original NumPy
        # scalar (float32(.1) is '0.1', not the expanded Python float).
        return converted if kind == 'json' else value
    value = converted
    if kind == 'float' and not math.isfinite(value):
        return str(value)
    if excel and kind == 'int' and abs(value) >= 10**15:
        return str(value)
    return value


def _write_csv(path, rows, columns):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([_tabular(row.get(k)) for k in columns])


def _write_xls(path, rows, columns):
    import xlwt
    book = xlwt.Workbook(encoding='utf-8')
    sheet = book.add_sheet('Statistics')
    for c, key in enumerate(columns):
        sheet.write(0, c, key)
    for r, row in enumerate(rows, 1):
        for c, key in enumerate(columns):
            sheet.write(r, c, _tabular(row.get(key), excel=True))
    book.save(str(path))


def _write_xlsx(path, rows, columns):
    from openpyxl import Workbook
    from openpyxl.cell import WriteOnlyCell
    from openpyxl.worksheet._writer import WorksheetWriter
    from openpyxl.writer.excel import ExcelWriter
    from zipfile import ZipFile, ZIP_DEFLATED

    class LocalWorksheetWriter(WorksheetWriter):
        # openpyxl 3.1.5's default cleanup removes an ALL_TEMP_FILES entry.
        # An explicit out is never registered there; keep this export local.
        def cleanup(self):
            Path(self.out).unlink(missing_ok=True)

    book = Workbook(write_only=True)
    sheet = book.create_sheet('Statistics')
    writer = LocalWorksheetWriter(sheet, out=str(path.parent / 'worksheet.xml'))
    sheet._writer = writer
    try:
        writer.write_top()

        def cells(values):
            for value in values:
                cell = WriteOnlyCell(sheet, value=value)
                if isinstance(value, str):
                    cell.data_type = 's'  # '=...' and '#N/A' are literal text.
                yield cell

        if columns:
            sheet.append(cells(columns))
        for row in rows:
            sheet.append(cells(_tabular(row.get(k), excel=True) for k in columns))
        # A context-managed archive also closes on writer/save exceptions.
        with ZipFile(path, 'w', ZIP_DEFLATED, allowZip64=True) as archive:
            ExcelWriter(book, archive).save()
    finally:
        if not sheet.closed:
            sheet.close()
        writer.close()
        writer.cleanup()


def _write_xml(path, rows, columns):
    with path.open('wb') as stream:
        stream.write(b'<?xml version="1.0" encoding="utf-8"?>\n<weiview-statistics version="1">')
        header = ET.Element('columns')
        for name in columns:
            ET.SubElement(header, 'column', name=name)
        stream.write(ET.tostring(header, encoding='utf-8'))
        stream.write(b'<rows>')
        for row in rows:
            element = ET.Element('row')
            for key in columns:
                kind, value = _cell(row.get(key))
                cell = ET.SubElement(element, 'cell', type=kind)
                if value is not None:
                    cell.text = str(value).lower() if kind == 'bool' else str(value)
            # Preserve CR rather than XML's literal newline normalization.
            stream.write(ET.tostring(element, encoding='utf-8').replace(b'\r', b'&#13;'))
        stream.write(b'</rows></weiview-statistics>')


def export_statistics(path, rows, *, format=None):
    """Write csv/xls/xlsx/xml atomically and return the caller's Path.

    All output intermediates, including worksheet XML, are confined to a
    unique child of path.parent/'temp'. Only that child's exact files are
    removed. A newly created, still empty temp root is removed too.
    """
    path = Path(path)
    fmt = path.suffix[1:] if format is None else format
    if fmt not in ('csv', 'xls', 'xlsx', 'xml'):
        raise ValueError(f'unsupported statistics format/extension {fmt!r}')
    # Keep the original sequence; one-shot iterables need only row references.
    if not isinstance(rows, Sequence):
        rows = tuple(rows)
    columns = _preflight(rows, fmt)
    temp_root = path.parent / 'temp'
    created_root = False
    stage = None
    try:
        while stage is None:
            try:
                temp_root.mkdir()
                created_root = True
            except FileExistsError:
                pass
            try:
                stage = Path(tempfile.mkdtemp(prefix='weiview-statistics-', dir=temp_root))
            except FileNotFoundError:
                # Another export can remove its empty root between mkdir and
                # mkdtemp. Once our child exists, that root cannot be removed.
                if not path.parent.is_dir():
                    raise
        output = stage / ('statistics.' + fmt)
        {'csv': _write_csv, 'xls': _write_xls, 'xlsx': _write_xlsx, 'xml': _write_xml}[fmt](output, rows, columns)
        os.replace(output, path)
    finally:
        if stage is not None:
            for name in ('worksheet.xml', 'statistics.' + fmt):
                (stage / name).unlink(missing_ok=True)
            stage.rmdir()
        if created_root:
            try:
                temp_root.rmdir()
            except OSError:
                # A different export/user may have populated this shared root.
                pass
    return path
