# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Quote-aware Spreadsheet-RL answer-position parsing and sheet-name resolution.

The upstream workbook metadata mixes valid ``'Sheet Name'!A1:B2`` tokens with
malformed variants such as ``'Sheet Name!'A1:B2``, ``'Sheet!A1:B2'``,
``'Sheet'!'A1:B2``, unquoted apostrophes, full-width colons, and row-only range
endpoints.  This module normalizes all of those forms without depending on
openpyxl so the converter and the grader agree on the declared ranges.
"""

from __future__ import annotations

import io
import re
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Iterator, Sequence

MAIN_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
SPREADSHEET_ERROR_VALUES = frozenset(
    {"#NULL!", "#DIV/0!", "#VALUE!", "#REF!", "#NAME?", "#NUM!", "#N/A", "#SPILL!", "#CALC!"}
)
SINGLE_CELL = re.compile(r"^([A-Za-z]+)(\d+)$")
CELL_RANGE = re.compile(r"^([A-Za-z]+)(\d+):([A-Za-z]+)(\d+)$")
ROW_END_RANGE = re.compile(r"^([A-Za-z]+)(\d+):(\d+)$")
FULLWIDTH_COLON = "\uff1a"
"""The corpus writes cell ranges with a full-width colon as often as with the ASCII one."""


def workbook_sheet_names(data: bytes) -> tuple[str, ...]:
    """Return the workbook's sheet names in workbook order."""
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = set(archive.namelist())
        rels: dict[str, str] = {}
        if "xl/_rels/workbook.xml.rels" in names:
            root = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
            for rel in root:
                rels[rel.attrib["Id"]] = rel.attrib["Target"]
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        sheet_names: list[str] = []
        for sheet in workbook.findall(".//m:sheets/m:sheet", MAIN_NS):
            rid = next((value for key, value in sheet.attrib.items() if key.endswith("}id")), None)
            _ = rels.get(rid or "")
            sheet_names.append(sheet.attrib["name"])
        return tuple(sheet_names)


def split_positions(answer_position: str) -> list[str]:
    """Split an answer-position string on commas outside quoted sheet names."""
    tokens: list[str] = []
    buffer: list[str] = []
    quote: str | None = None
    at_token_start = True
    index = 0
    while index < len(answer_position):
        character = answer_position[index]
        if quote is not None:
            buffer.append(character)
            if character == quote:
                if index + 1 < len(answer_position) and answer_position[index + 1] == quote:
                    buffer.append(answer_position[index + 1])
                    index += 2
                    continue
                quote = None
        elif character in ("'", '"') and at_token_start:
            quote = character
            buffer.append(character)
            at_token_start = False
        elif character == ",":
            token = "".join(buffer).strip()
            if token:
                tokens.append(token)
            buffer = []
            at_token_start = True
        else:
            buffer.append(character)
            if not character.isspace():
                at_token_start = False
        index += 1
    token = "".join(buffer).strip()
    if token:
        tokens.append(token)
    return tokens


def _split_unquoted(token: str) -> tuple[str | None, str]:
    if "!" not in token:
        return None, token
    sheet, remainder = token.split("!", 1)
    return sheet, remainder


def _strip_sheet_quotes(value: str) -> str:
    return value.strip().replace("\u00a0", " ").strip("'\"").strip().replace("''", "'").replace('""', '"')


def _closing_quote(text: str, start: int, quote: str) -> int:
    index = start
    while index < len(text):
        if text[index] == quote:
            if index + 1 < len(text) and text[index + 1] == quote:
                index += 2
                continue
            return index
        index += 1
    return -1


def normalize_range(cell_range: str) -> str:
    """Normalize a declared cell range to openpyxl's ``A1:B2`` shape."""
    value = cell_range.replace("\u00a0", " ").strip().strip("'\"").strip()
    value = value.replace(FULLWIDTH_COLON, ":").replace("$", "")
    if value.startswith("!"):
        value = value[1:].strip()
    row_end = ROW_END_RANGE.fullmatch(value)
    if row_end:
        column, start_row, end_row = row_end.groups()
        return f"{column.upper()}{start_row}:{column.upper()}{end_row}"
    if CELL_RANGE.fullmatch(value) or SINGLE_CELL.fullmatch(value):
        return value.upper()
    return value


def parse_position(token: str, default_sheet: str) -> tuple[str, str]:
    """Parse one answer-position token into ``(sheet, cell_range)``."""
    text = token.replace("\u00a0", " ").strip()
    text = text.replace(FULLWIDTH_COLON, ":")
    raw_sheet: str | None = None
    remainder = ""
    if text and text[0] in ("'", '"'):
        quote = text[0]
        close = _closing_quote(text, 1, quote)
        if close != -1:
            inside = text[1:close]
            after = text[close + 1 :].strip()
            if after.startswith("!"):
                raw_sheet = inside
                remainder = after[1:]
            elif inside.endswith("!"):
                raw_sheet = inside[:-1]
                remainder = after
            elif "!" in inside:
                raw_sheet, tail = inside.split("!", 1)
                remainder = tail + after
            else:
                raw_sheet = inside
                remainder = after.lstrip("!")
        else:
            raw_sheet, remainder = _split_unquoted(text[1:])
    else:
        raw_sheet, remainder = _split_unquoted(text)
    if raw_sheet is not None:
        raw_sheet = _strip_sheet_quotes(raw_sheet)
        if raw_sheet.endswith("!"):
            raw_sheet = _strip_sheet_quotes(raw_sheet[:-1])
        raw_sheet = raw_sheet.strip()
    remainder = (remainder or "").strip()
    while remainder and remainder[0] in ("'", '"'):
        quote = remainder[0]
        if len(remainder) >= 2 and remainder[-1] == quote:
            remainder = remainder[1:-1].strip()
        else:
            remainder = remainder[1:].strip()
    remainder = remainder.strip("'\"").strip()
    if "!" in remainder:
        prefix, tail = remainder.split("!", 1)
        prefix_clean = _strip_sheet_quotes(prefix)
        if raw_sheet is not None and prefix_clean.casefold() == raw_sheet.casefold():
            remainder = tail.strip()
    if raw_sheet is None and "!" in remainder:
        raw_sheet, remainder = _split_unquoted(remainder)
        raw_sheet = _strip_sheet_quotes(raw_sheet or "")
    sheet = raw_sheet if raw_sheet else default_sheet
    return _strip_sheet_quotes(sheet), normalize_range(remainder)


def resolve_sheet_name(requested: str, sheet_names: Sequence[str], *, fallback_single: bool = True) -> str:
    """Resolve a declared sheet name to the workbook's actual sheet name."""
    if not sheet_names:
        return _strip_sheet_quotes(requested)
    cleaned = _strip_sheet_quotes(requested)
    if not cleaned:
        return sheet_names[0]
    if cleaned in sheet_names:
        return cleaned
    folded = cleaned.casefold()
    for candidate in sheet_names:
        if candidate.casefold() == folded:
            return candidate
    compact = re.sub(r"\s+", "", cleaned).casefold()
    matches = [candidate for candidate in sheet_names if re.sub(r"\s+", "", candidate).casefold() == compact]
    if len(matches) == 1:
        return matches[0]
    prefix_matches = [
        candidate
        for candidate in sheet_names
        if "," in candidate and candidate.split(",", 1)[0].strip().casefold() == folded
    ]
    if len(prefix_matches) == 1:
        return prefix_matches[0]
    if fallback_single and len(sheet_names) == 1:
        return sheet_names[0]
    return cleaned


def parse_answer_positions(answer_position: str, sheet_names: Sequence[str]) -> list[tuple[str, str]]:
    """Parse and resolve every declared answer position."""
    default_sheet = sheet_names[0] if sheet_names else ""
    positions: list[tuple[str, str]] = []
    for token in split_positions(answer_position):
        sheet, cell_range = parse_position(token, default_sheet)
        positions.append((resolve_sheet_name(sheet, sheet_names), cell_range))
    return positions


def format_position(sheet: str, cell_range: str) -> str:
    escaped = sheet.replace("'", "''")
    return f"'{escaped}'!{cell_range}"


def format_positions(positions: Sequence[tuple[str, str]]) -> str:
    return ",".join(format_position(sheet, cell_range) for sheet, cell_range in positions)


def iter_merged_positions(cells: dict[tuple[str, int, int], None]) -> list[tuple[str, str]]:
    """Merge changed cells into a small set of rectangular ranges.

    ``cells`` maps ``(sheet, column, row)`` to ``None``.  The merge first forms
    horizontal runs per row, then joins identical-column runs across adjacent
    rows.  This keeps repaired answer positions compact without including
    unchanged cells that would give a no-op submission partial credit.
    """
    by_sheet: dict[str, dict[int, list[int]]] = {}
    for sheet, column, row in cells:
        by_sheet.setdefault(sheet, {}).setdefault(row, []).append(column)
    positions: list[tuple[str, str]] = []
    for sheet in sorted(by_sheet):
        runs_by_rows: list[tuple[int, int, int, int]] = []
        for row in sorted(by_sheet[sheet]):
            columns = sorted(set(by_sheet[sheet][row]))
            start = columns[0]
            previous = columns[0]
            for column in columns[1:]:
                if column == previous + 1:
                    previous = column
                    continue
                runs_by_rows.append((start, previous, row, row))
                start = column
                previous = column
            runs_by_rows.append((start, previous, row, row))
        # Join identical-column runs on adjacent rows.
        used = [False] * len(runs_by_rows)
        merged: list[tuple[int, int, int, int]] = []
        for index, (c1, c2, r1, r2) in enumerate(runs_by_rows):
            if used[index]:
                continue
            used[index] = True
            end_row = r2
            for next_index in range(index + 1, len(runs_by_rows)):
                nc1, nc2, nr1, nr2 = runs_by_rows[next_index]
                if not used[next_index] and nc1 == c1 and nc2 == c2 and nr1 == end_row + 1:
                    used[next_index] = True
                    end_row = nr2
            merged.append((c1, c2, r1, end_row))
        for c1, c2, r1, r2 in sorted(merged, key=lambda item: (item[2], item[0], item[3])):
            start = f"{column_letters(c1)}{r1}"
            end = f"{column_letters(c2)}{r2}"
            cell_range = start if start == end else f"{start}:{end}"
            positions.append((sheet, cell_range))
    return positions


def column_index(letters: str) -> int:
    total = 0
    for character in letters.upper():
        total = total * 26 + ord(character) - 64
    return total


def column_letters(index: int) -> str:
    letters = ""
    while index:
        index, remainder = divmod(index - 1, 26)
        letters = chr(65 + remainder) + letters
    return letters


def coordinate(cell: str) -> tuple[int, int]:
    match = SINGLE_CELL.fullmatch(cell)
    if match is None:
        raise ValueError(f"invalid cell coordinate: {cell}")
    return column_index(match.group(1)), int(match.group(2))


def expand_range(cell_range: str) -> Iterator[str]:
    if ":" in cell_range:
        start, end = cell_range.split(":", 1)
    else:
        start = end = cell_range
    c1, r1 = coordinate(start)
    c2, r2 = coordinate(end)
    for row in range(min(r1, r2), max(r1, r2) + 1):
        for column in range(min(c1, c2), max(c1, c2) + 1):
            yield f"{column_letters(column)}{row}"
