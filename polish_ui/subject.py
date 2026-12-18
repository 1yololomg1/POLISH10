"""The depth an item is about. D29, D100, UXC5.

Presentation only: the interval is read from the finding and the run, and
nothing is recorded. The first rule that applies wins.

Structure
---------
subject_interval
    Top and bottom depth in the file's depth unit, or None.
subject_words
    The sentence for the record and the refusals card.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass

from polish.model.ids import CurveRef, SampleRef
from polish_ui import wording

# s04_validity.py writes these three keys. depth_at_start and depth_at_end
# are the tool-absence gap (lines 1024-1025). sample_indexes is JSON text of
# a list of ints for suspicious samples (line 948).
_DEPTH_AT_START = "depth_at_start"
_DEPTH_AT_END = "depth_at_end"
_SAMPLE_INDEXES = "sample_indexes"


@dataclass(frozen=True)
class _Subject:
    """Which rule matched, the interval it gave, and the curve columns it names."""

    kind: str
    interval: tuple[float, float] | None
    columns: tuple[int, ...]


def subject_interval(finding: object, run: object) -> tuple[float, float] | None:
    """Top and bottom depth of this item, or None. D29, UXC5.

    None means the item is the whole file, or it is about curves that have
    no measured samples. Depths are in the file's depth unit.
    """

    return _classify(finding, run).interval


def subject_words(finding: object, run: object, mnemonics: Mapping[int, str]) -> str:
    """The item's subject in words. D100, UXC5.

    ``mnemonics`` maps a column to the original mnemonic, as the queue does.
    Depth numbers use the same ``g`` format as the sample record.
    """

    subject = _classify(finding, run)
    if subject.kind == "file":
        return wording.WHOLE_FILE
    names = ", ".join(mnemonics[column] for column in subject.columns if column in mnemonics)
    if subject.interval is None:
        if subject.kind == "curves":
            if names:
                return f"{names}, {wording.NO_MEASURED_SAMPLES}"
            return wording.NO_MEASURED_SAMPLES
        return names if names else wording.WHOLE_FILE
    top, bottom = subject.interval
    unit = _unit(run)
    span = f"{top:g} to {bottom:g} {unit}".rstrip()
    if names:
        return f"{names}, {span}"
    return span


def _classify(finding: object, run: object) -> _Subject:
    """The first subject rule that applies. D29, UXC5."""

    refs = finding.subject_refs
    samples = [ref for ref in refs if isinstance(ref, SampleRef)]
    curves = [ref for ref in refs if isinstance(ref, CurveRef)]
    if samples:
        columns = _unique(ref.curve_ref.column_index for ref in samples)
        grid = _grid(run)
        if grid is None:
            return _Subject("samples", None, columns)
        depths = [float(grid[ref.sample_index]) for ref in samples]
        return _Subject("samples", (min(depths), max(depths)), columns)
    fields = finding.evidence.as_dict()
    if _DEPTH_AT_START in fields and _DEPTH_AT_END in fields:
        start = _number(fields[_DEPTH_AT_START])
        end = _number(fields[_DEPTH_AT_END])
        if start is not None and end is not None:
            low, high = (start, end) if start <= end else (end, start)
            return _Subject("depths", (low, high), _unique(ref.column_index for ref in curves))
    indexes = _index_list(fields.get(_SAMPLE_INDEXES))
    if indexes is not None:
        columns = _unique(ref.column_index for ref in curves)
        grid = _grid(run)
        if grid is None:
            return _Subject("indexes", None, columns)
        depths = [float(grid[index]) for index in indexes]
        return _Subject("indexes", (min(depths), max(depths)), columns)
    if curves:
        columns = _unique(ref.column_index for ref in curves)
        return _Subject("curves", _measured(run, columns), columns)
    return _Subject("file", None, ())


def _unique(columns) -> tuple[int, ...]:
    seen: list[int] = []
    for column in columns:
        if column not in seen:
            seen.append(column)
    return tuple(seen)


def _grid(run: object):
    """The depth grid, or None when this run has no dataset."""

    if run is None:
        return None
    ingest = getattr(run, "ingest", None)
    dataset = None if ingest is None else getattr(ingest, "dataset", None)
    if dataset is None:
        return None
    return dataset.grid.values


def _unit(run: object) -> str:
    if run is None:
        return ""
    ingest = getattr(run, "ingest", None)
    dataset = None if ingest is None else getattr(ingest, "dataset", None)
    if dataset is None:
        return ""
    unit = dataset.grid.unit
    return unit if isinstance(unit, str) else ""


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _index_list(value: object) -> list[int] | None:
    """A JSON list of ints, or None when the value is not that."""

    if not isinstance(value, str) or value.strip() == "":
        return None
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return None
    if type(parsed) is not list or not parsed:
        return None
    if any(type(item) is not int for item in parsed):
        return None
    return parsed


def _measured(run: object, columns: tuple[int, ...]) -> tuple[float, float] | None:
    """Lowest start to highest last of the curves that were measured. D49.

    None when Stage 4 did not run, or no listed curve has measured samples.
    """

    if run is None:
        return None
    validity = getattr(run, "validity", None)
    if validity is None:
        return None
    starts: list[float] = []
    ends: list[float] = []
    for column in columns:
        interval = validity.curves[column].measured_interval
        if interval is None:
            continue
        starts.append(float(interval.depth_at_start))
        ends.append(float(interval.depth_at_last))
    if not starts:
        return None
    return (min(starts), max(ends))
