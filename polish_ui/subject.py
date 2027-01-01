"""The depth an item is about. D29, D100, UXC5.

Presentation only: the interval is read from the finding and the run, and
nothing is recorded. The first rule that applies wins.

Structure
---------
classify_subject
    Which rule matched, including Stage 4 not run and no measured samples.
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
class SubjectClass:
    """Which rule matched, the interval it gave, and the curve columns it names. D29, UXC5.

    ``kind`` ``not_run`` means the item names curves and Stage 4 did not run.
    ``no_measured`` means Stage 4 ran and none of those curves has a measured
    interval. ``file`` is the whole file. The other kinds may carry an interval.
    """

    kind: str
    interval: tuple[float, float] | None
    columns: tuple[int, ...]


def classify_subject(finding: object, run: object) -> SubjectClass:
    """The first subject rule that applies. D29, UXC5.

    Callers that choose a sentence, including G, use ``kind`` from this
    result. They do not inspect the wording of the sentence.
    """

    return _classify(finding, run)


def subject_interval(finding: object, run: object) -> tuple[float, float] | None:
    """Top and bottom depth of this item, or None. D29, UXC5.

    None means the item is the whole file, Stage 4 did not run, or the curves
    have no measured samples. Depths are in the file's depth unit.
    """

    return classify_subject(finding, run).interval


def subject_words(finding: object, run: object, mnemonics: Mapping[int, str]) -> str:
    """The item's subject in words. D100, UXC5.

    ``mnemonics`` maps a column to the original mnemonic, as the queue does.
    Depth numbers use the same ``g`` format as the sample record. One depth,
    top equal to bottom, is written once. ``NO_MEASURED_SAMPLES`` is used
    only when Stage 4 ran and none of the curves has a measured interval.
    When Stage 4 did not run, the words are the mnemonics alone.
    """

    subject = classify_subject(finding, run)
    if subject.kind == "file":
        return wording.WHOLE_FILE
    names = ", ".join(mnemonics[column] for column in subject.columns if column in mnemonics)
    if subject.kind == "not_run":
        return names if names else wording.WHOLE_FILE
    if subject.kind == "no_measured":
        if names:
            return f"{names}, {wording.NO_MEASURED_SAMPLES}"
        return wording.NO_MEASURED_SAMPLES
    if subject.interval is None:
        return names if names else wording.WHOLE_FILE
    top, bottom = subject.interval
    unit = _unit(run)
    if top == bottom:
        span = f"{top:g} {unit}".rstrip()
    else:
        span = f"{top:g} to {bottom:g} {unit}".rstrip()
    if names:
        return f"{names}, {span}"
    return span


def _classify(finding: object, run: object) -> SubjectClass:
    """The first subject rule that applies. D29, UXC5."""

    refs = finding.subject_refs
    samples = [ref for ref in refs if isinstance(ref, SampleRef)]
    curves = [ref for ref in refs if isinstance(ref, CurveRef)]
    if samples:
        columns = _unique(ref.curve_ref.column_index for ref in samples)
        grid = _grid(run)
        if grid is None:
            return SubjectClass("samples", None, columns)
        depths = [float(grid[ref.sample_index]) for ref in samples]
        return SubjectClass("samples", (min(depths), max(depths)), columns)
    fields = finding.evidence.as_dict()
    if _DEPTH_AT_START in fields and _DEPTH_AT_END in fields:
        start = _number(fields[_DEPTH_AT_START])
        end = _number(fields[_DEPTH_AT_END])
        if start is not None and end is not None:
            low, high = (start, end) if start <= end else (end, start)
            return SubjectClass("depths", (low, high), _unique(ref.column_index for ref in curves))
    indexes = _index_list(fields.get(_SAMPLE_INDEXES))
    if indexes is not None:
        columns = _unique(ref.column_index for ref in curves)
        grid = _grid(run)
        if grid is None:
            return SubjectClass("indexes", None, columns)
        depths = [float(grid[index]) for index in indexes]
        return SubjectClass("indexes", (min(depths), max(depths)), columns)
    if curves:
        columns = _unique(ref.column_index for ref in curves)
        # Stage 4 did not run, and Stage 4 ran but measured nothing, used to
        # share one empty interval. They are different results.
        if _validity(run) is None:
            return SubjectClass("not_run", None, columns)
        interval = _measured(run, columns)
        if interval is None:
            return SubjectClass("no_measured", None, columns)
        return SubjectClass("curves", interval, columns)
    return SubjectClass("file", None, ())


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


def _validity(run: object):
    """Stage 4's result, or None when that stage did not run."""

    if run is None:
        return None
    return getattr(run, "validity", None)


def _measured(run: object, columns: tuple[int, ...]) -> tuple[float, float] | None:
    """Lowest start to highest last of the curves that were measured. D49.

    None when Stage 4 did not run, or no listed curve has measured samples.
    The caller tells those two apart before using this interval.
    """

    validity = _validity(run)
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
