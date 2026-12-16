"""Full-well coverage rows for one curve, and the stack rule. D104, D74, UXC6.

No UI toolkit is imported here. The widget paints only what these functions
return. Gap classes come from the interval summaries Stage 4 stored
(CurveValidity.summaries). The changed gutter comes from ``bin_curve``, fed
the sample statuses. Both place a sample with ``depth_pixels``, so there is
no second decimation.

A refused gap is not built. It would be a black cross-hatch body. Stage 4
cannot produce one: GapRecord requires fill_outcome NOT_REQUESTED (D104).

Structure
---------
RowBody
    The three body readings a full-well row can show.
CoverageRows
    Body, gap classes, and changed flags for every row of one column.
coverage_rows
    Build CoverageRows for one curve over the whole depth window.
combine_rows
    The stack rule: gap if any member has one, else measured, else not logged.
state_sentence
    Glossary words for one row of a column.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy

from polish.model.states import GapClass, SampleStatus
from polish.model.words import words
from polish.render.bins import bin_curve, depth_pixels

# Body codes reduced with a maximum: gap beats measured, measured beats not logged.
_NOT_LOGGED = 0
_MEASURED = 1
_GAP = 2

# One bit per gap class that is drawn as a gap. OUTSIDE_INTERVAL is not a gap.
_GAP_BIT = {
    GapClass.TOOL_ABSENCE_EVIDENCED: 1,
    GapClass.DROPOUT: 2,
    GapClass.AMBIGUOUS: 4,
}
_GAP_FROM_BIT = (
    (1, GapClass.TOOL_ABSENCE_EVIDENCED),
    (2, GapClass.DROPOUT),
    (4, GapClass.AMBIGUOUS),
)


class RowBody(Enum):
    """What the body of one full-well row shows. D104, UXC6.

    MEASURED includes an invalid value: the strip does not give invalid its
    own body. GAP is an absent span inside the logged interval. NOT_LOGGED
    is outside the logged interval, or a row with no sample.
    """

    MEASURED = "MEASURED"
    GAP = "GAP"
    NOT_LOGGED = "NOT_LOGGED"


@dataclass(frozen=True)
class CoverageRows:
    """Per-row paint for one column over one depth window. D104, D74, UXC6.

    ``body`` is the winning reading. ``gap_classes`` lists the gap classes
    present in that row, never OUTSIDE_INTERVAL. ``modified`` is true when
    the row holds a CREATED, CHANGED, or RESAMPLED sample. The three flags
    underneath it are kept so the readout can name the right glossary words.
    """

    depth_top: float
    depth_bottom: float
    body: tuple[RowBody, ...]
    gap_classes: tuple[tuple[GapClass, ...], ...]
    modified: tuple[bool, ...]
    any_created: tuple[bool, ...]
    any_changed: tuple[bool, ...]
    any_resampled: tuple[bool, ...]


def coverage_rows(
    depths: object,
    values: object,
    statuses: tuple[SampleStatus, ...],
    summaries: tuple[object, ...],
    row_count: int,
) -> CoverageRows:
    """Rows for one curve from its summaries and its sample statuses. D104, D74, UXC6.

    ``summaries`` are CurveValidity.summaries: each has ``status``,
    ``gap_class``, ``sample_start``, and ``sample_end``. An absent span whose
    class is not OUTSIDE_INTERVAL is a gap. MEASURED and INVALID are drawn as
    measured. OUTSIDE_INTERVAL is not logged. The changed flags are
    ``bin_curve``'s, on the same pixels ``depth_pixels`` assigns.

    Parameters
    ----------
    depths:
        Strictly ascending depths, one per sample. The window is the first
        depth to the last, which is the whole well.
    values:
        Stored values, one per sample. ``bin_curve`` needs them; the body
        does not read them.
    statuses:
        One SampleStatus per sample, as Stage 4 recorded it.
    summaries:
        The curve's interval summaries, in sample order.
    row_count:
        Pixel rows, at least 1.

    Raises
    ------
    ValueError
        The arrays disagree, a summary is not a span, or the row count is
        below 1.
    """

    depth_array = numpy.asarray(depths, dtype=numpy.float64)
    value_array = numpy.asarray(values, dtype=numpy.float64)
    if depth_array.ndim != 1 or depth_array.size == 0:
        raise ValueError("depths must be a one-dimensional array with at least one sample.")
    if value_array.shape != depth_array.shape:
        raise ValueError("values and depths must have the same length.")
    if type(statuses) is not tuple or len(statuses) != depth_array.size:
        raise ValueError("statuses must be a tuple with one SampleStatus per sample.")
    if type(summaries) is not tuple:
        raise TypeError("summaries must be a tuple.")
    if type(row_count) is not int or row_count < 1:
        raise ValueError("row_count must be an int of at least 1.")
    top = float(depth_array[0])
    bottom = float(depth_array[-1])
    body_code, gap_bits = _sample_codes(summaries, depth_array.size)
    if not (bottom > top):
        return _one_depth(top, statuses, body_code, gap_bits, row_count)
    binned = bin_curve(depth_array, value_array, statuses, top, bottom, row_count)
    inside, pixel = depth_pixels(depth_array, top, bottom, row_count)
    body = numpy.zeros(row_count, dtype=numpy.int8)
    bits = numpy.zeros(row_count, dtype=numpy.int8)
    if pixel.size:
        numpy.maximum.at(body, pixel, body_code[inside])
        numpy.bitwise_or.at(bits, pixel, gap_bits[inside])
    return _rows_from_arrays(
        top,
        bottom,
        body,
        bits,
        binned.any_modified,
        binned.any_created,
        binned.any_changed,
        binned.any_resampled,
    )


def combine_rows(members: tuple[CoverageRows, ...]) -> CoverageRows:
    """One stack column from its members' rows. D104, UXC5, UXC6.

    A row is a gap if any member has a gap, else measured if any member has
    a measured sample, else not logged. The gutter is black if any member
    is changed. Gap classes and the three changed flags are the union.

    Raises
    ------
    ValueError
        No members were given, or the members do not share a window and a
        row count.
    """

    if type(members) is not tuple or not members:
        raise ValueError("A stack needs its members' rows.")
    first = members[0]
    count = len(first.body)
    for member in members:
        if (
            len(member.body) != count
            or member.depth_top != first.depth_top
            or member.depth_bottom != first.depth_bottom
        ):
            raise ValueError("Stack members must share the depth window and the row count.")
    body: list[RowBody] = []
    gap_classes: list[tuple[GapClass, ...]] = []
    modified: list[bool] = []
    created: list[bool] = []
    changed: list[bool] = []
    resampled: list[bool] = []
    for index in range(count):
        readings = [member.body[index] for member in members]
        if RowBody.GAP in readings:
            body.append(RowBody.GAP)
        elif RowBody.MEASURED in readings:
            body.append(RowBody.MEASURED)
        else:
            body.append(RowBody.NOT_LOGGED)
        seen: list[GapClass] = []
        for member in members:
            for gap in member.gap_classes[index]:
                if gap not in seen:
                    seen.append(gap)
        gap_classes.append(tuple(seen))
        modified.append(any(member.modified[index] for member in members))
        created.append(any(member.any_created[index] for member in members))
        changed.append(any(member.any_changed[index] for member in members))
        resampled.append(any(member.any_resampled[index] for member in members))
    return CoverageRows(
        first.depth_top,
        first.depth_bottom,
        tuple(body),
        tuple(gap_classes),
        tuple(modified),
        tuple(created),
        tuple(changed),
        tuple(resampled),
    )


def state_sentence(rows: CoverageRows, row: int) -> str:
    """Glossary words for one row: the body, then any changed status. D100, D104.

    A gap names each gap class in the row. A measured row, including an
    invalid value drawn as measured, says the measured-value words. Not
    logged says the outside-interval words. A changed row adds the words
    for whichever of created, changed, and resampled the row holds.

    Raises
    ------
    IndexError
        ``row`` is outside this column.
    """

    if type(row) is not int or not 0 <= row < len(rows.body):
        raise IndexError("row is outside this column.")
    reading = rows.body[row]
    if reading is RowBody.GAP:
        text = ", ".join(words(gap) for gap in rows.gap_classes[row])
    elif reading is RowBody.MEASURED:
        text = words(SampleStatus.MEASURED)
    else:
        text = words(GapClass.OUTSIDE_INTERVAL)
    changed = []
    if rows.any_created[row]:
        changed.append(words(SampleStatus.CREATED))
    if rows.any_changed[row]:
        changed.append(words(SampleStatus.CHANGED))
    if rows.any_resampled[row]:
        changed.append(words(SampleStatus.RESAMPLED))
    if changed:
        return f"{text}. {', '.join(changed)}"
    return text


def _sample_codes(summaries: tuple[object, ...], sample_count: int) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Per-sample body code and gap-class bits, filled from the summaries."""

    body = numpy.zeros(sample_count, dtype=numpy.int8)
    bits = numpy.zeros(sample_count, dtype=numpy.int8)
    for span in summaries:
        status = getattr(span, "status", None)
        gap_class = getattr(span, "gap_class", None)
        start = getattr(span, "sample_start", None)
        end = getattr(span, "sample_end", None)
        if not isinstance(status, SampleStatus) or type(start) is not int or type(end) is not int:
            raise ValueError("A summary needs a status and a sample range.")
        if start < 0 or end > sample_count or end <= start:
            raise ValueError("A summary's sample range is outside the curve.")
        if status is SampleStatus.ABSENT:
            if gap_class is GapClass.OUTSIDE_INTERVAL:
                continue
            bit = _GAP_BIT.get(gap_class)
            if bit is None:
                raise ValueError("An absent span names a gap class.")
            body[start:end] = _GAP
            bits[start:end] = bit
        elif status in (SampleStatus.MEASURED, SampleStatus.INVALID):
            body[start:end] = _MEASURED
        else:
            raise ValueError("A summary is measured, invalid, or absent.")
    return body, bits


def _one_depth(
    depth: float,
    statuses: tuple[SampleStatus, ...],
    body_code: numpy.ndarray,
    gap_bits: numpy.ndarray,
    row_count: int,
) -> CoverageRows:
    """Every row is the only depth. There is no span for ``bin_curve`` to divide.

    ``bin_curve`` refuses a window whose ends are equal. The changed flags
    are the same three statuses it would have flagged.
    """

    code = int(body_code[0]) if body_code.size else _NOT_LOGGED
    bits = int(gap_bits[0]) if gap_bits.size else 0
    status = statuses[0]
    created = status is SampleStatus.CREATED
    changed = status is SampleStatus.CHANGED
    resampled = status is SampleStatus.RESAMPLED
    return _rows_from_arrays(
        depth,
        depth,
        numpy.full(row_count, code, dtype=numpy.int8),
        numpy.full(row_count, bits, dtype=numpy.int8),
        numpy.full(row_count, created or changed or resampled),
        numpy.full(row_count, created),
        numpy.full(row_count, changed),
        numpy.full(row_count, resampled),
    )


def _rows_from_arrays(
    top: float,
    bottom: float,
    body: numpy.ndarray,
    bits: numpy.ndarray,
    modified: numpy.ndarray,
    created: numpy.ndarray,
    changed: numpy.ndarray,
    resampled: numpy.ndarray,
) -> CoverageRows:
    readings = tuple(_body(int(code)) for code in body)
    classes = tuple(_classes(int(value)) for value in bits)
    return CoverageRows(
        top,
        bottom,
        readings,
        classes,
        tuple(bool(item) for item in modified),
        tuple(bool(item) for item in created),
        tuple(bool(item) for item in changed),
        tuple(bool(item) for item in resampled),
    )


def _body(code: int) -> RowBody:
    if code == _GAP:
        return RowBody.GAP
    if code == _MEASURED:
        return RowBody.MEASURED
    return RowBody.NOT_LOGGED


def _classes(bits: int) -> tuple[GapClass, ...]:
    return tuple(gap for bit, gap in _GAP_FROM_BIT if bits & bit)
