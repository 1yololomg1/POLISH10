"""Main window: fixed regions around one depth view. D71, D81, D83, D100, D104, D105, UXC5, UXC6, C6.

Regions, each with its space reserved from the start: stage rail; depth-axis
and curve results; the coverage strip, then a fixed depth column, then the
log tracks; hover readout; findings queue; the detail and record pane; export
review. The strip is 200 px wide and shares the tracks'
height, so the tracks gain the height the old coverage band used. Depth
values and the "Depth (unit)" label are in the depth column, which stays put
while the track area scrolls sideways inside itself. No track draws depth
values. Value numbers and an empty or hidden track's sentence stay inside
that track. Showing or hiding the queue does not change the geometry of the depth
view. Filling the export review does not either: it has a fixed size.

Opening a file runs Stages 0-4 and alters nothing (C6). Track selection,
zoom, pan, the selected-sample line, panel visibility, and the coverage
arrangement are presentation only and call no engine function that changes
analytical state (UXC5). A track is a plain line with gaps where samples are
absent (C7.4), and the hover readout states the sample status in words (D100). The coverage strip
is full-well truth only: measured, gap, not logged, and whether the row was
changed (D104, UXC6). The code stays on the tooltip. Keys come from polish_ui.keymap.
Recording saves the decision and does not run the well; Re-run runs it once.
After a record, the rail, the findings, the depth view and the impact summary
show what is out of date (D102, D103, UXC3). Re-run and opening a file clear
those marks. After a record, focus returns to the findings list.
"""

from __future__ import annotations

import datetime
import math
from dataclasses import dataclass
from pathlib import Path

import numpy
import pyqtgraph
from PySide6 import QtCore, QtGui, QtWidgets

import polish
from polish.decisions import Session, session_path
from polish.model.states import BlockType, CurveRole, IssueDisposition, SampleStatus, StageStatus, UserAction
from polish.model.words import words
from polish.provenance.describe import OutputRefused
from polish.provenance.review import ReviewImage, ReviewWriteFailed, build_review, planned_review_files, write_review
from polish_ui.qc_image import QcImageFailed, render_qc_image
from polish.render import hit_test
from polish.tables.loader import load_shipped_tables
from polish_ui import wording
from polish_ui.arrangement import SLOTS, slot_for
from polish_ui.coverage import CoverageStrip
from polish_ui.curve_colours import curve_colour
from polish_ui.export_review_panel import ExportReviewPanel
from polish_ui.keymap import BINDINGS, overlay_text, sequence_for
from polish_ui.loading import (
    LoadResult,
    OutOfDate,
    SessionNotWritten,
    finished_stage_lines,
    load_well,
    out_of_date,
    record_batch,
    record_decision,
    review_acknowledgement,
    review_prefix_strip,
    review_state,
    stamp_load,
)
from polish_ui.queue_panel import QueuePanel, usable_actions
from polish_ui.record import RecordLine, RecordPane, finding_record_lines, record_lines, sample_line
from polish_ui.refusals import refusal_cards
from polish_ui.refusals_panel import RefusalsPanel
from polish_ui.subject import classify_subject
from polish_ui.theme import (
    AXIS_COLOUR,
    COVERAGE_WIDTH,
    CURVE_WIDTH,
    DEPTH_AXIS_WIDTH,
    EMPTY_SLOT_INK,
    EXPORT_HEIGHT,
    GO_TO_MIN_SAMPLES,
    QUEUE_WIDTH,
    RAIL_WIDTH,
    TABLE_HEIGHT,
    TITLE_CHARS,
    TRACK_MIN_WIDTH,
)

class ValueAxis(pyqtgraph.AxisItem):
    """Bottom value axis whose numbers do not run together. D105, D110.

    At most three value ticks are drawn. Labels that would touch are moved
    onto later rows. The axis reserves one row per tick, so the plotting area
    keeps the height those rows do not use. A bare axis draws neither ticks
    nor numbers and reserves the same height, for an empty or hidden track.
    A log axis prints plain numbers. A log track with fewer than two log
    ticks shows round values inside its range.
    """

    _MAX_TICKS = 3

    def __init__(self, *, bare: bool = False) -> None:
        super().__init__(orientation="bottom")
        self._bare = bare
        self.enableAutoSIPrefix(False)
        self.setStyle(hideOverlappingLabels=False)
        if bare:
            self.setStyle(showValues=False)

    def logTickStrings(self, values, scale, spacing):
        """Plain numbers on a log axis: 20, 0.2, 100.2 and 1000000. D105, D110."""

        return [format(10 ** value * scale, ".10g") for value in values]

    def reserve_for_separate_labels(self) -> None:
        """Reserve one row per value tick, drawn or not. D105.

        An empty track reserves the same height as a curve track, so every
        plotting area has the same top and height.
        """

        font = self.style["tickFont"]
        metrics = QtGui.QFontMetrics(font if font is not None else QtGui.QFont())
        line = metrics.height()
        tick = max(0, int(self.style["tickLength"]))
        offset = int(self.style["tickTextOffset"][1])
        self.setHeight(tick + offset + self._MAX_TICKS * line + _unit_label_row(self) + 4)

    def boundingRect(self):
        """Keep the label overflow margin a linked grid would otherwise drop. D105.

        AxisItem widens its bounds when overlapping labels are allowed, then
        skips that widening once grid lines are linked to the view. A number on
        a narrow track hangs past the axis line; without the margin it is not
        drawn at all. The rows that separate those labels still have room.
        """

        rect = super().boundingRect()
        # The same 15 px AxisItem adds when hideOverlappingLabels is false.
        margin = 15.0
        return rect.adjusted(-margin, 0, margin, 0)

    def tickValues(self, minVal, maxVal, size):
        """At most three major values. A bare axis draws none. Minor levels are not drawn. D105, D110.

        A log axis whose first level has fewer than two values uses round
        values inside the range, placed at their log10 positions.
        """

        if self._bare:
            return []
        levels = super().tickValues(minVal, maxVal, size)
        if self.logMode:
            first = list(levels[0][1]) if levels else []
            if len(first) < 2:
                low, high = sorted((float(minVal), float(maxVal)))
                rounded = _round_log_ticks(low, high)
                if rounded:
                    spacing = (rounded[1] - rounded[0]) if len(rounded) > 1 else None
                    return [(spacing, _three_ticks(rounded, self._MAX_TICKS))]
        if not levels:
            return levels
        spacing, values = levels[0]
        kept = _three_ticks(list(values), self._MAX_TICKS)
        return [(spacing, kept)]

    def generateDrawSpecs(self, painter):
        """Keep each number inside this track, then separate touching numbers onto rows. D105.

        The overflow margin on boundingRect lets pyqtgraph keep a number that
        hangs past the axis. That number is then moved so its rect runs from
        0 to this axis's width. A number wider than the track is not drawn.
        """

        specs = super().generateDrawSpecs(painter)
        if specs is None:
            return None
        axis_spec, tick_specs, text_specs = specs
        if self._bare:
            return axis_spec, [], []
        if self.orientation != "bottom":
            return axis_spec, tick_specs, text_specs
        fitted = _fit_numbers_inside(self, text_specs)
        if len(fitted) < 2:
            return axis_spec, tick_specs, fitted
        return axis_spec, tick_specs, _separate_labels(fitted)


class DepthAxis(pyqtgraph.AxisItem):
    """Left depth axis. Numbers are the depths as written, with no SI prefix. D105.

    12000 stays 12000. The label is the words "Depth (unit)", not a scaled unit.
    """

    def __init__(self) -> None:
        super().__init__(orientation="left")
        self.enableAutoSIPrefix(False)

    def updateAutoSIPrefix(self) -> None:
        """Keep the scale at 1. Depths are shown as written. D105."""

        self.autoSIPrefixScale = 1.0
        self.labelUnitPrefix = ""
        self._updateLabel()


def _unit_label_row(axis: pyqtgraph.AxisItem) -> int:
    """The height of one value-axis unit label, the same for every track. D105.

    An empty track does not show a unit, and a curve track does. Both reserve
    this row so their plotting areas share a top and a height.
    """

    probe = QtWidgets.QGraphicsTextItem()
    probe.setFont(axis.label.font())
    probe.setHtml("<span>m</span>")
    return int(probe.boundingRect().height())


def _round_log_ticks(min_val: float, max_val: float) -> list[float]:
    """Round linear values inside a log-axis range, as log10 positions. D105, D110.

    The step is the largest of 1, 2 or 5 times a power of ten that puts at
    least three values between 10**min_val and 10**max_val.
    """

    low = 10 ** min_val
    high = 10 ** max_val
    if not (math.isfinite(low) and math.isfinite(high) and 0.0 < low < high):
        return []
    span = high - low
    exponent = math.floor(math.log10(span)) + 1
    lowest = math.floor(math.log10(span)) - 16
    while exponent >= lowest:
        for mantissa in (5, 2, 1):
            step = mantissa * (10 ** exponent)
            linear = _values_on_step(low, high, step)
            if len(linear) >= 3:
                return [math.log10(value) for value in linear]
        exponent -= 1
    return []


def _values_on_step(low: float, high: float, step: float) -> list[float]:
    """Multiples of ``step`` that lie between ``low`` and ``high``, inclusive. D105, D110."""

    if step <= 0.0 or not math.isfinite(step):
        return []
    start = math.ceil((low / step) - 1e-12)
    stop = math.floor((high / step) + 1e-12)
    if stop < start:
        return []
    values: list[float] = []
    slack = abs(step) * 1e-12
    for index in range(int(start), int(stop) + 1):
        value = index * step
        if value > 0.0 and (low - slack) <= value <= (high + slack):
            values.append(value)
    return values


def _three_ticks(values: list[float], limit: int) -> list[float]:
    """The ends and the middle, with duplicates dropped. D105."""

    if len(values) <= limit:
        return values
    picked = [values[0], values[len(values) // 2], values[-1]]
    kept: list[float] = []
    for value in picked:
        if value not in kept:
            kept.append(value)
    return kept


def _fit_numbers_inside(axis: pyqtgraph.AxisItem, text_specs: list) -> list:
    """Move each number 2 px inside the axis width. Drop one that cannot fit. D105, D110.

    A number that would sit closer than 2 px to the left edge starts at 2.
    One that would sit closer than 2 px to the right edge ends 2 px inside.
    """

    width = float(axis.geometry().width())
    inset = 2.0
    fitted = []
    for rect, flags, text in text_specs:
        if rect.width() > width - 2 * inset:
            continue
        moved = QtCore.QRectF(rect)
        if moved.left() < inset:
            moved.moveLeft(inset)
        if moved.right() > width - inset:
            moved.moveRight(width - inset)
        fitted.append((moved, flags, text))
    return fitted


def _separate_labels(text_specs: list) -> list:
    """Put each label on the first row where it does not meet the label already there."""

    ordered = sorted(text_specs, key=lambda item: (item[0].left(), item[0].top()))
    row_right: list[float] = []
    placed = []
    gap = 2.0
    for rect, flags, text in ordered:
        row = 0
        while row < len(row_right) and rect.left() < row_right[row] + gap:
            row += 1
        if row == len(row_right):
            row_right.append(rect.right())
        else:
            row_right[row] = rect.right()
        moved = QtCore.QRectF(rect)
        moved.translate(0, row * (rect.height() + gap))
        placed.append((moved, flags, text))
    return placed


STAGES = tuple(enumerate(wording.STAGE_NAMES))
_BUILT_THROUGH = 4
_COLUMNS = (
    "Show",
    "Col",
    "Mnemonic",
    "Unit as written",
    "Family",
    "Role",
    "Evidence tier",
    "Processing eligibility",
    "Unit interpretation",
    "Canonical unit",
    "Validation",
)
# Columns whose stage, when stale, is marked in the header and the cells. D103.
_STAGE_COLUMNS = {
    0: (2, 3),
    2: (4, 5, 6),
    3: (7, 8, 9),
    4: (10,),
}


class LoadWorker(QtCore.QThread):
    """Runs Stages 0-4 off the interface thread. No dialog is shown while it runs.

    Each progress call from the engine is emitted as ``progressed``. The
    window updates that stage when the call arrives. The calls are not in a
    promised order: Stage 3 may start before Stage 2 finishes.
    """

    loaded = QtCore.Signal(object)
    progressed = QtCore.Signal(object)

    def __init__(self, path: Path, app_data: Path | None, tables: Path | None, parent: QtCore.QObject) -> None:
        super().__init__(parent)
        self._path = path
        self._app_data = app_data
        self._tables = tables

    def run(self) -> None:
        """Thread body."""

        self.loaded.emit(
            load_well(
                self._path,
                app_data=self._app_data,
                local_tables_directory=self._tables,
                progress=self.progressed.emit,
            )
        )


@dataclass(frozen=True)
class _Track:
    """One column of the track row. A placeholder has no curve column. D105."""

    header: str
    column: int | None
    note: str | None
    grey: bool


class _TrackScroll(QtWidgets.QScrollArea):
    """The track area. Its size hint ignores how wide the tracks grew. D105.

    The strip, the depth column, the readout, and the queue stay where they
    are when the tracks scroll sideways inside this area.
    """

    def sizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(TRACK_MIN_WIDTH, super().sizeHint().height())

    def minimumSizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(TRACK_MIN_WIDTH, 0)


class _DepthColumn(QtWidgets.QWidget):
    """Depth values in a fixed column, outside the track scroll. D105, UXC5.

    The column is DEPTH_AXIS_WIDTH wide. Its view has the same title band and
    the same bottom-axis band as a track, so a depth sits level with that
    depth on every track. It draws no values when the track row is absent.
    """

    def __init__(self) -> None:
        super().__init__()
        self.setFixedWidth(DEPTH_AXIS_WIDTH)
        self.setMinimumHeight(0)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Fixed, QtWidgets.QSizePolicy.Policy.Expanding)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.view = pyqtgraph.GraphicsLayoutWidget()
        self.view.setBackground("w")
        self.view.setMinimumHeight(0)
        self.view.ci.layout.setSpacing(0)
        self.view.ci.layout.setContentsMargins(0, 0, 0, 0)
        bottom = ValueAxis(bare=True)
        self.plot = self.view.addPlot(row=0, col=0, axisItems={"left": DepthAxis(), "bottom": bottom})
        self.plot.setTitle("", size="9pt")
        self.plot.hideAxis("top")
        self.plot.hideAxis("right")
        self.plot.showGrid(x=False, y=False)
        self.plot.setMouseEnabled(x=False, y=False)
        self.plot.invertY(True)
        self.plot.setXRange(0, 1, padding=0)
        self.plot.enableAutoRange(x=False, y=False)
        self.plot.vb.setDefaultPadding(0)
        self.plot.layout.setContentsMargins(0, 0, 0, 0)
        self.plot.layout.setSpacing(0)
        axis = self.plot.getAxis("left")
        axis.setPen(AXIS_COLOUR)
        axis.setTextPen(AXIS_COLOUR)
        axis.enableAutoSIPrefix(False)
        axis.setStyle(showValues=False)
        bottom.setPen(AXIS_COLOUR)
        bottom.setTextPen(AXIS_COLOUR)
        bottom.reserve_for_separate_labels()
        self._gap = QtWidgets.QWidget()
        self._gap.setFixedHeight(0)
        layout.addWidget(self.view, 1)
        layout.addWidget(self._gap)

    def set_scrollbar_gap(self, height: int) -> None:
        """Match the track area's horizontal scrollbar so the depth axis stays level. D105."""

        gap = max(int(height), 0)
        if self._gap.height() != gap:
            self._gap.setFixedHeight(gap)

    def show_depths(self, unit: str, master: object) -> None:
        """Show depths as written, linked to the tracks' shared range. D105."""

        axis = self.plot.getAxis("left")
        axis.enableAutoSIPrefix(False)
        axis.setStyle(showValues=True)
        self.plot.setLabel("left", f"Depth ({unit})", color=AXIS_COLOUR)
        axis.enableAutoSIPrefix(False)
        self.plot.setYLink(master)

    def hide_depths(self) -> None:
        """Draw no depth values. Used when the track row is not shown. D105."""

        self.plot.setYLink(None)
        self.plot.setLabel("left", "")
        self.plot.getAxis("left").setStyle(showValues=False)


def _default_tracks(run: object, columns: list[int]) -> set[int]:
    """The curve columns ticked when a file opens. D105.

    Every curve whose family has a coverage slot is ticked. Curves in the
    Other stack are not. The index is never a track. Presentation only:
    nothing is run or saved.
    """

    identification = getattr(run, "identification", None)
    if identification is None:
        return set()
    shown: set[int] = set()
    for column in columns:
        ident = identification.curves[column]
        if ident.role is CurveRole.INDEX:
            continue
        if slot_for(ident.family_id) is not None:
            shown.add(column)
    return shown


def _short(name: str) -> str:
    """The track title. The table and the tooltip keep the full mnemonic. D105."""

    if len(name) <= TITLE_CHARS:
        return name
    return name[: TITLE_CHARS - 1] + "…"


class _TrackSentence(QtWidgets.QLabel):
    """The empty or hidden sentence, wrapped inside the plotting area. D105.

    Words break at spaces. A word is broken inside only when that word alone
    is wider than the area. The label is placed on the ViewBox; it does not
    change the track layout.
    """

    def __init__(self, message: str, parent: QtWidgets.QWidget) -> None:
        super().__init__(message, parent)
        self.setMinimumSize(0, 0)
        self.setWordWrap(True)
        self.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        font = self.font()
        font.setItalic(True)
        self.setFont(font)
        self.setStyleSheet(f"color: {EMPTY_SLOT_INK}; background: transparent;")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        """Draw the wrapped sentence. Nothing is clipped by an earlier wrap mode. D105."""

        painter = QtGui.QPainter(self)
        painter.setPen(QtGui.QColor(EMPTY_SLOT_INK))
        painter.setFont(self.font())
        layout = _sentence_layout(self.text(), self.font(), float(self.width()))
        block = layout.boundingRect()
        top = max(0.0, (self.height() - block.height()) / 2.0)
        layout.draw(painter, QtCore.QPointF(0.0, top))
        painter.end()


def _sentence_layout(text: str, font: QtGui.QFont, width: float) -> QtGui.QTextLayout:
    """Lay the sentence out at ``width``, breaking inside a word only when it must. D105."""

    layout = QtGui.QTextLayout(text, font)
    option = QtGui.QTextOption()
    option.setWrapMode(QtGui.QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
    option.setAlignment(QtCore.Qt.AlignmentFlag.AlignHCenter)
    layout.setTextOption(option)
    layout.beginLayout()
    y = 0.0
    limit = max(width, 1.0)
    while True:
        line = layout.createLine()
        if not line.isValid():
            break
        line.setLineWidth(limit)
        line.setPosition(QtCore.QPointF(0.0, y))
        y += line.height()
    layout.endLayout()
    return layout


def _empty_slot_note(slot: str) -> str:
    """The sentence in an empty slot track. Sw has its own sentence. D104, D105."""

    if slot == "Sw":
        return wording.NO_WATER_SATURATION_FAMILY
    return wording.NO_CURVE_OF_THAT_KIND


def _set_title(plot: object, text: str, colour: str, *, italic: bool) -> None:
    plot.setTitle(text, size="9pt", color=colour)
    item = plot.titleLabel.item
    font = item.font()
    font.setItalic(italic)
    item.setFont(font)
    item.setDefaultTextColor(QtGui.QColor(colour))


def _uses_log_scale(tables: object, family: str | None) -> bool:
    """True only when the family table says display_log_scale is true. F7, D105."""

    if family is None:
        return False
    record = tables.family(family)
    if record is None:
        return False
    return record.display_log_scale is True


def _invalid_mask(run: object, column: int, count: int) -> numpy.ndarray:
    """Samples Stage 4 marked INVALID. A suspicious sample stays on the line. D105."""

    mask = numpy.zeros(count, dtype=bool)
    validity = getattr(run, "validity", None)
    if validity is None:
        return mask
    for index, mark in enumerate(validity.curves[column].samples):
        if index < count and mark.status is SampleStatus.INVALID:
            mask[index] = True
    return mask


def _axis_unit(run: object, column: int, curve: object) -> tuple[str, str | None]:
    """The value-axis label, and a decision id when a unit was chosen. C7.3, D105.

    The label is CurveUnits.declared_unit. When CurveUnits.decision_id is set,
    the label is CurveUnits.canonical_unit and says the unit was chosen. The
    plotted values are the stored samples. Nothing is converted. A choice with
    no canonical unit is stated rather than replaced with the file unit. When
    Stage 3 did not record a declared unit, the label is the unit as written
    on the curve.
    """

    units = getattr(run, "units", None)
    interpreted = None if units is None else units.curves[column]
    if interpreted is not None and interpreted.decision_id is not None:
        if interpreted.canonical_unit:
            return wording.chosen_unit_label(interpreted.canonical_unit), interpreted.decision_id
        return wording.CHOSEN_UNIT_NOT_RECORDED, interpreted.decision_id
    if interpreted is not None and interpreted.declared_unit:
        return interpreted.declared_unit, None
    written = getattr(curve, "original_unit", None)
    if written:
        return written, None
    return "no unit", None


def _line_body(summary: str) -> str:
    """The stage line without its ``Stage n: `` prefix. D100."""

    prefix, separator, rest = summary.partition(": ")
    if separator and prefix.startswith("Stage "):
        return rest
    return summary


def _impact_lines(report: OutOfDate) -> tuple[str, ...]:
    """The three-line impact summary. UXC3, D102.

    Line 1 names the earliest stale stage. Line 2 lists the others and the
    related decisions. Line 3 is the UXC3 sentence when data was not altered
    and export is blocked.
    """

    if not report.stale_stages:
        return ()
    first = report.stale_stages[0]
    lines = [f"Stage {first} {wording.STAGE_NAMES[first]} changed"]
    pieces = [wording.STAGE_NAMES[number] for number in report.stale_stages[1:]]
    if report.related:
        count = len(report.related)
        noun = "decision" if count == 1 else "decisions"
        pieces.append(f"{count} related {noun}")
    if pieces:
        ending = "is now out of date." if len(pieces) == 1 else "are now out of date."
        lines.append(f"{_join_and(pieces)} {ending}")
    if report.data_altered and report.export_blocked is True:
        lines.append(
            "No data has been altered. Export remains blocked until these items are rerun or re-dispositioned."
        )
    return tuple(lines)


def _join_and(parts: list[str]) -> str:
    """Join with commas and a final 'and', without a comma before 'and'."""

    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return f"{parts[0]} and {parts[1]}"
    return ", ".join(parts[:-1]) + " and " + parts[-1]


_READOUT_DEFAULT = "Move the pointer over a track to read the nearest actual sample."
_NO_TRACKS = "No tracks: the depth axis did not pass."
_LOAD_REASON = "A file is still being read."


def _log_paper_text(label: QtWidgets.QLabel, *, fill: bool) -> None:
    """Black text on a label that sits on the white tracks. D103.

    The colour is ``AXIS_COLOUR``, set on this label's own palette, so a
    light application palette does not paint it white. ``fill`` paints the
    same white as the tracks, for the out-of-date line.
    """

    palette = label.palette()
    ink = QtGui.QColor(AXIS_COLOUR)
    for group in (
        QtGui.QPalette.ColorGroup.Active,
        QtGui.QPalette.ColorGroup.Inactive,
        QtGui.QPalette.ColorGroup.Disabled,
    ):
        palette.setColor(group, QtGui.QPalette.ColorRole.WindowText, ink)
        if fill:
            palette.setColor(group, QtGui.QPalette.ColorRole.Window, QtGui.QColor("white"))
    if fill:
        label.setAutoFillBackground(True)
    label.setPalette(palette)


def _subject_range(interval: tuple[float, float], grid: object) -> tuple[float, float]:
    """The depth range shown for one subject, kept inside the well. UXC5.

    Ten percent of the span is added above and below. A result shorter than
    ``GO_TO_MIN_SAMPLES`` depth steps is widened about its centre. The range
    is never wider than the well, and it is shifted to stay inside it.
    """

    top, bottom = interval
    if bottom < top:
        top, bottom = bottom, top
    span = bottom - top
    pad = 0.1 * span
    low = top - pad
    high = bottom + pad
    values = numpy.asarray(grid, dtype=float)
    steps = numpy.diff(values)
    if steps.size:
        step = float(numpy.median(steps))
        minimum = GO_TO_MIN_SAMPLES * step
        if step > 0 and (high - low) < minimum:
            centre = (low + high) / 2.0
            half = minimum / 2.0
            low = centre - half
            high = centre + half
    well_low = float(numpy.min(values))
    well_high = float(numpy.max(values))
    if high - low >= well_high - well_low:
        return well_low, well_high
    if low < well_low:
        shift = well_low - low
        low += shift
        high += shift
    if high > well_high:
        shift = high - well_high
        low -= shift
        high -= shift
    return low, high


def _quantity(value: object) -> str:
    if value is None:
        return "not recorded"
    unit = f" {value.unit}" if value.unit else ""
    return f"{value.text}{unit}"


class MainWindow(QtWidgets.QMainWindow):
    """The shell. ``synchronous`` loads on the calling thread, for tests."""

    def __init__(
        self,
        *,
        app_data: Path | None = None,
        local_tables_directory: Path | None = None,
        synchronous: bool = False,
    ) -> None:
        super().__init__()
        self._app_data = app_data
        self._tables = local_tables_directory
        self._synchronous = synchronous
        self._result: LoadResult | None = None
        self._worker: LoadWorker | None = None
        self._saved: Session | None = None
        self._stamp = None
        self._recorded_since_run = 0
        self._view_stale: frozenset[int] = frozenset()
        self._depth_plain = ""
        self._queued_path: Path | None = None
        self._epoch = 0
        self._loading = False
        self._stage_status = {number: StageStatus.NOT_RUN for number, _name in STAGES}
        self._stage_lines: dict[int, str] = {}
        self._plots: list[tuple[object, int]] = []
        self._row_plots: list[object] = []
        self._track_headers: list[str] = []
        self._extra_order: list[int] = []
        self._placeholder_notes: list[_TrackSentence] = []
        self._fitting_tracks = False
        self._selected_sample: tuple[int, int] | None = None
        self.setWindowTitle("POLISH")
        self.resize(1500, 900)

        self.headline = QtWidgets.QLabel("No file is open. File → Open reads a LAS file and alters nothing.")
        self.headline.setWordWrap(True)
        self.headline.setFixedHeight(44)

        self.rail = QtWidgets.QListWidget()
        self.rail.setFixedWidth(RAIL_WIDTH)
        self.rail.setWordWrap(True)
        self.rail.setUniformItemSizes(False)
        self.rail.setTextElideMode(QtCore.Qt.TextElideMode.ElideNone)
        self.rail.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.rail.currentItemChanged.connect(self._rail_stage_chosen)

        self.coverage = CoverageStrip()
        self.coverage.setFixedWidth(COVERAGE_WIDTH)
        self.coverage.hovered.connect(self._show_coverage_readout)
        self.coverage.clicked.connect(self._centre_tracks)
        self.coverage.track_change.connect(self._set_curve_shown)
        self.depth_summary = QtWidgets.QLabel("")
        self.depth_summary.setWordWrap(True)
        self.depth_summary.setFixedHeight(64)
        self.table = QtWidgets.QTableWidget(0, len(_COLUMNS))
        self.table.setHorizontalHeaderLabels(list(_COLUMNS))
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setFixedHeight(TABLE_HEIGHT)
        self.table.setTextElideMode(QtCore.Qt.TextElideMode.ElideNone)
        self.table.setHorizontalScrollMode(QtWidgets.QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.table.horizontalHeader().setStretchLastSection(False)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.table.itemChanged.connect(self._track_selection_changed)
        self.tracks = pyqtgraph.GraphicsLayoutWidget()
        # White, like log paper: some family colours are black (caliper, depth,
        # and any curve with no family), which a black background would hide.
        self.tracks.setBackground("w")
        self.tracks.scene().sigMouseMoved.connect(self._hover)
        self.tracks.scene().sigMouseClicked.connect(self._track_clicked)
        self.track_scroll = _TrackScroll()
        self.track_scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.track_scroll.setWidgetResizable(False)
        self.track_scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.track_scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.track_scroll.setWidget(self.tracks)
        self.track_scroll.viewport().installEventFilter(self)
        self.depth_column = _DepthColumn()
        self.tracks_note = QtWidgets.QLabel(_NO_TRACKS, self.tracks)
        self.tracks_note.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        _log_paper_text(self.tracks_note, fill=False)
        self.tracks_note.hide()
        self.tracks_stale = QtWidgets.QLabel(wording.TRACKS_OUT_OF_DATE, self.tracks)
        self.tracks_stale.setWordWrap(True)
        _log_paper_text(self.tracks_stale, fill=True)
        self.tracks_stale.hide()
        self.tracks.installEventFilter(self)
        self.readout = QtWidgets.QLabel(_READOUT_DEFAULT)
        self.readout.setFixedHeight(40)
        self.readout.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        self.export_review = self._export_strip()
        self.detail_record = RecordPane()

        self.queue = QueuePanel()
        self.queue.decision_requested.connect(self._record)
        self.queue.batch_requested.connect(self._open_batch)
        self.queue.batch_commit_requested.connect(self._commit_batch)
        self.queue.review.cancelled.connect(self.queue.tree.setFocus)
        self.queue.rerun_button.clicked.connect(self.rerun)
        self.queue.rerun_button.setEnabled(False)
        self.queue.tree.currentItemChanged.connect(self._finding_chosen)
        self.refusals = RefusalsPanel()
        self.refusals.finding_selected.connect(self._refusal_chosen)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setDocumentMode(True)
        self.export_panel = ExportReviewPanel()
        self.export_panel.write_requested.connect(self._write_review)
        self.export_panel.interval_box.toggled.connect(self._interval_box_changed)
        self.export_panel.rerun_requested.connect(self.rerun)
        self.export_panel.go_to_items_requested.connect(self._go_to_review_items)
        self.tabs.addTab(self.queue, "Findings (0)")
        self.tabs.addTab(self.refusals, f"{words(IssueDisposition.DECLINED_BY_POLISH)} (0)")
        self.tabs.addTab(self.export_panel, "Export review")
        self.queue.items_changed.connect(self._retitle_tabs)
        self.refusals.count_changed.connect(self._retitle_tabs)
        self.queue_region = QtWidgets.QWidget()
        self.queue_region.setFixedWidth(QUEUE_WIDTH)
        region = QtWidgets.QVBoxLayout(self.queue_region)
        region.setContentsMargins(0, 0, 0, 0)
        region.addWidget(self.tabs, 1)
        region.addWidget(self.detail_record)

        track_row = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(track_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(self.coverage)
        row.addWidget(self.depth_column)
        row.addWidget(self.track_scroll, 1)

        middle = QtWidgets.QVBoxLayout()
        middle.addWidget(self.headline)
        middle.addWidget(self.depth_summary)
        middle.addWidget(self.table)
        middle.addWidget(track_row, 1)
        middle.addWidget(self.readout)
        middle.addWidget(self.export_review)

        central = QtWidgets.QWidget()
        layout = QtWidgets.QHBoxLayout(central)
        layout.addWidget(self.rail)
        layout.addLayout(middle, 1)
        layout.addWidget(self.queue_region)
        self.setCentralWidget(central)

        open_action = QtGui.QAction("Open…", self)
        open_action.triggered.connect(self._choose_file)
        self.rerun_action = QtGui.QAction("Re-run", self)
        self.rerun_action.triggered.connect(self.rerun)
        self.rerun_action.setEnabled(False)
        self.queue_action = QtGui.QAction("Show findings queue", self)
        self.queue_action.setCheckable(True)
        self.queue_action.setChecked(True)
        self.queue_action.toggled.connect(self.set_queue_visible)
        file_menu = self.menuBar().addMenu("File")
        file_menu.addAction(open_action)
        file_menu.addAction(self.rerun_action)
        view_menu = self.menuBar().addMenu("View")
        view_menu.addAction(self.queue_action)
        self.reset_coverage = QtGui.QAction("Reset coverage columns", self)
        self.reset_coverage.triggered.connect(self.coverage.reset_columns)
        view_menu.addAction(self.reset_coverage)
        self.statusBar().showMessage("")
        self._keymap_overlay = _KeymapOverlay(central)
        self._keymap_overlay.hide()
        self._install_keymap()
        self._show_rail({number: StageStatus.NOT_RUN for number, _name in STAGES})
        self._show_review_none()

    # ----- presentation only (UXC5) -----

    def set_queue_visible(self, visible: bool) -> None:
        """Show or hide the queue contents. The region keeps its width."""

        self.queue.setVisible(visible)

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """Keep the track note filling the depth view, and refit track widths. UXC5, D105."""

        if watched is self.tracks and event.type() == QtCore.QEvent.Type.Resize:
            self.tracks_note.setGeometry(self.tracks.rect())
            self._place_tracks_stale()
            self._place_placeholder_notes()
        if watched is self.track_scroll.viewport() and event.type() == QtCore.QEvent.Type.Resize:
            self._fit_track_widths()
        return super().eventFilter(watched, event)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        """Keep the keymap overlay over the middle of the window. D100."""

        super().resizeEvent(event)
        self._place_overlay()

    # ----- loading -----

    def _choose_file(self) -> None:
        name, _filter = QtWidgets.QFileDialog.getOpenFileName(self, "Open a LAS file", "", "LAS files (*.las);;All files (*)")
        if name:
            self.open_path(Path(name))

    def open_path(self, path: Path) -> None:
        """Run Stages 0-4 on ``path`` and show the result. Nothing is altered or written.

        A load started while another is still running is queued. It is not
        dropped (P21.7). The queue form takes no input until the load that is
        showing has finished.
        """

        path = Path(path)
        if self._synchronous:
            self._clear_for_load(path)
            self._saved = None
            self.show_result(load_well(path, app_data=self._app_data, local_tables_directory=self._tables))
            return
        if self._saved is not None and Path(self._saved.input_path) != path:
            self._saved = None
        # A result from a load that started before this request is stale.
        self._epoch += 1
        if self._worker is not None and self._worker.isRunning():
            self._queued_path = path
            self._clear_for_load(path)
            return
        self._queued_path = None
        self._start_worker(path)

    def _start_worker(self, path: Path) -> None:
        """Start one background load at the current epoch. The worker is deleted when it finishes."""

        self._clear_for_load(path)
        epoch = self._epoch
        worker = LoadWorker(path, self._app_data, self._tables, self)
        worker.loaded.connect(lambda result, epoch=epoch: self._accept_load(result, epoch))
        worker.progressed.connect(lambda notice, epoch=epoch: self._on_progress(notice, epoch))
        worker.finished.connect(lambda worker=worker: self._retire(worker))
        self._worker = worker
        worker.start()

    def _accept_load(self, result: LoadResult, epoch: int) -> None:
        """Show ``result`` only when no later save or open has superseded this load."""

        if epoch != self._epoch:
            return
        self._saved = None
        self.show_result(result)

    def _retire(self, worker: LoadWorker) -> None:
        """Drop a finished worker and start the load that was waiting for it. P21.7."""

        if self._worker is worker:
            self._worker = None
        worker.deleteLater()
        if self._queued_path is None:
            return
        path = self._queued_path
        self._queued_path = None
        self._start_worker(path)

    def _on_progress(self, notice: object, epoch: int) -> None:
        """Update the one stage this call names. A superseded load is ignored. D98.

        The hook does not promise an order, so this does not assume Stage 3
        arrives after Stage 2.
        """

        if epoch != self._epoch:
            return
        stage = getattr(notice, "stage", None)
        phase = getattr(notice, "phase", None)
        if type(stage) is not int or stage not in self._stage_status or phase not in ("started", "finished"):
            return
        if phase == "started":
            self._stage_status[stage] = StageStatus.RUNNING
            self._stage_lines.pop(stage, None)
        else:
            status = getattr(notice, "status", None)
            try:
                self._stage_status[stage] = StageStatus(status)
            except ValueError:
                return
            summary = getattr(notice, "summary", "")
            if isinstance(summary, str) and summary.strip() != "":
                self._stage_lines[stage] = _line_body(summary)
        self._show_rail(self._stage_status)

    def _clear_for_load(self, path: Path) -> None:
        """Show that this file is being read, and nothing from the previous file. P18.2, P18.3, D100."""

        self._loading = True
        self._stamp = None
        self._recorded_since_run = 0
        self._view_stale = frozenset()
        self._depth_plain = "Depth axis: not run."
        self.tracks_stale.hide()
        self.coverage.show_unavailable()
        self.coverage.set_out_of_date(False)
        self.queue.set_pending_count(0)
        self._set_rerun_enabled(False)
        self._stage_lines = {}
        self.headline.setText(f"Reading {path.name}. Nothing in the file is altered.")
        self._stage_status = {number: StageStatus.NOT_RUN for number, _name in STAGES}
        self._show_rail(self._stage_status)
        self.table.setRowCount(0)
        self.tracks.clear()
        self._plots = []
        self._row_plots = []
        self._track_headers = []
        self._extra_order = []
        self._selected_sample = None
        self._clear_placeholder_notes()
        self.depth_column.hide_depths()
        self.detail_record.show_lines((RecordLine(wording.SELECT_A_SAMPLE, ""),))
        self.tracks_note.hide()
        self.readout.setText(_READOUT_DEFAULT)
        self.readout.setToolTip("")
        self.depth_summary.setText("Depth axis: not run.")
        self.depth_summary.setToolTip("")
        self.queue.set_items((), None, ())
        self.refusals.set_cards((), {}, announce=False)
        self.tabs.setCurrentIndex(0)
        self.queue.set_form_enabled(False, _LOAD_REASON)
        self._show_review_none()
        self.export_panel.reset_interval_box()

    def show_result(self, result: LoadResult) -> None:
        """Fill every region from one load. No state is carried over from the previous file."""

        self._loading = False
        self._saved = None
        self._recorded_since_run = 0
        self._view_stale = frozenset()
        self.queue.set_pending_count(0)
        self._set_rerun_enabled(True)
        self._result = result
        self._stage_lines = self._lines_from(result)
        self._show_rail(self._statuses(result))
        self.headline.setText(self._headline(result))
        self._show_depth(result)
        self._show_curves(result)
        curves = self._loaded_curves(result)
        if result.run is not None:
            session = result.run.session_load.session
            self._stamp = stamp_load(result.run)
            findings = session.findings
            self.queue.set_items(findings, session, curves)
        elif result.partial is not None:
            self._stamp = None
            findings = result.partial.findings
            self.queue.set_items(findings, None, curves)
        else:
            self._stamp = None
            findings = ()
            self.queue.set_items((), None, curves)
        self.refusals.set_cards(
            refusal_cards(findings, result.run),
            {item.id: item for item in findings},
            announce=False,
        )
        self.tabs.setCurrentIndex(0)
        if result.run is not None:
            self.coverage.show_run(result.run)
        else:
            self.coverage.show_unavailable()
        self._draw_tracks()
        self._paint_view()
        self.queue.tree.setFocus()
        self.statusBar().clearMessage()
        self.export_panel.reset_interval_box()
        self._refresh_review()
        self._update_interval_box()

    def _statuses(self, result: LoadResult) -> dict[int, StageStatus]:
        statuses = {number: StageStatus.NOT_RUN for number, _name in STAGES}
        if result.run is not None:
            run = result.run
            statuses[0] = run.ingest.status
            for number, part in ((1, run.depth), (2, run.identification), (3, run.units), (4, run.validity)):
                if part is not None:
                    statuses[number] = part.status
        elif result.partial is not None:
            statuses[0] = result.partial.status
        return statuses

    def _loaded_curves(self, result: LoadResult) -> tuple:
        """Curves of the dataset this load produced, or none."""

        run = result.run
        if run is not None and run.ingest.dataset is not None:
            return run.ingest.dataset.curves
        if result.partial is not None and result.partial.dataset is not None:
            return result.partial.dataset.curves
        return ()

    def _lines_from(self, result: LoadResult) -> dict[int, str]:
        """Stage-line bodies for a finished load. An error load has none. D100."""

        run = result.run
        if run is None:
            return {}
        lines: dict[int, str] = {}
        for summary in finished_stage_lines(run):
            prefix, separator, rest = summary.partition(": ")
            if not separator or not prefix.startswith("Stage "):
                continue
            number_text = prefix.removeprefix("Stage ").strip()
            if number_text.isdigit():
                lines[int(number_text)] = rest
        return lines

    def _show_rail(self, statuses: dict[int, StageStatus]) -> None:
        """Two lines per stage: status words, then that stage's line. D100, UXC2.

        An unbuilt stage says "Not built yet" in place of its status. A refused
        stage keeps the UXC2 sentence that names the stage. The code is the tooltip.
        """

        self.rail.blockSignals(True)
        selection = self.rail.selectionModel()
        if selection is not None:
            selection.blockSignals(True)
        self.rail.clear()
        metrics = QtGui.QFontMetrics(self.rail.font())
        width = max(40, RAIL_WIDTH - 28)
        for number, name in STAGES:
            status = statuses[number]
            if number > _BUILT_THROUGH:
                shown = "Not built yet"
            elif status is StageStatus.REFUSED_STRUCTURAL:
                shown = wording.structural_sentence(name)
            else:
                shown = words(status)
            text = f"{number}  {name}: {shown}"
            body = self._stage_lines.get(number, "")
            if body and number <= _BUILT_THROUGH:
                text = f"{text}\n{body}"
            item = QtWidgets.QListWidgetItem(text)
            item.setData(QtCore.Qt.ItemDataRole.UserRole, number)
            item.setToolTip(status.value)
            rect = metrics.boundingRect(0, 0, width, 2000, int(QtCore.Qt.TextFlag.TextWordWrap), text)
            item.setSizeHint(QtCore.QSize(width, rect.height() + 8))
            self.rail.addItem(item)
        self.rail.setCurrentRow(-1)
        if selection is not None:
            selection.blockSignals(False)
        self.rail.blockSignals(False)

    def _rail_stage_chosen(self, current: QtWidgets.QListWidgetItem | None, _previous: object) -> None:
        """Selecting a stage selects its first finding. Presentation only. D100, P18."""

        if current is None:
            return
        number = current.data(QtCore.Qt.ItemDataRole.UserRole)
        if type(number) is not int:
            return
        if number > _BUILT_THROUGH:
            self.statusBar().showMessage(f"Stage {number} is not built yet.")
            return
        findings = [item for item in self.queue.findings_shown() if item.stage == number]
        if not findings:
            self.statusBar().showMessage(f"No findings from Stage {number}.")
            return
        self.queue.select_finding(findings[0].id)

    def _refused_stage(self, result: LoadResult) -> int | None:
        """The stage whose status is REFUSED_STRUCTURAL, if one refused."""

        if result.run is not None:
            run = result.run
            parts = (
                (0, run.ingest),
                (1, run.depth),
                (2, run.identification),
                (3, run.units),
                (4, run.validity),
            )
            for number, part in parts:
                if part is not None and part.status is StageStatus.REFUSED_STRUCTURAL:
                    return number
            return None
        if result.partial is not None and result.partial.status is StageStatus.REFUSED_STRUCTURAL:
            return 0
        return None

    def _headline(self, result: LoadResult) -> str:
        if result.error is not None:
            return f"Not read. {result.error}"
        if result.unclassified is not None:
            return f"Unclassified at Stage 0. {result.unclassified}"
        run = result.run
        if run is None:
            return "Not read."
        findings = run.session_load.session.findings
        refused = self._refused_stage(result)
        if refused is not None:
            structural = [item for item in findings if item.block_type is BlockType.STRUCTURAL_DATA_FAILURE]
            extra = f" {structural[0].message}" if structural else ""
            sentence = f"{wording.structural_sentence(wording.STAGE_NAMES[refused])}.{extra}"
            return sentence
        curves = 0 if run.ingest.dataset is None else len(run.ingest.dataset.curves)
        return f"Read {result.path.name}: {curves} curves, {len(findings)} findings. No value has been altered."

    def _show_depth(self, result: LoadResult) -> None:
        depth = None if result.run is None else result.run.depth
        if depth is None:
            self._depth_plain = "Depth axis: not run."
            self.depth_summary.setText(self._depth_plain)
            self.depth_summary.setToolTip("")
            return
        direction = "Direction not set." if depth.direction is None else f"{words(depth.direction)}."
        regularity = "Regularity not set." if depth.regularity is None else f"{words(depth.regularity)}."
        unit = depth.depth_unit if depth.depth_unit else "not recorded"
        codes = [depth.status.value]
        if depth.direction is not None:
            codes.append(depth.direction.value)
        if depth.regularity is not None:
            codes.append(depth.regularity.value)
        self.depth_summary.setToolTip(" ".join(codes))
        self._depth_plain = (
            f"Depth axis: {words(depth.status)}. {direction} {regularity} Depth unit {unit}.\n"
            f"Declared step {_quantity(depth.declared_step)}. Observed step {_quantity(depth.observed_step)}. "
            f"Corrected step {_quantity(depth.corrected_step)}. Displacement {_quantity(depth.displacement)}.\n"
            f"Recorded STRT {_quantity(depth.recorded_strt)}. Recorded STOP {_quantity(depth.recorded_stop)}."
        )
        self.depth_summary.setText(self._depth_plain)

    def _show_curves(self, result: LoadResult) -> None:
        self._extra_order = []
        self.table.blockSignals(True)
        self.table.setRowCount(0)
        run = result.run
        if run is not None:
            rows = [(curve.column_index, curve.mnemonic, curve.unit) for curve in run.ingest.audit.curves]
        elif result.partial is not None:
            rows = [(curve.column_index, curve.mnemonic, curve.unit) for curve in result.partial.audit.curves]
        else:
            rows = []
        has_data = run is not None and run.ingest.dataset is not None
        ticked = _default_tracks(run, [column for column, _mnemonic, _unit in rows]) if has_data else set()
        for column, mnemonic, unit in rows:
            identified = None if run is None or run.identification is None else run.identification.curves[column]
            interpreted = None if run is None or run.units is None else run.units.curves[column]
            assessed = None if run is None or run.validity is None else run.validity.curves[column]
            tier = "" if identified is None else words(identified.evidence_tier)
            if identified is not None and identified.label:
                tier = f"{tier} ({identified.label})"
            role = None if identified is None else identified.role
            eligibility = None if interpreted is None else interpreted.processing_eligibility
            unit_reading = None if interpreted is None else interpreted.outcome
            coded = {
                5: None if role is None else role.value,
                6: None if identified is None else identified.evidence_tier.value,
                7: None if eligibility is None else eligibility.value,
                8: None if unit_reading is None else unit_reading.value,
            }
            cells = [
                "",
                str(column),
                mnemonic,
                unit,
                "" if identified is None or identified.family_id is None else identified.family_id,
                "" if role is None else words(role),
                tier,
                "" if eligibility is None else words(eligibility),
                "" if unit_reading is None else words(unit_reading),
                "" if interpreted is None or interpreted.canonical_unit is None else interpreted.canonical_unit,
                "" if assessed is None else wording.validation_wording(assessed.outcome, assessed.rule_set_version),
            ]
            row = self.table.rowCount()
            self.table.insertRow(row)
            for position, text in enumerate(cells):
                item = QtWidgets.QTableWidgetItem(text)
                code = coded.get(position)
                if code and text:
                    item.setToolTip(code)
                if position == 0 and has_data and column != 0:
                    item.setFlags(item.flags() | QtCore.Qt.ItemFlag.ItemIsUserCheckable)
                    checked = column in ticked
                    item.setCheckState(QtCore.Qt.CheckState.Checked if checked else QtCore.Qt.CheckState.Unchecked)
                self.table.setItem(row, position, item)
        self.table.resizeColumnsToContents()
        self.table.blockSignals(False)

    # ----- tracks and hover (presentation only) -----

    def selected_columns(self) -> list[int]:
        """Curve columns ticked in the table, in table order. D105."""

        columns: list[int] = []
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None and item.checkState() == QtCore.Qt.CheckState.Checked:
                columns.append(int(self.table.item(row, 1).text()))
        return columns

    def track_headers(self) -> list[str]:
        """Headers of every track in the row, including empty tracks. D105."""

        return list(self._track_headers)

    def track_widths(self) -> list[float]:
        """Width of each track in the row, in pixels. D105."""

        return [float(plot.geometry().width()) for plot in self._row_plots]

    def _track_selection_changed(self, item: QtWidgets.QTableWidgetItem) -> None:
        if item.column() != 0:
            return
        column_item = self.table.item(item.row(), 1)
        if column_item is None:
            return
        column = int(column_item.text())
        checked = item.checkState() == QtCore.Qt.CheckState.Checked
        if slot_for(self._family_of(column)) is None and self._role_of(column) is not CurveRole.INDEX:
            if checked and column not in self._extra_order:
                self._extra_order.append(column)
            if not checked:
                self._extra_order = [item for item in self._extra_order if item != column]
        self._draw_tracks()

    def _set_curve_shown(self, column: int, show: bool) -> None:
        """Tick or clear the Show box. The box is the one source of truth. D105, UXC5."""

        state = QtCore.Qt.CheckState.Checked if show else QtCore.Qt.CheckState.Unchecked
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 1)
            if item is None or int(item.text()) != column:
                continue
            box = self.table.item(row, 0)
            if box is not None and box.checkState() != state:
                box.setCheckState(state)
            return

    def _draw_tracks(self) -> None:
        self._plots = []
        self._row_plots = []
        self._track_headers = []
        self._clear_placeholder_notes()
        self.tracks.clear()
        self.tracks_note.hide()
        run = None if self._result is None else self._result.run
        # Tracks are a Stage 1 view. A file that stopped earlier is not drawn,
        # including a decreasing depth axis, which would not be strictly
        # ascending (D3, D88, P17).
        if run is None or run.depth is None or run.depth.status is not StageStatus.COMPLETE:
            if self._result is not None:
                self.tracks_note.setGeometry(self.tracks.rect())
                self.tracks_note.show()
            self.coverage.set_shown_columns(frozenset())
            self._bind_coverage_frame()
            self.depth_column.hide_depths()
            self._fit_track_widths()
            return
        if run.ingest.dataset is None:
            self.coverage.set_shown_columns(frozenset())
            self._bind_coverage_frame()
            self.depth_column.hide_depths()
            self._fit_track_widths()
            return
        dataset = run.ingest.dataset
        depths = numpy.asarray(dataset.grid.values, dtype=float)
        low = float(depths.min()) if len(depths) else 0.0
        high = float(depths.max()) if len(depths) else 0.0
        plan = self._track_plan(run)
        tables = load_shipped_tables()
        for position, spec in enumerate(plan):
            value_axis = ValueAxis(bare=spec.column is None)
            plot = self.tracks.addPlot(row=0, col=position, axisItems={"bottom": value_axis})
            self._style_plot(plot)
            if spec.column is None:
                self._draw_placeholder(plot, spec)
            else:
                self._draw_curve(plot, run, dataset, spec, depths, tables)
                self._plots.append((plot, spec.column))
            plot.invertY(True)
            plot.showGrid(x=True, y=True, alpha=0.2)
            plot.enableAutoRange(y=False)
            self._row_plots.append(plot)
            self._track_headers.append(spec.header)
        self._link_depth(dataset, low, high)
        self.coverage.set_shown_columns(frozenset(column for _plot, column in self._plots))
        self._bind_coverage_frame()
        self._fit_track_widths()
        self._draw_selection_mark()

    def _track_plan(self, run: object) -> list[_Track]:
        """Slot tracks in strip order, then other shown curves in the order shown. D105."""

        identification = run.identification
        checked = set(self.selected_columns())
        if identification is None:
            return [
                _Track(self._mnemonic(column), column, None, False)
                for column in self.selected_columns()
            ]
        grouped: dict[str, list[object]] = {name: [] for name, _families in SLOTS}
        for ident in identification.curves:
            if ident.role is CurveRole.INDEX:
                continue
            slot = slot_for(ident.family_id)
            if slot is not None:
                grouped[slot].append(ident)
        plan: list[_Track] = []
        for name, _families in SLOTS:
            found = grouped[name]
            if not found:
                plan.append(_Track(name, None, _empty_slot_note(name), True))
                continue
            for ident in found:
                column = ident.curve.column_index
                if column in checked:
                    plan.append(_Track(ident.mnemonic, column, None, False))
                else:
                    plan.append(_Track(name, None, wording.CURVE_HIDDEN, True))
        for column in self._extra_order:
            if column in checked:
                plan.append(_Track(self._mnemonic(column), column, None, False))
        return plan

    def _draw_placeholder(
        self,
        plot: object,
        spec: _Track,
        *,
        parent: QtWidgets.QWidget | None = None,
        notes: list[_TrackSentence] | None = None,
    ) -> None:
        """An empty or hidden track: grey italic slot name, and the sentence. D105.

        ``parent`` is the widget the sentence is parented to. ``notes`` is the
        list that keeps it. Both default to the live track widget and list.
        """

        _set_title(plot, _short(spec.header), EMPTY_SLOT_INK, italic=True)
        plot.titleLabel.setToolTip(spec.note or "")
        plot.setLabel("bottom", "", color=AXIS_COLOUR)
        plot.getAxis("bottom").reserve_for_separate_labels()
        plot.setXRange(0, 1, padding=0)
        plot.enableAutoRange(x=False, y=False)
        if spec.note:
            self._add_placeholder_note(plot, spec.note, parent=parent, notes=notes)

    def _draw_curve(
        self,
        plot: object,
        run: object,
        dataset: object,
        spec: _Track,
        depths: numpy.ndarray,
        tables: object,
        *,
        line_width: float = CURVE_WIDTH,
    ) -> None:
        """One curve: its colour, a broken line at invalid samples, and its unit label. D72, D105, C7."""

        if spec.column is None:
            raise ValueError("A curve track needs a column.")
        column = spec.column
        curve = dataset.curves[column]
        family = self._family_of(column)
        colour = curve_colour(family)
        label, chosen = _axis_unit(run, column, curve)
        _set_title(plot, _short(spec.header), colour, italic=False)
        what = family if family is not None else "no family: drawn grey"
        tip = f"{curve.original_mnemonic} ({label}) · {what}"
        log_scale = _uses_log_scale(tables, family)
        values = numpy.asarray(curve.values, dtype=float).copy()
        invalid = _invalid_mask(run, column, len(values))
        left_off = 0
        if log_scale:
            nonpositive = numpy.isfinite(values) & (values <= 0)
            left_off = int(nonpositive.sum())
            values[nonpositive] = numpy.nan
            plot.setLogMode(x=True, y=False)
        values[invalid] = numpy.nan
        if left_off:
            tip = f"{tip}. {wording.values_left_off_log(left_off)}"
        if chosen:
            tip = f"{tip}. {chosen}"
        plot.titleLabel.setToolTip(tip)
        plot.setLabel("bottom", label, color=AXIS_COLOUR)
        plot.getAxis("bottom").reserve_for_separate_labels()
        plot.plot(values, depths, connect="finite", pen=pyqtgraph.mkPen(colour, width=line_width))
        original = numpy.asarray(curve.values, dtype=float)
        draw_x = invalid & numpy.isfinite(original)
        if log_scale:
            draw_x = draw_x & (original > 0)
        if bool(draw_x.any()):
            plot.plot(
                original[draw_x],
                depths[draw_x],
                pen=None,
                symbol="x",
                symbolPen=pyqtgraph.mkPen(colour, width=line_width),
                symbolBrush=None,
                symbolSize=8,
            )

    def _link_depth(
        self,
        dataset: object,
        low: float,
        high: float,
        *,
        plots: list[tuple[object, int]] | None = None,
        row_plots: list[object] | None = None,
        depth_column: _DepthColumn | None = None,
    ) -> None:
        """Every track shares one depth range. The depth column carries the values. D88, D105.

        ``plots``, ``row_plots`` and ``depth_column`` default to the live curve
        plots, the live row and the live depth column.
        """

        curve_plots = self._plots if plots is None else plots
        tracks = self._row_plots if row_plots is None else row_plots
        column = self.depth_column if depth_column is None else depth_column
        if not tracks:
            column.hide_depths()
            return
        master = curve_plots[0][0] if curve_plots else tracks[0]
        for plot in tracks:
            if plot is not master:
                plot.setYLink(master)
        depth_unit = dataset.grid.unit if dataset.grid.unit else "no unit"
        column.show_depths(depth_unit, master)
        # The depth column's blank bottom band is the same height as a track's
        # value axis, so its plotting area lines up with the tracks. D105.
        column.plot.getAxis("bottom").setHeight(tracks[0].getAxis("bottom").minimumHeight())
        if low != high:
            master.setYRange(low, high, padding=0)
            master.enableAutoRange(y=False)

    def _style_plot(self, plot: object) -> None:
        for side in ("left", "bottom"):
            plot.getAxis(side).setPen(AXIS_COLOUR)
            plot.getAxis(side).setTextPen(AXIS_COLOUR)
            # Show values as written: no automatic rescaling (porosity
            # 0.2-0.6 must not read as 200-600 "x0.001").
            plot.getAxis(side).enableAutoSIPrefix(False)
        # Every track keeps the same left axis: no depth values and no label,
        # so the plotting areas share the width equally. D105.
        plot.getAxis("left").setStyle(showValues=False)
        plot.setLabel("left", "")
        # No inset, so the plotting area is the column width and lines up with
        # the depth column. A long title must not widen the plotting area. D105.
        plot.layout.setContentsMargins(0, 0, 0, 0)
        plot.layout.setSpacing(0)

    def _fit_track_widths(self) -> None:
        """Share the plotting areas equally, at least TRACK_MIN_WIDTH, and scroll inside the track area. D105."""

        if self._fitting_tracks:
            return
        self._fitting_tracks = True
        try:
            self._apply_track_widths()
            # A scrollbar that appears on the first pass shortens the viewport.
            # The second pass matches the depth column to that height.
            self._apply_track_widths()
        finally:
            self._fitting_tracks = False

    def _apply_track_widths(self) -> None:
        """Set each track's width from the viewport, and keep the depth column level with it. D105.

        The left axis is the same on every track and carries no text, so the
        column width is the plotting area. TRACK_MIN_WIDTH applies to that area.
        """

        scroll = self.track_scroll
        viewport = scroll.viewport()
        self.depth_column.set_scrollbar_gap(scroll.height() - viewport.height())
        count = len(self._row_plots)
        available = viewport.width()
        height = max(viewport.height(), 1)
        if count == 0:
            if available > 0:
                self.tracks.setFixedSize(available, height)
            return
        if available < 1 or count * TRACK_MIN_WIDTH > available:
            widths = [TRACK_MIN_WIDTH] * count
        else:
            base, extra = divmod(available, count)
            widths = [base + (1 if index < extra else 0) for index in range(count)]
        layout = self.tracks.ci.layout
        layout.setSpacing(0)
        layout.setContentsMargins(0, 0, 0, 0)
        for index, width in enumerate(widths):
            self._set_one_track_width(self._row_plots[index], width, layout=layout, index=index)
        total = sum(widths)
        if self.tracks.width() != total or self.tracks.height() != height:
            self.tracks.setFixedSize(total, height)
        self._place_placeholder_notes()

    def _set_one_track_width(self, plot: object, width: int, *, layout: object, index: int) -> None:
        """Set one plot to one width. The plotting area is that width. D105."""

        layout.setColumnFixedWidth(index, width)
        layout.setColumnStretchFactor(index, 0)
        plot.setMinimumWidth(width)
        plot.setMaximumWidth(width)
        inner = plot.layout
        inner.setColumnFixedWidth(0, 0)
        inner.setColumnFixedWidth(2, 0)
        inner.setColumnFixedWidth(1, width)
        plot.titleLabel.setMinimumWidth(0)
        plot.titleLabel.setMaximumWidth(width)
        plot.getAxis("bottom").setMaximumWidth(width)

    def _clear_placeholder_notes(self) -> None:
        for label in self._placeholder_notes:
            label._track.vb.sigResized.disconnect(self._place_placeholder_notes)
            label.hide()
            label.setParent(None)
        self._placeholder_notes = []

    def _add_placeholder_note(
        self,
        plot: object,
        message: str,
        *,
        parent: QtWidgets.QWidget | None = None,
        notes: list[_TrackSentence] | None = None,
    ) -> None:
        """The empty or hidden sentence, wrapped inside the plotting area. D105.

        The label follows the ViewBox. It does not change the track layout.
        ``parent`` is the widget the sentence is parented to. ``notes`` is the
        list that keeps it. A sentence made for another target is not added to
        the window's list, and its plot is not connected to the window's placer.
        """

        host = self.tracks if parent is None else parent
        kept = self._placeholder_notes if notes is None else notes
        label = _TrackSentence(message, host)
        label._track = plot
        if kept is self._placeholder_notes:
            plot.vb.sigResized.connect(self._place_placeholder_notes)
        kept.append(label)

    def _plotting_rect(self, plot: object, *, tracks: QtWidgets.QWidget | None = None) -> QtCore.QRect:
        """The ViewBox, in the track widget's coordinates, after the layout has settled. D105.

        ``tracks`` is the widget the ViewBox is mapped into. It defaults to the
        live track widget.
        """

        host = self.tracks if tracks is None else tracks
        viewbox = plot.vb
        scene_rect = viewbox.parentItem().mapRectToScene(viewbox.geometry())
        mapped = host.mapFromScene(scene_rect).boundingRect()
        left = math.ceil(mapped.left() - 1e-6)
        top = math.ceil(mapped.top() - 1e-6)
        right = math.floor(mapped.right() + 1e-6)
        bottom = math.floor(mapped.bottom() + 1e-6)
        return QtCore.QRect(left, top, max(right - left, 1), max(bottom - top, 1))

    def _place_placeholder_notes(
        self,
        _viewbox: object = None,
        *,
        notes: list[_TrackSentence] | None = None,
        tracks: QtWidgets.QWidget | None = None,
    ) -> None:
        """Put each sentence inside its ViewBox. Called again when that area changes size. D105.

        ``notes`` is the list to place. ``tracks`` is the widget those sentences
        map into. Both default to the live list and the live track widget.
        """

        kept = self._placeholder_notes if notes is None else notes
        host = self.tracks if tracks is None else tracks
        for label in kept:
            rect = self._plotting_rect(label._track, tracks=host)
            if rect.width() < 2 or rect.height() < 2:
                continue
            label.setGeometry(rect)
            label.show()

    def _mnemonic(self, column: int) -> str:
        run = None if self._result is None else self._result.run
        if run is None or run.ingest.dataset is None:
            return ""
        return run.ingest.dataset.curves[column].original_mnemonic

    def _role_of(self, column: int):
        run = None if self._result is None else self._result.run
        if run is None or run.identification is None:
            return None
        return run.identification.curves[column].role

    def _family_of(self, column: int) -> str | None:
        """Stage 2's family for ``column``, or None when Stage 2 gave none."""

        run = None if self._result is None else self._result.run
        if run is None or run.identification is None:
            return None
        return run.identification.curves[column].family_id

    def _hover(self, position: object) -> None:
        for plot, column in self._plots:
            if plot.sceneBoundingRect().contains(position):
                depth = plot.vb.mapSceneToView(position).y()
                self.show_readout(column, float(depth))
                return

    def show_readout(self, column: int, depth: float) -> None:
        """Show the hover sentence and put the sample codes on its tooltip. D100."""

        text, tip = self._readout(column, depth)
        self.readout.setText(text)
        self.readout.setToolTip(tip)

    def readout_text(self, column: int, depth: float) -> str:
        """The hover sentence for the actual sample of ``column`` nearest ``depth``."""

        return self._readout(column, depth)[0]

    def _readout(self, column: int, depth: float) -> tuple[str, str]:
        """Hover words and the status codes they stand for. D100."""

        run = self._result.run
        index = hit_test(run.ingest.dataset.grid.values, depth)
        line = sample_line(run, column, index)
        return line.text, line.tip

    def select_sample(self, column: int, depth: float) -> None:
        """Select the actual sample nearest ``depth`` and fill the record pane. D84, D105, UXC5.

        A 1 px black line is drawn across that curve's track at the sample's
        depth. Presentation only. Nothing is written and no engine function
        is called.
        """

        run = None if self._result is None else self._result.run
        if run is None or run.ingest.dataset is None:
            return
        index = hit_test(run.ingest.dataset.grid.values, depth)
        self._selected_sample = (column, index)
        self.detail_record.show_lines(record_lines(run, column, index))
        self._draw_selection_mark()

    def _draw_selection_mark(self) -> None:
        """Draw the selected sample's depth on that curve's track, and nowhere else. UXC5, D105.

        Opening a file clears the selection. Hiding the track leaves nothing
        to draw. A later redraw puts the line back while the track is shown.
        """

        self._remove_selection_marks()
        selected = self._selected_sample
        run = None if self._result is None else self._result.run
        if selected is None or run is None or run.ingest.dataset is None:
            return
        column, index = selected
        values = run.ingest.dataset.grid.values
        if index < 0 or index >= len(values):
            return
        sample_depth = float(values[index])
        for plot, plotted in self._plots:
            if plotted != column:
                continue
            mark = pyqtgraph.InfiniteLine(
                pos=sample_depth,
                angle=0,
                pen=pyqtgraph.mkPen(AXIS_COLOUR, width=1),
                movable=False,
            )
            mark.setZValue(10)
            plot.addItem(mark)
            return

    def _remove_selection_marks(self) -> None:
        """Take every selection line off the tracks. UXC5."""

        for plot in self._row_plots:
            for item in list(plot.items):
                if isinstance(item, pyqtgraph.InfiniteLine):
                    plot.removeItem(item)

    def _track_clicked(self, event: object) -> None:
        """A click on a curve track selects that sample. The strip still only centres. D84, D105."""

        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            return
        position = event.scenePos()
        for plot, column in self._plots:
            if plot.sceneBoundingRect().contains(position):
                depth = float(plot.vb.mapSceneToView(position).y())
                self.select_sample(column, depth)
                return

    # ----- decisions -----

    def _record(self, finding: object, action: UserAction, fields: dict) -> None:
        """Record against the session last saved. Do not run the well. D47, D100, P21.7.

        The saved session stays current until the user re-runs or opens another
        file. A re-run asked for while a load is running is queued by
        ``open_path``; it is not dropped.
        """

        if self._loading:
            self.queue.set_form_enabled(False, _LOAD_REASON)
            self.statusBar().showMessage(_LOAD_REASON)
            return
        session = self._saved
        if session is None:
            if self._result is None or self._result.run is None:
                self.queue.set_form_enabled(False, _LOAD_REASON)
                return
            session = self._result.run.session_load.session
        try:
            recorded = record_decision(session, finding, action, app_data=self._app_data, **fields)
        except SessionNotWritten as exc:
            self.queue.show_message(exc.finding.message)
            return
        except ValueError as exc:
            self.queue.show_message(f"Not recorded. {exc}")
            return
        self._saved = recorded.session
        self._recorded_since_run += 1
        problem = self._show_freshness()
        self.queue.relabel(recorded.session)
        saved = f"Recorded for this well and saved to {recorded.path}."
        nxt = self.queue.next_open_id(finding.id)
        if nxt is None:
            self.queue._show_current(self.queue.tree.currentItem(), None)
            self.statusBar().showMessage(f"{saved} No open findings after this one.")
        else:
            self.queue.select_finding(nxt)
            self.statusBar().showMessage(saved)
        if problem is not None:
            self.queue.show_message(problem)
        self._refresh_review()
        self.queue.tree.setFocus()

    def _show_freshness(self) -> str | None:
        """Mark what the saved session made stale, or say the check failed. D102, UXC3.

        Returns the queue message when the check raises, and None when the
        rail, the items and the summary were updated. A failed check marks
        nothing. This does not run a stage.
        """

        if self._stamp is None or self._saved is None or self._result is None or self._result.run is None:
            self._view_stale = frozenset()
            self._paint_view()
            self.queue.clear_out_of_date()
            self.refusals.clear_out_of_date()
            self.queue.set_pending_count(self._recorded_since_run)
            return None
        before = {item.decision_id for item in self._result.run.session_load.session.decisions}
        recorded_ids = tuple(
            item.decision_id for item in self._saved.decisions if item.decision_id not in before
        )
        try:
            report = out_of_date(self._stamp, self._saved, recorded_ids)
        except ValueError as exc:
            self._view_stale = frozenset()
            self._paint_view()
            self.queue.clear_out_of_date()
            self.refusals.clear_out_of_date()
            self._show_rail(self._statuses(self._result))
            self.queue.set_pending_count(self._recorded_since_run)
            return f"Could not check what is out of date. {exc}"
        if not report.stale_stages:
            self._view_stale = frozenset()
            self._paint_view()
            self.queue.clear_out_of_date()
            self.refusals.clear_out_of_date()
            self._show_rail(self._statuses(self._result))
            self.queue.set_pending_count(self._recorded_since_run)
            return None
        statuses = self._statuses(self._result)
        for number in report.stale_stages:
            statuses[number] = StageStatus.STALE
        self._show_rail(statuses)
        self.queue.mark_out_of_date(report.stale_stages, report.causes)
        self.refusals.mark_out_of_date(report.stale_stages, report.causes)
        self.queue.show_impact("\n".join(_impact_lines(report)))
        self._view_stale = frozenset(report.stale_stages)
        self._paint_view()
        return None

    def rerun(self) -> None:
        """Run the shown file again with the decisions saved beside it. D100, D47."""

        if self._loading:
            self.statusBar().showMessage(_LOAD_REASON)
            return
        if self._result is None:
            self.statusBar().showMessage("No file is open.")
            return
        self.open_path(self._result.path)

    def _set_rerun_enabled(self, enabled: bool) -> None:
        self.rerun_action.setEnabled(enabled)
        self.queue.rerun_button.setEnabled(enabled)
        reason = "" if enabled else _LOAD_REASON
        self.rerun_action.setToolTip(reason)
        self.queue.rerun_button.setToolTip(reason)

    def _install_keymap(self) -> None:
        """Install one shortcut per binding token. The map lives in keymap.py. D100.

        Esc is a window shortcut so it can close the keymap overlay as well as
        the action form. It closes the form only while that form is open.
        """

        self._shortcuts: list[QtGui.QShortcut] = []
        for binding in BINDINGS:
            for token in binding.keys:
                if token == "Esc" or binding.acts_in == "anywhere":
                    parent: QtWidgets.QWidget = self
                    context = QtCore.Qt.ShortcutContext.WindowShortcut
                elif binding.acts_in == "action form":
                    parent = self.queue.form
                    context = QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut
                else:
                    parent = self.queue.tree
                    context = QtCore.Qt.ShortcutContext.WidgetShortcut
                shortcut = QtGui.QShortcut(sequence_for(token), parent)
                shortcut.setContext(context)
                shortcut.activated.connect(lambda b=binding, t=token: self._on_shortcut(b, t))
                self._shortcuts.append(shortcut)

    def _on_shortcut(self, binding: object, token: str) -> None:
        """Run one keymap binding. D100."""

        if self._keymap_overlay.isVisible() and token in {"Esc", "?", "F1"}:
            self._keymap_overlay.hide()
            return
        if token == "Esc":
            if self.queue.review_is_open():
                self.queue.close_review()
                self.queue.tree.setFocus()
                return
            if self.queue.form.isVisible():
                self._run_binding(binding, token)
            return
        self._run_binding(binding, token)

    def _run_binding(self, binding: object, token: str) -> None:
        if token == "Ctrl+R":
            self.rerun()
            return
        if token == "Ctrl+E":
            self._show_export_review()
            return
        if token == "Ctrl+O":
            self._choose_file()
            return
        if token in {"F1", "?"}:
            self._show_keymap()
            return
        if self._loading and self._key_waits_for_the_load(token):
            self.statusBar().showMessage(_LOAD_REASON)
            return
        if self._key_needs_finding(token) and self.queue.selected_finding() is None:
            self.statusBar().showMessage("Select a finding first.")
            return
        prompt = getattr(binding, "prompt", None)
        if prompt is not None:
            self.statusBar().showMessage(f"{binding.action} is not built yet ({prompt}).")
            return
        if token == "Enter" and getattr(binding, "acts_in", "") == "findings list":
            self._show_finding_record()
            return
        self._do_built(token)

    def _key_needs_finding(self, token: str) -> bool:
        return token in set("AXMDBOG") or token in {"1", "2", "3", "4", "5", "6", "7", "8", "9", "Enter"}

    def _key_waits_for_the_load(self, token: str) -> bool:
        return token == "Ctrl+R" or self._key_needs_finding(token) or token in {"Enter", "Esc"}

    def _do_built(self, token: str) -> None:
        if token in {"J", "↓"}:
            if not self.queue.move_finding(1):
                self.statusBar().showMessage("Select a finding first.")
            return
        if token in {"K", "↑"}:
            if not self.queue.move_finding(-1):
                self.statusBar().showMessage("Select a finding first.")
            return
        if token == "A":
            self._acknowledge()
            return
        if token == "B":
            self._open_batch()
            return
        if token in {"1", "2", "3", "4", "5", "6", "7", "8", "9"}:
            self._choose_numbered_option(int(token))
            return
        if token == "X":
            self._arm(UserAction.REJECT_PROPOSAL, self.queue.reason_edit)
            return
        if token == "D":
            self._arm(UserAction.DEFER, self.queue.reason_edit)
            return
        if token == "M":
            self._arm(UserAction.MAP_EXPLICITLY, self.queue.family_box)
            return
        if token == "G":
            finding = self.queue.selected_finding()
            if finding is not None:
                self._go_to_subject(finding, explain=True)
            return
        if token == "Z":
            self._full_well()
            return
        if token == "+":
            self._zoom_depth(0.5)
            return
        if token == "−":
            self._zoom_depth(2.0)
            return
        if token in {"[", "]"}:
            self._move_stage(-1 if token == "[" else 1)
            return
        if token == "Enter":
            self.queue.record_button.click()
            return
        if token == "Esc":
            self.queue.close_form()
            self.queue.tree.setFocus()

    def _open_batch(self) -> None:
        """Open the batch review for the selected item. D103, UXC4."""

        finding = self.queue.selected_finding()
        if finding is None:
            self.statusBar().showMessage("Select a finding first.")
            return
        if not self.queue.has_batch(finding):
            self.statusBar().showMessage(wording.NO_BATCH)
            return
        if self._loading or self._result is None:
            self.statusBar().showMessage(_LOAD_REASON)
            return
        session = self._saved
        if session is None:
            if self._result.run is None:
                self.statusBar().showMessage(_LOAD_REASON)
                return
            session = self._result.run.session_load.session
        curves = self._loaded_curves(self._result)
        try:
            if finding.check == "prefix_group":
                proposal = review_prefix_strip(session, finding, curves)
            else:
                proposal = review_acknowledgement(session, finding, curves)
        except ValueError as exc:
            self.statusBar().showMessage(str(exc))
            return
        ids = set(proposal.finding_ids)
        ids.update(member.finding_id for member in proposal.members)
        stages = {item.stage for item in session.findings if item.id in ids}
        self.queue.show_review(proposal, stale=bool(stages & self._view_stale))

    def _commit_batch(self, proposal: object, excluded: object, reason: object) -> None:
        """Record the open review and do what one record does, for every record written. D103."""

        if self._loading:
            self.statusBar().showMessage(_LOAD_REASON)
            return
        session = self._saved
        if session is None:
            if self._result is None or self._result.run is None:
                self.statusBar().showMessage(_LOAD_REASON)
                return
            session = self._result.run.session_load.session
        finding = self.queue.selected_finding()
        before = len(session.decisions)
        try:
            recorded = record_batch(session, proposal, excluded, reason if isinstance(reason, str) else "")
        except SessionNotWritten as exc:
            self.queue.review.message.setText(exc.finding.message)
            return
        except (TypeError, ValueError) as exc:
            self.queue.review.message.setText(f"Not recorded. {exc}")
            return
        written = len(recorded.session.decisions) - before
        self.queue.close_review()
        self._saved = recorded.session
        self._recorded_since_run += written
        problem = self._show_freshness()
        self.queue.relabel(recorded.session)
        saved = f"Recorded for this well and saved to {recorded.path}."
        nxt = None if finding is None else self.queue.next_open_id(finding.id)
        if nxt is None:
            self.queue._show_current(self.queue.tree.currentItem(), None)
            self.statusBar().showMessage(f"{saved} No open findings after this one.")
        else:
            self.queue.select_finding(nxt)
            self.statusBar().showMessage(saved)
        if problem is not None:
            self.queue.show_message(problem)
        self._refresh_review()
        self.queue.tree.setFocus()

    def _export_strip(self) -> QtWidgets.QWidget:
        """The reserved export strip: two facts and the review button. UXC10, P18.1."""

        region = QtWidgets.QWidget()
        region.setFixedHeight(EXPORT_HEIGHT)
        layout = QtWidgets.QVBoxLayout(region)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.review_fact = QtWidgets.QLabel(wording.REVIEW_NONE)
        self.review_fact.setWordWrap(True)
        self.review_fact.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        self.export_fact = QtWidgets.QLabel("")
        self.export_fact.setWordWrap(True)
        self.export_review_button = QtWidgets.QPushButton(wording.EXPORT_REVIEW_BUTTON)
        self.export_review_button.clicked.connect(self._show_export_review)
        layout.addWidget(self.review_fact)
        layout.addWidget(self.export_fact)
        layout.addWidget(self.export_review_button)
        return region

    def _review_session(self) -> Session | None:
        """The session a decision would be recorded against. D47."""

        if self._saved is not None:
            return self._saved
        if self._result is None or self._result.run is None:
            return None
        return self._result.run.session_load.session

    def _suggested_review_path(self) -> Path | None:
        if self._result is None:
            return None
        source = Path(self._result.path)
        return source.with_name(source.stem + ".polish-review.md")

    def _planned_images(self) -> tuple[ReviewImage, ...]:
        """Placeholder image records used only to name the files a write would create. D109."""

        images = [ReviewImage(b"", 1, 1, 0.0, 0.0, "", True, ())]
        box = self.export_panel.interval_box
        if box.isChecked() and box.isEnabled():
            images.append(ReviewImage(b"", 1, 1, 0.0, 0.0, "", False, ()))
        return tuple(images)

    def _view_depths(self) -> tuple[float, float] | None:
        """The depth range the tracks show, clipped to the well, or none. D105, D109, UXC5.

        None when no curve is shown, when the view does not overlap the well,
        or when the clipped range has no length. The coverage frame still
        receives the unclipped view.
        """

        if not self._plots:
            return None
        run = None if self._result is None else self._result.run
        if run is None or run.ingest.dataset is None:
            return None
        depths = run.ingest.dataset.grid.values
        well_low = float(min(depths))
        well_high = float(max(depths))
        rect = self._plots[0][0].getViewBox().viewRect()
        view_low = float(min(rect.top(), rect.bottom()))
        view_high = float(max(rect.top(), rect.bottom()))
        clipped_low = max(view_low, well_low)
        clipped_high = min(view_high, well_high)
        if clipped_low >= clipped_high:
            return None
        return clipped_low, clipped_high

    def _median_spacing(self) -> float | None:
        """Median sample spacing of the open well, or none. D109."""

        run = None if self._result is None else self._result.run
        if run is None or run.ingest.dataset is None:
            return None
        depths = numpy.asarray(run.ingest.dataset.grid.values, dtype=float)
        if len(depths) < 2:
            return None
        return float(numpy.median(numpy.diff(depths)))

    def _shows_less_than_full_well(self) -> bool:
        """True when the view starts or ends more than one median spacing inside the well. D109."""

        if not self._plots:
            return False
        view = self._view_depths()
        spacing = self._median_spacing()
        run = None if self._result is None else self._result.run
        if view is None or spacing is None or run is None or run.ingest.dataset is None:
            return False
        depths = run.ingest.dataset.grid.values
        well_low = float(min(depths))
        well_high = float(max(depths))
        return view[0] > well_low + spacing or view[1] < well_high - spacing

    def _depth_unit_text(self) -> str:
        run = None if self._result is None else self._result.run
        if run is None or run.ingest.dataset is None:
            return ""
        unit = run.ingest.dataset.grid.unit
        return unit if unit else "no unit"

    def _update_interval_box(self) -> None:
        """Enable the interval checkbox only when the tracks show less than the full well. D109."""

        if not hasattr(self, "export_panel"):
            return
        view = self._view_depths()
        unit = self._depth_unit_text()
        if view is None:
            self.export_panel.set_interval_box(
                enabled=False,
                text=wording.INTERVAL_IMAGE_ON_SCREEN,
                uncheck=True,
            )
            return
        text = wording.interval_image_checkbox(view[0], view[1], unit)
        enabled = self._shows_less_than_full_well()
        self.export_panel.set_interval_box(enabled=enabled, text=text, uncheck=not enabled)

    def _interval_box_changed(self, _checked: bool) -> None:
        """The file list follows the checkbox. The review list is not rebuilt. D109."""

        self.export_panel.set_file_names(self._planned_names())

    def _draw_review_images(self, report_path: Path | str) -> tuple[ReviewImage, ...]:
        """Draw the full-well image, and the interval image when the checkbox is checked. D109."""

        run = None if self._result is None else self._result.run
        if run is None or run.ingest.dataset is None:
            raise QcImageFailed(wording.QC_IMAGE_FAILED)
        depths = run.ingest.dataset.grid.values
        well = (float(min(depths)), float(max(depths)))
        written_at = datetime.datetime.now().astimezone()
        images = [render_qc_image(self, well, written_at=written_at, version=polish.__version__)]
        box = self.export_panel.interval_box
        if box.isChecked() and box.isEnabled():
            view = self._view_depths()
            if view is None:
                raise QcImageFailed(wording.QC_IMAGE_FAILED)
            images.append(render_qc_image(self, view, written_at=written_at, version=polish.__version__))
        return tuple(images)

    def _planned_names(self) -> tuple[str, ...]:
        suggested = self._suggested_review_path()
        if suggested is None or self._result is None:
            return ()
        stored = session_path(Path(self._result.path))
        session_file = stored if stored.is_file() else None
        images = self._planned_images()
        return tuple(path.name for path in planned_review_files(suggested, session_file, images=images))

    def _show_review_none(self) -> None:
        """No run: nothing to review, and Write stays disabled. UXC10."""

        if not hasattr(self, "review_fact"):
            return
        self.review_fact.setText(wording.REVIEW_NONE)
        self.export_fact.setText("")
        self.export_fact.hide()
        messages: tuple[str, ...] = ()
        if self._result is not None and self._result.unclassified is not None and self._result.partial is not None:
            messages = tuple(item.message for item in self._result.partial.findings)
        self.export_panel.show_none(messages)
        self.export_panel.write_button.setEnabled(False)
        self.export_panel.reset_interval_box()

    def _refresh_review(self) -> None:
        """Refresh the strip and the tab from the run and the session a decision would use. UXC10, D102."""

        if self._loading or self._result is None or self._result.run is None or self._stamp is None:
            self._show_review_none()
            return
        session = self._review_session()
        if session is None:
            self._show_review_none()
            return
        state = review_state(self._stamp, session)
        waiting = len(state.waiting)
        self.review_fact.setText(wording.REVIEW_DONE if waiting == 0 else wording.review_open(waiting))
        reasons = 1 if state.unchecked else len(state.permission.reasons)
        if state.permission.allowed:
            self.export_fact.setText(wording.EXPORT_PERMITTED)
        else:
            self.export_fact.setText(wording.export_blocked(reasons))
        self.export_fact.show()
        write_enabled = state.permission.allowed and not self._loading
        self.export_panel.show_review(
            self._result.run,
            session,
            state,
            self._planned_names(),
            write_enabled=write_enabled,
        )

    def _show_export_review(self) -> None:
        """Show the Export review tab. D100, UXC10."""

        self.tabs.setCurrentWidget(self.export_panel)

    def _go_to_review_items(self) -> None:
        """The existing go-to-items action, from the export review. UXC3."""

        self.tabs.setCurrentWidget(self.queue)
        self.queue.go_to_first_marked()

    def _write_review(self) -> None:
        """Save dialog, refuse protected names, confirm, then write. D83, D19, D17."""

        if self._loading or self._result is None or self._result.run is None:
            return
        session = self._review_session()
        if session is None or self._stamp is None:
            return
        state = review_state(self._stamp, session)
        if not state.permission.allowed:
            return
        suggested = self._suggested_review_path()
        if suggested is None:
            return
        chosen, _filter = QtWidgets.QFileDialog.getSaveFileName(
            self,
            wording.WRITE_REVIEW,
            str(suggested),
            "Markdown (*.md)",
            options=QtWidgets.QFileDialog.Option.DontConfirmOverwrite,
        )
        if not chosen:
            return
        source = Path(self._result.path)
        stored = session_path(source)
        session_file = stored if stored.is_file() else None
        images = self._planned_images()
        targets = planned_review_files(chosen, session_file, images=images)
        input_path = source.resolve()
        live = stored.resolve()
        named = Path(chosen).resolve()
        for candidate in (named, *(path.resolve() for path in targets)):
            if candidate == input_path:
                self.statusBar().showMessage(wording.WRITE_IS_INPUT)
                return
            if candidate == live:
                self.statusBar().showMessage(wording.WRITE_IS_SESSION)
                return
        replacing = tuple(path.name for path in targets if path.exists())
        names = tuple(path.name for path in targets)
        folder = str(Path(chosen).resolve().parent)
        if not self._confirm_review_write(names, replacing, folder):
            return
        try:
            drawn = self._draw_review_images(chosen)
        except QcImageFailed:
            self.statusBar().showMessage(wording.QC_IMAGE_FAILED)
            return
        report = build_review(
            self._result.run,
            session,
            state.records,
            local_tables_directory=self._tables,
            images=drawn,
            report_path=chosen,
        )
        try:
            written = write_review(report, source, session_file, chosen, overwrite=True, images=drawn)
        except OutputRefused as exc:
            self.statusBar().showMessage(str(exc))
            return
        except ReviewWriteFailed as exc:
            self.statusBar().showMessage(wording.write_failed(tuple(path.name for path in exc.replaced)))
            return
        except OSError:
            self.statusBar().showMessage(wording.write_failed(()))
            return
        self.statusBar().showMessage(wording.files_written(tuple(path.name for path in written)))

    def _confirm_review_write(self, names: tuple[str, ...], replacing: tuple[str, ...], folder: str) -> bool:
        """Final confirmation. Cancel is the default. D83."""

        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle(wording.CONFIRM_WRITE_TITLE)
        box.setText(wording.confirm_write(names, replacing, folder))
        write = box.addButton(wording.WRITE_BUTTON, QtWidgets.QMessageBox.ButtonRole.AcceptRole)
        cancel = box.addButton(wording.CANCEL_BUTTON, QtWidgets.QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel)
        box.exec()
        return box.clickedButton() is write

    def _paint_view(self) -> None:
        """Mark the depth summary, curve columns and tracks from the last freshness check. D103, UXC3."""

        stale = self._view_stale
        font = self.depth_summary.font()
        font.setItalic(1 in stale)
        self.depth_summary.setFont(font)
        prefix = wording.DEPTH_OUT_OF_DATE if 1 in stale and self._depth_plain else ""
        self.depth_summary.setText(prefix + self._depth_plain)
        marked = {index for stage, columns in _STAGE_COLUMNS.items() if stage in stale for index in columns}
        labels = [
            name + wording.HEADER_OUT_OF_DATE if index in marked else name for index, name in enumerate(_COLUMNS)
        ]
        # A font set on a fresh cell changes it, and column 0 redraws the tracks.
        # The signals stay blocked for the whole pass, as they do in _show_curves.
        self.table.blockSignals(True)
        self.table.setHorizontalHeaderLabels(labels)
        italic = self.table.font()
        italic.setItalic(True)
        plain = self.table.font()
        plain.setItalic(False)
        for row in range(self.table.rowCount()):
            for column in range(self.table.columnCount()):
                item = self.table.item(row, column)
                if item is None:
                    continue
                item.setFont(italic if column in marked else plain)
        self.table.blockSignals(False)
        self.tracks_stale.setVisible(0 in stale)
        if 0 in stale:
            self._place_tracks_stale()
        self.coverage.set_out_of_date(0 in stale)

    def _place_tracks_stale(self) -> None:
        """Keep the out-of-date line at the top of the tracks area. D103."""

        self.tracks_stale.adjustSize()
        width = max(self.tracks.width() - 16, 1)
        self.tracks_stale.setGeometry(8, 4, width, max(self.tracks_stale.sizeHint().height(), 24))
        self.tracks_stale.raise_()

    def _acknowledge(self) -> None:
        finding = self.queue.selected_finding()
        if finding is None:
            self.statusBar().showMessage("Select a finding first.")
            return
        offered, _notes = usable_actions(finding)
        if UserAction.ACKNOWLEDGE not in offered:
            self._not_offered(finding, UserAction.ACKNOWLEDGE)
            return
        self._record(finding, UserAction.ACKNOWLEDGE, {})

    def _arm(self, action: UserAction, focus: QtWidgets.QWidget) -> None:
        finding = self.queue.selected_finding()
        if finding is None:
            self.statusBar().showMessage("Select a finding first.")
            return
        offered, _notes = usable_actions(finding)
        if action not in offered or not self.queue.select_action(action):
            self._not_offered(finding, action)
            return
        focus.setFocus()
        self.statusBar().clearMessage()

    def _choose_numbered_option(self, number: int) -> None:
        finding = self.queue.selected_finding()
        if finding is None:
            self.statusBar().showMessage("Select a finding first.")
            return
        offered, _notes = usable_actions(finding)
        if UserAction.CHOOSE_OPTION not in offered:
            self._not_offered(finding, UserAction.CHOOSE_OPTION)
            return
        self.queue.select_action(UserAction.CHOOSE_OPTION)
        labels = self.queue.option_labels()
        if number > len(labels):
            self.statusBar().showMessage(f"This question has {len(labels)} options.")
            return
        self.queue.select_option(labels[number - 1])
        self.queue.reason_edit.setFocus()
        self.statusBar().clearMessage()

    def _not_offered(self, finding: object, action: UserAction) -> None:
        _offered, notes = usable_actions(finding)
        sentence = f"{words(action)} is not offered for this finding."
        if notes:
            sentence = f"{sentence} {' '.join(notes)}"
        self.statusBar().showMessage(sentence)

    def _move_stage(self, delta: int) -> None:
        count = self.rail.count()
        if count == 0:
            return
        current = self.rail.currentRow()
        if current < 0:
            target = 0 if delta > 0 else count - 1
        else:
            target = min(count - 1, max(0, current + delta))
        self.rail.setCurrentRow(target)

    def _show_coverage_readout(self, text: str, tip: str) -> None:
        """The strip's hover sentence. The codes stay on the tooltip. D100, D104."""

        self.readout.setText(text)
        self.readout.setToolTip(tip)

    def _centre_tracks(self, depth: float) -> None:
        """Centre every track on ``depth``, keeping the span. Presentation only. D104, UXC5.

        With no tracks shown this does nothing, and the strip draws no frame.
        """

        if not self._plots:
            return
        plot = self._plots[0][0]
        span = float(plot.getViewBox().viewRect().height())
        if span <= 0:
            return
        half = span / 2.0
        plot.setYRange(depth - half, depth + half, padding=0)

    def _bind_coverage_frame(self) -> None:
        """The strip's frame follows the tracks' depth range. D104."""

        if not self._plots:
            self.coverage.set_shown_depths(None)
            return
        box = self._plots[0][0].getViewBox()
        box.sigYRangeChanged.connect(self._on_track_range)
        self._on_track_range()

    def _on_track_range(self, *_args: object) -> None:
        if not self._plots:
            self.coverage.set_shown_depths(None)
            self._update_interval_box()
            if hasattr(self, "export_panel"):
                self.export_panel.set_file_names(self._planned_names())
            return
        rect = self._plots[0][0].getViewBox().viewRect()
        self.coverage.set_shown_depths(float(min(rect.top(), rect.bottom())), float(max(rect.top(), rect.bottom())))
        self._update_interval_box()
        if hasattr(self, "export_panel"):
            self.export_panel.set_file_names(self._planned_names())

    def _retitle_tabs(self, *_args: object) -> None:
        """Keep both tab counts visible, including zero. D106."""

        findings = len(self.queue.findings_shown())
        self.tabs.setTabText(0, f"Findings ({findings})")
        declined = words(IssueDisposition.DECLINED_BY_POLISH)
        self.tabs.setTabText(1, f"{declined} ({self.refusals.count()})")
        self.tabs.setTabText(2, "Export review")

    def _finding_chosen(self, _current: object, _previous: object) -> None:
        """Selecting a finding goes to its subject. Nothing is recorded. UXC5."""

        finding = self.queue.selected_finding()
        if finding is None:
            return
        self._go_to_subject(finding, explain=False)

    def _refusal_chosen(self, finding: object) -> None:
        """Selecting a refusal card goes to its subject. Nothing is recorded. D106, UXC5."""

        if finding is None:
            return
        self._go_to_subject(finding, explain=False)

    def _show_finding_record(self) -> None:
        """Show the selected item in the record pane. Focus stays in the list. D100, UXC5.

        The session is the one a decision would be recorded against, so a
        decision saved a moment ago is already in the record.
        """

        finding = self.queue.selected_finding()
        if finding is None:
            self.statusBar().showMessage("Select a finding first.")
            return
        run = None if self._result is None else self._result.run
        session = self._saved
        if session is None and run is not None:
            session = run.session_load.session
        self.detail_record.show_lines(finding_record_lines(finding, session, run, self.queue.curve_names()))
        self.queue.tree.setFocus()

    def _go_to_subject(self, finding: object, explain: bool) -> None:
        """Move the depth view to this item, or say why it cannot. UXC5, D100.

        Presentation only. The sentence comes from ``classify_subject``, not
        from the end of the subject words. With no interval and ``explain``
        false, the view stays and the status bar is left as it is.
        """

        run = None if self._result is None else self._result.run
        tracks = self._tracks_drawn()
        subject = classify_subject(finding, run)
        if explain and not tracks:
            self.statusBar().showMessage(wording.GO_TO_NO_TRACKS)
            return
        if subject.kind == "no_measured":
            if explain:
                self.statusBar().showMessage(wording.GO_TO_NO_SAMPLES)
            return
        if subject.kind == "not_run":
            if explain and tracks:
                self.statusBar().showMessage(wording.GO_TO_NO_INTERVAL)
            return
        if subject.interval is None:
            if explain:
                self.statusBar().showMessage(wording.GO_TO_WHOLE_FILE)
            return
        if not tracks or run is None or run.ingest.dataset is None:
            return
        low, high = _subject_range(subject.interval, run.ingest.dataset.grid.values)
        self._plots[0][0].setYRange(low, high, padding=0)

    def _tracks_drawn(self) -> bool:
        """True when Depth Axis completed and the tracks were drawn. D88, UXC5."""

        run = None if self._result is None else self._result.run
        if run is None or run.depth is None or run.depth.status is not StageStatus.COMPLETE:
            return False
        if run.ingest.dataset is None:
            return False
        return bool(self._plots)

    def _zoom_depth(self, factor: float) -> None:
        """Zoom every track about the centre of its view. Presentation only. UXC5, D100."""

        if not self._plots:
            return
        box = self._plots[0][0].getViewBox()
        box.scaleBy((1.0, factor), box.viewRect().center())

    def _full_well(self) -> None:
        """Show the whole depth axis. Presentation only. UXC5, D100."""

        run = None if self._result is None else self._result.run
        if run is None or run.ingest.dataset is None or not self._plots:
            return
        depths = run.ingest.dataset.grid.values
        low = float(depths.min())
        high = float(depths.max())
        if low == high:
            return
        self._plots[0][0].setYRange(low, high, padding=0.02)

    def _show_keymap(self) -> None:
        self._place_overlay()
        self._keymap_overlay.show()
        self._keymap_overlay.raise_()

    def _place_overlay(self) -> None:
        central = self.centralWidget()
        if central is None or not hasattr(self, "_keymap_overlay"):
            return
        rail = self.rail.width() or RAIL_WIDTH
        queue = self.queue_region.width() or QUEUE_WIDTH
        self._keymap_overlay.setGeometry(rail, 0, max(0, central.width() - rail - queue), central.height())


class _KeymapOverlay(QtWidgets.QFrame):
    """The keymap drawn over the main area. It is not a dialog. D100."""

    def __init__(self, parent: QtWidgets.QWidget) -> None:
        super().__init__(parent)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.setAutoFillBackground(True)
        self.setStyleSheet("QFrame { background: white; color: black; border: 1px solid black; }")
        layout = QtWidgets.QVBoxLayout(self)
        title = QtWidgets.QLabel("Keyboard map")
        title.setStyleSheet("font-weight: bold; background: white; color: black;")
        layout.addWidget(title)
        self.body = QtWidgets.QTextEdit()
        self.body.setReadOnly(True)
        self.body.setFocusPolicy(QtCore.Qt.FocusPolicy.NoFocus)
        self.body.setPlainText(overlay_text())
        self.body.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.body.setStyleSheet("background: white; color: black;")
        font = self.body.font()
        font.setPointSize(11)
        self.body.setFont(font)
        layout.addWidget(self.body, 1)
