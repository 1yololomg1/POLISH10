"""The coverage strip beside the log tracks. D104, D70, D72, D73, D74, D100, UXC5, UXC6.

The strip is COVERAGE_WIDTH wide and as tall as the tracks. A 64 px header,
the drawing, and a fixed legend share that height, and the horizontal
scrollbar is reserved from the start. The legend is four swatch rows; its
tooltip keeps the full wording. Columns come from the arrangement.
Pixel rows come from polish.render. This module only paints them.

Stack onto, Pull out, and Reset change the arrangement and nothing else.

Structure
---------
PaintColumn
    One column handed to the painter: header, colour, and rows.
CoverageStrip
    The strip widget: header, drawing, legend, notes, and the context menu.
    ``draw_header_band`` and ``draw_body`` paint the whole strip at a given
    pixel height without changing the live cache, row count or widths.
_Legend
    Four swatch rows at one fixed height. The tooltip is the full wording.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy
from PySide6 import QtCore, QtGui, QtWidgets

from polish.model.states import GapClass, SampleStatus, StageStatus
from polish.render.coverage import CoverageRows, RowBody, combine_rows, coverage_rows, state_sentence
from polish.tables.loader import load_shipped_tables
from polish_ui.arrangement import StripCurve, arrange
from polish_ui.curve_colours import STACK_COLOUR, curve_colour
from polish_ui.theme import (
    AXIS_COLOUR,
    COVERAGE_GUTTER,
    COVERAGE_HEADER,
    COVERAGE_MIN_COLUMN,
    COVERAGE_WIDTH,
    EMPTY_SLOT_INK,
    EMPTY_SLOT_OUTLINE,
)
from polish_ui.wording import (
    COVERAGE_NOT_RUN,
    FAMILY_NAME_NOT_IN_THE_TABLE,
    NO_FAMILY,
    TRACKS_OUT_OF_DATE,
    coverage_gap_names,
    coverage_gutter_sentence,
    coverage_hover,
    coverage_legend,
    words,
)

# Legend swatches. The body paints match _paint_body; the gutter matches _paint_gutter.
_SWATCH_W = 16
_SWATCH_H = 12
_LEGEND_PAD = 4
_LEGEND_GAP = 6

_WHITE = (255, 255, 255)
_OUTLINE = QtGui.QColor(EMPTY_SLOT_OUTLINE)
_OUTLINE_RGB = numpy.array((_OUTLINE.red(), _OUTLINE.green(), _OUTLINE.blue()), dtype=numpy.uint8)


@dataclass(frozen=True)
class PaintColumn:
    """One column the drawing paints, already reduced to rows. D104."""

    header: str
    tooltip: str
    colour: str | None
    rows: CoverageRows | None
    kind: str = "curve"


@dataclass
class _Source:
    """What coverage_rows needs for one curve. The arrays stay the dataset's."""

    depths: numpy.ndarray
    values: numpy.ndarray
    statuses: tuple[SampleStatus, ...]
    summaries: tuple[object, ...]


@dataclass
class _Paint:
    """A column plus the member rows a stack hover names. D104."""

    header: str
    tooltip: str
    kind: str
    colour: str | None
    rows: CoverageRows | None
    member_rows: tuple[CoverageRows, ...]
    member_names: tuple[str, ...]


def column_widths(count: int, viewport_width: int) -> list[int]:
    """Share ``viewport_width`` across ``count`` columns, at least the minimum. D104.

    When the minimum does not fit, every column is the minimum and the strip
    scrolls. The widths sum to the viewport when they do fit, so the drawing
    does not leave a gap.
    """

    if count <= 0 or viewport_width < 1:
        return []
    if count * COVERAGE_MIN_COLUMN <= viewport_width:
        base = viewport_width // count
        extra = viewport_width % count
        return [base + (1 if index < extra else 0) for index in range(count)]
    return [COVERAGE_MIN_COLUMN] * count


class CoverageStrip(QtWidgets.QWidget):
    """Full-well columns to the left of the tracks. D104, UXC5, UXC6.

    ``hovered`` is the readout sentence and the status codes. ``clicked`` is
    the depth under the pointer. The window centres the tracks; with no
    tracks it ignores the click.
    """

    hovered = QtCore.Signal(str, str)
    clicked = QtCore.Signal(float)
    track_change = QtCore.Signal(int, bool)

    def __init__(self) -> None:
        super().__init__()
        self.setFixedWidth(COVERAGE_WIDTH)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Fixed, QtWidgets.QSizePolicy.Policy.Expanding)
        self._tables = load_shipped_tables()
        self._arrangement = None
        self._sources: dict[int, _Source] = {}
        self._cache: dict[int, CoverageRows] = {}
        self._paints: list[_Paint] = []
        self._widths: list[int] = []
        self._row_count = 0
        self._draw_h = 1
        self._depth_top = 0.0
        self._depth_bottom = 0.0
        self._unit = ""
        self._mode = "unavailable"
        self._locked: int | None = None
        self._frame: tuple[float, float] | None = None
        self._fitting = False
        self._shown_columns: frozenset[int] = frozenset()

        self._header = _Header(self)
        self.drawing = _Drawing(self)
        self._canvas = QtWidgets.QWidget()
        canvas = QtWidgets.QVBoxLayout(self._canvas)
        canvas.setContentsMargins(0, 0, 0, 0)
        canvas.setSpacing(0)
        canvas.addWidget(self._header)
        canvas.addWidget(self.drawing)

        self._scroll = QtWidgets.QScrollArea()
        self._scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self._scroll.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setWidgetResizable(False)
        self._scroll.setWidget(self._canvas)
        self._scroll.viewport().installEventFilter(self)

        self._legend = _Legend()

        self._note = QtWidgets.QLabel(COVERAGE_NOT_RUN, self)
        self._note.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self._note.setWordWrap(True)
        _ink(self._note, fill=True)
        self._stale = QtWidgets.QLabel(TRACKS_OUT_OF_DATE, self)
        self._stale.setWordWrap(True)
        _ink(self._stale, fill=True)
        self._stale.hide()

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._scroll, 1)
        layout.addWidget(self._legend)
        self._show_note(True)

    def show_unavailable(self) -> None:
        """Stage 4 did not complete. One line, and no columns. D104."""

        self._mode = "unavailable"
        self._arrangement = None
        self._sources = {}
        self._cache = {}
        self._paints = []
        self._frame = None
        self._note.setText(COVERAGE_NOT_RUN)
        self._show_note(True)
        self._stale.hide()
        self._fit(recompute=False)

    def show_run(self, run: object) -> None:
        """Draw the strip from one finished Stage 4, in the opening arrangement. D104.

        The arrangement is rebuilt. A previous file's stacking is not kept.
        """

        validity = getattr(run, "validity", None)
        identification = getattr(run, "identification", None)
        dataset = getattr(getattr(run, "ingest", None), "dataset", None)
        if (
            validity is None
            or getattr(validity, "status", None) is not StageStatus.COMPLETE
            or identification is None
            or dataset is None
        ):
            self.show_unavailable()
            return
        depths = dataset.grid.values
        sources: dict[int, _Source] = {}
        curves: list[StripCurve] = []
        for index, curve in enumerate(dataset.curves):
            identified = identification.curves[index]
            assessed = validity.curves[index]
            statuses = tuple(sample.status for sample in assessed.samples)
            sources[index] = _Source(depths, curve.values, statuses, assessed.summaries)
            curves.append(
                StripCurve(
                    column_index=index,
                    mnemonic=curve.original_mnemonic,
                    family_id=identified.family_id,
                    role=identified.role,
                    family_words=self._family_words(identified.family_id),
                    slot_name="",
                )
            )
        self._arrangement = arrange(curves)
        self._sources = sources
        self._cache = {}
        self._row_count = 0
        self._depth_top = float(depths[0])
        self._depth_bottom = float(depths[-1])
        self._unit = dataset.grid.unit or ""
        self._mode = "well"
        self._show_note(False)
        self._fit(recompute=True)

    def show_painted(
        self,
        columns: list[PaintColumn],
        depth_top: float,
        depth_bottom: float,
        unit: str = "",
    ) -> None:
        """Paint columns whose rows are already built. Used by the greyscale check. D104.

        Resizing does not recompute them. ``lock_drawing`` keeps the drawing
        at the row count those columns were built for.
        """

        self._mode = "painted"
        self._arrangement = None
        self._sources = {}
        self._cache = {}
        self._depth_top = float(depth_top)
        self._depth_bottom = float(depth_bottom)
        self._unit = unit
        self._frame = None
        self._paints = [
            _Paint(
                header=item.header,
                tooltip=item.tooltip,
                kind=item.kind,
                colour=item.colour,
                rows=item.rows,
                member_rows=(item.rows,) if item.rows is not None else (),
                member_names=(item.header,),
            )
            for item in columns
        ]
        self._show_note(False)
        self._fit(recompute=False)

    def lock_drawing(self, rows: int) -> None:
        """Fix the drawing area at ``rows`` pixels. The scrollbar stays reserved. D104."""

        self._locked = rows
        bar = max(self._scroll.horizontalScrollBar().sizeHint().height(), 1)
        self.setFixedHeight(COVERAGE_HEADER + rows + bar + self._legend.height())

    def set_out_of_date(self, out_of_date: bool) -> None:
        """Show the tracks' out-of-date line on the strip as well. D104, D102."""

        show = bool(out_of_date) and self._mode == "well"
        self._stale.setVisible(show)
        if show:
            self._place_stale()

    def set_shown_depths(self, low: float | None, high: float | None = None) -> None:
        """The depth range the tracks are showing, or none when they are not. D104."""

        if low is None or high is None or self._mode != "well":
            self._frame = None
        else:
            self._frame = (float(low), float(high))
        self.drawing.update()

    def draw_header_band(self, height: int) -> QtGui.QImage:
        """Column names at ``height`` pixels, across the whole strip. D104, D100.

        Every column is at ``column_widths(count, COVERAGE_WIDTH)``. The live
        strip's cached rows, row count and widths are not changed.
        """

        paints, widths = self._whole_strip_columns(max(self._row_count, 1))
        width = max(sum(widths), 1)
        image = QtGui.QImage(width, max(int(height), 1), QtGui.QImage.Format.Format_RGB888)
        image.fill(QtGui.QColor("white"))
        painter = QtGui.QPainter(image)
        _paint_header_band(painter, paints, widths, image.height())
        painter.end()
        return image

    def draw_body(
        self,
        height: int,
        low: float | None = None,
        high: float | None = None,
    ) -> QtGui.QImage:
        """The body at ``height`` pixels, with the frame for a depth range. D104.

        Rows are computed with ``coverage_rows`` from this strip's sources.
        Every column is at ``column_widths(count, COVERAGE_WIDTH)``. The live
        strip's cached rows, row count and widths are not changed. ``low`` and
        ``high`` are the framed depths, or none when there is no frame.
        """

        paints, widths = self._whole_strip_columns(max(int(height), 1))
        image = _raster_columns(paints, widths, max(int(height), 1))
        if low is None or high is None:
            return image
        painter = QtGui.QPainter(image)
        top = self._depth_to_y_at(min(low, high), image.height())
        bottom = self._depth_to_y_at(max(low, high), image.height())
        _draw_depth_frame(painter, image.width(), (top, bottom))
        painter.end()
        return image

    def headers(self) -> tuple[str, ...]:
        """Column headers, left to right. D104."""

        if self._arrangement is not None:
            return self._arrangement.headers()
        return tuple(paint.header for paint in self._paints)

    def tooltips(self) -> tuple[str, ...]:
        """Column tooltips, left to right. D104."""

        if self._arrangement is not None:
            return self._arrangement.tooltips()
        return tuple(paint.tooltip for paint in self._paints)

    def set_shown_columns(self, columns: frozenset[int]) -> None:
        """Curve columns that currently have a track. Presentation only. D105."""

        self._shown_columns = columns

    def menu_for(self, index: int) -> QtWidgets.QMenu:
        """The header menu: Stack onto, Show curves, and Show or Hide track. D104, D105, UXC5.

        Show as track and Hide track are offered on a column that is one curve,
        and beside Pull out for each member of a stack. An empty slot and a
        stack do not offer them on the column itself.
        """

        menu = QtWidgets.QMenu(self)
        arrangement = self._arrangement
        if arrangement is None or not 0 <= index < len(arrangement.columns):
            return menu
        column = arrangement.columns[index]
        if column.kind in ("curve", "pulled") and len(column.members) == 1:
            self._add_track_action(menu, column.members[0].column_index)
        stack = menu.addMenu("Stack onto")
        for other, item in enumerate(arrangement.columns):
            if other == index:
                continue
            action = stack.addAction(item.header)
            action.triggered.connect(lambda checked=False, source=index, target=other: self._do_stack(source, target))
        if column.kind in ("other", "stack") and column.members:
            show = menu.addMenu("Show curves")
            for member_index, member in enumerate(column.members):
                sub = show.addMenu(member.mnemonic)
                pull = sub.addAction("Pull out")
                pull.triggered.connect(
                    lambda checked=False, col=index, mem=member_index: self._do_pull(col, mem)
                )
                self._add_track_action(sub, member.column_index)
        return menu

    def _add_track_action(self, menu: QtWidgets.QMenu, column_index: int) -> None:
        """Show as track, or Hide track when that curve is already shown. D105, UXC5."""

        shown = column_index in self._shown_columns
        text = "Hide track" if shown else "Show as track"
        action = menu.addAction(text)
        action.triggered.connect(
            lambda checked=False, col=column_index, show=not shown: self.track_change.emit(col, show)
        )

    def reset_columns(self) -> None:
        """Return to the opening arrangement. Presentation only. D104, UXC5."""

        if self._arrangement is None:
            return
        self._arrangement.reset()
        self._compose()
        self._fit(recompute=False)

    def column_spans(self) -> list[tuple[int, int]]:
        """``(x, width)`` of each column in the drawing, in pixels. D104."""

        spans: list[tuple[int, int]] = []
        cursor = 0
        for width in self._widths:
            spans.append((cursor, width))
            cursor += width
        return spans

    def frame_y(self) -> tuple[float, float] | None:
        """Top and bottom of the track frame, in drawing pixels. D104."""

        if self._frame is None:
            return None
        top = self._depth_to_y(min(self._frame))
        bottom = self._depth_to_y(max(self._frame))
        return (top, bottom)

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """Refit when the scroll viewport changes size. The scrollbar stays. D104."""

        if watched is self._scroll.viewport() and event.type() == QtCore.QEvent.Type.Resize:
            self._fit(recompute=False)
        return super().eventFilter(watched, event)

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        """Keep the note and the out-of-date line on the strip. D104."""

        super().resizeEvent(event)
        self._note.setGeometry(self.rect())
        self._place_stale()
        self._fit(recompute=False)

    def _do_stack(self, source: int, target: int) -> None:
        if self._arrangement is None:
            return
        self._arrangement.stack_onto(source, target)
        self._compose()
        self._fit(recompute=False)

    def _do_pull(self, column: int, member: int) -> None:
        if self._arrangement is None:
            return
        self._arrangement.pull_out(column, member)
        self._compose()
        self._fit(recompute=False)

    def _family_words(self, family_id: str | None) -> str:
        if family_id is None:
            return NO_FAMILY
        record = self._tables.family(family_id)
        if record is None:
            return FAMILY_NAME_NOT_IN_THE_TABLE
        return record.display_name

    def _show_note(self, show: bool) -> None:
        self._note.setVisible(show)
        self._scroll.setVisible(not show)
        self._legend.setVisible(not show)
        if show:
            self._note.setGeometry(self.rect())
            self._note.raise_()

    def _place_stale(self) -> None:
        self._stale.adjustSize()
        width = max(self.width() - 16, 1)
        self._stale.setGeometry(8, 4, width, max(self._stale.sizeHint().height(), 24))
        self._stale.raise_()

    def _fit(self, *, recompute: bool) -> None:
        if self._fitting:
            return
        # Before the strip is on screen the viewport has no height. Computing
        # rows then would throw away a full-well pass on the next resize.
        if self._locked is None and self._scroll.viewport().height() < 1:
            return
        self._fitting = True
        try:
            viewport = self._scroll.viewport()
            view_w = viewport.width()
            if view_w < 1:
                view_w = COVERAGE_WIDTH
            if self._locked is not None:
                draw_h = self._locked
            else:
                draw_h = max(1, viewport.height() - COVERAGE_HEADER)
            self._draw_h = draw_h
            if self._mode == "well" and self._arrangement is not None:
                if recompute or draw_h != self._row_count or not self._cache:
                    self._compute(draw_h)
                else:
                    self._compose()
            widths = column_widths(len(self._paints), view_w)
            content_w = max(sum(widths), view_w)
            self._widths = widths
            self._header.setFixedHeight(COVERAGE_HEADER)
            self.drawing.setFixedHeight(draw_h)
            self._canvas.setFixedSize(content_w, COVERAGE_HEADER + draw_h)
            self._header.update()
            self.drawing.update()
        finally:
            self._fitting = False

    def _compute(self, row_count: int) -> None:
        """Build one CoverageRows per drawn curve, at this pixel height. D104, D74."""

        cache: dict[int, CoverageRows] = {}
        arrangement = self._arrangement
        if arrangement is None:
            raise RuntimeError("Coverage rows are computed only after an arrangement exists.")
        for column in arrangement.columns:
            for member in column.members:
                if member.column_index in cache:
                    continue
                source = self._sources[member.column_index]
                cache[member.column_index] = coverage_rows(
                    source.depths,
                    source.values,
                    source.statuses,
                    source.summaries,
                    row_count,
                )
        self._cache = cache
        self._row_count = row_count
        self._compose()

    def _compose(self) -> None:
        """Turn the arrangement plus cached rows into paint columns. D104, UXC5."""

        if self._arrangement is None:
            return
        self._paints = _compose_paints(self._arrangement, self._cache)

    def _whole_strip_columns(self, row_count: int) -> tuple[list[_Paint], list[int]]:
        """Paints and whole-strip widths at ``row_count``. Live cache is not written. D104."""

        if self._mode == "well" and self._arrangement is not None:
            cache: dict[int, CoverageRows] = {}
            for column in self._arrangement.columns:
                for member in column.members:
                    if member.column_index in cache:
                        continue
                    source = self._sources[member.column_index]
                    cache[member.column_index] = coverage_rows(
                        source.depths,
                        source.values,
                        source.statuses,
                        source.summaries,
                        row_count,
                    )
            paints = _compose_paints(self._arrangement, cache)
        else:
            paints = list(self._paints)
        return paints, column_widths(len(paints), COVERAGE_WIDTH)

    def _paint_drawing(self, widget: QtWidgets.QWidget) -> None:
        image = self._raster()
        painter = QtGui.QPainter(widget)
        painter.drawImage(0, 0, image)
        frame = self.frame_y()
        if frame is not None:
            _draw_depth_frame(painter, widget.width(), frame)
        painter.end()

    def _raster(self) -> QtGui.QImage:
        return _raster_columns(self._paints, self._widths, max(self.drawing.height(), 1))

    def _depth_to_y_at(self, depth: float, height: int) -> float:
        span = self._depth_bottom - self._depth_top
        if span <= 0 or height <= 0:
            return 0.0
        return (depth - self._depth_top) / span * height

    def _hover_at(self, x: float, y: float) -> None:
        index = self._column_at(x)
        if index is None:
            return
        paint = self._paints[index]
        depth = f"{self._y_to_depth(y):g}"
        row = self._row_at(y)
        if paint.rows is None or row is None:
            if paint.kind == "empty":
                self.hovered.emit(coverage_hover(paint.header, depth, self._unit, paint.tooltip), "")
            return
        states = state_sentence(paint.rows, row)
        if paint.kind in ("other", "stack") and paint.rows.body[row] is RowBody.GAP:
            gap_names = [
                name
                for name, member in zip(paint.member_names, paint.member_rows)
                if member.body[row] is RowBody.GAP
            ]
            extra = coverage_gap_names(tuple(gap_names))
            if extra:
                states = f"{states}. {extra}"
        self.hovered.emit(coverage_hover(paint.header, depth, self._unit, states), " ".join(_codes(paint.rows, row)))

    def _click_at(self, y: float) -> None:
        if self._mode != "well":
            return
        self.clicked.emit(self._y_to_depth(y))

    def _column_at(self, x: float) -> int | None:
        cursor = 0
        for index, width in enumerate(self._widths):
            if cursor <= x < cursor + width:
                return index
            cursor += width
        return None

    def _row_at(self, y: float) -> int | None:
        if not self._paints or self._paints[0].rows is None:
            return None
        count = len(self._paints[0].rows.body)
        height = max(self.drawing.height(), 1)
        if count < 1:
            return None
        if count == height:
            return min(max(int(y), 0), count - 1)
        return min(max(int(y / height * count), 0), count - 1)

    def _y_to_depth(self, y: float) -> float:
        span = self._depth_bottom - self._depth_top
        height = max(self.drawing.height(), 1)
        if span <= 0:
            return self._depth_top
        fraction = min(max(y, 0.0), float(height)) / float(height)
        return self._depth_top + fraction * span

    def _depth_to_y(self, depth: float) -> float:
        return self._depth_to_y_at(depth, self.drawing.height())

    def _header_tooltip(self, x: float) -> str:
        index = self._column_at(x)
        if index is None:
            return ""
        return self._paints[index].tooltip

    def _open_menu(self, index: int, global_pos: QtCore.QPoint) -> None:
        self.menu_for(index).exec(global_pos)


def _legend_entries() -> tuple[tuple[str, str], ...]:
    """The four visible rows: how the strip paints, then the words. D100, D104."""

    return (
        ("measured", words(SampleStatus.MEASURED)),
        ("gap", words(GapClass.AMBIGUOUS)),
        ("blank", words(GapClass.OUTSIDE_INTERVAL)),
        ("gutter", coverage_gutter_sentence()),
    )


def _legend_flags() -> QtCore.Qt.AlignmentFlag:
    return (
        QtCore.Qt.AlignmentFlag.AlignLeft
        | QtCore.Qt.AlignmentFlag.AlignTop
        | QtCore.Qt.TextFlag.TextWordWrap
    )


def _swatch_image(kind: str) -> QtGui.QImage:
    """One legend swatch, drawn by the strip's body and gutter painters. D104.

    Measured is a solid fill, a gap is the diagonal-line fill, outside the
    logged interval is blank, and the changed mark is the black gutter.
    """

    if kind == "gap":
        reading = RowBody.GAP
        modified = False
    elif kind == "blank":
        reading = RowBody.NOT_LOGGED
        modified = False
    elif kind == "gutter":
        reading = RowBody.NOT_LOGGED
        modified = True
    else:
        reading = RowBody.MEASURED
        modified = False
    rows = CoverageRows(
        0.0,
        1.0,
        (reading,) * _SWATCH_H,
        ((),) * _SWATCH_H,
        (modified,) * _SWATCH_H,
        (modified,) * _SWATCH_H,
        (False,) * _SWATCH_H,
        (False,) * _SWATCH_H,
    )
    rgb = numpy.full((_SWATCH_H, _SWATCH_W, 3), 255, dtype=numpy.uint8)
    if kind == "gutter":
        _paint_gutter(rgb, rows, 0, min(COVERAGE_GUTTER, _SWATCH_W))
    else:
        colour = "#000000" if kind == "measured" else None
        _paint_body(rgb, rows, 0, _SWATCH_W, colour)
    raw = numpy.ascontiguousarray(rgb)
    image = QtGui.QImage(raw.data, _SWATCH_W, _SWATCH_H, _SWATCH_W * 3, QtGui.QImage.Format.Format_RGB888)
    return image.copy()


class _Legend(QtWidgets.QWidget):
    """Four swatch rows at one fixed height. D100, D104, UXC6.

    Each swatch is painted the way the strip paints that state. The words
    beside them are glossary words, and the gutter row is one sentence.
    The tooltip keeps the full legend text. The height is set once from
    the font and stays put when the strip is resized.
    """

    def __init__(self) -> None:
        super().__init__()
        self.setFixedWidth(COVERAGE_WIDTH)
        self.setAutoFillBackground(True)
        palette = self.palette()
        white = QtGui.QColor("white")
        for group in (
            QtGui.QPalette.ColorGroup.Active,
            QtGui.QPalette.ColorGroup.Inactive,
            QtGui.QPalette.ColorGroup.Disabled,
        ):
            palette.setColor(group, QtGui.QPalette.ColorRole.Window, white)
        self.setPalette(palette)
        self.setToolTip(coverage_legend())
        self._swatches = {kind: _swatch_image(kind) for kind, _text in _legend_entries()}
        _laid, height = self._rows()
        self.setFixedHeight(height)

    def lines(self) -> tuple[str, ...]:
        """The four wordings, top to bottom. D100, D104."""

        return tuple(text for _kind, text in _legend_entries())

    def swatch_rect(self, index: int) -> QtCore.QRect:
        """The swatch of row ``index``, in this widget's coordinates. D104."""

        laid, _height = self._rows()
        return laid[index][2]

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor("white"))
        flags = _legend_flags()
        laid, _height = self._rows()
        for kind, text, swatch, words_rect in laid:
            painter.drawImage(swatch.topLeft(), self._swatches[kind])
            painter.setPen(QtGui.QColor(AXIS_COLOUR))
            painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            # A white body needs an outline on the white legend. The gutter is
            # the black bar itself, so a box around it would hide that bar.
            if kind != "gutter":
                painter.drawRect(swatch.adjusted(0, 0, -1, -1))
            painter.drawText(QtCore.QRectF(words_rect), flags, text)
        painter.end()

    def _rows(self) -> tuple[list[tuple[str, str, QtCore.QRect, QtCore.QRect]], int]:
        metrics = QtGui.QFontMetrics(self.font())
        text_left = _LEGEND_PAD + _SWATCH_W + _LEGEND_GAP
        text_width = max(COVERAGE_WIDTH - text_left - _LEGEND_PAD, 1)
        flags = _legend_flags()
        y = _LEGEND_PAD
        laid: list[tuple[str, str, QtCore.QRect, QtCore.QRect]] = []
        for kind, text in _legend_entries():
            bounds = metrics.boundingRect(QtCore.QRect(0, 0, text_width, 10_000), flags, text)
            # Two extra pixels: boundingRect can sit a pixel short of the drawn line.
            row_h = max(_SWATCH_H, bounds.height() + 2)
            swatch_y = y + (row_h - _SWATCH_H) // 2
            swatch = QtCore.QRect(_LEGEND_PAD, swatch_y, _SWATCH_W, _SWATCH_H)
            words_rect = QtCore.QRect(text_left, y, text_width, row_h)
            laid.append((kind, text, swatch, words_rect))
            y += row_h + _LEGEND_PAD
        return laid, max(y, 1)


class _Header(QtWidgets.QWidget):
    """Rotated column titles. The full mnemonic stays on the tooltip. D104, D100."""

    def __init__(self, strip: CoverageStrip) -> None:
        super().__init__()
        self._strip = strip
        self.setFixedHeight(COVERAGE_HEADER)
        self.setMouseTracking(True)

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor("white"))
        _paint_header_band(painter, self._strip._paints, self._strip._widths, COVERAGE_HEADER)
        painter.end()

    def event(self, event: QtCore.QEvent) -> bool:
        if event.type() == QtCore.QEvent.Type.ToolTip and isinstance(event, QtGui.QHelpEvent):
            text = self._strip._header_tooltip(event.pos().x())
            if text:
                QtWidgets.QToolTip.showText(event.globalPos(), text, self)
            else:
                QtWidgets.QToolTip.hideText()
            return True
        return super().event(event)

    def contextMenuEvent(self, event: QtGui.QContextMenuEvent) -> None:
        index = self._strip._column_at(event.pos().x())
        if index is None:
            return
        self._strip._open_menu(index, event.globalPos())


class _Drawing(QtWidgets.QWidget):
    """The full-well rows. Hover and click are depths, not sample indexes. D104."""

    def __init__(self, strip: CoverageStrip) -> None:
        super().__init__()
        self._strip = strip
        self.setMouseTracking(True)
        self.setAutoFillBackground(True)
        palette = self.palette()
        palette.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor("white"))
        self.setPalette(palette)

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        self._strip._paint_drawing(self)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        self._strip._hover_at(event.position().x(), event.position().y())

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == QtCore.Qt.MouseButton.LeftButton:
            self._strip._click_at(event.position().y())


def _compose_paints(arrangement: object, cache: dict[int, CoverageRows]) -> list[_Paint]:
    """Turn one arrangement plus cached rows into paint columns. D104, UXC5."""

    paints: list[_Paint] = []
    for column in arrangement.columns:
        member_rows = tuple(cache[member.column_index] for member in column.members if member.column_index in cache)
        names = tuple(member.mnemonic for member in column.members)
        if not member_rows:
            paints.append(_Paint(column.header, column.tooltip, column.kind, None, None, (), names))
            continue
        stacked = column.kind in ("other", "stack") or len(member_rows) > 1
        rows = combine_rows(member_rows) if len(member_rows) > 1 else member_rows[0]
        colour = STACK_COLOUR if stacked else curve_colour(column.members[0].family_id)
        paints.append(_Paint(column.header, column.tooltip, column.kind, colour, rows, member_rows, names))
    return paints


def _paint_header_band(
    painter: QtGui.QPainter,
    paints: list[_Paint],
    widths: list[int],
    height: int,
) -> None:
    """Rotated column titles across ``widths``. D104, D100."""

    limit = height - 4
    cursor = 0
    for paint, width in zip(paints, widths):
        painter.save()
        empty = paint.kind == "empty"
        font = painter.font()
        font.setPointSize(8)
        font.setItalic(empty)
        painter.setFont(font)
        painter.setPen(QtGui.QColor(EMPTY_SLOT_INK if empty else AXIS_COLOUR))
        metrics = painter.fontMetrics()
        painter.setClipRect(cursor, 0, width, height)
        shown = metrics.elidedText(paint.header, QtCore.Qt.TextElideMode.ElideRight, limit)
        painter.translate(cursor, height)
        painter.rotate(-90)
        flags = QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter
        painter.drawText(QtCore.QRectF(2, 0, limit, width), flags, shown)
        painter.restore()
        cursor += width


def _raster_columns(paints: list[_Paint], widths: list[int], height: int) -> QtGui.QImage:
    """The coverage rows as one image. D104."""

    width = max(sum(widths), 1)
    rgb = numpy.full((height, width, 3), 255, dtype=numpy.uint8)
    cursor = 0
    for paint, column_width in zip(paints, widths):
        gutter = min(COVERAGE_GUTTER, column_width)
        body_x = cursor + gutter
        body_width = max(column_width - gutter, 0)
        if paint.rows is not None:
            _paint_gutter(rgb, paint.rows, cursor, gutter)
            _paint_body(rgb, paint.rows, body_x, body_width, paint.colour)
        if paint.kind == "empty":
            _outline_empty_slot(rgb, body_x, body_width)
        cursor += column_width
    raw = numpy.ascontiguousarray(rgb)
    image = QtGui.QImage(raw.data, width, height, width * 3, QtGui.QImage.Format.Format_RGB888)
    return image.copy()


def _draw_depth_frame(painter: QtGui.QPainter, width: int, frame: tuple[float, float]) -> None:
    """The 2 px frame of the depth range the tracks show. D104."""

    pen = QtGui.QPen(QtGui.QColor(AXIS_COLOUR))
    pen.setWidth(2)
    painter.setPen(pen)
    painter.setBrush(QtCore.Qt.BrushStyle.NoBrush)
    top, bottom = frame
    rect = QtCore.QRectF(1.0, top, max(width - 2.0, 1.0), max(bottom - top, 1.0))
    painter.drawRect(rect)


def _ink(label: QtWidgets.QLabel, *, fill: bool) -> None:
    """Black text. A light application palette must not paint the note white. D103, D104."""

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


def _outline_empty_slot(rgb: numpy.ndarray, x: int, width: int) -> None:
    """1 px light grey around an empty slot's body. D105.

    The outline is not a curve colour. A plain white body would read as
    outside the logged interval.
    """

    if width < 1 or rgb.shape[0] < 1:
        return
    rgb[0, x : x + width] = _OUTLINE_RGB
    rgb[-1, x : x + width] = _OUTLINE_RGB
    rgb[:, x] = _OUTLINE_RGB
    if width > 1:
        rgb[:, x + width - 1] = _OUTLINE_RGB


def _paint_gutter(rgb: numpy.ndarray, rows: CoverageRows, x: int, width: int) -> None:
    if width <= 0:
        return
    height = rgb.shape[0]
    count = len(rows.modified)
    for pixel in range(height):
        row = pixel if count == height else min(int(pixel * count / height), count - 1)
        rgb[pixel, x : x + width] = 0 if rows.modified[row] else 255


def _paint_body(rgb: numpy.ndarray, rows: CoverageRows, x: int, width: int, colour: str | None) -> None:
    if width <= 0:
        return
    height = rgb.shape[0]
    count = len(rows.body)
    ink = _rgb(colour) if colour else _WHITE
    xs = numpy.arange(x, x + width)
    for pixel in range(height):
        row = pixel if count == height else min(int(pixel * count / height), count - 1)
        reading = rows.body[row]
        if reading is RowBody.MEASURED:
            rgb[pixel, x : x + width] = ink
        elif reading is RowBody.GAP:
            rgb[pixel, x : x + width] = 255
            black = ((xs + pixel) % 3) == 0
            rgb[pixel, xs[black]] = 0


def _rgb(colour: str) -> tuple[int, int, int]:
    text = colour.removeprefix("#")
    return int(text[0:2], 16), int(text[2:4], 16), int(text[4:6], 16)


def _codes(rows: CoverageRows, row: int) -> list[str]:
    """The status codes behind the readout words. D100."""

    reading = rows.body[row]
    if reading is RowBody.GAP:
        codes = [gap.value for gap in rows.gap_classes[row]]
    elif reading is RowBody.MEASURED:
        codes = [SampleStatus.MEASURED.value]
    else:
        codes = [GapClass.OUTSIDE_INTERVAL.value]
    if rows.any_created[row]:
        codes.append(SampleStatus.CREATED.value)
    if rows.any_changed[row]:
        codes.append(SampleStatus.CHANGED.value)
    if rows.any_resampled[row]:
        codes.append(SampleStatus.RESAMPLED.value)
    return codes
