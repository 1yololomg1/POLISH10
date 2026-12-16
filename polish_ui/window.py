"""Main window: fixed regions around one depth view. D71, D81, D83, D100, D104, UXC5, UXC6, C6.

Regions, each with its space reserved from the start: stage rail; depth-axis
and curve results; the coverage strip to the left of the log tracks; hover
readout; findings queue; detail/record pane (reserved); export review
(reserved, empty). The strip is 200 px wide and shares the tracks' height, so
the tracks gain the height the old coverage band used. Showing or hiding the
queue does not change the geometry of the depth view. Filling a reserved
region later does not either: each one has a fixed size and a one-line note
until it is built.

Opening a file runs Stages 0-4 and alters nothing (C6). Track selection,
zoom, pan, panel visibility, and the coverage arrangement are presentation
only and call no engine function that changes analytical state (UXC5). A
track is a plain line with gaps where samples are absent (C7.4), and the
hover readout states the sample status in words (D100). The coverage strip
is full-well truth only: measured, gap, not logged, and whether the row was
changed (D104, UXC6). The code stays on the tooltip. Keys come from polish_ui.keymap.
Recording saves the decision and does not run the well; Re-run runs it once.
After a record, the rail, the findings, the depth view and the impact summary
show what is out of date (D102, D103, UXC3). Re-run and opening a file clear
those marks. After a record, focus returns to the findings list.
"""

from __future__ import annotations

from pathlib import Path

import numpy
import pyqtgraph
from PySide6 import QtCore, QtGui, QtWidgets

from polish.decisions import Session
from polish.model.states import BlockType, StageStatus, UserAction
from polish.model.words import words
from polish.render import annotate, hit_test
from polish_ui import wording
from polish_ui.coverage import CoverageStrip
from polish_ui.curve_colours import curve_colour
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
    stamp_load,
)
from polish_ui.queue_panel import QueuePanel, usable_actions
from polish_ui.theme import (
    AXIS_COLOUR,
    COVERAGE_WIDTH,
    CURVE_WIDTH,
    DETAIL_HEIGHT,
    EXPORT_HEIGHT,
    QUEUE_WIDTH,
    RAIL_WIDTH,
    TABLE_HEIGHT,
    TITLE_CHARS,
    TRACK_WIDTH,
)

class ValueAxis(pyqtgraph.AxisItem):
    """Bottom value axis whose numbers do not run together.

    The ticks are the ones pyqtgraph chooses. Labels that would touch are
    moved onto later rows, and the axis is tall enough that those rows are
    drawn rather than clipped.
    """

    _ROWS = 6

    def __init__(self) -> None:
        super().__init__(orientation="bottom")
        self.enableAutoSIPrefix(False)
        self.setStyle(hideOverlappingLabels=False)

    def reserve_for_separate_labels(self) -> None:
        """Reserve one row per label that may have to sit below the one before it."""

        font = self.style["tickFont"]
        metrics = QtGui.QFontMetrics(font if font is not None else QtGui.QFont())
        line = metrics.height()
        tick = max(0, int(self.style["tickLength"]))
        offset = int(self.style["tickTextOffset"][1])
        label = int(self.label.boundingRect().height()) if self.label.isVisible() else 0
        self.setHeight(tick + offset + self._ROWS * line + label + 4)

    def generateDrawSpecs(self, painter):
        """Tick specs unchanged. Overlapping value labels move to later rows."""

        axis_spec, tick_specs, text_specs = super().generateDrawSpecs(painter)
        if self.orientation != "bottom" or len(text_specs) < 2:
            return axis_spec, tick_specs, text_specs
        return axis_spec, tick_specs, _separate_labels(text_specs)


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
MAX_TRACKS = 6
_DEFAULT_TRACKS = 4
# Build plan P20 item 1 (domain expert, 14 Sept). Sw has no family yet.
_PREFERRED_FAMILIES = (
    "SONIC_COMPRESSIONAL",
    "SONIC_SHEAR",
    "BULK_DENSITY",
    "NEUTRON_POROSITY",
    "GAMMA_RAY_TOTAL",
    "RESISTIVITY_DEEP",
)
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


def _default_tracks(run: object, columns: list[int]) -> set[int]:
    """The curve columns ticked when a file opens, at most _DEFAULT_TRACKS.

    Identified curves come first, in the domain expert's track order (build plan
    P20 item 1, 14 Sept: compressional sonic, shear sonic, density, porosity, Sw,
    GR, deep resistivity; matched by family, never by mnemonic), then any other
    curve with a family in column order, then curves with no family. The index
    column (0) is never a track. Presentation only: nothing is run or saved."""

    identification = getattr(run, "identification", None)

    def family(column: int) -> str | None:
        if identification is None:
            return None
        return identification.curves[column].family_id

    candidates = [column for column in columns if column != 0]
    preferred = [
        column
        for wanted in _PREFERRED_FAMILIES
        for column in candidates
        if family(column) == wanted
    ]
    other_families = [c for c in candidates if family(c) is not None and c not in preferred]
    no_family = [c for c in candidates if family(c) is None]
    return set((preferred + other_families + no_family)[:_DEFAULT_TRACKS])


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


def _reserved(text: str, height: int) -> QtWidgets.QWidget:
    """A fixed region. The note is the only contents until that region is built. P18.1."""

    region = QtWidgets.QWidget()
    region.setFixedHeight(height)
    layout = QtWidgets.QVBoxLayout(region)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(0)
    label = QtWidgets.QLabel(text)
    label.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
    layout.addWidget(label)
    return region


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
        self.export_review = _reserved("Export review: Not built yet (P22).", EXPORT_HEIGHT)
        self.detail_record = _reserved("Detail and record: Not built yet (P20).", DETAIL_HEIGHT)

        self.queue = QueuePanel()
        self.queue.decision_requested.connect(self._record)
        self.queue.batch_requested.connect(self._open_batch)
        self.queue.batch_commit_requested.connect(self._commit_batch)
        self.queue.review.cancelled.connect(self.queue.tree.setFocus)
        self.queue.rerun_button.clicked.connect(self.rerun)
        self.queue.rerun_button.setEnabled(False)
        self.queue_region = QtWidgets.QWidget()
        self.queue_region.setFixedWidth(QUEUE_WIDTH)
        region = QtWidgets.QVBoxLayout(self.queue_region)
        region.setContentsMargins(0, 0, 0, 0)
        region.addWidget(self.queue, 1)
        region.addWidget(self.detail_record)

        track_row = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(track_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(self.coverage)
        row.addWidget(self.tracks, 1)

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

    # ----- presentation only (UXC5) -----

    def set_queue_visible(self, visible: bool) -> None:
        """Show or hide the queue contents. The region keeps its width."""

        self.queue.setVisible(visible)

    def eventFilter(self, watched: QtCore.QObject, event: QtCore.QEvent) -> bool:
        """Keep the track note filling the depth view. UXC5."""

        if watched is self.tracks and event.type() == QtCore.QEvent.Type.Resize:
            self.tracks_note.setGeometry(self.tracks.rect())
            self._place_tracks_stale()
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
        self.tracks_note.hide()
        self.readout.setText(_READOUT_DEFAULT)
        self.readout.setToolTip("")
        self.depth_summary.setText("Depth axis: not run.")
        self.depth_summary.setToolTip("")
        self.queue.set_items((), None, ())
        self.queue.set_form_enabled(False, _LOAD_REASON)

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
            self.queue.set_items(session.findings, session, curves)
        elif result.partial is not None:
            self._stamp = None
            self.queue.set_items(result.partial.findings, None, curves)
        else:
            self._stamp = None
            self.queue.set_items((), None, curves)
        if result.run is not None:
            self.coverage.show_run(result.run)
        else:
            self.coverage.show_unavailable()
        self._draw_tracks()
        self._paint_view()
        self.queue.tree.setFocus()
        self.statusBar().clearMessage()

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
        """Curve columns ticked for display, at most MAX_TRACKS."""

        columns: list[int] = []
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None and item.checkState() == QtCore.Qt.CheckState.Checked:
                columns.append(int(self.table.item(row, 1).text()))
        return columns[:MAX_TRACKS]

    def _track_selection_changed(self, item: QtWidgets.QTableWidgetItem) -> None:
        if item.column() == 0:
            self._draw_tracks()

    def _draw_tracks(self) -> None:
        self._plots = []
        self.tracks.clear()
        self.tracks_note.hide()
        run = None if self._result is None else self._result.run
        # Tracks are a Stage 1 view. A file that stopped earlier is not drawn,
        # including a decreasing depth axis, which would not be strictly
        # ascending (D3, P17, P20).
        if run is None or run.depth is None or run.depth.status is not StageStatus.COMPLETE:
            if self._result is not None:
                self.tracks_note.setGeometry(self.tracks.rect())
                self.tracks_note.show()
            self._bind_coverage_frame()
            return
        if run.ingest.dataset is None:
            self._bind_coverage_frame()
            return
        dataset = run.ingest.dataset
        depths = dataset.grid.values
        first = None
        for position, column in enumerate(self.selected_columns()):
            curve = dataset.curves[column]
            value_axis = ValueAxis()
            plot = self.tracks.addPlot(row=0, col=position, axisItems={"bottom": value_axis})
            unit = curve.original_unit if curve.original_unit else "no unit"
            name = curve.original_mnemonic
            # A long mnemonic is shortened in the track title only, so every
            # track keeps the same width. The table row carries it in full.
            short = name if len(name) <= TITLE_CHARS else name[: TITLE_CHARS - 1] + "…"
            family = self._family_of(column)
            colour = curve_colour(family)
            plot.setTitle(short, size="9pt", color=colour)
            what = family if family is not None else "no family: drawn grey"
            plot.titleLabel.setToolTip(f"{name} ({unit}) · {what}")
            for side in ("left", "bottom"):
                plot.getAxis(side).setPen(AXIS_COLOUR)
                plot.getAxis(side).setTextPen(AXIS_COLOUR)
                # Show values as written: no automatic rescaling (porosity
                # 0.2-0.6 must not read as 200-600 "x0.001").
                plot.getAxis(side).enableAutoSIPrefix(False)
            plot.setLabel("bottom", unit, color=AXIS_COLOUR)
            value_axis.reserve_for_separate_labels()
            plot.invertY(True)
            plot.showGrid(x=True, y=True, alpha=0.2)
            plot.plot(
                numpy.asarray(curve.values),
                numpy.asarray(depths),
                connect="finite",
                pen=pyqtgraph.mkPen(colour, width=CURVE_WIDTH),
            )
            if first is None:
                first = plot
                depth_unit = dataset.grid.unit if dataset.grid.unit else "no unit"
                plot.setLabel("left", f"Depth ({depth_unit})", color=AXIS_COLOUR)
            else:
                plot.setYLink(first)
                plot.getAxis("left").setStyle(showValues=False)
            self.tracks.ci.layout.setColumnStretchFactor(position, 1)
            self.tracks.ci.layout.setColumnPreferredWidth(position, TRACK_WIDTH)
            self._plots.append((plot, column))
        self._bind_coverage_frame()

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
        dataset = run.ingest.dataset
        curve = dataset.curves[column]
        index = hit_test(dataset.grid.values, depth)
        mark = None if run.validity is None else run.validity.curves[column].samples[index]
        note = annotate(
            dataset.grid.values,
            curve.values,
            index,
            depth_unit=dataset.grid.unit,
            unit=curve.original_unit,
            status=None if mark is None else mark.status,
            output_inclusion=None if mark is None else mark.output_inclusion,
            invalid_rules=() if mark is None else mark.invalid_rules,
        )
        value = "no value" if note.value is None else f"{note.value:g} {note.unit}".strip()
        status = "sample status not assessed" if note.status is None else words(note.status)
        parts = [
            f"Sample {note.sample_index}",
            f"depth {note.depth:g} {note.depth_unit}".strip(),
            f"{curve.original_mnemonic} {value}",
            status,
        ]
        codes: list[str] = []
        if note.status is not None:
            codes.append(note.status.value)
        if note.output_inclusion is not None:
            parts.append(words(note.output_inclusion))
            codes.append(note.output_inclusion.value)
        if note.invalid_rules:
            parts.append("marked by " + ", ".join(note.invalid_rules))
        return " · ".join(parts), " ".join(codes)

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
            self._show_rail(self._statuses(self._result))
            self.queue.set_pending_count(self._recorded_since_run)
            return f"Could not check what is out of date. {exc}"
        if not report.stale_stages:
            self._view_stale = frozenset()
            self._paint_view()
            self.queue.clear_out_of_date()
            self._show_rail(self._statuses(self._result))
            self.queue.set_pending_count(self._recorded_since_run)
            return None
        statuses = self._statuses(self._result)
        for number in report.stale_stages:
            statuses[number] = StageStatus.STALE
        self._show_rail(statuses)
        self.queue.mark_out_of_date(report.stale_stages, report.causes)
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
        self.queue.tree.setFocus()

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
        for plot, _column in self._plots:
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
            return
        rect = self._plots[0][0].getViewBox().viewRect()
        self.coverage.set_shown_depths(float(min(rect.top(), rect.bottom())), float(max(rect.top(), rect.bottom())))

    def _zoom_depth(self, factor: float) -> None:
        """Zoom every track about the centre of its view. Presentation only. UXC5, D100."""

        for plot, _column in self._plots:
            box = plot.getViewBox()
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
        for plot, _column in self._plots:
            plot.setYRange(low, high, padding=0.02)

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
