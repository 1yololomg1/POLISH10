"""Coverage strip: slots, stacking, greyscale, and clicks. D104, D72, D74, D100, UXC5, UXC6.

Greyscale thresholds, named here so a later change cannot quietly weaken them:
two body regions of one colour differ when their mean grey differs by at least
12, or their standard deviation differs by at least 8. The changed gutter and
the unchanged gutter differ in mean grey by at least 40. A pair that misses
both of its measures fails.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy
import pytest

if os.environ.get("POLISH_REQUIRE_UI"):
    import PySide6.QtWidgets  # noqa: F401
    import pyqtgraph  # noqa: F401
else:
    pytest.importorskip("PySide6.QtWidgets")
    pytest.importorskip("pyqtgraph")

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtTest import QTest

from polish.decisions import session_path
from polish.model.states import CurveRole, GapClass, SampleStatus
from polish.render.bins import depth_pixels
from polish.render.coverage import CoverageRows, RowBody
from polish.tables.loader import LOCAL_DECISIONS_FILE
from polish_ui.arrangement import StripCurve, arrange
from polish_ui.coverage import CoverageStrip, PaintColumn
from polish_ui.curve_colours import FAMILY_COLOURS, NO_FAMILY_COLOUR, STACK_COLOUR, curve_colour
from polish_ui.theme import COVERAGE_GUTTER, COVERAGE_WIDTH
from polish_ui.window import MainWindow
from polish_ui.wording import (
    COVERAGE_DETAIL,
    NO_CURVE_OF_THAT_KIND,
    NO_WATER_SATURATION_FAMILY,
    coverage_gutter_sentence,
    coverage_legend,
    curve_header_tip,
    words,
)
from tests.ui.conftest import dispose

_MEAN_GAP = 12.0
_STD_GAP = 8.0
_GUTTER_MEAN_GAP = 40.0


def _curve(
    index: int,
    mnemonic: str,
    family: str | None,
    role: CurveRole = CurveRole.MEASURED_LOG,
    family_words: str = "words",
) -> StripCurve:
    return StripCurve(index, mnemonic, family, role, family_words, "")


def test_slots_follow_family_and_file_order_and_leave_the_index_out():
    """Family, not mnemonic, chooses the slot. Sw is always empty. D104."""

    curves = [
        _curve(0, "DEPT", "DEPTH", CurveRole.INDEX, "Depth"),
        _curve(1, "AC", "SONIC_COMPRESSIONAL", family_words="Compressional transit time"),
        _curve(2, "DT", None, family_words="No family"),
        _curve(3, "RHOB", "BULK_DENSITY", family_words="Formation bulk density"),
        _curve(4, "ZDEN", "BULK_DENSITY", family_words="Formation bulk density"),
        _curve(5, "LLD", "RESISTIVITY_DEEP", family_words="Deep investigation resistivity"),
    ]
    arrangement = arrange(curves)
    headers = arrangement.headers()
    tips = arrangement.tooltips()
    assert "DEPT" not in headers
    assert headers[0] == "AC"
    assert "DTP" in tips[0]
    assert "Compressional transit time" in tips[0]
    assert headers[1] == "DTS"
    assert tips[1] == NO_CURVE_OF_THAT_KIND
    assert [header for header in headers if header in ("RHOB", "ZDEN")] == ["RHOB", "ZDEN"]
    assert headers[headers.index("GR") + 1] == "LLD"
    sw = headers.index("Sw")
    assert tips[sw] == NO_WATER_SATURATION_FAMILY
    other = arrangement.columns[-1]
    assert other.header == "Other 1"
    assert other.members[0].mnemonic == "DT"


def test_stack_onto_pull_out_and_reset_reorder_the_columns():
    """Stack onto keeps the target's place. Pull out of the last extra curve restores that curve. Reset restores. D104, UXC5."""

    arrangement = arrange(
        [
            _curve(0, "AC", "SONIC_COMPRESSIONAL"),
            _curve(1, "RHOB", "BULK_DENSITY"),
            _curve(2, "LLD", "RESISTIVITY_DEEP"),
            _curve(3, "APPLE", None),
        ]
    )
    opening = arrangement.headers()
    ac = opening.index("AC")
    lld = opening.index("LLD")
    arrangement.stack_onto(ac, lld)
    stacked = arrangement.headers()
    assert "AC" not in stacked
    assert stacked[stacked.index("2 curves") + 1] == "Caliper"
    assert stacked[0] == "DTS"
    host = stacked.index("2 curves")
    assert [member.mnemonic for member in arrangement.columns[host].members] == ["LLD", "AC"]
    arrangement.pull_out(host, 1)
    pulled = arrangement.headers()
    caliper = pulled.index("Caliper")
    assert pulled[caliper + 1] == "AC"
    assert pulled[caliper - 1] == "LLD"
    assert "1 curves" not in pulled
    restored = arrangement.columns[caliper - 1]
    assert restored.kind == "curve"
    assert restored.header == "LLD"
    assert restored.tooltip == curve_header_tip("LLD", "ILD", "words")
    other = arrangement.columns[-1]
    assert other.kind == "other"
    assert other.header == "Other 1"
    arrangement.reset()
    assert arrangement.headers() == opening


def _las() -> str:
    curves = (
        "DEPT.M : DEPTH\n"
        "DTC.US/FT : SONIC\n"
        "RHOB.G/C3 : DENSITY\n"
        "ZDEN.G/C3 : DENSITY\n"
        "GR.GAPI : GAMMA\n"
        "LLD.OHMM : RES\n"
        "APPLE. : FRUIT\n"
    )
    data = (
        "100.0 80.0 2.3 2.4 50.0 10.0 1.0\n"
        "100.5 81.0 2.3 2.4 51.0 11.0 1.0\n"
        "101.0 82.0 2.3 2.4 -999.25 12.0 1.0\n"
        "101.5 83.0 2.3 2.4 53.0 13.0 1.0\n"
        "102.0 84.0 2.3 2.4 54.0 14.0 1.0\n"
    )
    return (
        "~Version\nVERS. 2.0 : VERSION\nWRAP. NO : WRAP\n~Well\n"
        "STRT.M 100.0 : START\nSTOP.M 102.0 : STOP\nSTEP.M 0.5 : STEP\n"
        "NULL. -999.25 : NULL\n"
        f"~Curve\n{curves}~ASCII\n{data}"
    )


def _write(directory: Path, body: str, name: str = "well.las") -> Path:
    path = directory / name
    path.write_text(body, encoding="utf-8", newline="\n")
    return path


@pytest.fixture
def window(qapp, tmp_path: Path):
    shell = MainWindow(app_data=tmp_path / "app", local_tables_directory=tmp_path / "tables", synchronous=True)
    yield shell
    dispose(shell)


def test_a_loaded_well_uses_the_stage2_family_for_each_slot(window: MainWindow, tmp_path: Path):
    """DTC lands in DTP, LLD keeps its name, two densities stay in file order, Sw stays empty. D104."""

    window.open_path(_write(tmp_path, _las()))
    headers = window.coverage.headers()
    tips = window.coverage.tooltips()
    assert "DEPT" not in headers
    assert headers[0] == "DTC"
    assert "DTP" in tips[0]
    assert "Compressional transit time" in tips[0]
    assert headers[1] == "DTS"
    assert tips[1] == NO_CURVE_OF_THAT_KIND
    assert [header for header in headers if header in ("RHOB", "ZDEN")] == ["RHOB", "ZDEN"]
    assert "LLD" in headers
    assert tips[headers.index("LLD")].splitlines()[0] == "LLD"
    sw = headers.index("Sw")
    assert tips[sw] == NO_WATER_SATURATION_FAMILY
    assert window.coverage.headers()[-1] == "Other 1"


def test_stack_pull_and_reset_do_not_move_the_tracks_or_write(window: MainWindow, qapp, tmp_path: Path):
    """The three moves leave the tracks and the two decision files untouched. D104, UXC5."""

    path = _write(tmp_path, _las())
    window.open_path(path)
    window.resize(1500, 900)
    window.show()
    qapp.processEvents()
    before = window.tracks.geometry()
    session = session_path(path)
    local = tmp_path / "app" / LOCAL_DECISIONS_FILE

    def snapshot(file: Path) -> bytes | None:
        return file.read_bytes() if file.is_file() else None

    session_before = snapshot(session)
    local_before = snapshot(local)
    headers = window.coverage.headers()
    assert headers == ("DTC", "DTS", "RHOB", "ZDEN", "Porosity", "Sw", "GR", "LLD", "Caliper", "Other 1")
    menu = window.coverage.menu_for(headers.index("DTC"))
    stack = next(action.menu() for action in menu.actions() if action.text() == "Stack onto")
    next(action for action in stack.actions() if action.text() == "LLD").trigger()
    qapp.processEvents()
    stacked = window.coverage.headers()
    assert stacked == ("DTS", "RHOB", "ZDEN", "Porosity", "Sw", "GR", "2 curves", "Caliper", "Other 1")
    host = stacked.index("2 curves")
    show = next(action.menu() for action in window.coverage.menu_for(host).actions() if action.text() == "Show curves")
    member = next(action.menu() for action in show.actions() if action.text() == "DTC")
    next(action for action in member.actions() if action.text() == "Pull out").trigger()
    qapp.processEvents()
    pulled = window.coverage.headers()
    assert pulled == ("DTS", "RHOB", "ZDEN", "Porosity", "Sw", "GR", "LLD", "Caliper", "DTC", "Other 1")
    restored = window.coverage._arrangement.columns[pulled.index("LLD")]
    member = restored.members[0]
    assert restored.kind == "curve"
    assert restored.tooltip == curve_header_tip(member.mnemonic, member.slot_name, member.family_words)
    paint = window.coverage._paints[pulled.index("LLD")]
    assert paint.header == "LLD"
    assert paint.colour == curve_colour(member.family_id)
    assert paint.colour != STACK_COLOUR
    other = window.coverage._paints[pulled.index("Other 1")]
    assert other.kind == "other"
    assert other.colour == STACK_COLOUR
    view = next(action.menu() for action in window.menuBar().actions() if action.text() == "View")
    next(action for action in view.actions() if action.text() == "Reset coverage columns").trigger()
    qapp.processEvents()
    assert window.coverage.headers() == headers
    assert window.tracks.geometry() == before
    assert snapshot(session) == session_before
    assert snapshot(local) == local_before


def test_clicking_a_depth_centres_the_tracks_and_the_frame_follows_zoom(window: MainWindow, qapp, tmp_path: Path):
    """A click centres the current span. After a zoom the frame matches. No tracks, a click does nothing. D104."""

    window.open_path(_write(tmp_path, _las()))
    window.resize(1500, 900)
    window.show()
    qapp.processEvents()
    drawing = window.coverage.drawing
    assert drawing.height() > 10
    assert window._plots
    window._zoom_depth(0.5)
    qapp.processEvents()
    plot = window._plots[0][0]
    span_before = float(plot.getViewBox().viewRect().height())
    y = max(drawing.height() // 5, 1)
    QTest.mouseClick(drawing, QtCore.Qt.MouseButton.LeftButton, pos=QtCore.QPoint(8, y))
    qapp.processEvents()
    rect = plot.getViewBox().viewRect()
    center = (float(rect.top()) + float(rect.bottom())) / 2.0
    depths = window._result.run.ingest.dataset.grid.values
    top = float(depths.min())
    bottom = float(depths.max())
    expected = top + (y / drawing.height()) * (bottom - top)
    assert abs(center - expected) < max((bottom - top) / drawing.height(), 1e-3)
    assert abs(float(rect.height()) - span_before) < max(span_before * 0.02, 1e-3)
    frame = window.coverage.frame_y()
    assert frame is not None
    low = float(min(rect.top(), rect.bottom()))
    high = float(max(rect.top(), rect.bottom()))
    span = bottom - top
    expected_top = (low - top) / span * drawing.height()
    expected_bottom = (high - top) / span * drawing.height()
    assert abs(frame[0] - expected_top) < 2.0
    assert abs(frame[1] - expected_bottom) < 2.0
    seen: list[str] = []
    window.coverage.hovered.connect(lambda text, _tip: seen.append(text))
    _inside, pixel = depth_pixels(numpy.asarray(depths, dtype=numpy.float64), top, bottom, drawing.height())
    hover_y = int(pixel[len(depths) // 2])
    window.coverage.drawing.mouseMoveEvent(
        QtGui.QMouseEvent(
            QtCore.QEvent.Type.MouseMove,
            QtCore.QPointF(8, hover_y),
            QtCore.QPointF(8, hover_y),
            QtCore.Qt.MouseButton.NoButton,
            QtCore.Qt.MouseButton.NoButton,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
    )
    assert seen
    assert "DTC" in seen[-1]
    assert "depth" in seen[-1]
    assert words(SampleStatus.MEASURED) in seen[-1]
    for row in range(window.table.rowCount()):
        item = window.table.item(row, 0)
        if item is not None and item.flags() & QtCore.Qt.ItemFlag.ItemIsUserCheckable:
            item.setCheckState(QtCore.Qt.CheckState.Unchecked)
    qapp.processEvents()
    assert window._plots == []
    assert window.coverage.frame_y() is None
    QTest.mouseClick(drawing, QtCore.Qt.MouseButton.LeftButton, pos=QtCore.QPoint(8, y))
    qapp.processEvents()
    assert window._plots == []
    assert window.coverage.frame_y() is None


def test_the_strip_note_matches_a_well_that_never_reached_validity(window: MainWindow, tmp_path: Path):
    """Stage 4 did not run, so the strip shows its one-line note. D104."""

    body = _las().replace("STEP.M 0.5", "STEP.M -0.5")
    window.open_path(_write(tmp_path, body, name="down.las"))
    assert window.coverage._note.isHidden() is False
    assert window.coverage._note.text() == "No coverage: validity did not run."
    assert window.coverage.headers() == ()


def _band_rows(count: int) -> CoverageRows:
    third = count // 3
    body: list[RowBody] = []
    gaps: list[tuple[GapClass, ...]] = []
    modified: list[bool] = []
    created: list[bool] = []
    for index in range(count):
        if index < third:
            body.append(RowBody.MEASURED)
            gaps.append(())
            modified.append(True)
            created.append(True)
        elif index < 2 * third:
            body.append(RowBody.GAP)
            gaps.append((GapClass.AMBIGUOUS,))
            modified.append(False)
            created.append(False)
        else:
            body.append(RowBody.NOT_LOGGED)
            gaps.append(())
            modified.append(False)
            created.append(False)
    flags = tuple(modified)
    return CoverageRows(
        0.0,
        float(count),
        tuple(body),
        tuple(gaps),
        flags,
        tuple(created),
        tuple(False for _ in range(count)),
        tuple(False for _ in range(count)),
    )


def _stats(image: QtGui.QImage, x: int, y: int, width: int, height: int, ratio: float) -> tuple[float, float]:
    left = int(x * ratio)
    top = int(y * ratio)
    right = int((x + width) * ratio)
    bottom = int((y + height) * ratio)
    right = min(right, image.width())
    bottom = min(bottom, image.height())
    assert right - left >= 2 and bottom - top >= 2, (left, top, right, bottom, image.width(), image.height())
    values = numpy.empty((bottom - top, right - left), dtype=numpy.float64)
    for row in range(top, bottom):
        for column in range(left, right):
            values[row - top, column - left] = float(QtGui.qGray(image.pixel(column, row)))
    return float(values.mean()), float(values.std())


def _differs(left: tuple[float, float], right: tuple[float, float]) -> bool:
    return abs(left[0] - right[0]) >= _MEAN_GAP or abs(left[1] - right[1]) >= _STD_GAP


def test_the_legend_is_four_swatches_at_one_fixed_height(qapp):
    """Four rows, painted like the strip. The tooltip keeps the full text. D100, D104, UXC6."""

    strip = CoverageStrip()
    try:
        count = 30
        strip.show_painted(
            [PaintColumn(header="X", tooltip="X", colour="#008000", rows=_band_rows(count))],
            0.0,
            float(count),
        )
        strip.resize(COVERAGE_WIDTH, 700)
        strip.show()
        qapp.processEvents()
        legend = strip._legend
        assert legend.lines() == (
            words(SampleStatus.MEASURED),
            words(GapClass.AMBIGUOUS),
            words(GapClass.OUTSIDE_INTERVAL),
            coverage_gutter_sentence(),
        )
        tip = legend.toolTip()
        assert tip == coverage_legend()
        assert words(GapClass.DROPOUT) in tip
        assert words(GapClass.TOOL_ABSENCE_EVIDENCED) in tip
        assert COVERAGE_DETAIL in tip
        height = legend.height()
        strip.resize(COVERAGE_WIDTH, 900)
        qapp.processEvents()
        assert legend.height() == height
        pixmap = legend.grab()
        assert not pixmap.isNull()
        image = pixmap.toImage()
        ratio = image.devicePixelRatio() or 1.0

        def grey_at(rect: QtCore.QRect, dx: int, dy: int) -> int:
            column = int((rect.x() + dx) * ratio)
            row = int((rect.y() + dy) * ratio)
            return int(QtGui.qGray(image.pixel(column, row)))

        measured = legend.swatch_rect(0)
        gap = legend.swatch_rect(1)
        blank = legend.swatch_rect(2)
        gutter = legend.swatch_rect(3)
        assert grey_at(measured, measured.width() // 2, measured.height() // 2) < 10
        assert grey_at(blank, blank.width() // 2, blank.height() // 2) > 245
        gap_values = [
            grey_at(gap, x, y) for y in range(1, gap.height() - 1) for x in range(1, gap.width() - 1)
        ]
        assert min(gap_values) < 10
        assert max(gap_values) > 245
        assert grey_at(gutter, 1, gutter.height() // 2) < 10
        assert grey_at(gutter, COVERAGE_GUTTER + 2, gutter.height() // 2) > 245
    finally:
        dispose(strip)


def test_measured_gap_and_not_logged_differ_in_greyscale_for_every_curve_colour(qapp, tmp_path: Path):
    """Grab the strip. Each colour's three bodies differ, and the gutter does too. D73, D104, UXC6.

    Thresholds: mean grey differs by at least 12, or the standard deviation
    differs by at least 8. The changed and unchanged gutters differ in mean
    grey by at least 40.
    """

    count = 90
    rows = _band_rows(count)
    colours = list(FAMILY_COLOURS.values()) + [NO_FAMILY_COLOUR, STACK_COLOUR]
    strip = CoverageStrip()
    try:
        strip.lock_drawing(count)
        for colour in colours:
            strip.show_painted([PaintColumn(header="X", tooltip="X", colour=colour, rows=rows)], 0.0, float(count))
            strip.show()
            qapp.processEvents()
            strip.repaint()
            pixmap = strip.grab()
            assert not pixmap.isNull()
            image = pixmap.toImage().convertToFormat(QtGui.QImage.Format.Format_Grayscale8)
            ratio = image.devicePixelRatio() or 1.0
            origin = strip.drawing.mapTo(strip, QtCore.QPoint(0, 0))
            spans = strip.column_spans()
            assert len(spans) == 1
            column_x, column_w = spans[0]
            third = count // 3
            body_x = origin.x() + column_x + COVERAGE_GUTTER + 2
            body_w = column_w - COVERAGE_GUTTER - 4
            measured = _stats(image, body_x, origin.y() + 2, body_w, third - 4, ratio)
            gap = _stats(image, body_x, origin.y() + third + 2, body_w, third - 4, ratio)
            blank = _stats(image, body_x, origin.y() + 2 * third + 2, body_w, third - 4, ratio)
            assert _differs(measured, gap), (colour, measured, gap)
            assert _differs(measured, blank), (colour, measured, blank)
            assert _differs(gap, blank), (colour, gap, blank)
            gutter_changed = _stats(image, origin.x() + column_x, origin.y() + 2, COVERAGE_GUTTER, third - 4, ratio)
            gutter_plain = _stats(image, origin.x() + column_x, origin.y() + third + 2, COVERAGE_GUTTER, third - 4, ratio)
            assert abs(gutter_changed[0] - gutter_plain[0]) >= _GUTTER_MEAN_GAP, (colour, gutter_changed, gutter_plain)
        assert strip.width() == COVERAGE_WIDTH
    finally:
        dispose(strip)
