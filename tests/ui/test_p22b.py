"""QC images in the read-only export. D109, D17, D19, D100, D104, D105, D107, UXC5, UXC10.

The offscreen platform may draw no letters, so these tests do not read text
from pixels. Write stays disabled when export is blocked:
tests/ui/test_p22.py test_scenario_6_shows_the_recorded_choice_and_keeps_write_disabled
and test_review_completed_and_export_blocked_are_independent.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import jsonschema
import pytest
from PySide6 import QtCore, QtGui, QtWidgets

import polish
from polish.provenance.review import qc_image_path
from polish_ui import wording
from polish_ui.curve_colours import FAMILY_COLOURS, NO_FAMILY_COLOUR, STACK_COLOUR
from polish_ui.qc_image import QcImageFailed, assemble_qc_image, render_qc_image
from polish_ui.coverage import column_widths
from polish_ui.theme import (
    COVERAGE_HEADER,
    COVERAGE_WIDTH,
    QC_CURVE_WIDTH,
    QC_DEPTH_PANEL_HEIGHT,
    QC_HEADER_HEIGHT,
    QC_LEGEND_HEIGHT,
    QC_TRACK_WIDTH,
)
from polish_ui.window import MainWindow
from tests.ui.conftest import dispose
from tests.ui.test_coverage import _GUTTER_MEAN_GAP, _MEAN_GAP, _STD_GAP, _differs, _stats
from tests.ui.test_p22 import _dispose_open
from tests.ui.test_shell import _write

_SCHEMA = Path(__file__).resolve().parents[2] / "polish" / "provenance" / "schema" / "review.schema.json"
_WHEN = datetime(2026, 12, 27, 12, 30, tzinfo=timezone(timedelta(hours=-6)))


def _gr_column(window: MainWindow) -> tuple[int, int]:
    headers = window.coverage.headers()
    widths = column_widths(len(headers), COVERAGE_WIDTH)
    index = headers.index("GR")
    left = sum(widths[:index])
    return left, widths[index]


def _gap_rows(body: QtGui.QImage, left: int, width: int) -> list[int]:
    rows = []
    for y in range(body.height()):
        dark = 0
        light = 0
        for x in range(left + 4, left + width - 2):
            grey = QtGui.qGray(body.pixel(x, y))
            if grey < 40:
                dark += 1
            if grey > 220:
                light += 1
        if dark > 2 and light > 2:
            rows.append(y)
    return rows


def _las_filled(*, gap: bool = False) -> str:
    rows = []
    for index in range(40):
        depth = 1000.0 + index * 0.5
        if gap and (index < 3 or index > 36 or 10 <= index <= 16):
            gr = -999.25
        else:
            gr = 45.0 + (index % 9) * 3.0
        rows.append(
            f"{depth:.1f} {80.0 + index * 0.4:.2f} {140.0 + index * 0.3:.2f} "
            f"{2.20 + (index % 7) * 0.03:.3f} {0.18 + (index % 5) * 0.02:.3f} "
            f"{gr:.2f} {2.0 * (1.15 ** index):.3f} {8.5 + (index % 4) * 0.1:.2f}\n"
        )
    return (
        "~Version\nVERS. 2.0 : VERSION\nWRAP. NO : WRAP\n~Well\n"
        "STRT.M 1000.0 : START\nSTOP.M 1019.5 : STOP\nSTEP.M 0.5 : STEP\n"
        "NULL. -999.25 : NULL\n~Curve\n"
        "DEPT.M : DEPTH\nDT.US/FT : SONIC\nDTS.US/FT : SHEAR\nRHOB.G/C3 : DENSITY\n"
        "NPHI.V/V : NEUTRON\nGR.GAPI : GAMMA\nILD.OHMM : RESISTIVITY\nCALI.IN : CALIPER\n"
        "~ASCII\n" + "".join(rows)
    )


def _las_empty_slot() -> str:
    rows = []
    for index in range(40):
        depth = 1000.0 + index * 0.5
        rows.append(f"{depth:.1f} {45.0 + index:.1f} {80.0 + index * 0.4:.2f}\n")
    return (
        "~Version\nVERS. 2.0 : VERSION\nWRAP. NO : WRAP\n~Well\n"
        "STRT.M 1000.0 : START\nSTOP.M 1019.5 : STOP\nSTEP.M 0.5 : STEP\n"
        "NULL. -999.25 : NULL\n~Curve\n"
        "DEPT.M : DEPTH\nGR.GAPI : GAMMA\nDT.US/FT : SONIC\n~ASCII\n" + "".join(rows)
    )


@pytest.fixture
def window(qapp, tmp_path: Path):
    shell = MainWindow(app_data=tmp_path / "app", local_tables_directory=tmp_path / "tables", synchronous=True)
    yield shell
    dispose(shell)


def _open(window: MainWindow, tmp_path: Path, body: str, name: str = "well.las") -> Path:
    path = _write(tmp_path, body, name)
    window.open_path(path)
    return path


def _decode(png: bytes) -> QtGui.QImage:
    image = QtGui.QImage.fromData(png, "PNG")
    assert not image.isNull()
    return image


def test_render_qc_image_holds_the_file_facts_and_not_the_folder(window, tmp_path: Path):
    """The PNG decodes at the layout size. Header lines name the file, not the folder. D109, D17."""

    path = _open(window, tmp_path, _las_filled())
    image = render_qc_image(
        window,
        (1000.0, 1019.5),
        written_at=_WHEN,
        version=polish.__version__,
    )
    decoded = _decode(image.png)
    plan = window._track_plan(window._result.run)
    expected_w = window.coverage.draw_header_band(1).width() + 88 + len(plan) * QC_TRACK_WIDTH
    expected_h = QC_HEADER_HEIGHT + QC_DEPTH_PANEL_HEIGHT + QC_LEGEND_HEIGHT
    assert decoded.width() == expected_w
    assert decoded.height() == expected_h
    assert image.width == expected_w
    assert image.height == expected_h
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    lines = wording.qc_header_lines(
        file_name=path.name,
        sha256=digest,
        version=polish.__version__,
        written_at=_WHEN,
        top=1000.0,
        bottom=1019.5,
        unit="M",
        full_well=True,
        well_top=1000.0,
        well_bottom=1019.5,
    )
    joined = "\n".join(lines)
    assert path.name in joined
    assert digest in joined
    assert polish.__version__ in joined
    assert "2026-12-27 12:30" in joined
    assert "-06:00" in joined
    assert "1000.00" in joined and "1019.50" in joined
    folder = str(tmp_path)
    for line in lines:
        assert folder not in line
        assert tmp_path.as_posix() not in line


def test_the_same_state_gives_the_same_png_and_leaves_the_live_window(window, tmp_path: Path, qapp):
    """Window size does not change the PNG. Live strip, tracks and notes stay. D109."""

    _open(window, tmp_path, _las_filled())
    window.resize(1200, 800)
    qapp.processEvents()
    before_rows = window.coverage._row_count
    before_widths = list(window.coverage._widths)
    before_cache = dict(window.coverage._cache)
    before_plots = list(window._row_plots)
    before_notes = list(window._placeholder_notes)
    before_top = set(QtWidgets.QApplication.topLevelWidgets())
    first = render_qc_image(window, (1000.0, 1019.5), written_at=_WHEN, version=polish.__version__)
    window.resize(1900, 1000)
    qapp.processEvents()
    second = render_qc_image(window, (1000.0, 1019.5), written_at=_WHEN, version=polish.__version__)
    assert first.png == second.png
    assert window.coverage._row_count == before_rows
    assert list(window.coverage._widths) == before_widths
    assert window.coverage._cache.keys() == before_cache.keys()
    assert window._row_plots == before_plots
    assert window._placeholder_notes == before_notes
    after_top = set(QtWidgets.QApplication.topLevelWidgets())
    extra = [widget for widget in after_top - before_top if widget.isVisible()]
    assert extra == []


def test_strip_body_and_tracks_share_the_same_pixel_rows(window, tmp_path: Path):
    """The strip body and every track plotting area share first and last rows. D109, D104, D105."""

    _open(window, tmp_path, _las_filled(gap=True))
    assembly = assemble_qc_image(window, (1000.0, 1019.5), written_at=_WHEN, version=polish.__version__)
    try:
        strip = assembly.strip_body.geometry()
        assert strip.top() == assembly.plot_top
        assert strip.bottom() == assembly.plot_bottom
        for plot in assembly.row_plots:
            rect = window._plotting_rect(plot, tracks=assembly.tracks)
            assert rect.top() == assembly.plot_top
            assert rect.bottom() == assembly.plot_bottom
        depth = window._plotting_rect(assembly.depth_column.plot, tracks=assembly.depth_column.view)
        assert abs(depth.top() - assembly.plot_top) <= 2
        assert abs(depth.bottom() - assembly.plot_bottom) <= 2
        body = assembly.strip_body.pixmap().toImage()
        left, width = _gr_column(window)
        gap_rows = _gap_rows(body, left, width)
        assert gap_rows
        first_gap = gap_rows[0]
        last_gap = gap_rows[-1]
        span = 1019.5 - 1000.0
        first_depth = 1000.0 + first_gap / body.height() * span
        last_depth = 1000.0 + last_gap / body.height() * span
        depth_first = depth.top() + (first_depth - 1000.0) / span * depth.height()
        depth_last = depth.top() + (last_depth - 1000.0) / span * depth.height()
        strip_first = assembly.plot_top + first_gap
        strip_last = assembly.plot_top + last_gap
        assert abs(strip_first - depth_first) <= 2
        assert abs(strip_last - depth_last) <= 2
    finally:
        assembly.close()


def test_empty_and_hidden_sentences_lie_inside_their_tracks(window, tmp_path: Path):
    """Each empty or hidden sentence lies inside its own plotting area. D109, D105."""

    _open(window, tmp_path, _las_empty_slot())
    assembly = assemble_qc_image(window, (1000.0, 1019.5), written_at=_WHEN, version=polish.__version__)
    try:
        assert assembly.notes
        for note in assembly.notes:
            rect = window._plotting_rect(note._track, tracks=assembly.tracks)
            assert rect.contains(note.geometry())
    finally:
        assembly.close()
    window._set_curve_shown(1, False)
    hidden = assemble_qc_image(window, (1000.0, 1019.5), written_at=_WHEN, version=polish.__version__)
    try:
        hidden_notes = [note for note in hidden.notes if note.text() == wording.CURVE_HIDDEN]
        assert hidden_notes
        for note in hidden_notes:
            rect = window._plotting_rect(note._track, tracks=hidden.tracks)
            assert rect.contains(note.geometry())
    finally:
        hidden.close()


def test_qc_image_strip_keeps_greyscale_thresholds_and_curve_colours(window, tmp_path: Path):
    """Gap, measured and outside-interval differ in greyscale. Curve colours differ from white. D109, D73."""

    _open(window, tmp_path, _las_filled(gap=True))
    image = render_qc_image(window, (1000.0, 1019.5), written_at=_WHEN, version=polish.__version__)
    decoded = _decode(image.png).convertToFormat(QtGui.QImage.Format.Format_Grayscale8)
    assembly = assemble_qc_image(window, (1000.0, 1019.5), written_at=_WHEN, version=polish.__version__)
    try:
        top = QC_HEADER_HEIGHT + assembly.plot_top
        height = assembly.plot_bottom - assembly.plot_top + 1
        left, width = _gr_column(window)
        body_x = left + 4
        body_w = max(width - 6, 4)
        outside = _stats(decoded, body_x, top + 2, body_w, max(height // 20, 4), 1.0)
        measured = _stats(decoded, body_x, top + height // 5, body_w, max(height // 10, 4), 1.0)
        gap = _stats(decoded, body_x, top + height // 3, body_w, max(height // 12, 4), 1.0)
        assert _differs(measured, gap)
        assert _differs(measured, outside)
        assert _differs(gap, outside)
        assert _MEAN_GAP == 12.0 and _STD_GAP == 8.0 and _GUTTER_MEAN_GAP == 40.0
    finally:
        assembly.close()
    white = 255
    for colour in list(FAMILY_COLOURS.values()) + [NO_FAMILY_COLOUR, STACK_COLOUR]:
        grey = QtGui.qGray(QtGui.QColor(colour).rgb())
        assert abs(white - grey) >= 50, colour


def test_interval_checkbox_follows_the_view_and_survives_an_answer(window, tmp_path: Path, qapp, monkeypatch):
    """The checkbox is off at full well, on after zoom, and stays checked after an answer. D109."""

    path = _open(window, tmp_path, _las_filled())
    box = window.export_panel.interval_box
    assert box.isEnabled() is False
    assert box.isChecked() is False
    window._zoom_depth(0.5)
    qapp.processEvents()
    assert box.isEnabled() is True
    view = window._view_depths()
    assert view is not None
    assert f"{view[0]:.2f}" in box.text()
    assert f"{view[1]:.2f}" in box.text()
    box.setChecked(True)
    names = window._planned_names()
    assert any(name.endswith(".qc-interval.png") for name in names)
    assert any(name.endswith(".qc-full-well.png") for name in names)
    window.tabs.setCurrentWidget(window.export_panel)
    text = window.export_panel.visible_text()
    assert any(name.endswith(".qc-interval.png") for name in text.splitlines())
    finding = window.queue.findings_shown()[0]
    assert window.queue.select_finding(finding.id)
    window.queue.record_button.click()
    qapp.processEvents()
    assert window.export_panel.interval_box.isEnabled() is True
    assert window.export_panel.interval_box.isChecked() is True
    seen: dict[str, tuple[str, ...]] = {}

    def capture(confirm_names, replacing, folder):
        seen["names"] = confirm_names
        return False

    monkeypatch.setattr(window, "_confirm_review_write", capture)
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        lambda *_args, **_kwargs: (str(tmp_path / "out.md"), ""),
    )
    _dispose_open(window)
    window.rerun()
    window._zoom_depth(0.5)
    qapp.processEvents()
    window.export_panel.interval_box.setChecked(True)
    window.export_panel.write_button.click()
    assert any(name.endswith(".qc-interval.png") for name in seen["names"])
    assert any(name.endswith(".qc-full-well.png") for name in seen["names"])
    window._run_binding(None, "Z")
    qapp.processEvents()
    assert window.export_panel.interval_box.isEnabled() is False
    assert window.export_panel.interval_box.isChecked() is False
    window._zoom_depth(0.5)
    qapp.processEvents()
    window.export_panel.interval_box.setChecked(True)
    window.open_path(path)
    assert window.export_panel.interval_box.isChecked() is False


def test_interval_export_writes_both_images_and_uses_the_automatic_value_range(
    window, tmp_path: Path, qapp, monkeypatch
):
    """Both images are written. A zoomed value axis still uses the automatic range. D109."""

    path = _open(window, tmp_path, _las_filled())
    _dispose_open(window)
    window.rerun()
    window._zoom_depth(0.5)
    qapp.processEvents()
    window.export_panel.interval_box.setChecked(True)
    plot = window._plots[0][0]
    plot.setXRange(0, 1, padding=0)
    destination = tmp_path / "review" / "well.polish-review.md"
    destination.parent.mkdir()
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        lambda *_args, **_kwargs: (str(destination), ""),
    )
    monkeypatch.setattr(window, "_confirm_review_write", lambda *_args, **_kwargs: True)
    window.export_panel.write_button.click()
    full_path = qc_image_path(destination, full_well=True)
    interval_path = qc_image_path(destination, full_well=False)
    assert full_path.is_file()
    assert interval_path.is_file()
    view = window._view_depths()
    assert view is not None
    document = json.loads(destination.with_suffix(".json").read_text(encoding="utf-8"))
    interval_row = next(row for row in document["qc_images"] if row["interval"]["full_well"] is False)
    assert interval_row["file"] == interval_path.name
    assert interval_row["interval"]["top"] == pytest.approx(view[0], abs=0.01)
    assert interval_row["interval"]["bottom"] == pytest.approx(view[1], abs=0.01)
    decoded = _decode(interval_path.read_bytes())
    assert decoded.width() == interval_row["width"]
    assert decoded.height() == interval_row["height"]
    assembly = assemble_qc_image(window, view, written_at=_WHEN, version=polish.__version__)
    try:
        master = assembly.row_plots[0]
        y_range = master.getViewBox().viewRange()[1]
        assert min(y_range) == pytest.approx(min(view), abs=0.05)
        assert max(y_range) == pytest.approx(max(view), abs=0.05)
        live_x = plot.getViewBox().viewRange()[0]
        image_x = master.getViewBox().viewRange()[0]
        assert image_x != live_x
        assert abs(image_x[1] - image_x[0]) > abs(live_x[1] - live_x[0])
        body = assembly.strip_body.pixmap().toImage()
        span = 1019.5 - 1000.0
        frame_top = int((min(view) - 1000.0) / span * body.height())
        frame_bottom = int((max(view) - 1000.0) / span * body.height())
        found_top = False
        found_bottom = False
        for y in range(max(frame_top - 3, 0), min(frame_top + 4, body.height())):
            if QtGui.qGray(body.pixel(1, y)) < 40 or QtGui.qGray(body.pixel(2, y)) < 40:
                found_top = True
                break
        for y in range(max(frame_bottom - 3, 0), min(frame_bottom + 4, body.height())):
            if QtGui.qGray(body.pixel(1, y)) < 40 or QtGui.qGray(body.pixel(2, y)) < 40:
                found_bottom = True
                break
        assert found_top
        assert found_bottom
    finally:
        assembly.close()
    assert path.is_file()


def test_image_tracks_match_the_window_headers(window, tmp_path: Path):
    """Image tracks equal track_headers, with None for an empty or hidden slot. D109, D105."""

    _open(window, tmp_path, _las_empty_slot())
    image = render_qc_image(window, (1000.0, 1019.5), written_at=_WHEN, version=polish.__version__)
    headers = window.track_headers()
    assert [header for header, _column in image.tracks] == headers
    plan = window._track_plan(window._result.run)
    assert image.tracks == tuple((spec.header, spec.column) for spec in plan)
    assert any(column is None for _header, column in image.tracks)
    window._set_curve_shown(1, False)
    hidden = render_qc_image(window, (1000.0, 1019.5), written_at=_WHEN, version=polish.__version__)
    hidden_plan = window._track_plan(window._result.run)
    assert [header for header, _column in hidden.tracks] == window.track_headers()
    assert hidden.tracks == tuple((spec.header, spec.column) for spec in hidden_plan)
    assert any(column is None for _header, column in hidden.tracks)


def test_a_real_export_writes_the_full_well_image_and_a_failed_draw_writes_nothing(
    window, tmp_path: Path, monkeypatch
):
    """A real export writes the Markdown, JSON, session copy and full-well image. D109, D17."""

    path = _open(window, tmp_path, _las_filled())
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    _dispose_open(window)
    window.rerun()
    destination = tmp_path / "review" / "well.polish-review.md"
    destination.parent.mkdir()
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        lambda *_args, **_kwargs: (str(destination), ""),
    )
    monkeypatch.setattr(window, "_confirm_review_write", lambda *_args, **_kwargs: True)
    window.export_panel.write_button.click()
    image_path = qc_image_path(destination, full_well=True)
    assert destination.is_file()
    assert destination.with_suffix(".json").is_file()
    assert destination.with_name(destination.stem + ".session.json").is_file()
    assert image_path.is_file()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    status = window.statusBar().currentMessage()
    for name in (
        destination.name,
        destination.with_suffix(".json").name,
        destination.stem + ".session.json",
        image_path.name,
    ):
        assert name in status
    document = json.loads(destination.with_suffix(".json").read_text(encoding="utf-8"))
    jsonschema.validate(document, json.loads(_SCHEMA.read_text(encoding="utf-8")))

    def boom(*_args, **_kwargs):
        raise QcImageFailed("draw failed")

    other = tmp_path / "failed" / "well.polish-review.md"
    other.parent.mkdir()
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        lambda *_args, **_kwargs: (str(other), ""),
    )
    monkeypatch.setattr("polish_ui.window.render_qc_image", boom)
    window.export_panel.write_button.click()
    assert not other.exists()
    assert not qc_image_path(other, full_well=True).exists()
    assert window.statusBar().currentMessage() == wording.QC_IMAGE_FAILED


def test_blocked_export_writes_no_image(window, tmp_path: Path, monkeypatch):
    """When export is blocked, Write stays disabled and no image is written. D107, D109.

    Write disabled is also covered by tests/ui/test_p22.py
    test_review_completed_and_export_blocked_are_independent.
    """

    path = _write(
        tmp_path,
        _las_filled().replace("NULL. -999.25 : NULL\n", ""),
    )
    window.open_path(path)
    window.tabs.setCurrentWidget(window.export_panel)
    assert window.export_panel.write_button.isEnabled() is False
    destination = tmp_path / "blocked" / "well.polish-review.md"
    destination.parent.mkdir()
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        lambda *_args, **_kwargs: (str(destination), ""),
    )
    window._write_review()
    assert not destination.exists()
    assert not qc_image_path(destination, full_well=True).exists()
    assert QC_CURVE_WIDTH == 2


def _set_view(window: MainWindow, low: float, high: float, qapp) -> None:
    window._plots[0][0].setYRange(low, high, padding=0)
    qapp.processEvents()


def _header_text(assembly) -> str:
    for label in assembly.container.findChildren(QtWidgets.QLabel):
        text = label.text()
        if text.startswith(wording.QC_HEADER_NOTICE):
            return text
    raise AssertionError("the QC image header label is missing")


def test_interval_box_has_no_numbers_before_a_file_is_open(window):
    """Before a file is open the checkbox names the range on screen with no numbers. D109, D100."""

    box = window.export_panel.interval_box
    assert box.isEnabled() is False
    assert box.isChecked() is False
    assert box.text() == wording.INTERVAL_IMAGE_ON_SCREEN
    assert not any(character.isdigit() for character in box.text())


@pytest.mark.parametrize("low, high", [(980.0, 990.0), (1030.0, 1040.0)])
def test_view_wholly_outside_the_well_disables_the_interval_box(
    window, tmp_path: Path, qapp, low: float, high: float
):
    """A view wholly above or below the well leaves the interval box off, with no numbers. D109."""

    _open(window, tmp_path, _las_filled())
    box = window.export_panel.interval_box
    window._zoom_depth(0.5)
    qapp.processEvents()
    box.setChecked(True)
    _set_view(window, low, high, qapp)
    assert window._view_depths() is None
    assert box.isEnabled() is False
    assert box.isChecked() is False
    assert box.text() == wording.INTERVAL_IMAGE_ON_SCREEN
    assert not any(character.isdigit() for character in box.text())
    names = window._planned_names()
    assert not any(name.endswith(".qc-interval.png") for name in names)


@pytest.mark.parametrize(
    "view_low, view_high, clip_low, clip_high",
    [
        (990.0, 1010.0, 1000.0, 1010.0),
        (1010.0, 1030.0, 1010.0, 1019.5),
    ],
)
def test_view_partly_outside_the_well_uses_the_clipped_range(
    window,
    tmp_path: Path,
    qapp,
    view_low: float,
    view_high: float,
    clip_low: float,
    clip_high: float,
):
    """A view that hangs off one end of the well uses the clipped range everywhere. D109."""

    _open(window, tmp_path, _las_filled())
    _set_view(window, view_low, view_high, qapp)
    box = window.export_panel.interval_box
    assert box.isEnabled() is True
    view = window._view_depths()
    assert view is not None
    assert view[0] == pytest.approx(clip_low)
    assert view[1] == pytest.approx(clip_high)
    assert f"{clip_low:.2f}" in box.text()
    assert f"{clip_high:.2f}" in box.text()
    image = render_qc_image(window, view, written_at=_WHEN, version=polish.__version__)
    assert image.top == pytest.approx(clip_low)
    assert image.bottom == pytest.approx(clip_high)
    assembly = assemble_qc_image(window, view, written_at=_WHEN, version=polish.__version__)
    try:
        header = _header_text(assembly)
        interval_line = f"Interval: {clip_low:.2f} to {clip_high:.2f}"
        assert interval_line in header
        outside = view_low if view_low < clip_low else view_high
        assert f"{outside:.2f}" not in header
    finally:
        assembly.close()


def test_view_wider_than_the_well_on_both_sides_disables_the_interval_box(window, tmp_path: Path, qapp):
    """A view that covers more than the well on both sides leaves the interval box disabled. D109."""

    _open(window, tmp_path, _las_filled())
    _set_view(window, 990.0, 1030.0, qapp)
    assert window.export_panel.interval_box.isEnabled() is False
    view = window._view_depths()
    assert view is not None
    assert view[0] == pytest.approx(1000.0)
    assert view[1] == pytest.approx(1019.5)


def test_assemble_qc_image_refuses_an_interval_outside_the_well(window, tmp_path: Path, qapp):
    """An interval outside the well raises QcImageFailed and leaves no extra top-level widget. D109."""

    _open(window, tmp_path, _las_filled())
    before = set(QtWidgets.QApplication.topLevelWidgets())
    with pytest.raises(QcImageFailed):
        assemble_qc_image(window, (1400.0, 1500.0), written_at=_WHEN, version=polish.__version__)
    after = set(QtWidgets.QApplication.topLevelWidgets())
    extra = [widget for widget in after - before if widget.isVisible()]
    assert extra == []


def test_strip_header_is_coverage_header_high_and_meets_the_body(window, tmp_path: Path):
    """The strip header is COVERAGE_HEADER high and meets the body. Rows stay level. D109, D104, D105."""

    _open(window, tmp_path, _las_filled(gap=True))
    assembly = assemble_qc_image(window, (1000.0, 1019.5), written_at=_WHEN, version=polish.__version__)
    try:
        header = assembly.strip_header.geometry()
        body = assembly.strip_body.geometry()
        assert header.height() == COVERAGE_HEADER
        assert header.y() + header.height() == body.top()
        assert body.top() == assembly.plot_top
        assert body.bottom() == assembly.plot_bottom
        for plot in assembly.row_plots:
            rect = window._plotting_rect(plot, tracks=assembly.tracks)
            assert rect.top() == assembly.plot_top
            assert rect.bottom() == assembly.plot_bottom
        depth = window._plotting_rect(assembly.depth_column.plot, tracks=assembly.depth_column.view)
        assert abs(depth.top() - assembly.plot_top) <= 2
        assert abs(depth.bottom() - assembly.plot_bottom) <= 2
    finally:
        assembly.close()


def _checkbox_sentence_fits(box: QtWidgets.QCheckBox) -> bool:
    """True when the wrapped sentence lies inside the contents rectangle. D109."""

    option = QtWidgets.QStyleOptionButton()
    box.initStyleOption(option)
    contents = box.style().subElementRect(
        QtWidgets.QStyle.SubElement.SE_CheckBoxContents, option, box
    )
    bounds = box.fontMetrics().boundingRect(
        contents,
        int(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.TextFlag.TextWordWrap),
        box.text(),
    )
    return bounds.width() <= contents.width() and bounds.height() <= contents.height()


def test_wrapped_checkbox_sentence_fits_its_contents(window, qapp, monkeypatch):
    """At 26 px and 1500x900 the wrapped checkbox sentence fits its contents. D109, D100.

    The previous check, sizeHint width against the box width, could not fail:
    sizeHint returned the box's own width.
    """

    window.resize(1500, 900)
    window.show()
    window.tabs.setCurrentWidget(window.export_panel)
    font = QtGui.QFont(window.font())
    font.setPixelSize(26)
    window.export_panel.interval_box.setFont(font)
    qapp.processEvents()
    box = window.export_panel.interval_box
    box.setText(wording.interval_image_checkbox(12067.50, 12232.75, "FT"))
    qapp.processEvents()
    assert _checkbox_sentence_fits(box)

    def one_line(width: int) -> int:
        return box.fontMetrics().height()

    monkeypatch.setattr(box, "heightForWidth", one_line)
    box._fit_height()
    box.setFixedHeight(box.minimumHeight())
    qapp.processEvents()
    assert _checkbox_sentence_fits(box) is False
    window.hide()
