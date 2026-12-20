"""Interface shell over Stages 0-4. D71, D81, D83, D86, UXC2, UXC5, C6.

Qt runs on the offscreen platform. The tests are skipped where PySide6 or
pyqtgraph cannot be imported, unless POLISH_REQUIRE_UI is set, in which case
a missing library fails the run. Loads are synchronous so no thread is involved.
App-data and local tables are temporary directories.
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import shutil
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

if os.environ.get("POLISH_REQUIRE_UI"):
    import PySide6.QtWidgets  # noqa: F401
    import pyqtgraph  # noqa: F401
else:
    pytest.importorskip("PySide6.QtWidgets")
    pytest.importorskip("pyqtgraph")

from PySide6 import QtCore, QtGui, QtWidgets

from polish.decisions import session_path
from polish.model.states import UserAction
from polish_ui import theme, wording
from polish_ui.loading import load_well
from polish_ui.queue_panel import CHOOSE_FAMILY
from polish_ui.window import LoadWorker, MainWindow
from tests.ui.conftest import dispose


def _las(
    *,
    curves: str = "DEPT.M : DEPTH\nGR.GAPI : GAMMA\nDT.US/FT : SONIC\n",
    data: str = "100.0 50.0 80.0\n100.5 51.0 81.0\n101.0 -999.25 82.0\n101.5 53.0 83.0\n102.0 54.0 84.0\n",
    strt: str = "100.0",
    stop: str = "102.0",
    step: str = "0.5",
    null_line: str = "NULL. -999.25 : NULL\n",
) -> str:
    return (
        "~Version\nVERS. 2.0 : VERSION\nWRAP. NO : WRAP\n~Well\n"
        f"STRT.M {strt} : START\nSTOP.M {stop} : STOP\nSTEP.M {step} : STEP\n{null_line}"
        f"~Curve\n{curves}~ASCII\n{data}"
    )


def _write(directory: Path, body: str, name: str = "well.las") -> Path:
    path = directory / name
    path.write_text(body, encoding="utf-8", newline="\n")
    return path


@pytest.fixture(scope="module")
def app(qapp):
    """The session QApplication. P18c."""

    return qapp


@pytest.fixture
def window(app, tmp_path: Path):
    shell = MainWindow(app_data=tmp_path / "app", local_tables_directory=tmp_path / "tables", synchronous=True)
    yield shell
    dispose(shell)


@pytest.fixture
def async_window(app, tmp_path: Path):
    """An asynchronous window. Teardown deletes it even when the test fails. P18c."""

    shell = MainWindow(app_data=tmp_path / "app", local_tables_directory=tmp_path / "tables", synchronous=False)
    yield shell
    dispose(shell)


def _finding(window: MainWindow, check: str):
    found = [item for item in window.queue.findings_shown() if item.check == check]
    assert len(found) == 1, f"{check}: {len(found)} findings"
    return found[0]


def _choose(window: MainWindow, check: str, action: UserAction) -> None:
    assert window.queue.select_finding(_finding(window, check).id)
    index = window.queue.action_box.findData(action)
    assert index >= 0, f"{action.value} is not offered for {check}"
    window.queue.action_box.setCurrentIndex(index)


def _rail(window: MainWindow) -> list[str]:
    return [window.rail.item(row).text() for row in range(window.rail.count())]


def _rail_status(text: str) -> str:
    return text.split("\n", 1)[0].split(": ", 1)[1]


def test_opening_a_file_draws_the_tracks_once(window, tmp_path: Path):
    """A load paints the table without redrawing the tracks for every cell. D103."""

    calls = {"n": 0}
    original = window._draw_tracks

    def wrapped() -> None:
        calls["n"] += 1
        original()

    window._draw_tracks = wrapped
    window.open_path(_write(tmp_path, _las()))
    assert calls["n"] == 1
    box = None
    for row in range(window.table.rowCount()):
        item = window.table.item(row, 0)
        if item is not None and item.flags() & QtCore.Qt.ItemFlag.ItemIsUserCheckable:
            box = item
            break
    assert box is not None
    calls["n"] = 0
    if box.checkState() == QtCore.Qt.CheckState.Checked:
        box.setCheckState(QtCore.Qt.CheckState.Unchecked)
    else:
        box.setCheckState(QtCore.Qt.CheckState.Checked)
    assert calls["n"] == 1


def test_track_labels_stay_dark_when_the_application_text_is_light(app, tmp_path: Path):
    """The tracks labels keep AXIS_COLOUR even if the application text is white. D103."""

    original = app.palette()
    window = None
    try:
        pale = QtGui.QPalette(original)
        pale.setColor(QtGui.QPalette.ColorRole.WindowText, QtGui.QColor("white"))
        app.setPalette(pale)
        window = MainWindow(app_data=tmp_path / "app", local_tables_directory=tmp_path / "tables", synchronous=True)
        ink = QtGui.QColor(theme.AXIS_COLOUR)
        assert window.tracks_note.palette().color(QtGui.QPalette.ColorRole.WindowText) == ink
        assert window.tracks_stale.palette().color(QtGui.QPalette.ColorRole.WindowText) == ink
    finally:
        app.setPalette(original)
        if window is not None:
            dispose(window)


def test_opening_a_file_shows_the_depth_and_curve_results_and_writes_nothing(window, tmp_path: Path):
    path = _write(tmp_path, _las())
    before = sorted(item.name for item in tmp_path.iterdir())
    window.open_path(path)
    rail = _rail(window)
    assert [_rail_status(text) for text in rail[:5]] == ["Done"] * 5
    assert all(_rail_status(text) == "Not built yet" for text in rail[5:])
    assert "Evenly spaced" in window.depth_summary.text()
    assert "Depth increases down the file" in window.depth_summary.text()
    assert "Depth unit M" in window.depth_summary.text()
    assert window.table.rowCount() == 3
    assert window.table.item(1, 4).text() == "GAMMA_RAY_TOTAL"
    assert window.table.item(1, 10).text() == "Validated against rule set v1"
    assert "No value has been altered" in window.headline.text()
    assert "Stage 0:" not in window.headline.text()
    assert "Stage 4:" not in window.headline.text()
    assert "curve" in rail[0] and "curve" in rail[4]
    assert "No findings from Stage" not in window.statusBar().currentMessage()
    assert sorted(item.name for item in tmp_path.iterdir()) == before


def test_a_structural_refusal_is_a_result_in_the_rail_with_no_disposition_controls(window, tmp_path: Path):
    body = _las(
        strt="102.0",
        stop="100.0",
        step="-0.5",
        data="102.0 54.0 84.0\n101.5 53.0 83.0\n101.0 52.0 82.0\n",
    )
    window.open_path(_write(tmp_path, body))
    rail = _rail(window)
    assert rail[1].split("\n", 1)[0] == "1  Depth Axis: This file cannot proceed past Depth Axis"
    assert rail[2].split("\n", 1)[0] == "2  Identification: Not run yet"
    assert window.headline.text().startswith("This file cannot proceed past Depth Axis.")
    assert window.queue.select_finding(_finding(window, "depth_bottom_up").id)
    assert window.queue.offered_actions() == []
    assert window.queue.form.isHidden()
    assert wording.VIEW_ONLY in window.queue.detail.toPlainText()


def test_only_actions_the_engine_can_carry_out_are_offered(window, tmp_path: Path):
    body = _las(curves="DEPT.M : DEPTH\nAPPLE.GAPI : FRUIT\nDT.US/FT : SONIC\n", null_line="")
    window.open_path(_write(tmp_path, body))
    assert window.queue.select_finding(_finding(window, "null_undeclared").id)
    assert window.queue.offered_actions() == ["CHOOSE_OPTION", "REJECT_PROPOSAL", "DEFER"]
    assert wording.NO_OPTIONS not in window.queue.detail.toPlainText()
    assert window.queue.select_finding(_finding(window, "mnemonic_unrecognised").id)
    assert window.queue.offered_actions() == ["MAP_EXPLICITLY", "ACKNOWLEDGE", "DEFER"]
    assert window.queue.select_finding(_finding(window, "vers_parsed_as_2").id)
    assert window.queue.offered_actions() == ["ACKNOWLEDGE", "DEFER"]
    detail = window.queue.detail.toPlainText()
    for heading in ("WHAT POLISH OBSERVED", "WHAT IT MEANS", "WHAT YOU MAY DO", "WHAT HAPPENS NEXT"):
        assert heading in detail


def test_an_acknowledgement_is_saved_beside_the_well_and_shown_after_the_rerun(window, tmp_path: Path):
    path = _write(tmp_path, _las())
    window.open_path(path)
    finding = _finding(window, "vers_parsed_as_2")
    _choose(window, "vers_parsed_as_2", UserAction.ACKNOWLEDGE)
    assert not session_path(path).exists()
    window.queue.record_button.click()
    assert session_path(path).is_file()
    assert not (tmp_path / "app").exists()
    window.rerun()
    assert window.queue.select_finding(finding.id)
    assert window.queue.tree.currentItem().text(0).startswith("[Acknowledged]")


def test_a_deferral_without_a_reason_is_refused_inline_and_nothing_is_saved(window, tmp_path: Path):
    path = _write(tmp_path, _las())
    window.open_path(path)
    _choose(window, "vers_parsed_as_2", UserAction.DEFER)
    window.queue.record_button.click()
    assert "requires a reason" in window.queue.message.text()
    assert not session_path(path).exists()


def test_mapping_a_curve_goes_through_the_engine_and_is_labelled_user_mapped(window, tmp_path: Path):
    body = _las(curves="DEPT.M : DEPTH\nAPPLE.GAPI : FRUIT\nDT.US/FT : SONIC\n")
    path = _write(tmp_path, body)
    window.open_path(path)
    assert window.table.item(1, 4).text() == ""
    assert window.table.item(1, 10).text() == "Not automatically validated"
    _choose(window, "mnemonic_unrecognised", UserAction.MAP_EXPLICITLY)
    window.queue.family_box.setCurrentText("GAMMA_RAY_TOTAL")
    window.queue.reason_edit.setText("behaves as gamma ray")
    window.queue.record_button.click()
    assert window.queue.message.text() == ""
    assert session_path(path).is_file()
    window.rerun()
    assert window.table.item(1, 2).text() == "APPLE"
    assert window.table.item(1, 4).text() == "GAMMA_RAY_TOTAL"
    assert "User-mapped — not identified by POLISH" in window.table.item(1, 6).text()
    assert window.table.item(1, 10).text() == "Validated against rule set v1"


def test_tracks_follow_the_ticked_curves_and_hover_reads_an_actual_sample(window, tmp_path: Path):
    window.open_path(_write(tmp_path, _las()))
    assert window.selected_columns() == [1, 2]
    # Slot order: DT (column 2) then GR (column 1). D105.
    assert [column for _plot, column in window._plots] == [2, 1]
    between = window.readout_text(1, 100.3)
    assert between.startswith("Sample 1 · depth 100.5 M · GR 51 GAPI · Measured value")
    absent = window.readout_text(1, 101.02)
    assert "Sample 2" in absent and "GR no value" in absent and "No value" in absent
    window.table.item(2, 0).setCheckState(QtCore.Qt.CheckState.Unchecked)
    assert [column for _plot, column in window._plots] == [1]


def test_presentation_actions_call_no_engine_function(window, app, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = _write(tmp_path, _las())
    window.open_path(path)
    window.resize(1500, 900)
    window.show()
    app.processEvents()
    calls: list[str] = []

    def _spy(name: str):
        def called(*_args: object, **_kwargs: object) -> None:
            calls.append(name)

        return called

    # The names loading.py imported, not the window's wrappers (P18.5, UXC5).
    monkeypatch.setattr("polish_ui.loading.run_well", _spy("run_well"))
    monkeypatch.setattr("polish_ui.loading.apply_decision", _spy("apply_decision"))
    monkeypatch.setattr("polish_ui.loading.save_session", _spy("save_session"))
    monkeypatch.setattr("polish_ui.loading.choose_changed_file", _spy("choose_changed_file"))
    window.set_queue_visible(False)
    window.set_queue_visible(True)
    window.table.item(1, 0).setCheckState(QtCore.Qt.CheckState.Unchecked)
    window.table.item(1, 0).setCheckState(QtCore.Qt.CheckState.Checked)
    window.queue.select_finding(_finding(window, "vers_parsed_as_2").id)
    plot, _column = window._plots[0]
    center = plot.sceneBoundingRect().center()
    move = QtWidgets.QGraphicsSceneMouseEvent(QtCore.QEvent.Type.GraphicsSceneMouseMove)
    move.setScenePos(center)
    window.tracks.scene().mouseMoveEvent(move)
    app.processEvents()
    assert window.readout.text().startswith("Sample ")
    from PySide6.QtTest import QTest

    window.queue.tree.setFocus()
    QTest.keyClick(window.queue.tree, QtCore.Qt.Key.Key_Z)
    QTest.keyClick(window.queue.tree, QtCore.Qt.Key.Key_Plus)
    QTest.keyClick(window.queue.tree, QtCore.Qt.Key.Key_Minus)
    box = plot.getViewBox()
    before = box.viewRange()
    box.scaleBy((2.0, 2.0))
    zoomed = box.viewRange()
    assert zoomed != before
    box.translateBy(x=5, y=10)
    assert box.viewRange() != zoomed
    from polish.tables.loader import LOCAL_DECISIONS_FILE

    def _bytes(file: Path) -> bytes | None:
        return file.read_bytes() if file.is_file() else None

    session = session_path(path)
    decisions = tmp_path / "app" / LOCAL_DECISIONS_FILE
    files_before = (_bytes(session), _bytes(decisions))
    # DT is the first strip column and a default track. Hide leaves the slot; Show puts it back.
    hide = next(action for action in window.coverage.menu_for(0).actions() if action.text() == "Hide track")
    hide.trigger()
    show = next(action for action in window.coverage.menu_for(0).actions() if action.text() == "Show as track")
    show.trigger()
    window.select_sample(2, 100.5)
    shown, shown_column = window._plots[0]
    assert shown_column == 2
    import pyqtgraph

    marks = [item for item in shown.items if isinstance(item, pyqtgraph.InfiniteLine)]
    assert len(marks) == 1
    assert calls == []
    assert (_bytes(session), _bytes(decisions)) == files_before


def test_hiding_the_queue_leaves_the_depth_view_geometry_identical(window, app, tmp_path: Path):
    window.open_path(_write(tmp_path, _las()))
    window.show()
    app.processEvents()
    before = window.tracks.geometry()
    width = window.queue_region.width()
    window.set_queue_visible(False)
    app.processEvents()
    assert window.tracks.geometry() == before
    assert window.queue_region.width() == width
    window.set_queue_visible(True)
    app.processEvents()
    assert window.tracks.geometry() == before


def _record_option(window: MainWindow, check: str, option: str, reason: str) -> None:
    assert window.queue.select_finding(_finding(window, check).id)
    assert option in window.queue.option_labels()
    _choose(window, check, UserAction.CHOOSE_OPTION)
    assert window.queue.select_option(option)
    window.queue.reason_edit.setText(reason)
    window.queue.record_button.click()
    assert window.queue.message.text() == ""


def test_a_missing_null_can_be_chosen_from_the_queue(window, tmp_path: Path):
    body = _las(
        null_line="",
        curves="DEPT.M : DEPTH\nGR.GAPI : GAMMA\n",
        data="0.0 -999.25\n1.0 40.0\n",
        strt="0.0",
        stop="1.0",
        step="1.0",
    )
    path = _write(tmp_path, body)
    window.open_path(path)
    assert window.queue.option_labels() == []
    window.queue.select_finding(_finding(window, "null_undeclared").id)
    assert window.queue.option_labels() == ["-999.25", "NONE"]
    assert window.queue.option_box.isHidden()
    assert [button.text() for button in window.queue._option_group.buttons()] == ["-999.25", "NONE"]
    _record_option(window, "null_undeclared", "-999.25", "the file uses -999.25")
    window.rerun()
    values = window._result.run.ingest.dataset.curves[1].values
    assert math.isnan(float(values[0]))
    assert float(values[1]) == 40.0
    assert window.queue.select_finding(_finding(window, "null_undeclared").id)
    assert window.queue.tree.currentItem().text(0).startswith("[Resolved]")
    assert session_path(path).is_file()


def test_a_blank_depth_unit_can_be_chosen_from_the_queue(window, tmp_path: Path):
    body = _las(curves="DEPT. : DEPTH\nGR.GAPI : GAMMA\nDT.US/FT : SONIC\n")
    window.open_path(_write(tmp_path, body))
    window.queue.select_finding(_finding(window, "depth_unit_unrecognised").id)
    assert window.queue.option_labels() == ["FT", "M"]
    assert window.queue.option_box.isHidden()
    _record_option(window, "depth_unit_unrecognised", "FT", "the depth is in feet")
    window.rerun()
    assert "Depth unit FT" in window.depth_summary.text()
    assert window.queue.select_finding(_finding(window, "depth_unit_unrecognised").id)
    assert window.queue.tree.currentItem().text(0).startswith("[Resolved]")


def test_a_blank_curve_unit_can_be_chosen_from_the_queue(window, tmp_path: Path):
    body = _las(
        curves="DEPT.M : DEPTH\nGR. : GAMMA\n",
        data="0.0 40.0\n1.0 50.0\n",
        strt="0.0",
        stop="1.0",
        step="1.0",
    )
    window.open_path(_write(tmp_path, body))
    window.queue.select_finding(_finding(window, "unit_unresolved").id)
    assert window.queue.option_labels() == ["GAPI", "CPS"]
    assert window.queue.option_box.isHidden()
    _record_option(window, "unit_unresolved", "GAPI", "the curve is in GAPI")
    window.rerun()
    assert window.table.item(1, 9).text() == "GAPI"
    assert window.table.item(1, 10).text() == "Validated against rule set v1"


def test_more_than_six_options_stay_in_the_dropdown(window, tmp_path: Path):
    from datetime import datetime, timezone

    from polish.decisions.session import open_session
    from polish.model.findings import Evidence, FindingRecord, finding_key
    from polish.model.states import BlockType

    labels = [f"U{number}" for number in range(7)]
    finding = FindingRecord(
        id=finding_key(0, "null_undeclared", ()),
        stage=0,
        check="null_undeclared",
        identity=(),
        block_type=BlockType.AMBIGUOUS_INTERPRETATION,
        subject_refs=(),
        evidence=Evidence(BlockType.AMBIGUOUS_INTERPRETATION.value, (("options", json.dumps(labels)),)),
        message="NULL is not declared.",
        created_at=datetime(2026, 11, 21, tzinfo=timezone.utc),
    )
    path = tmp_path / "seven.las"
    path.write_text("x\n", encoding="utf-8")
    window.queue.set_items((finding,), open_session(path, (finding,)))
    assert window.queue.select_finding(finding.id)
    assert window.queue.option_labels() == labels
    assert window.queue.option_radios.isHidden()
    assert window.queue.select_option("U6")
    assert window.queue.chosen_option() == "U6"


def test_the_screenshot_tool_refuses_the_offscreen_platform():
    import subprocess
    import sys

    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    result = subprocess.run(
        [sys.executable, "tools/progress_screenshots.py", "P13k"],
        cwd=Path(__file__).resolve().parents[2],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "offscreen" in result.stderr
    assert "no letters" in result.stderr


def test_value_axis_numbers_stay_separate(window, app, tmp_path: Path):
    source = Path(__file__).resolve().parents[2] / "tests" / "fixtures" / "159-19A_LFP.las"
    path = tmp_path / source.name
    shutil.copy(source, path)
    window.resize(1500, 900)
    window.setAttribute(QtCore.Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    window.show()
    window.open_path(path)
    app.processEvents()
    # The prefix is not stripped, so these curves are not slot tracks. Show the
    # ones whose values sit in the thousands. D105 draws at most three ticks.
    dataset = window._result.run.ingest.dataset
    shown = 0
    for row in range(window.table.rowCount()):
        box = window.table.item(row, 0)
        if box is None or not (box.flags() & QtCore.Qt.ItemFlag.ItemIsUserCheckable):
            continue
        column = int(window.table.item(row, 1).text())
        finite = [float(value) for value in dataset.curves[column].values if math.isfinite(float(value))]
        if finite and max(finite) >= 6000:
            box.setCheckState(QtCore.Qt.CheckState.Checked)
            shown += 1
        if shown == 4:
            break
    assert window._plots
    labelled = 0
    for plot, _column in window._plots:
        axis = plot.getAxis("bottom")
        picture = QtGui.QPicture()
        painter = QtGui.QPainter(picture)
        _axis_spec, _tick_specs, text_specs = axis.generateDrawSpecs(painter)
        painter.end()
        # D105: at most three value ticks. Labels on one axis still must not overlap.
        assert len(text_specs) <= 3
        rects = [rect for rect, _flags, _text in text_specs]
        for index, left in enumerate(rects):
            for right in rects[index + 1 :]:
                assert not left.intersects(right)
        if text_specs:
            labelled += 1
    assert labelled
    assert any("curve" in text for text in _rail(window)[:5])


def test_opening_a_second_file_carries_nothing_over(window, tmp_path: Path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    window.open_path(_write(first, _las(null_line="")))
    assert any(item.check == "null_undeclared" for item in window.queue.findings_shown())
    body = _las(curves="DEPT.M : DEPTH\nGR.GAPI : GAMMA\n", data="100.0 50.0\n100.5 51.0\n101.0 52.0\n", stop="101.0")
    window.open_path(_write(second, body))
    assert window.table.rowCount() == 2
    assert all(item.check != "null_undeclared" for item in window.queue.findings_shown())
    assert [column for _plot, column in window._plots] == [1]
    assert not session_path(first / "well.las").exists()
    assert not session_path(second / "well.las").exists()


def _pen_colours(window) -> dict[int, str]:
    return {
        column: plot.listDataItems()[0].opts["pen"].color().name().upper()
        for plot, column in window._plots
    }


def test_each_curve_is_drawn_in_its_family_colour(window, tmp_path: Path):
    body = _las(
        curves="DEPT.M : DEPTH\nGR.GAPI : GAMMA\nDT.US/FT : SONIC\nZZQ.M : UNKNOWN\n",
        data="100.0 50.0 80.0 1.0\n100.5 51.0 81.0 2.0\n101.0 52.0 82.0 3.0\n",
        stop="101.0",
    )
    window.open_path(_write(tmp_path, body))
    assert window.table.item(1, 4).text() == "GAMMA_RAY_TOTAL"
    assert window.table.item(2, 4).text() == "SONIC_COMPRESSIONAL"
    assert window.table.item(3, 4).text() == ""
    # DT then GR are the default curve tracks. ZZQ is not shown until it is ticked.
    assert _pen_colours(window) == {2: "#800080", 1: "#008000"}
    window.table.item(3, 0).setCheckState(QtCore.Qt.CheckState.Checked)
    assert _pen_colours(window)[3] == "#808080"
    assert window.tracks.backgroundBrush().color().name().upper() == "#FFFFFF"


def test_every_shipped_family_has_a_colour():
    from polish.tables.loader import load_shipped_tables
    from polish_ui.curve_colours import FAMILY_COLOURS

    shipped = {family.id for family in load_shipped_tables().families}
    assert shipped == set(FAMILY_COLOURS)


def test_track_axes_show_values_as_written(window, tmp_path: Path):
    body = _las(
        curves="DEPT.M : DEPTH\nNPHI.V/V : NEUTRON\n",
        data="100.0 0.21\n100.5 0.35\n101.0 0.52\n",
        stop="101.0",
    )
    window.open_path(_write(tmp_path, body))
    plot, _column = window._plots[0]
    for side in ("left", "bottom"):
        assert plot.getAxis(side).autoSIPrefix is False
        assert plot.getAxis(side).autoSIPrefixScale == 1.0
    depth_axis = window.depth_column.plot.getAxis("left")
    assert depth_axis.autoSIPrefix is False
    assert depth_axis.autoSIPrefixScale == 1.0
    deep = _las(
        curves="DEPT.FT : DEPTH\nGR.GAPI : GAMMA\n",
        data="10000 40.0\n12000 50.0\n14000 60.0\n",
        strt="10000",
        stop="14000",
        step="2000",
    )
    deep = deep.replace("STRT.M", "STRT.FT").replace("STOP.M", "STOP.FT").replace("STEP.M", "STEP.FT")
    window.open_path(_write(tmp_path, deep, name="deep.las"))
    window.resize(1500, 900)
    window.show()
    app = QtWidgets.QApplication.instance()
    app.processEvents()
    window.resize(1500, 900)
    app.processEvents()
    depth_axis = window.depth_column.plot.getAxis("left")
    assert depth_axis.autoSIPrefix is False
    assert depth_axis.autoSIPrefixScale == 1.0
    image = QtGui.QImage(8, 8, QtGui.QImage.Format.Format_ARGB32)
    painter = QtGui.QPainter(image)
    try:
        specs = depth_axis.generateDrawSpecs(painter)
    finally:
        painter.end()
    assert specs is not None
    shown = [text for _rect, _flags, text in specs[2]]
    assert "12000" in shown
    assert all("k" not in text.lower() for text in shown)
    label = depth_axis.label.toPlainText()
    assert "Depth" in label
    assert "x" not in label.lower()


def test_identified_curves_are_ticked_first_in_the_expert_order(window, tmp_path: Path):
    # Caliper is a slot, so it is a default track. ZZQ is not. D105.
    body = _las(
        curves=(
            "DEPT.M : DEPTH\nZZQ.M : UNKNOWN\nCALI.IN : CALIPER\nGR.GAPI : GAMMA\n"
            "RHOB.G/CM3 : DENSITY\nNPHI.V/V : NEUTRON\nDT.US/FT : SONIC\n"
        ),
        data=(
            "100.0 1.0 8.5 50.0 2.30 0.25 80.0\n"
            "100.5 2.0 8.6 51.0 2.31 0.26 81.0\n"
            "101.0 3.0 8.7 52.0 2.32 0.27 82.0\n"
        ),
        stop="101.0",
    )
    window.open_path(_write(tmp_path, body))
    families = {row: window.table.item(row, 4).text() for row in range(window.table.rowCount())}
    assert families[3] == "GAMMA_RAY_TOTAL" and families[4] == "BULK_DENSITY"
    assert families[5] == "NEUTRON_POROSITY" and families[6] == "SONIC_COMPRESSIONAL"
    assert window.selected_columns() == [2, 3, 4, 5, 6]
    assert set(_pen_colours(window).values()) == {"#008000", "#FF0000", "#0000FF", "#800080", "#000000"}


def test_a_file_the_engine_cannot_handle_is_reported_not_hung(window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # A web server error page saved as .las is not a LAS file. Stage 0 records
    # no_sections. The monkeypatch below is the backstop: an exception the
    # engine still lets escape is reported, and the window does not stay on Running.
    page = (
        '<!DOCTYPE HTML PUBLIC "-//IETF//DTD HTML 2.0//EN">\n<html><head>\n'
        "<title>502 Proxy Error</title>\n</head><body>\n<h1>Proxy Error</h1>\n"
        "</body></html>\n"
    )
    path = _write(tmp_path, page, name="download.las")
    result = load_well(path, app_data=tmp_path / "app", local_tables_directory=tmp_path / "tables")
    assert result.error is None
    assert result.run is not None
    assert any(item.check == "no_sections" for item in result.run.ingest.findings)

    def engine_fault(*_args, **_kwargs):
        raise KeyError("No ~ sections found. Is this a LAS file?")

    monkeypatch.setattr("polish_ui.loading.run_well", engine_fault)
    window.open_path(path)
    assert window.headline.text().startswith("Not read.")
    assert "Unexpected error while reading, KeyError" in window.headline.text()
    assert window.table.rowCount() == 0
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == ["download.las"]


def _wait_until(app, predicate, timeout: float = 60.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        app.processEvents()
        if predicate():
            app.processEvents()
            return
        time.sleep(0.01)
    raise AssertionError("timed out")


def _idle(window: MainWindow) -> bool:
    worker = window._worker
    running = worker is not None and worker.isRunning()
    return not running and window._queued_path is None and not window._loading


class _LoadGate:
    """Block load_well on the worker thread so a test can act during a load."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.entered = threading.Event()
        self.calls = 0
        self.block_after = 0

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        real = load_well

        def gated(path: Path, **kwargs: object):
            self.calls += 1
            if self.calls > self.block_after:
                self.entered.set()
                assert self.release.wait(30)
            return real(path, **kwargs)

        monkeypatch.setattr("polish_ui.window.load_well", gated)


def test_a_load_shows_running_and_the_queue_form_takes_no_input(
    app, async_window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    window = async_window
    gate = _LoadGate()
    gate.block_after = 1
    gate.install(monkeypatch)
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    window.open_path(_write(first, _las()))
    _wait_until(app, lambda: _idle(window) and window.table.rowCount() == 3)
    assert window.queue.findings_shown()
    other = _write(second, _las(curves="DEPT.M : DEPTH\nGR.GAPI : GAMMA\n", data="100.0 50.0\n101.0 51.0\n", stop="101.0"))
    window.open_path(other)
    assert gate.entered.wait(30)
    rail = _rail(window)
    assert [_rail_status(text) for text in rail[:5]] == ["Not run yet"] * 5
    assert all(_rail_status(text) == "Not built yet" for text in rail[5:])
    assert window.table.rowCount() == 0
    assert window.queue.findings_shown() == []
    assert other.name in window.headline.text()
    assert window.queue.form.isEnabled() is False
    assert window.queue.message.text() == "A file is still being read."
    assert "\n" not in window.queue.message.text()
    gate.release.set()
    _wait_until(app, lambda: _idle(window) and window.table.rowCount() == 2)
    assert window.queue.form.isEnabled() is True


def test_two_decisions_recorded_back_to_back_both_remain_after_the_reload(
    app, async_window: MainWindow, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    window = async_window
    gate = _LoadGate()
    gate.block_after = 1
    gate.install(monkeypatch)
    path = _write(tmp_path, _las())
    window.open_path(path)
    _wait_until(app, lambda: _idle(window) and "No value has been altered" in window.headline.text())
    finding = _finding(window, "vers_parsed_as_2")
    window._record(finding, UserAction.ACKNOWLEDGE, {})
    assert gate.entered.is_set() is False
    window._record(finding, UserAction.DEFER, {"reason": "review later"})
    payload = json.loads(session_path(path).read_text(encoding="utf-8"))
    assert [item["action"] for item in payload["decisions"]] == ["ACKNOWLEDGE", "DEFER"]
    window.rerun()
    assert gate.entered.wait(30)
    gate.release.set()
    _wait_until(app, lambda: _idle(window))
    payload = json.loads(session_path(path).read_text(encoding="utf-8"))
    assert [item["action"] for item in payload["decisions"]] == ["ACKNOWLEDGE", "DEFER"]
    assert window.queue.form.isEnabled() is True


def test_an_empty_ascii_section_is_refused_at_ingest(window, tmp_path: Path):
    body = (
        "~Version\nVERS. 2.0 : VERSION\nWRAP. NO : WRAP\n"
        "~Well\nSTRT.M 0.0 : START\nSTOP.M 1.0 : STOP\nSTEP.M 1.0 : STEP\nNULL. -999.25 : NULL\n"
        "~Curve\nDEPT.M : DEPTH\nGR.GAPI : GAMMA\n"
        "~ASCII\n"
    )
    window.open_path(_write(tmp_path, body))
    assert "past Ingest" in window.headline.text()
    assert _rail(window)[0].split("\n", 1)[0] == "0  Ingest: This file cannot proceed past Ingest"


def test_a_decreasing_depth_file_draws_no_tracks(window, tmp_path: Path):
    body = _las(
        strt="102.0",
        stop="100.0",
        step="-0.5",
        data="102.0 54.0 84.0\n101.5 53.0 83.0\n101.0 52.0 82.0\n",
    )
    window.open_path(_write(tmp_path, body))
    assert window._plots == []
    assert window.tracks_note.isHidden() is False
    assert window.tracks_note.text() == "No tracks: the depth axis did not pass."
    assert window.readout.text() == "Move the pointer over a track to read the nearest actual sample."
    assert window.depth_column.plot.getAxis("left").style["showValues"] is False
    assert window.depth_column.plot.getAxis("left").label.toPlainText().strip() == ""


def test_the_mapping_form_starts_empty_for_the_next_finding_and_the_next_well(window, tmp_path: Path):
    first = tmp_path / "one"
    second = tmp_path / "two"
    first.mkdir()
    second.mkdir()
    body = _las(
        curves="DEPT.M : DEPTH\nAPPLE.GAPI : FRUIT\nPEAR.GAPI : FRUIT\nDT.US/FT : SONIC\n",
        data="100.0 50.0 40.0 80.0\n100.5 51.0 41.0 81.0\n101.0 52.0 42.0 82.0\n",
        stop="101.0",
    )
    path = _write(first, body, "one.las")
    window.open_path(path)
    apple = _mnemonic_finding(window, "APPLE")
    assert window.queue.select_finding(apple.id)
    index = window.queue.action_box.findData(UserAction.MAP_EXPLICITLY)
    window.queue.action_box.setCurrentIndex(index)
    assert window.queue.family_box.currentText() == CHOOSE_FAMILY
    window.queue.record_button.click()
    assert window.queue.message.text() == "Choose a family before recording."
    assert not session_path(path).exists()
    window.queue.family_box.setCurrentText("GAMMA_RAY_TOTAL")
    window.queue.reason_edit.setText("behaves as gamma ray")
    window.queue.record_button.click()
    assert session_path(path).is_file()
    pear = _mnemonic_finding(window, "PEAR")
    assert window.queue.select_finding(pear.id)
    assert window.queue.family_box.currentText() == CHOOSE_FAMILY
    assert window.queue.role_box.currentText() == ""
    assert window.queue.label_edit.text() == ""
    assert window.queue.reason_edit.text() == ""
    other = _write(
        second,
        _las(curves="DEPT.M : DEPTH\nORANGE.GAPI : FRUIT\n", data="100.0 50.0\n101.0 51.0\n", stop="101.0"),
        "two.las",
    )
    window.open_path(other)
    orange = _mnemonic_finding(window, "ORANGE")
    assert window.queue.select_finding(orange.id)
    assert window.queue.family_box.currentText() == CHOOSE_FAMILY
    assert window.queue.label_edit.text() == ""
    assert window.queue.reason_edit.text() == ""


def _mnemonic_finding(window: MainWindow, mnemonic: str):
    found = [
        item
        for item in window.queue.findings_shown()
        if item.check == "mnemonic_unrecognised" and item.evidence.as_dict().get("mnemonic") == mnemonic
    ]
    assert len(found) == 1, mnemonic
    return found[0]


def test_evidence_names_curves_and_does_not_print_a_source_hash(window, tmp_path: Path):
    source = Path(__file__).resolve().parents[1] / "fixtures" / "159-19A_LFP.las"
    folder = tmp_path / "lfp"
    folder.mkdir()
    dest = folder / source.name
    shutil.copy(source, dest)
    window.open_path(dest)
    hex64 = re.compile(r"[0-9a-fA-F]{64}")
    prefix = None
    for finding in window.queue.findings_shown():
        assert window.queue.select_finding(finding.id)
        detail = window.queue.detail.toPlainText()
        assert hex64.search(detail) is None, finding.check
        if finding.check == "prefix_group":
            prefix = detail
            assert len(detail) < 5000
    assert prefix is not None
    assert "col " in prefix


def test_filling_a_reserved_region_does_not_move_the_tracks(window, app, tmp_path: Path):
    window.open_path(_write(tmp_path, _las()))
    window.resize(1500, 900)
    window.show()
    app.processEvents()
    before = window.tracks.geometry()
    for region in (window.export_review,):
        size = region.size()
        layout = region.layout()
        taken = layout.takeAt(0)
        assert taken is not None and taken.widget() is not None
        taken.widget().setParent(None)
        filler = QtWidgets.QWidget()
        filler.setFixedSize(size)
        layout.addWidget(filler)
        app.processEvents()
        assert window.tracks.geometry() == before


def test_finished_load_workers_are_released(app, async_window: MainWindow, tmp_path: Path):
    window = async_window
    path = _write(tmp_path, _las())
    for _ in range(3):
        window.open_path(path)
        _wait_until(app, lambda: _idle(window) and "No value has been altered" in window.headline.text())
    for _ in range(5):
        app.processEvents()
    assert len(window.findChildren(LoadWorker)) <= 1


def test_mapping_depth_records_the_role_code(window, tmp_path: Path):
    """A DEPTH mapping stores the role code, while the dropdown shows the words. D100."""

    body = _las(curves="DEPT.M : DEPTH\nAPPLE.GAPI : FRUIT\nDT.US/FT : SONIC\n")
    path = _write(tmp_path, body)
    window.open_path(path)
    _choose(window, "mnemonic_unrecognised", UserAction.MAP_EXPLICITLY)
    window.queue.family_box.setCurrentText("DEPTH")
    index = window.queue.role_box.findText("Geometric reference (TVD)")
    assert index >= 0
    window.queue.role_box.setCurrentIndex(index)
    window.queue.reason_edit.setText("treat the curve as TVD")
    window.queue.record_button.click()
    assert window.queue.message.text() == ""
    payload = json.loads(session_path(path).read_text(encoding="utf-8"))
    assert payload["decisions"][-1]["role"] == "GEOMETRIC_REFERENCE"
    assert payload["decisions"][-1]["family_id"] == "DEPTH"


def test_dispose_leaves_no_main_window(qapp, tmp_path: Path):
    """dispose deletes the window while the application is still running. P18c."""

    shell = MainWindow(app_data=tmp_path / "app", local_tables_directory=tmp_path / "tables", synchronous=True)
    dispose(shell)
    assert not any(isinstance(widget, MainWindow) for widget in QtWidgets.QApplication.topLevelWidgets())


def test_a_closed_window_is_still_a_top_level_widget(qapp, tmp_path: Path):
    """close() alone leaves the window. That is the condition the autouse check fails on. P18c."""

    shell = MainWindow(app_data=tmp_path / "app", local_tables_directory=tmp_path / "tables", synchronous=True)
    try:
        shell.close()
        assert shell in QtWidgets.QApplication.topLevelWidgets()
    finally:
        dispose(shell)


def test_only_loading_imports_the_engine_entry_points():
    root = Path(__file__).resolve().parents[2] / "polish_ui"
    banned = {
        "run_well",
        "apply_decision",
        "save_session",
        "choose_changed_file",
        "stamp_run",
        "freshness",
        "stale_stage_numbers",
        "impact_summary",
    }
    offenders: list[str] = []
    for path in sorted(root.rglob("*.py")):
        if path.name == "loading.py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                imported = [alias.name for alias in node.names]
            elif isinstance(node, ast.Import):
                imported = [alias.name for alias in node.names]
            else:
                continue
            for name in imported:
                if name in banned:
                    offenders.append(f"{path.name} imports {name}")
    assert offenders == []


def _display_codes() -> tuple[str, ...]:
    from polish.model.dataset import DepthDirection, DepthRegularity
    from polish.model.states import (
        BlockType,
        CurveRole,
        DependencyState,
        EvidenceTier,
        GapClass,
        GapFillOutcome,
        IssueDisposition,
        MethodOutcome,
        OutputInclusion,
        ProcessingEligibility,
        SampleStatus,
        StageStatus,
        UnitInterpretation,
        UserAction,
        ValidationOutcome,
    )

    enums = (
        CurveRole,
        EvidenceTier,
        ProcessingEligibility,
        UnitInterpretation,
        ValidationOutcome,
        SampleStatus,
        OutputInclusion,
        GapClass,
        GapFillOutcome,
        MethodOutcome,
        BlockType,
        IssueDisposition,
        DependencyState,
        StageStatus,
        UserAction,
        DepthDirection,
        DepthRegularity,
    )
    return tuple(member.value for enum in enums for member in enum)


def _contains_code(text: str, codes: tuple[str, ...]) -> str | None:
    for code in codes:
        if re.search(rf"\b{re.escape(code)}\b", text):
            return code
    return None


def _press(widget: QtWidgets.QWidget, token: str) -> None:
    from PySide6.QtTest import QTest

    no = QtCore.Qt.KeyboardModifier.NoModifier
    named = {
        "↓": QtCore.Qt.Key.Key_Down,
        "↑": QtCore.Qt.Key.Key_Up,
        "Enter": QtCore.Qt.Key.Key_Return,
        "Esc": QtCore.Qt.Key.Key_Escape,
        "F1": QtCore.Qt.Key.Key_F1,
        "+": QtCore.Qt.Key.Key_Plus,
        "−": QtCore.Qt.Key.Key_Minus,
        "?": QtCore.Qt.Key.Key_Question,
        "[": QtCore.Qt.Key.Key_BracketLeft,
        "]": QtCore.Qt.Key.Key_BracketRight,
        "Ctrl+O": QtCore.Qt.Key.Key_O,
        "Ctrl+R": QtCore.Qt.Key.Key_R,
        "Ctrl+E": QtCore.Qt.Key.Key_E,
    }
    modifiers = QtCore.Qt.KeyboardModifier.ControlModifier if token.startswith("Ctrl+") else no
    if token in named:
        key = named[token]
    elif len(token) == 1 and token.isalpha():
        key = getattr(QtCore.Qt.Key, f"Key_{token.upper()}")
    else:
        key = getattr(QtCore.Qt.Key, f"Key_{token}")
    QTest.keyClick(widget, key, modifiers)


def test_words_are_on_screen_and_codes_are_on_hover(window, tmp_path: Path):
    from polish_ui.theme import RAIL_WIDTH

    window.open_path(_write(tmp_path, _las()))
    codes = _display_codes()
    rail = _rail(window)
    for text in rail:
        assert _contains_code(text, codes) is None
    assert window.rail.minimumWidth() == RAIL_WIDTH
    assert window.rail.maximumWidth() == RAIL_WIDTH
    for row in range(5):
        assert "\n" in rail[row]
        assert window.rail.item(row).toolTip()
        assert _contains_code(window.rail.item(row).toolTip(), codes)
    depth = window.depth_summary.text()
    assert _contains_code(depth, codes) is None
    assert "COMPLETE" in window.depth_summary.toolTip()
    assert "ASCENDING" in window.depth_summary.toolTip()
    assert "REGULAR" in window.depth_summary.toolTip()
    for column in (5, 6, 7, 8):
        item = window.table.item(1, column)
        assert item is not None and item.text()
        assert _contains_code(item.text(), codes) is None
        assert item.toolTip()
        assert _contains_code(item.toolTip(), codes)
    window.show_readout(1, 100.3)
    assert _contains_code(window.readout.text(), codes) is None
    assert "MEASURED" in window.readout.toolTip()
    for index in range(window.queue.tree.topLevelItemCount()):
        group = window.queue.tree.topLevelItem(index)
        assert _contains_code(group.text(0), codes) is None
        assert _contains_code(group.toolTip(0), codes)
        child = group.child(0)
        prefix = child.text(0).split("]", 1)[0] + "]"
        assert _contains_code(prefix, codes) is None
        assert _contains_code(child.toolTip(0), codes)
    window.queue.select_finding(_finding(window, "vers_parsed_as_2").id)
    for index in range(window.queue.action_box.count()):
        assert _contains_code(window.queue.action_box.itemText(index), codes) is None
        tip = window.queue.action_box.itemData(index, QtCore.Qt.ItemDataRole.ToolTipRole)
        assert _contains_code(str(tip), codes)
    plain = window.queue.detail.toPlainText()
    for heading in ("WHAT IT MEANS", "WHAT YOU MAY DO", "WHAT HAPPENS NEXT"):
        assert heading in plain
        section = plain.split(heading, 1)[1]
        for later in ("WHAT IT MEANS", "WHAT YOU MAY DO", "WHAT HAPPENS NEXT"):
            if later != heading and later in section:
                section = section.split(later, 1)[0]
        assert _contains_code(section, codes) is None
    assert "INFORMATIONAL" in window.queue.detail.toolTip()
    assert "UNDISPOSITIONED" in window.queue.detail.toolTip()
    window.open_path(_write(tmp_path, _las(curves="DEPT.M : DEPTH\nAPPLE.GAPI : FRUIT\nDT.US/FT : SONIC\n"), "mapped.las"))
    _choose(window, "mnemonic_unrecognised", UserAction.MAP_EXPLICITLY)
    window.queue.family_box.setCurrentText("DEPTH")
    assert window.queue.role_box.count() > 1
    for index in range(window.queue.role_box.count()):
        assert _contains_code(window.queue.role_box.itemText(index), codes) is None
        tip = window.queue.role_box.itemData(index, QtCore.Qt.ItemDataRole.ToolTipRole)
        assert _contains_code(str(tip), codes)


def test_two_records_do_not_run_the_well_until_ctrl_r(window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls: list[Path] = []
    real = load_well

    def spy(path: Path, **kwargs: object):
        calls.append(path)
        return real(path, **kwargs)

    monkeypatch.setattr("polish_ui.window.load_well", spy)
    path = _write(tmp_path, _las())
    window.open_path(path)
    assert len(calls) == 1
    calls.clear()
    first = _finding(window, "vers_parsed_as_2")
    window.queue.select_finding(first.id)
    window._record(first, UserAction.ACKNOWLEDGE, {})
    second = window.queue.selected_finding()
    assert second is not None and second.id != first.id
    window._record(second, UserAction.ACKNOWLEDGE, {})
    assert calls == []
    assert window.queue.pending.text().startswith("2 decisions")
    window.queue.select_finding(first.id)
    assert window.queue.tree.currentItem().text(0).startswith("[Acknowledged]")
    window.queue.select_finding(second.id)
    assert window.queue.tree.currentItem().text(0).startswith("[Acknowledged]")
    window.show()
    window.activateWindow()
    window.queue.tree.setFocus()
    QtWidgets.QApplication.instance().processEvents()
    _press(window.queue.tree, "Ctrl+R")
    assert len(calls) == 1
    payload = json.loads(session_path(path).read_text(encoding="utf-8"))
    assert [item["action"] for item in payload["decisions"]] == ["ACKNOWLEDGE", "ACKNOWLEDGE"]
    shown = {item.id: item for item in window.queue.findings_shown()}
    assert first.id in shown and second.id in shown
    assert window.queue.pending.isHidden()


def test_every_binding_acts_or_explains(window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from polish_ui.keymap import BINDINGS

    opened: list[str] = []
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getOpenFileName",
        lambda *_args, **_kwargs: opened.append("open") or ("", ""),
    )
    path = _write(tmp_path, _las())
    window.open_path(path)
    window.show()
    window.activateWindow()
    window.queue.select_finding(_finding(window, "vers_parsed_as_2").id)
    window.queue.tree.setFocus()
    QtWidgets.QApplication.instance().processEvents()
    pressed: set[str] = set()

    def press(token: str) -> None:
        window.queue.tree.setFocus()
        _press(window.queue.tree, token)
        pressed.add(token)

    for token, fragment in (
        ("B", "No batch for this item."),
        ("O", "not built yet (P27)"),
        ("1", "is not offered"),
        ("X", "is not offered"),
        ("M", "is not offered"),
    ):
        press(token)
        assert fragment in window.statusBar().currentMessage()
    press("G")
    assert wording.GO_TO_WHOLE_FILE in window.statusBar().currentMessage()
    press("Enter")
    shown = window.queue.selected_finding()
    assert shown is not None
    assert shown.message in window.detail_record.visible_text()
    press("D")
    assert window.queue.action_box.currentData() is UserAction.DEFER
    assert QtWidgets.QApplication.focusWidget() is window.queue.reason_edit
    window.queue.reason_edit.setText("later")
    _press(window.queue.reason_edit, "Esc")
    assert not session_path(path).exists()
    assert window.queue.reason_edit.text() == ""
    press("J")
    press("K")
    press("Z")
    press("+")
    press("−")
    press("[")
    press("]")
    press("?")
    assert window._keymap_overlay.isVisible()
    assert not isinstance(window._keymap_overlay, QtWidgets.QDialog)
    press("F1")
    assert window._keymap_overlay.isHidden()
    press("Ctrl+O")
    assert opened == ["open"]
    before = len(json.loads(session_path(path).read_text(encoding="utf-8"))["decisions"]) if session_path(path).exists() else 0
    window.queue.select_finding(_finding(window, "vers_parsed_as_2").id)
    press("A")
    payload = json.loads(session_path(path).read_text(encoding="utf-8"))
    assert len(payload["decisions"]) == before + 1
    press("Ctrl+R")
    press("Ctrl+E")
    assert window.tabs.currentWidget() is window.export_panel
    covered = [item for item in BINDINGS if any(key in pressed or (key == "Esc" and "Esc" in pressed) for key in item.keys)]
    assert len(covered) == len(BINDINGS) - 1  # Esc is pressed in the form, not as a list token above
    assert any(item.acts_in == "action form" and "Esc" in item.keys for item in BINDINGS)


def test_a_letter_in_the_reason_box_records_nothing(window, tmp_path: Path):
    path = _write(tmp_path, _las())
    window.open_path(path)
    _choose(window, "vers_parsed_as_2", UserAction.DEFER)
    window.queue.reason_edit.setFocus()
    _press(window.queue.reason_edit, "A")
    assert window.queue.reason_edit.text().lower() == "a"
    assert not session_path(path).exists()


def test_enter_in_the_reason_box_records(window, tmp_path: Path):
    path = _write(tmp_path, _las())
    window.open_path(path)
    _choose(window, "vers_parsed_as_2", UserAction.DEFER)
    window.show()
    window.activateWindow()
    window.queue.reason_edit.setText("review later")
    window.queue.reason_edit.setFocus()
    QtWidgets.QApplication.instance().processEvents()
    _press(window.queue.reason_edit, "Enter")
    payload = json.loads(session_path(path).read_text(encoding="utf-8"))
    assert [item["action"] for item in payload["decisions"]] == ["DEFER"]


def test_the_help_overlay_lists_every_binding(window, tmp_path: Path):
    from polish_ui.keymap import BINDINGS

    window.open_path(_write(tmp_path, _las()))
    window.show()
    window.activateWindow()
    window.queue.tree.setFocus()
    QtWidgets.QApplication.instance().processEvents()
    _press(window.queue.tree, "?")
    overlay = window._keymap_overlay
    assert overlay.isVisible()
    assert not isinstance(overlay, QtWidgets.QDialog)
    text = overlay.body.toPlainText()
    for binding in BINDINGS:
        assert binding.keys[0] in text
        assert binding.action in text
        if binding.prompt is not None:
            assert f"Not built yet ({binding.prompt})" in text
    _press(window.queue.tree, "Esc")
    assert overlay.isHidden()


def _null_body() -> str:
    return _las(
        null_line="",
        curves="DEPT.M : DEPTH\nGR.GAPI : GAMMA\n",
        data="0.0 -999.25\n1.0 40.0\n",
        strt="0.0",
        stop="1.0",
        step="1.0",
    )


def _finding_rows(window: MainWindow) -> list[QtWidgets.QTreeWidgetItem]:
    rows: list[QtWidgets.QTreeWidgetItem] = []
    tree = window.queue.tree
    for index in range(tree.topLevelItemCount()):
        group = tree.topLevelItem(index)
        for row in range(group.childCount()):
            rows.append(group.child(row))
    return rows


def _row_finding(row: QtWidgets.QTreeWidgetItem):
    return row.data(0, QtCore.Qt.ItemDataRole.UserRole)[0]


def test_a_null_choice_marks_every_stage_until_rerun(window, app, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Recording the NULL choice marks Stages 0-4, and Re-run clears the marks. D102, UXC3."""

    path = _write(tmp_path, _null_body())
    window.open_path(path)
    bodies = []
    for number in range(5):
        text = window.rail.item(number).text()
        assert "\n" in text
        bodies.append(text.split("\n", 1)[1])
    calls: list[Path] = []
    real = load_well

    def spy(file_path: Path, **kwargs: object):
        calls.append(file_path)
        return real(file_path, **kwargs)

    monkeypatch.setattr("polish_ui.window.load_well", spy)
    _record_option(window, "null_undeclared", "-999.25", "the file uses -999.25")
    assert calls == []
    for number, body in enumerate(bodies):
        text = window.rail.item(number).text()
        head, _, rest = text.partition("\n")
        assert head.endswith("Out of date: an earlier input changed")
        assert rest == body
        assert window.rail.item(number).toolTip() == "STALE"
    stages = set()
    for row in _finding_rows(window):
        finding = _row_finding(row)
        assert finding.stage in range(5)
        assert row.text(0).startswith("(Out of date) ")
        assert row.font(0).italic()
        assert row.toolTip(0).split("\n", 1)[1].startswith("Out of date: ")
        stages.add(finding.stage)
    assert {0, 4} <= stages <= {0, 1, 2, 3, 4}
    lines = window.queue.pending.text().splitlines()
    assert lines == [
        "Stage 0 Ingest changed",
        "Depth Axis, Identification, Units and Validity are now out of date.",
        "No data has been altered. Export remains blocked until these items are rerun or re-dispositioned.",
    ]
    assert not window.queue.go_to_items_button.isHidden()
    codes = _display_codes()
    for number in range(5):
        assert _contains_code(window.rail.item(number).text(), codes) is None
    for row in _finding_rows(window):
        assert _contains_code(row.text(0), codes) is None
    assert _contains_code(window.queue.pending.text(), codes) is None
    window.show()
    window.activateWindow()
    window.queue.tree.setFocus()
    app.processEvents()
    _press(window.queue.tree, "Ctrl+R")
    app.processEvents()
    assert len(calls) == 1
    for number in range(5):
        assert "Out of date" not in window.rail.item(number).text().split("\n", 1)[0]
        assert window.rail.item(number).toolTip() != "STALE"
    for row in _finding_rows(window):
        assert not row.text(0).startswith("(Out of date) ")
        assert row.font(0).italic() is False
    assert window.queue.go_to_items_button.isHidden()
    assert window.queue.pending.isHidden()


def test_a_mapping_marks_identification_and_the_stages_after_it(window, tmp_path: Path):
    body = _las(curves="DEPT.M : DEPTH\nAPPLE.GAPI : FRUIT\nDT.US/FT : SONIC\n")
    window.open_path(_write(tmp_path, body))
    _choose(window, "mnemonic_unrecognised", UserAction.MAP_EXPLICITLY)
    window.queue.family_box.setCurrentText("GAMMA_RAY_TOTAL")
    window.queue.reason_edit.setText("behaves as gamma ray")
    window.queue.record_button.click()
    assert window.queue.message.text() == ""
    for number in (0, 1):
        assert "Out of date" not in window.rail.item(number).text().split("\n", 1)[0]
    for number in (2, 3, 4):
        head = window.rail.item(number).text().split("\n", 1)[0]
        assert head.endswith("Out of date: an earlier input changed")
        assert window.rail.item(number).toolTip() == "STALE"
    for row in _finding_rows(window):
        stage = _row_finding(row).stage
        marked = row.text(0).startswith("(Out of date) ")
        if stage in (2, 3, 4):
            assert marked
            assert row.font(0).italic()
        if stage in (0, 1):
            assert not marked
    lines = window.queue.pending.text().splitlines()
    assert lines[0] == "Stage 2 Identification changed"
    assert lines[1] == "Units and Validity are now out of date."


def test_an_acknowledgement_shows_the_pending_line_and_no_stale_mark(window, tmp_path: Path):
    path = _write(tmp_path, _las())
    window.open_path(path)
    _choose(window, "vers_parsed_as_2", UserAction.ACKNOWLEDGE)
    window.queue.record_button.click()
    _assert_not_stale(window)
    assert window.queue.pending.text() == (
        "1 decision recorded and saved since this run. "
        "Choices and mappings change the results only when you re-run."
    )


def test_an_all_wells_pass_default_is_not_marked_when_another_item_is_acknowledged(window, tmp_path: Path):
    from polish.decisions.apply import apply_decision
    from polish.decisions.session import save_session
    from polish.model.findings import DecisionActor, DecisionScope
    from polish.pipeline.run import run_well

    body = _las(curves="DEPT.M : DEPTH\nGR_MAIN.GAPI : GAMMA\nGR_REF.GAPI : GAMMA\n")
    rule_dir = tmp_path / "rule"
    rule_dir.mkdir()
    rule_path = _write(rule_dir, body, "rule.las")
    ran = run_well(rule_path, app_data=window._app_data, local_tables_directory=window._tables)
    question = next(item for item in ran.identification.findings if item.check == "pass_default")
    saved = apply_decision(
        ran.session_load.session,
        question,
        UserAction.CHOOSE_OPTION,
        reason="use the main pass on every well",
        chosen_option="main pass",
        scope=DecisionScope.LOCAL_RULE,
        app_data=window._app_data,
    )
    save_session(saved)
    window.open_path(_write(tmp_path, body, "second.las"))
    assert any(
        item.actor is DecisionActor.DEFAULT_APPLIED for item in window._result.run.session_load.session.decisions
    )
    _choose(window, "vers_parsed_as_2", UserAction.ACKNOWLEDGE)
    window.queue.record_button.click()
    _assert_not_stale(window)
    assert "recorded and saved since this run" in window.queue.pending.text()


def test_go_to_items_selects_the_first_marked_finding(window, tmp_path: Path):
    window.open_path(_write(tmp_path, _null_body()))
    _record_option(window, "null_undeclared", "-999.25", "the file uses -999.25")
    marked = [row for row in _finding_rows(window) if row.text(0).startswith("(Out of date) ")]
    assert marked
    window.queue.go_to_items_button.click()
    assert window.queue.tree.currentItem() is marked[0]


def test_keys_to_the_focused_widget_record_the_null_choice(window, app, tmp_path: Path):
    path = _write(tmp_path, _null_body())
    window.open_path(path)
    assert window.queue.select_finding(_finding(window, "null_undeclared").id)
    window.show()
    window.activateWindow()
    window.queue.tree.setFocus()
    app.processEvents()
    for token in ("1", "t", "e", "s", "t", "Enter"):
        target = QtWidgets.QApplication.focusWidget()
        assert target is not None
        _press(target, token)
        app.processEvents()
    payload = json.loads(session_path(path).read_text(encoding="utf-8"))
    decision = payload["decisions"][-1]
    assert decision["action"] == "CHOOSE_OPTION"
    assert decision["chosen_option"] == "-999.25"
    assert decision["reason"] == "test"
    for number in range(5):
        assert window.rail.item(number).text().split("\n", 1)[0].endswith("Out of date: an earlier input changed")


def _assert_not_stale(window: MainWindow) -> None:
    for number in range(5):
        assert "Out of date" not in window.rail.item(number).text().split("\n", 1)[0]
    for row in _finding_rows(window):
        assert not row.text(0).startswith("(Out of date) ")
        assert row.font(0).italic() is False
    assert window.queue.go_to_items_button.isHidden()
    assert not window.queue.pending.isHidden()
