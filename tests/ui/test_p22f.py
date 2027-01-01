"""Narrow log-track numbers, and Not done by POLISH row wording. D105, D106, D110.

A resistivity track from 20 to 60: tests/ui/test_p22e.py
test_a_resistivity_track_prints_plain_log_numbers.
The Not done by POLISH row count: tests/ui/test_p22e.py
test_declined_section_row_count_matches_the_window_tab.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6 import QtCore

from polish_ui.window import MainWindow
from tests.ui.conftest import dispose
from tests.ui.test_p22b import _open
from tests.ui.test_p22e import _axis_labels, _depth_refusal, _mixed, _report, _rows
from tests.ui.test_shell import _write


@pytest.fixture
def window(qapp, tmp_path: Path):
    shell = MainWindow(app_data=tmp_path / "app", local_tables_directory=tmp_path / "tables", synchronous=True)
    yield shell
    dispose(shell)


def _resistivity_span(low: float, high: float) -> str:
    rows = []
    for index in range(40):
        depth = 1000.0 + index * 0.5
        value = low + index * ((high - low) / 39.0)
        rows.append(f"{depth:.1f} {value:.6f}")
    return (
        "~VERSION INFORMATION\nVERS. 2.0 : CWLS\nWRAP. NO : WRAP\n~WELL INFORMATION\n"
        "STRT.M 1000.0 : START\nSTOP.M 1019.5 : STOP\nSTEP.M 0.5 : STEP\nNULL. -999.25 : NULL\n"
        "~CURVE INFORMATION\nDEPT.M : DEPTH\nILD.OHMM : RESISTIVITY\n~A\n" + "\n".join(rows) + "\n"
    )


def _stop_refusal() -> str:
    return (
        "~VERSION INFORMATION\nVERS. 2.0 : CWLS\nWRAP. NO : WRAP\n~WELL INFORMATION\n"
        "STRT.M 1000.0 : START\nSTOP.M 180.0 : STOP\nSTEP.M 0.5 : STEP\nNULL. -999.25 : NULL\n"
        "~CURVE INFORMATION\nDEPT.M : DEPTH\nGR.GAPI : GAMMA\n~A\n"
        "1000.0 45.0\n1000.5 46.0\n1001.0 47.0\n"
    )


def _ild_plot(window: MainWindow):
    for plot, column in window._plots:
        if column is not None and window._result.run.ingest.dataset.curves[column].original_mnemonic == "ILD":
            return plot
    raise AssertionError("The resistivity track was not drawn.")


def _shown_numbers(window: MainWindow, tmp_path: Path, qapp, low: float, high: float) -> list[tuple[QtCore.QRectF, str]]:
    window.resize(1800, 900)
    window.show()
    _open(window, tmp_path, _resistivity_span(low, high))
    qapp.processEvents()
    plot = _ild_plot(window)
    axis = plot.getAxis("bottom")
    return _axis_labels(axis, qapp)


@pytest.mark.parametrize(
    "low, high",
    [(12.0, 18.0), (11.0, 13.0), (1.2, 1.8), (10.0, 10.5), (1100.0, 1400.0)],
)
def test_a_narrow_resistivity_track_shows_two_numbers_inside_its_range(
    window, tmp_path: Path, qapp, low: float, high: float
):
    """A narrow log track shows at least two different numbers inside its range. D105, D110."""

    placed = _shown_numbers(window, tmp_path, qapp, low, high)
    labels = [text for _rect, text in placed]
    numbers = [float(text) for text in labels]
    assert len(set(labels)) >= 2
    for value in numbers:
        assert low <= value <= high
    for index, (left, _text) in enumerate(placed):
        for right, _other in placed[index + 1 :]:
            assert not left.intersects(right)
    window.hide()


@pytest.mark.parametrize(
    "low, high, expected",
    [
        (20.0, 60.0, ["20", "40", "60"]),
        (2.0, 200.0, ["10", "100"]),
        (0.2, 2000.0, ["1", "100"]),
    ],
)
def test_a_wide_resistivity_track_keeps_the_p22e_numbers(
    window, tmp_path: Path, qapp, low: float, high: float, expected: list[str]
):
    """Tracks that already showed two or three numbers keep those numbers. D105, D110."""

    placed = _shown_numbers(window, tmp_path, qapp, low, high)
    labels = [text for _rect, text in placed]
    assert labels == expected
    window.hide()


def test_declined_rows_name_what_was_not_done(qapp, tmp_path: Path):
    """Curve, refusal and the row count match the tab. D106, D110."""

    cases = (
        ("mixed.las", _mixed(), True),
        ("stop.las", _stop_refusal(), False),
        ("depth.las", _depth_refusal(), False),
    )
    for name, body, numbered in cases:
        folder = tmp_path / name
        folder.mkdir()
        window = MainWindow(
            app_data=folder / "app",
            local_tables_directory=folder / "tables",
            synchronous=True,
        )
        try:
            window.open_path(_write(folder, body, name))
            report = _report(window)
            markdown = report.markdown()
            rows = _rows(markdown)
            assert len(rows) == window.refusals.count()
            if numbered:
                assert (
                    "Not automatically validated: RM, APPLE. Low tier. "
                    "Evidence that would make them eligible: An evidence tier of CITED, OBSERVED, or USER_DEFINED."
                ) in rows
                assert (
                    "Not automatically validated: DTS. No family rule. "
                    "Evidence that would make them eligible: "
                    "A versioned family rule for this family and unit in the rule library."
                ) in rows
            elif name == "stop.las":
                assert rows == [
                    "This file cannot proceed past Depth Axis: "
                    "STOP 180.0 differs from the data 1001.0 by -821.0, which is beyond one step."
                ]
            else:
                assert rows[0].startswith("This file cannot proceed past Depth Axis: ")
                assert "depth decreases from 1001.0 to 1000.0" in rows[0]
        finally:
            dispose(window)
