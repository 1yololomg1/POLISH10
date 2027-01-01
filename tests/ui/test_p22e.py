"""The review report's Not done by POLISH section matches the window tab. D106, D110.

A view wholly above or below the well: tests/ui/test_p22b.py
test_view_wholly_outside_the_well_disables_the_interval_box.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6 import QtCore, QtGui

from polish.deps import stamp_run
from polish.provenance.review import build_review, export_records
from polish_ui import wording
from polish_ui.window import MainWindow
from tests.ui.conftest import dispose
from tests.ui.test_p22b import _las_filled, _open, _set_view
from tests.ui.test_shell import _write


@pytest.fixture
def window(qapp, tmp_path: Path):
    shell = MainWindow(app_data=tmp_path / "app", local_tables_directory=tmp_path / "tables", synchronous=True)
    yield shell
    dispose(shell)


_INGEST_FAIL = (
    "~V\nVERS. 2.0 : CWLS\nWRAP. NO : WRAP\n"
    "~W\nSTRT.M 0.0 : START\nSTOP.M 1.0 : STOP\nSTEP.M 1.0 : STEP\nNULL. -999.25 : NULL\n"
    "~C\nDEPT.M : DEPTH\nGR.GAPI : GAMMA\n"
)


def _rows(markdown: str) -> list[str]:
    heading = "## Not done by POLISH"
    assert heading in markdown
    body = markdown.split(heading, 1)[1]
    nxt = body.find("\n## ")
    section = body if nxt < 0 else body[:nxt]
    return [line[2:] for line in section.splitlines() if line.startswith("- ")]


def _report(window: MainWindow):
    run = window._result.run
    assert run is not None
    records = export_records(stamp_run(run), run.session_load.session)
    return build_review(
        run,
        run.session_load.session,
        records,
        local_tables_directory=window._tables,
    )


def _mixed() -> str:
    rows = []
    for index in range(8):
        depth = 1000.0 + index * 0.5
        rows.append(f"{depth:.1f} {45.0 + index:.1f} 1.20 10.00 {120.0 + index:.1f}")
    return (
        "~VERSION INFORMATION\nVERS. 2.0 : CWLS\nWRAP. NO : WRAP\n~WELL INFORMATION\n"
        "STRT.M 1000.0 : START\nSTOP.M 1003.5 : STOP\nSTEP.M 0.5 : STEP\nNULL. -999.25 : NULL\n"
        "~CURVE INFORMATION\nDEPT.M : DEPTH\nGR.GAPI : GAMMA\nRM.OHMM : MUD\n"
        "APPLE.API : APPLE\nDTS.US/FT : SHEAR\n~A\n" + "\n".join(rows) + "\n"
    )


def _clean() -> str:
    rows = []
    for index in range(8):
        depth = 1000.0 + index * 0.5
        rows.append(f"{depth:.1f} {45.0 + index:.1f} {80.0 + index * 0.4:.1f}")
    return (
        "~VERSION INFORMATION\nVERS. 2.0 : CWLS\nWRAP. NO : WRAP\n~WELL INFORMATION\n"
        "STRT.M 1000.0 : START\nSTOP.M 1003.5 : STOP\nSTEP.M 0.5 : STEP\nNULL. -999.25 : NULL\n"
        "~CURVE INFORMATION\nDEPT.M : DEPTH\nGR.GAPI : GAMMA\nDT.US/FT : SONIC\n~A\n"
        + "\n".join(rows)
        + "\n"
    )


def _depth_refusal() -> str:
    return (
        "~VERSION INFORMATION\nVERS. 2.0 : CWLS\nWRAP. NO : WRAP\n~WELL INFORMATION\n"
        "STRT.M 1001.0 : START\nSTOP.M 1000.0 : STOP\nSTEP.M -0.5 : STEP\nNULL. -999.25 : NULL\n"
        "~CURVE INFORMATION\nDEPT.M : DEPTH\nGR.GAPI : GAMMA\n~A\n"
        "1001.0 45.0\n1000.5 46.0\n1000.0 47.0\n"
    )


def test_declined_section_row_count_matches_the_window_tab(qapp, tmp_path: Path):
    """The Not done by POLISH section has as many rows as the tab. D106, D110."""

    cases = (
        ("mixed.las", _mixed(), True),
        ("clean.las", _clean(), True),
        ("depth.las", _depth_refusal(), False),
        ("ingest.las", _INGEST_FAIL, False),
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
                assert markdown.splitlines()[0].endswith(f"{len(rows)} not done by POLISH")
            else:
                assert markdown.splitlines()[0].startswith("Refused:")
                assert "not done by POLISH" not in markdown.splitlines()[0]
        finally:
            dispose(window)


def _resistivity_well() -> str:
    rows = []
    for index in range(40):
        depth = 1000.0 + index * 0.5
        ild = 20.0 + index * (40.0 / 39.0)
        rows.append(f"{depth:.1f} {ild:.3f}")
    return (
        "~VERSION INFORMATION\nVERS. 2.0 : CWLS\nWRAP. NO : WRAP\n~WELL INFORMATION\n"
        "STRT.M 1000.0 : START\nSTOP.M 1019.5 : STOP\nSTEP.M 0.5 : STEP\nNULL. -999.25 : NULL\n"
        "~CURVE INFORMATION\nDEPT.M : DEPTH\nILD.OHMM : RESISTIVITY\n~A\n" + "\n".join(rows) + "\n"
    )


def _axis_labels(axis, qapp) -> list[tuple[QtCore.QRectF, str]]:
    image = QtGui.QImage(8, 8, QtGui.QImage.Format.Format_ARGB32)
    painter = QtGui.QPainter(image)
    try:
        specs = axis.generateDrawSpecs(painter)
    finally:
        painter.end()
    if specs is None:
        return []
    _axis_spec, _tick_specs, text_specs = specs
    return [(rect, text) for rect, _flags, text in text_specs]


def test_a_resistivity_track_prints_plain_log_numbers(window, tmp_path: Path, qapp):
    """A resistivity track from 20 to 60 shows 20, 40 and 60. Numbers stay 2 px inside. D105, D110."""

    window.resize(1500, 900)
    window.show()
    _open(window, tmp_path, _resistivity_well())
    qapp.processEvents()
    ild = None
    for plot, column in window._plots:
        if column is not None and window._result.run.ingest.dataset.curves[column].original_mnemonic == "ILD":
            ild = plot
            break
    assert ild is not None
    axis = ild.getAxis("bottom")
    labels = [text for _rect, text in _axis_labels(axis, qapp)]
    assert "20" in labels
    assert "40" in labels
    assert "60" in labels
    assert not any("10" in text and ("·" in text or "¹" in text) for text in labels)
    for plot, _column in window._plots:
        axis = plot.getAxis("bottom")
        width = float(axis.geometry().width())
        placed = _axis_labels(axis, qapp)
        for rect, _text in placed:
            assert rect.left() >= 2.0
            assert rect.right() <= width - 2.0
        for index, (left, _text) in enumerate(placed):
            for right, _other in placed[index + 1 :]:
                assert not left.intersects(right)
    window.hide()


@pytest.mark.parametrize("low, high", [(1019.5, 1030.0), (990.0, 1000.0)])
def test_a_view_that_meets_the_well_at_one_depth_turns_the_interval_box_off(
    window, tmp_path: Path, qapp, low: float, high: float
):
    """A view that meets the well at one depth leaves the interval box off, with no numbers. D109."""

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
