"""The review report's Not done by POLISH section matches the window tab. D106, D110."""

from __future__ import annotations

from pathlib import Path

from polish.provenance.review import build_review, export_records
from polish.deps import stamp_run
from polish_ui.window import MainWindow
from tests.ui.conftest import dispose
from tests.ui.test_shell import _write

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
