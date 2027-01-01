"""Depth index in the window, and the export-review wording. D108, D100, UXC9, UXC10.

A curve that is not the index and has no family rule stays NOT_ELIGIBLE, with
its not_validated item: tests/stages/test_s04_validity.py
test_curve_with_no_family_rule_is_not_passed.

The written review still names files, not folders:
tests/provenance/test_review.py test_build_review_records_decisions_and_hides_folder_paths.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6 import QtWidgets

from polish.decisions.session import save_session
from polish.model.states import BlockType, CurveRole, ValidationOutcome
from polish.model.words import words
from polish.pipeline.run import run_well
from polish.provenance.describe import build_report
from polish.provenance.review import build_review, export_records
from polish.deps import stamp_run
from polish_ui import wording
from polish_ui.window import MainWindow
from tests.pipeline.test_run_well import _finding, _map, _roots, _well
from tests.pipeline.test_saved_well_reopens import _close_outstanding
from tests.ui.conftest import dispose
from tests.ui.test_p22 import _dispose_open
from tests.ui.test_shell import _las, _rail, _write

_INGEST_FAIL = (
    "~V\nVERS. 2.0 : CWLS\nWRAP. NO : WRAP\n"
    "~W\nSTRT.M 0.0 : START\nSTOP.M 1.0 : STOP\nSTEP.M 1.0 : STEP\nNULL. -999.25 : NULL\n"
    "~C\nDEPT.M : DEPTH\nGR.GAPI : GAMMA\n"
)


def test_the_depth_index_is_checked_by_depth_axis_and_export_is_permitted(qapp, tmp_path: Path):
    """DEPT is checked by Depth Axis. After the rest is acknowledged, export is permitted. D108, UXC10."""

    window = MainWindow(app_data=tmp_path / "app", local_tables_directory=tmp_path / "tables", synchronous=True)
    try:
        window.open_path(_write(tmp_path, _las()))
        run = window._result.run
        assert run is not None and run.validity is not None
        dept = run.validity.curves[0]
        assert dept.mnemonic == "DEPT"
        assert dept.outcome is ValidationOutcome.CHECKED_BY_DEPTH_AXIS
        assert not any(
            item.check in {"not_validated", "no_measured_samples"} and "DEPT" in item.message
            for item in run.validity.findings
        )
        gr = next(item for item in run.validity.curves if item.mnemonic == "GR")
        dt = next(item for item in run.validity.curves if item.mnemonic == "DT")
        assert gr.outcome is ValidationOutcome.PASSED
        assert dt.outcome is ValidationOutcome.PASSED
        checked = words(ValidationOutcome.CHECKED_BY_DEPTH_AXIS)
        assert checked in _rail(window)[4]
        assert window.table.item(0, 10).text() == checked
        window.select_sample(0, 100.0)
        assert checked in window.detail_record.visible_text()
        cards = [card.title for card in window.refusals.cards()]
        assert not any(title.endswith(": DEPT") or title == "DEPT" for title in cards)
        _dispose_open(window)
        window.rerun()
        window.tabs.setCurrentWidget(window.export_panel)
        assert window.export_panel.write_button.isEnabled() is True
        assert window.export_fact.text() == wording.EXPORT_PERMITTED
    finally:
        dispose(window)


def test_the_describe_report_of_an_ingest_failure_names_ingest(tmp_path: Path):
    """A file that fails at Ingest names Ingest, not Depth Axis. UXC2, D100."""

    path = tmp_path / "no-ascii.las"
    path.write_text(_INGEST_FAIL, encoding="utf-8", newline="\n")
    report = build_report(path, local_tables_directory=tmp_path / "no-local-tables")
    markdown = report.markdown()
    structural = [
        group for group in report.document["findings_by_block"] if group["block_type"] == "STRUCTURAL_DATA_FAILURE"
    ]
    assert structural
    assert "Ingest" in structural[0]["wording"]
    assert "Depth Axis" not in structural[0]["wording"]
    for item in report.document["refusals"]:
        assert "Ingest" in item["wording"]
        assert "Depth Axis" not in item["wording"]
    assert "This file cannot proceed past Ingest" in markdown
    assert "past Depth Axis" not in markdown


def test_the_export_review_of_an_ingest_failure_names_ingest(qapp, tmp_path: Path):
    """The Cannot be overridden row names Ingest. The tab does not say past Depth Axis. UXC2, UXC10."""

    window = MainWindow(app_data=tmp_path / "app", local_tables_directory=tmp_path / "tables", synchronous=True)
    try:
        path = tmp_path / "no-ascii.las"
        path.write_text(_INGEST_FAIL, encoding="utf-8", newline="\n")
        window.open_path(path)
        window.tabs.setCurrentWidget(window.export_panel)
        text = window.export_panel.visible_text()
        cannot = text.split(wording.HEADING_CANNOT, 1)[1]
        assert "This file cannot proceed past Ingest" in cannot
        assert "past Depth Axis" not in text
    finally:
        dispose(window)


def test_waiting_rows_name_the_kind_not_the_glossary_sentence(qapp, tmp_path: Path):
    """Waiting rows say (Notice) and (Question). D100, UXC10."""

    window = MainWindow(app_data=tmp_path / "app", local_tables_directory=tmp_path / "tables", synchronous=True)
    try:
        window.open_path(_write(tmp_path, _las(null_line="")))
        window.tabs.setCurrentWidget(window.export_panel)
        text = window.export_panel.visible_text()
        waiting = text.split(wording.HEADING_WAITING, 1)[1].split(wording.HEADING_DEFERRED, 1)[0]
        assert "(Notice)" in waiting
        assert "(Question)" in waiting
        assert words(BlockType.INFORMATIONAL) not in text
    finally:
        dispose(window)


def test_the_confirmation_names_the_folder(
    qapp, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """The confirmation names the folder. The report still names files only. D83, D107.

    The written Markdown and JSON do not contain the folder:
    tests/provenance/test_review.py test_build_review_records_decisions_and_hides_folder_paths.
    """

    window = MainWindow(app_data=tmp_path / "app", local_tables_directory=tmp_path / "tables", synchronous=True)
    try:
        path = _write(tmp_path, _las())
        window.open_path(path)
        _dispose_open(window)
        window.rerun()
        destination = tmp_path / "review" / "well.polish-review.md"
        destination.parent.mkdir()
        monkeypatch.setattr(
            QtWidgets.QFileDialog,
            "getSaveFileName",
            lambda *_args, **_kwargs: (str(destination), ""),
        )
        seen: dict[str, str] = {}

        def capture(names, replacing, folder):
            seen["folder"] = folder
            seen["text"] = wording.confirm_write(names, replacing, folder)
            return False

        monkeypatch.setattr(window, "_confirm_review_write", capture)
        window.export_panel.write_button.click()
        assert seen["folder"] == str(destination.parent.resolve())
        assert seen["folder"] in seen["text"]
        assert "These files will be written to" in seen["text"]
    finally:
        dispose(window)


def test_a_mapped_explicitly_line_names_the_family_and_the_role(tmp_path: Path):
    """A Mapped explicitly line names the family and the role in words. D100, D95."""

    path, tables, app = _well(tmp_path, [("APPLE", "GAPI"), ("DT", "US/FT")])
    first = run_well(path, local_tables_directory=tables, app_data=app)
    notice = _finding(first.identification, "mnemonic_unrecognised", "APPLE")
    mapped = _map(first.session_load.session, notice, "GAMMA_RAY_TOTAL")
    save_session(_close_outstanding(mapped))
    run = run_well(path, local_tables_directory=tables, app_data=app)
    records = export_records(stamp_run(run), run.session_load.session)
    report = build_review(run, run.session_load.session, records, local_tables_directory=tables)
    markdown = report.markdown()
    assert "Mapped explicitly" in markdown
    assert "GAMMA_RAY_TOTAL" in markdown
    assert words(CurveRole.MEASURED_LOG) in markdown
    mapped_rows = [
        finding
        for group in report.document["findings_by_block"]
        for finding in group["findings"]
        if finding["decision"] is not None and finding["decision"]["action"] == "MAP_EXPLICITLY"
    ]
    assert mapped_rows
    assert mapped_rows[0]["decision"]["family_id"] == "GAMMA_RAY_TOTAL"
    assert mapped_rows[0]["decision"]["role"] == "MEASURED_LOG"
