"""Go to a depth, open an item's record, and the refusals tab. D29, D86, D100, D106, UXC2, UXC5, UXC7.

Subject intervals come from real loads. A synthetic FindingRecord is used only
where no file raises that subject. Structural view-only is already
test_a_structural_refusal_is_a_result_in_the_rail_with_no_disposition_controls
in test_shell.py. Scenario 4's batch, count, exclusions and one record are
already test_the_strip_review_records_one_decision_and_refuses_it_while_out_of_date
in test_batch_review.py; the golden count and the modal check are added there.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6 import QtCore, QtTest, QtWidgets

from polish.decisions import session_path
from polish.decisions.session import open_session
from polish.deps import freshness, stamp_run
from polish.model.findings import Evidence, FindingRecord, finding_key
from polish.model.ids import CurveRef, DatasetId, FileHash, SampleRef
from polish.model.states import BlockType, DependencyState, IssueDisposition, UserAction, ValidationOutcome
from polish.model.words import words
from polish.pipeline.run import run_well
from polish.stages.s04_validity import assess
from polish_ui import wording
from polish_ui.record import finding_record_lines
from polish_ui.refusals import refusal_cards
from polish_ui.subject import classify_subject, subject_interval, subject_words
from polish_ui.window import MainWindow, _STAGE_COLUMNS
from tests.stages.test_s04_validity import _DENSITY_GROUPS, _density_body, _exact_shared, _las as _stage_las, _pipeline
from tests.ui.conftest import dispose
from tests.ui.test_shell import (
    _contains_code,
    _display_codes,
    _finding,
    _las,
    _press,
    _record_option,
    _row_finding,
    _write,
)

_HEADINGS = ("WHAT POLISH OBSERVED", "WHAT IT MEANS", "WHAT YOU MAY DO", "WHAT HAPPENS NEXT")
_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
_WHEN = datetime(2026, 12, 18, tzinfo=timezone.utc)


@pytest.fixture
def window(qapp, tmp_path: Path):
    shell = MainWindow(app_data=tmp_path / "app", local_tables_directory=tmp_path / "tables", synchronous=True)
    yield shell
    dispose(shell)


def _names(run: object) -> dict[int, str]:
    return {curve.ref.column_index: curve.original_mnemonic for curve in run.ingest.dataset.curves}


def _ran(directory: Path, body: str, name: str = "well.las"):
    directory.mkdir(parents=True, exist_ok=True)
    path = _write(directory, body, name)
    return run_well(path, app_data=directory / "app", local_tables_directory=directory / "tables")


def _finding_of(run: object, check: str):
    found = [item for item in run.findings if item.check == check]
    assert found, check
    return found[0]


def _synthetic(stage: int, check: str, block: BlockType, refs: tuple, message: str) -> FindingRecord:
    return FindingRecord(
        id=finding_key(stage, check, ()),
        stage=stage,
        check=check,
        identity=(),
        block_type=block,
        subject_refs=refs,
        evidence=Evidence(block.value, ()),
        message=message,
        created_at=_WHEN,
    )


def _depth_span(window: MainWindow) -> tuple[float, float]:
    low, high = window._plots[0][0].getViewBox().viewRange()[1]
    return (float(min(low, high)), float(max(low, high)))


def _bottom_up() -> str:
    return _las(
        strt="102.0",
        stop="100.0",
        step="-0.5",
        data="102.0 54.0 84.0\n101.5 53.0 83.0\n101.0 52.0 82.0\n",
    )


def test_subject_interval_follows_the_first_rule_that_applies(tmp_path: Path):
    """Rules a to e, and a curve with no measured samples. Depths come from the grid or the evidence."""

    grid_body = _stage_las([("RHOB", "KG/M3")], [["2650", "1000", "2600"]])
    suspicious_run = _ran(tmp_path / "suspicious", grid_body)
    suspicious = _finding_of(suspicious_run, "suspicious_samples")
    indexes = json.loads(suspicious.evidence.as_dict()["sample_indexes"])
    grid = suspicious_run.ingest.dataset.grid.values
    expected = (float(min(grid[index] for index in indexes)), float(max(grid[index] for index in indexes)))
    assert subject_interval(suspicious, suspicious_run) == expected
    names = _names(suspicious_run)
    words_c = subject_words(suspicious, suspicious_run, names)
    top, bottom = expected
    unit = suspicious_run.ingest.dataset.grid.unit
    mnemonic = names[suspicious.subject_refs[0].column_index]
    if top == bottom:
        assert words_c == f"{mnemonic}, {top:g} {unit}".rstrip()
    else:
        assert words_c == f"{mnemonic}, {top:g} to {bottom:g} {unit}".rstrip()

    absent = _ran(tmp_path / "absent", _stage_las([("GR", "GAPI")], [["-999.25", "-999.25"]]))
    bare = _finding_of(absent, "no_measured_samples")
    assert subject_interval(bare, absent) is None
    assert subject_words(bare, absent, _names(absent)) == f"GR, {wording.NO_MEASURED_SAMPLES}"

    fixture = _FIXTURES / "30_3-5 S.las"
    copied = tmp_path / "fixture" / fixture.name
    copied.parent.mkdir()
    shutil.copy(fixture, copied)
    validated = run_well(copied, app_data=tmp_path / "fixture-app", local_tables_directory=tmp_path / "fixture-tables")
    not_validated = next(
        item
        for item in validated.findings
        if item.check == "not_validated" and subject_interval(item, validated) is not None
    )
    column = next(ref.column_index for ref in not_validated.subject_refs)
    measured = validated.validity.curves[column].measured_interval
    assert measured is not None
    assert subject_interval(not_validated, validated) == (
        float(measured.depth_at_start),
        float(measured.depth_at_last),
    )
    mnemonic = _names(validated)[column]
    start, last = subject_interval(not_validated, validated)
    assert subject_words(not_validated, validated, _names(validated)) == (
        f"{mnemonic}, {start:g} to {last:g} {validated.ingest.dataset.grid.unit}"
    )

    ingested, depth, identified, units, _plain = _pipeline(tmp_path / "gap", _density_body())
    shared = assess(ingested, depth, identified, units, tool_groups=_DENSITY_GROUPS, shared=_exact_shared)
    gap_run = SimpleNamespace(ingest=ingested, validity=shared)
    gap = next(item for item in shared.findings if item.check == "tool_absence_gap")
    evidence = gap.evidence.as_dict()
    assert subject_interval(gap, gap_run) == (float(evidence["depth_at_start"]), float(evidence["depth_at_end"]))
    gap_top, gap_bottom = subject_interval(gap, gap_run)
    gap_names = _names(gap_run)
    gap_column = next(ref.column_index for ref in gap.subject_refs)
    assert subject_words(gap, gap_run, gap_names) == (
        f"{gap_names[gap_column]}, {gap_top:g} to {gap_bottom:g} {ingested.dataset.grid.unit}"
    )

    whole = _finding_of(suspicious_run, "vers_parsed_as_2")
    assert all(isinstance(ref, FileHash) for ref in whole.subject_refs)
    assert subject_interval(whole, suspicious_run) is None
    assert subject_words(whole, suspicious_run, names) == wording.WHOLE_FILE

    curve = suspicious_run.ingest.dataset.curves[1]
    samples = _synthetic(
        4,
        "sample_subject",
        BlockType.INFORMATIONAL,
        (SampleRef(curve.ref, 0), SampleRef(curve.ref, 2)),
        "Two samples on one curve.",
    )
    sample_grid = suspicious_run.ingest.dataset.grid.values
    sample_expected = (float(min(sample_grid[0], sample_grid[2])), float(max(sample_grid[0], sample_grid[2])))
    assert subject_interval(samples, suspicious_run) == sample_expected
    assert subject_words(samples, suspicious_run, names).startswith(f"{curve.original_mnemonic}, ")

    dataset_only = _synthetic(
        0,
        "dataset_subject",
        BlockType.INFORMATIONAL,
        (DatasetId.for_source(suspicious_run.ingest.source_file.file_hash),),
        "The dataset.",
    )
    none_subject = _synthetic(0, "no_subject", BlockType.INFORMATIONAL, (), "No subject.")
    assert subject_interval(dataset_only, suspicious_run) is None
    assert subject_interval(none_subject, suspicious_run) is None
    assert subject_words(dataset_only, suspicious_run, names) == wording.WHOLE_FILE
    assert subject_words(none_subject, suspicious_run, names) == wording.WHOLE_FILE


def test_selecting_goes_to_the_subject_and_g_explains_a_whole_file_item(window: MainWindow, tmp_path: Path):
    """Presentation only: the view moves, and no decision or session file is written. UXC5."""

    values = ["2650"] * 400
    values[50] = "1000"
    path = _write(tmp_path, _stage_las([("RHOB", "KG/M3")], [values]), "long.las")
    window.open_path(path)
    run = window._result.run
    session = run.session_load.session
    decisions = session.decisions
    assert not session_path(path).exists()
    suspicious = _finding(window, "suspicious_samples")
    indexes = json.loads(suspicious.evidence.as_dict()["sample_indexes"])
    grid = run.ingest.dataset.grid.values
    assert window.queue.select_finding(suspicious.id)
    low, high = _depth_span(window)
    for index in indexes:
        depth = float(grid[index])
        assert low <= depth <= high
    well = (float(grid.min()), float(grid.max()))
    assert (low, high) != pytest.approx(well)
    shown = _depth_span(window)
    whole = _finding(window, "vers_parsed_as_2")
    assert window.queue.select_finding(whole.id)
    assert _depth_span(window) == pytest.approx(shown)
    assert window.queue.select_finding(suspicious.id)
    window._plots[0][0].setYRange(well[0], well[1], padding=0)
    assert _depth_span(window) == pytest.approx(well)
    window.show()
    window.queue.tree.setFocus()
    QtWidgets.QApplication.processEvents()
    _press(window.queue.tree, "G")
    assert _depth_span(window) == pytest.approx(shown)
    assert window.queue.select_finding(whole.id)
    before = _depth_span(window)
    _press(window.queue.tree, "G")
    assert wording.GO_TO_WHOLE_FILE in window.statusBar().currentMessage()
    assert _depth_span(window) == pytest.approx(before)
    assert session.decisions is decisions
    assert not session_path(path).exists()


def test_enter_lists_both_decisions_oldest_first_and_keeps_codes_on_the_tips(window: MainWindow, tmp_path: Path):
    """A decision recorded immediately before Enter is in the record. D100, UXC5."""

    path = _write(tmp_path, _las())
    window.open_path(path)
    finding = _finding(window, "vers_parsed_as_2")
    window.queue.select_finding(finding.id)
    window._record(finding, UserAction.ACKNOWLEDGE, {})
    window.queue.select_finding(finding.id)
    window._record(finding, UserAction.DEFER, {"reason": "later"})
    window.queue.select_finding(finding.id)
    window.show()
    window.activateWindow()
    window.queue.tree.setFocus()
    QtWidgets.QApplication.processEvents()
    _press(window.queue.tree, "Enter")
    assert QtWidgets.QApplication.focusWidget() is window.queue.tree
    text = window.detail_record.visible_text()
    acknowledge = text.index(words(UserAction.ACKNOWLEDGE))
    replaced = text.index(wording.REPLACED_BY_LATER)
    deferred = text.index(words(UserAction.DEFER))
    assert acknowledge < replaced < deferred
    assert "later" in text
    codes = _display_codes()
    assert _contains_code(text, codes) is None
    tips = window.detail_record.tooltip_text()
    assert finding.check in tips
    assert finding.id in tips
    assert finding.block_type.value in tips
    assert UserAction.ACKNOWLEDGE.value in tips
    assert UserAction.DEFER.value in tips


def test_the_queue_can_be_worked_from_the_keyboard_without_the_mouse(window: MainWindow, qapp, tmp_path: Path):
    """Load, move, go to depth, open the record, record a reason, then close a form. D100, UXC5."""

    path = _write(tmp_path, _las())
    window.open_path(path)
    window.resize(1500, 900)
    window.show()
    window.activateWindow()
    window.queue.tree.setFocus()
    qapp.processEvents()
    _press(window.queue.tree, "J")
    _press(window.queue.tree, "K")
    _press(window.queue.tree, "G")
    _press(window.queue.tree, "Enter")
    finding = window.queue.selected_finding()
    assert finding is not None
    assert finding.message in window.detail_record.visible_text()
    _press(window.queue.tree, "D")
    assert qapp.focusWidget() is window.queue.reason_edit
    QtTest.QTest.keyClicks(window.queue.reason_edit, "review later")
    _press(window.queue.reason_edit, "Enter")
    payload = json.loads(session_path(path).read_text(encoding="utf-8"))
    assert [item["action"] for item in payload["decisions"]] == ["DEFER"]
    assert payload["decisions"][0]["reason"] == "review later"
    assert window.queue.form.isVisible()
    _press(window, "Esc")
    assert window.queue.form.isHidden()
    again = json.loads(session_path(path).read_text(encoding="utf-8"))
    assert again["decisions"] == payload["decisions"]


def test_every_block_type_uses_the_same_queue_anatomy(window: MainWindow, qapp, tmp_path: Path):
    """The four headings stay in order, in one pane. Scientific and export findings are view only.

    Structural view-only is test_shell.py
    test_a_structural_refusal_is_a_result_in_the_rail_with_no_disposition_controls.
    """

    informational = _finding_of(_ran(tmp_path / "info", _las()), "vers_parsed_as_2")
    ambiguous = _finding_of(_ran(tmp_path / "ambiguous", _las(null_line="")), "null_undeclared")
    ruled = _finding_of(
        _ran(tmp_path / "ruled", _las(curves="DEPT.M : DEPTH\nAPPLE.GAPI : FRUIT\nDT.US/FT : SONIC\n")),
        "mnemonic_unrecognised",
    )
    structural = _finding_of(_ran(tmp_path / "structural", _bottom_up()), "depth_bottom_up")
    scientific = _synthetic(
        5,
        "endpoint_non_positive",
        BlockType.SCIENTIFIC_PRECONDITION_FAILURE,
        (),
        "Logarithmic interpolation was not run.",
    )
    export = _synthetic(
        10,
        "export_conformance",
        BlockType.EXPORT_CONFORMANCE_FAILURE,
        (),
        "Export conformance has not been met.",
    )
    findings = (informational, ambiguous, ruled, structural, scientific, export)
    path = tmp_path / "queue.las"
    path.write_text("x\n", encoding="utf-8")
    window.resize(1500, 900)
    window.show()
    window.queue.set_items(findings, open_session(path, findings))
    qapp.processEvents()
    geometries = []
    for finding in findings:
        assert window.queue.select_finding(finding.id)
        qapp.processEvents()
        plain = window.queue.detail.toPlainText()
        positions = [plain.index(heading) for heading in _HEADINGS]
        assert positions == sorted(positions)
        geometries.append(window.queue.detail.geometry())
    assert len({(item.x(), item.y(), item.width(), item.height()) for item in geometries}) == 1
    for finding in (scientific, export):
        assert window.queue.select_finding(finding.id)
        assert wording.VIEW_ONLY in window.queue.detail.toPlainText()
        assert window.queue.form.isHidden()
        assert window.queue.offered_actions() == []


def test_a_synthetic_scientific_refusal_uses_the_card_shape(window: MainWindow, tmp_path: Path):
    """All five lines, the export effect, and codes only on the tooltip. D106, UXC7."""

    path = _write(tmp_path, _las())
    window.open_path(path)
    run = window._result.run
    curve = run.ingest.dataset.curves[1]
    grid = run.ingest.dataset.grid.values
    indexes = (0, len(grid) - 1)
    finding = _synthetic(
        5,
        "endpoint_non_positive",
        BlockType.SCIENTIFIC_PRECONDITION_FAILURE,
        tuple(SampleRef(curve.ref, index) for index in indexes),
        (
            "The left endpoint is 0.0 ohm·m. Logarithmic interpolation is undefined for "
            "non-positive values, so POLISH did not create values in this interval."
        ),
    )
    cards = refusal_cards((finding,), run)
    assert len(cards) == 1
    card = cards[0]
    assert card.export_effect == "Does not block export; recorded in refusals."
    assert card.result == wording.REFUSAL_RESULT_KEPT
    assert card.title == words(BlockType.SCIENTIFIC_PRECONDITION_FAILURE)
    unit = run.ingest.dataset.grid.unit
    for index in indexes:
        assert f"{float(grid[index]):g}" in card.interval
    assert unit in card.interval
    assert curve.original_mnemonic in card.interval
    window.refusals.set_cards(cards, {finding.id: finding})
    assert window.tabs.tabText(1) == f"{words(IssueDisposition.DECLINED_BY_POLISH)} (1)"
    detail = window.refusals.detail.text()
    assert detail == "\n".join(
        (
            card.title,
            f"{wording.REFUSAL_INTERVAL}: {card.interval}",
            f"{wording.REFUSAL_REASON}: {card.reason}",
            f"{wording.REFUSAL_RESULT_LABEL}: {card.result}",
            f"{wording.REFUSAL_EXPORT}: {card.export_effect}",
        )
    )
    codes = _display_codes()
    assert _contains_code(detail, codes) is None
    assert _contains_code(window.refusals.list.item(0).text(), codes) is None
    tip = window.refusals.detail.toolTip()
    assert finding.check in tip
    assert finding.block_type.value in tip
    assert finding.id in tip


def test_real_files_produce_structural_and_not_validated_cards_without_icons(window: MainWindow, tmp_path: Path):
    """A bottom-up file and a fixture curve that was not validated. D106, UXC7."""

    window.open_path(_write(tmp_path, _bottom_up(), "down.las"))
    structural = [card for card in window.refusals.cards() if card.result == wording.REFUSAL_RESULT_STRUCTURAL]
    assert structural
    assert structural[0].finding_id == _finding(window, "depth_bottom_up").id
    _assert_no_icons(window)
    fixture = _FIXTURES / "30_3-5 S.las"
    copied = tmp_path / fixture.name
    shutil.copy(fixture, copied)
    window.open_path(copied)
    validated = [
        card
        for card in window.refusals.cards()
        if card.title.startswith(f"{words(ValidationOutcome.NOT_ELIGIBLE)}:")
    ]
    assert validated
    _assert_no_icons(window)


def test_changing_a_blank_gamma_ray_unit_marks_what_freshness_reports(window: MainWindow, tmp_path: Path):
    """Scenario 3. The rail follows freshness. The export summary is P22. D102, UXC3."""

    body = _las(
        curves="DEPT.M : DEPTH\nGR. : GAMMA\n",
        data="0.0 40.0\n1.0 50.0\n",
        strt="0.0",
        stop="1.0",
        step="1.0",
    )
    path = _write(tmp_path, body, "blank-gr.las")
    window.open_path(path)
    gr_before = [
        card
        for card in window.refusals.cards()
        if card.title == f"{words(ValidationOutcome.NOT_ELIGIBLE)}: GR"
    ]
    run = window._result.run
    _record_option(window, "unit_unresolved", "GAPI", "the curve is in GAPI")
    records = freshness(stamp_run(run), window._saved)
    stale = set()
    current = set()
    for record in records:
        if not record.dependency_id.startswith("stage-"):
            continue
        number = int(record.dependency_id.removeprefix("stage-"))
        head = window.rail.item(number).text().split("\n", 1)[0]
        if record.state is DependencyState.STALE:
            assert head.endswith("Out of date: an earlier input changed")
            stale.add(number)
        else:
            assert "Out of date" not in head
            current.add(number)
    assert stale
    assert stale.isdisjoint(current)
    for row in _rows(window):
        finding = _row_finding(row)
        marked = row.text(0).startswith("(Out of date) ") and row.font(0).italic()
        assert marked is (finding.stage in stale)
    _assert_depth_view(window, stale)
    summary = window.queue.pending.text()
    assert summary
    assert not window.queue.go_to_items_button.isHidden()
    for number in stale:
        assert wording.STAGE_NAMES[number] in summary
    if gr_before:
        card = gr_before[0]
        item = _refusal_row(window, card.finding_id)
        assert item is not None
        assert item.text().startswith("(Out of date) ")
        assert item.font().italic()
    window.rerun()
    for number in range(window.rail.count()):
        assert "Out of date" not in window.rail.item(number).text().split("\n", 1)[0]
    for row in _rows(window):
        assert not row.text(0).startswith("(Out of date) ")
        assert row.font(0).italic() is False
    for index in range(window.refusals.list.count()):
        item = window.refusals.list.item(index)
        assert not item.text().startswith("(Out of date) ")
        assert item.font().italic() is False
    assert window.tracks_stale.isHidden()
    assert not window.depth_summary.text().startswith(wording.DEPTH_OUT_OF_DATE)
    assert window.queue.pending.isHidden()
    assert window.queue.go_to_items_button.isHidden()
    if gr_before:
        assert not any(card.title == gr_before[0].title for card in window.refusals.cards())
    assert words(IssueDisposition.DECLINED_BY_POLISH) in window.tabs.tabText(1)


def test_finding_record_lines_name_a_missing_decision_and_a_missing_session():
    """The two sentences the record uses when there is nothing to list. D100."""

    finding = _synthetic(0, "vers_parsed_as_2", BlockType.INFORMATIONAL, (), "VERS was parsed as 2.")
    none = finding_record_lines(finding, None, None, {})
    assert none[-1].text == wording.NO_SESSION_OPEN
    empty = finding_record_lines(finding, SimpleNamespace(decisions=(), held_ids=frozenset()), None, {})
    assert empty[-1].text == wording.NO_DECISION_FOR_ITEM


def test_a_long_record_keeps_every_line_and_scrolls(window: MainWindow, qapp, tmp_path: Path):
    """Word-wrapped lines keep heightForWidth, and a long record scrolls. UXC5.

    This is the RHOB suspicious-samples record from long.las. Sample records
    use the same pane.
    """

    values = ["2650"] * 400
    values[50] = "1000"
    path = _write(tmp_path, _stage_las([("RHOB", "KG/M3")], [values]), "long.las")
    window.resize(1500, 900)
    window.show()
    qapp.processEvents()
    window.open_path(path)
    window.queue.select_finding(_finding(window, "suspicious_samples").id)
    window.queue.tree.setFocus()
    qapp.processEvents()
    _press(window.queue.tree, "Enter")
    qapp.processEvents()
    labels = window.detail_record._labels
    assert labels
    previous_bottom = -1
    for label in labels:
        rect = label.geometry()
        assert rect.height() >= label.heightForWidth(rect.width())
        assert rect.y() >= previous_bottom
        previous_bottom = rect.y() + rect.height()
    assert window.detail_record.verticalScrollBar().maximum() > 0


def test_a_structural_card_names_the_whole_file(window: MainWindow, qapp, tmp_path: Path):
    """The refusal stops the file, so the card does not say there are no samples. D106, UXC5."""

    window.resize(1500, 900)
    window.show()
    qapp.processEvents()
    window.open_path(_write(tmp_path, _bottom_up(), "down.las"))
    finding = _finding(window, "depth_bottom_up")
    card = next(item for item in window.refusals.cards() if item.finding_id == finding.id)
    assert card.interval == wording.WHOLE_FILE
    window.queue.select_finding(finding.id)
    window.queue.tree.setFocus()
    qapp.processEvents()
    _press(window.queue.tree, "Enter")
    qapp.processEvents()
    about = [line for line in window.detail_record.visible_text().splitlines() if line.startswith("About:")]
    assert about
    assert wording.NO_MEASURED_SAMPLES not in about[0]


def test_g_says_the_interval_is_unknown_when_validity_did_not_run(window: MainWindow, qapp, tmp_path: Path):
    """Stage 2 and Stage 3 do not stop once depth has completed, so this case is synthetic.

    ``identify`` raises unless Stage 1 completed, and then returns complete.
    ``interpret`` raises unless Stage 2 completed, and then returns complete.
    ``run_well`` runs Stage 4 when units are complete. No real file stops at
    Stage 2 or 3 with tracks drawn. This test opens a real file, clears
    validity on that run, and asks G about a synthetic curve finding.
    """

    window.resize(1500, 900)
    window.show()
    qapp.processEvents()
    window.open_path(_write(tmp_path, _las()))
    qapp.processEvents()
    assert window._plots
    result = window._result
    assert result.run.validity is not None
    window._result = replace(result, run=replace(result.run, validity=None))
    curve = result.run.ingest.dataset.curves[1]
    finding = FindingRecord(
        id=finding_key(2, "mnemonic_unrecognised", (("mnemonic", curve.original_mnemonic),)),
        stage=2,
        check="mnemonic_unrecognised",
        identity=(("mnemonic", curve.original_mnemonic),),
        block_type=BlockType.RULE_DEPENDENT_WARNING,
        subject_refs=(curve.ref,),
        evidence=Evidence(BlockType.RULE_DEPENDENT_WARNING.value, (("mnemonic", curve.original_mnemonic),)),
        message=f"{curve.original_mnemonic} was not recognised.",
        created_at=_WHEN,
    )
    assert isinstance(curve.ref, CurveRef)
    assert classify_subject(finding, window._result.run).kind == "not_run"
    window.queue.set_items((finding,), result.run.session_load.session, result.run.ingest.dataset.curves)
    assert window.queue.select_finding(finding.id)
    before = _depth_span(window)
    window.queue.tree.setFocus()
    qapp.processEvents()
    _press(window.queue.tree, "G")
    assert window.statusBar().currentMessage() == wording.GO_TO_NO_INTERVAL
    assert _depth_span(window) == pytest.approx(before)


def test_one_sample_is_written_as_one_depth(tmp_path: Path):
    """Top and bottom are the same depth, so the sentence does not repeat it. UXC5, D100."""

    run = _ran(tmp_path, _stage_las([("RHOB", "KG/M3")], [["2650", "1000", "2600"]]))
    curve = run.ingest.dataset.curves[1]
    one = _synthetic(
        4,
        "sample_subject",
        BlockType.INFORMATIONAL,
        (SampleRef(curve.ref, 0),),
        "One sample.",
    )
    depth = float(run.ingest.dataset.grid.values[0])
    unit = run.ingest.dataset.grid.unit
    assert subject_words(one, run, _names(run)) == f"{curve.original_mnemonic}, {depth:g} {unit}".rstrip()


def test_six_options_and_the_mapping_rows_fit_in_the_form(window: MainWindow, qapp, tmp_path: Path):
    """The form is tall enough for six radios and for Family, Role and Label. UXC2.

    The detail pane staying put is test_every_block_type_uses_the_same_queue_anatomy.
    """

    window.resize(1500, 900)
    window.show()
    qapp.processEvents()
    labels = [f"U{number}" for number in range(6)]
    choose = FindingRecord(
        id=finding_key(0, "null_undeclared", ()),
        stage=0,
        check="null_undeclared",
        identity=(),
        block_type=BlockType.AMBIGUOUS_INTERPRETATION,
        subject_refs=(),
        evidence=Evidence(BlockType.AMBIGUOUS_INTERPRETATION.value, (("options", json.dumps(labels)),)),
        message="NULL is not declared.",
        created_at=_WHEN,
    )
    path = tmp_path / "six.las"
    path.write_text("x\n", encoding="utf-8")
    window.queue.set_items((choose,), open_session(path, (choose,)))
    assert window.queue.select_finding(choose.id)
    qapp.processEvents()
    assert window.queue.option_labels() == labels
    assert window.queue.option_box.isHidden()
    _assert_form_fits(window)
    mapped = FindingRecord(
        id=finding_key(2, "mnemonic_unrecognised", (("mnemonic", "APPLE"),)),
        stage=2,
        check="mnemonic_unrecognised",
        identity=(("mnemonic", "APPLE"),),
        block_type=BlockType.RULE_DEPENDENT_WARNING,
        subject_refs=(),
        evidence=Evidence(BlockType.RULE_DEPENDENT_WARNING.value, (("mnemonic", "APPLE"),)),
        message="APPLE was not recognised.",
        created_at=_WHEN,
    )
    window.queue.set_items((mapped,), open_session(path, (mapped,)))
    assert window.queue.select_finding(mapped.id)
    assert window.queue.select_action(UserAction.MAP_EXPLICITLY)
    shown_role = False
    for index in range(window.queue.family_box.count()):
        window.queue.family_box.setCurrentIndex(index)
        qapp.processEvents()
        if window.queue.role_box.isVisible() and window.queue.role_box.count() > 1 and window.queue.label_edit.isVisible():
            shown_role = True
            break
    assert shown_role
    assert window.queue.family_box.isVisible()
    qapp.processEvents()
    _assert_form_fits(window)


def test_not_validated_curves_share_a_card_per_reason(window: MainWindow, tmp_path: Path):
    """159-19A_LFP groups curves that were not validated. D106, UXC7."""

    source = _FIXTURES / "159-19A_LFP.las"
    copied = tmp_path / source.name
    shutil.copy(source, copied)
    window.open_path(copied)
    run = window._result.run
    findings = [item for item in run.findings if item.check == "not_validated"]
    assert findings
    pairs = {
        (item.evidence.as_dict()["reason"], item.evidence.as_dict()["eligibility_evidence"]) for item in findings
    }
    cards = [card for card in window.refusals.cards() if card.tip.startswith("not_validated ")]
    assert len(cards) == len(pairs)
    seen: list[str] = []
    by_id = {item.id: item for item in findings}
    for card in cards:
        ids = card.tip.split()[2:]
        assert ids
        seen.extend(ids)
        kind = card.tip.split()[1]
        assert kind == findings[0].block_type.value
        if len(ids) == 1:
            finding = by_id[ids[0]]
            mnemonic = finding.evidence.as_dict()["mnemonic"]
            assert card.title == f"{words(ValidationOutcome.NOT_ELIGIBLE)}: {mnemonic}"
            assert card.reason == finding.message
            assert card.finding_id == finding.id
        else:
            assert card.finding_id == ""
            assert card.title == wording.NOT_VALIDATED_COUNT.format(n=len(ids))
            reason, evidence = by_id[ids[0]].evidence.as_dict()["reason"], by_id[ids[0]].evidence.as_dict()[
                "eligibility_evidence"
            ]
            assert card.reason == wording.NOT_VALIDATED_GROUP_REASON.format(
                reason=reason[0].upper() + reason[1:],
                evidence=evidence,
            )
        assert card.result == wording.REFUSAL_RESULT_KEPT
    assert sorted(seen) == sorted(item.id for item in findings)
    assert len(seen) == len(set(seen))
    structural_findings = [
        item for item in run.findings if item.block_type is BlockType.STRUCTURAL_DATA_FAILURE
    ]
    structural_cards = [card for card in window.refusals.cards() if card.result == wording.REFUSAL_RESULT_STRUCTURAL]
    assert len(structural_cards) == len(structural_findings)
    assert window.refusals.count() == window.refusals.list.count()
    assert window.tabs.tabText(1).endswith(f"({window.refusals.count()})")


def test_a_grouped_refusal_stays_and_one_curve_goes_to_its_depth(window: MainWindow, qapp, tmp_path: Path):
    """One curve goes to its depth. Several curves leave the view where it is. D106, UXC5."""

    window.resize(1500, 900)
    window.show()
    qapp.processEvents()
    window.open_path(_write(tmp_path, _las()))
    qapp.processEvents()
    run = window._result.run
    measured = [
        curve
        for curve in run.ingest.dataset.curves
        if run.validity.curves[curve.ref.column_index].measured_interval is not None
    ]
    assert len(measured) >= 2
    reason = "no family"
    evidence = "A CITED, OBSERVED, or USER_DEFINED identification that assigns a shipped family."

    def make(curve: object, text: str) -> FindingRecord:
        identity = (("column", str(curve.ref.column_index)), ("mnemonic", curve.original_mnemonic))
        return FindingRecord(
            id=finding_key(4, "not_validated", identity),
            stage=4,
            check="not_validated",
            identity=identity,
            block_type=BlockType.INFORMATIONAL,
            subject_refs=(curve.ref,),
            evidence=Evidence(
                BlockType.INFORMATIONAL.value,
                (("mnemonic", curve.original_mnemonic), ("reason", reason), ("eligibility_evidence", evidence)),
            ),
            message=text,
            created_at=_WHEN,
        )

    pair = (make(measured[0], "First curve was not validated."), make(measured[1], "Second curve was not validated."))
    grouped = refusal_cards(pair, run)
    assert len(grouped) == 1
    assert grouped[0].finding_id == ""
    assert grouped[0].title == wording.NOT_VALIDATED_COUNT.format(n=2)
    window.refusals.set_cards(grouped, {item.id: item for item in pair}, announce=False)
    window._plots[0][0].setYRange(0, 1, padding=0)
    qapp.processEvents()
    before = _depth_span(window)
    window.refusals.list.setCurrentRow(0)
    qapp.processEvents()
    assert _depth_span(window) == pytest.approx(before)
    alone = refusal_cards((pair[0],), run)
    assert alone[0].finding_id == pair[0].id
    window.refusals.set_cards(alone, {pair[0].id: pair[0]}, announce=False)
    window._plots[0][0].setYRange(0, 1, padding=0)
    qapp.processEvents()
    parked = _depth_span(window)
    window.refusals.list.setCurrentRow(0)
    qapp.processEvents()
    assert _depth_span(window) != pytest.approx(parked)


def test_the_refusal_card_text_is_top_aligned(window: MainWindow, qapp, tmp_path: Path):
    """The card lines sit at the top left, and a long card scrolls. UXC7."""

    window.resize(1500, 900)
    window.show()
    qapp.processEvents()
    window.open_path(_write(tmp_path, _bottom_up(), "down.las"))
    qapp.processEvents()
    window.tabs.setCurrentIndex(1)
    qapp.processEvents()
    alignment = window.refusals.detail.alignment()
    assert alignment & QtCore.Qt.AlignmentFlag.AlignTop
    assert alignment & QtCore.Qt.AlignmentFlag.AlignLeft
    scroll_alignment = window.refusals.detail_scroll.alignment()
    assert scroll_alignment & QtCore.Qt.AlignmentFlag.AlignTop
    assert scroll_alignment & QtCore.Qt.AlignmentFlag.AlignLeft
    origin = window.refusals.detail.mapTo(window.refusals.detail_scroll.viewport(), QtCore.QPoint(0, 0))
    assert origin.y() <= 1
    assert origin.x() <= 1
    run = window._result.run
    long_finding = _synthetic(
        5,
        "endpoint_non_positive",
        BlockType.SCIENTIFIC_PRECONDITION_FAILURE,
        (),
        "Logarithmic interpolation was not run. " * 40,
    )
    cards = refusal_cards((long_finding,), run)
    window.refusals.set_cards(cards, {long_finding.id: long_finding})
    qapp.processEvents()
    assert window.refusals.detail_scroll.verticalScrollBar().maximum() > 0
    origin = window.refusals.detail.mapTo(window.refusals.detail_scroll.viewport(), QtCore.QPoint(0, 0))
    assert origin.y() <= 1


def _assert_form_fits(window: MainWindow) -> None:
    """Every visible control is inside the form, at its minimum height, and clear of the others."""

    form = window.queue.form
    controls = [
        window.queue.action_box,
        *window.queue._option_group.buttons(),
        window.queue.option_box,
        window.queue.family_box,
        window.queue.role_box,
        window.queue.label_edit,
        window.queue.reason_edit,
        window.queue.record_button,
    ]
    visible = [widget for widget in controls if widget.isVisible()]
    assert window.queue.record_button in visible
    rects = []
    for widget in visible:
        top = widget.mapTo(form, QtCore.QPoint(0, 0))
        assert top.x() >= 0
        assert top.y() >= 0
        assert top.x() + widget.width() <= form.width()
        assert top.y() + widget.height() <= form.height()
        assert widget.height() >= widget.minimumSizeHint().height()
        rects.append(QtCore.QRect(top.x(), top.y(), widget.width(), widget.height()))
    for index, left in enumerate(rects):
        for right in rects[index + 1 :]:
            assert not left.intersects(right)


def _rows(window: MainWindow):
    rows = []
    tree = window.queue.tree
    for index in range(tree.topLevelItemCount()):
        group = tree.topLevelItem(index)
        for row in range(group.childCount()):
            rows.append(group.child(row))
    return rows


def _refusal_row(window: MainWindow, finding_id: str):
    for index in range(window.refusals.list.count()):
        item = window.refusals.list.item(index)
        if item.data(QtCore.Qt.ItemDataRole.UserRole) == finding_id:
            return item
    return None


def _assert_no_icons(window: MainWindow) -> None:
    for index in range(window.refusals.list.count()):
        assert window.refusals.list.item(index).icon().isNull()


def _assert_depth_view(window: MainWindow, stale: set[int]) -> None:
    headers = [window.table.horizontalHeaderItem(index).text() for index in range(window.table.columnCount())]
    for stage, columns in _STAGE_COLUMNS.items():
        for column in columns:
            if stage in stale:
                assert headers[column].endswith(wording.HEADER_OUT_OF_DATE)
            else:
                assert wording.HEADER_OUT_OF_DATE not in headers[column]
    if 1 in stale:
        assert window.depth_summary.text().startswith(wording.DEPTH_OUT_OF_DATE)
        assert window.depth_summary.font().italic()
    else:
        assert not window.depth_summary.text().startswith(wording.DEPTH_OUT_OF_DATE)
    if 0 in stale:
        assert not window.tracks_stale.isHidden()
    else:
        assert window.tracks_stale.isHidden()
