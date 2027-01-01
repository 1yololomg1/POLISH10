"""Batch review, the depth-view marks, and focus after a record. D103, UXC4, UXC3.

159-19A is copied into the test folder, as the evidence test does. Counts come
from the review and the finding, not from a typed-in total.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from PySide6 import QtWidgets

from polish.decisions.session import session_path
from polish.model.states import UserAction
from polish_ui.loading import load_well
from polish_ui.window import MainWindow
from tests.ui.conftest import dispose
from tests.ui.test_shell import _contains_code, _display_codes, _finding, _null_body, _press, _write

_FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "159-19A_LFP.las"


@pytest.fixture
def window(qapp, tmp_path: Path):
    shell = MainWindow(app_data=tmp_path / "app", local_tables_directory=tmp_path / "tables", synchronous=True)
    yield shell
    dispose(shell)


def _copy_lfp(tmp_path: Path) -> Path:
    dest = tmp_path / _FIXTURE.name
    shutil.copy(_FIXTURE, dest)
    return dest


def _family_boxes(review):
    return [pair for pair in review.member_checks() if "stays not identified" not in pair[1].text()]


def _plain_boxes(review):
    return [pair for pair in review.member_checks() if "stays not identified" in pair[1].text()]


def _not_affected_lines(review) -> list[str]:
    widget = review.not_affected
    return [widget.item(row).text() for row in range(widget.count())]


def test_the_strip_review_records_one_decision_and_refuses_it_while_out_of_date(
    window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    facts = json.loads((Path(__file__).resolve().parents[1] / "golden" / "159-19A_LFP.facts.json").read_text(encoding="utf-8"))
    lfp_count = sum(1 for curve in facts["curves"] if str(curve["mnemonic"]).startswith("LFP_"))
    path = _copy_lfp(tmp_path)
    window.open_path(path)
    assert QtWidgets.QApplication.activeModalWidget() is None
    assert window.queue.select_finding(_finding(window, "prefix_group").id)
    detail = window.queue.detail.toPlainText()
    assert "Strip LFP_ from these curves: batch review (B)" in detail
    assert "Choose through the batch review (B)." in detail
    assert window.queue.action_box.findData(UserAction.CHOOSE_OPTION) < 0
    window.show()
    QtWidgets.QApplication.instance().processEvents()
    assert window.queue.batch_button.isVisible()
    assert window.queue.batch_button.text() == "Batch review (B)"
    codes = _display_codes()
    window.queue.tree.setFocus()
    QtWidgets.QApplication.instance().processEvents()
    _press(window.queue.tree, "B")
    review = window.queue.review
    assert review.isVisible()
    assert QtWidgets.QApplication.activeModalWidget() is None
    members = review.member_checks()
    assert len(members) == lfp_count
    family = _family_boxes(review)
    plain = _plain_boxes(review)
    assert len(family) + len(plain) == len(members)
    assert review.apply_button.text() == f"Apply to {len(members)} curves"
    proposal = review._proposal
    identified = sum(1 for member in proposal.members if member.would_family is not None)
    staying = len(proposal.members) - identified
    assert review.count.text() == (
        f"{len(proposal.members)} curves: stripping identifies {identified}; {staying} stay not identified."
    )
    assert review.not_affected_button.text() == "Not affected (1)"
    lines = _not_affected_lines(review)
    assert len(lines) == 1
    assert "No LFP_ prefix" in lines[0]
    assert "This file only" in review.file_only.text()
    for _member_id, box in family[:3]:
        box.setChecked(False)
    assert review.apply_button.text() == f"Apply to {len(members) - 3} curves"
    assert QtWidgets.QApplication.activeModalWidget() is None
    _press(window, "Esc")
    assert QtWidgets.QApplication.activeModalWidget() is None
    assert not review.isVisible()
    assert not session_path(path).exists()
    window.queue.select_finding(_finding(window, "prefix_group").id)
    _press(window.queue.tree, "B")
    family = _family_boxes(review)
    excluded = []
    for member_id, box in family[:3]:
        box.setChecked(False)
        excluded.append(member_id)
    excluded_names = {box.text().split(" → ", 1)[0] for _member_id, box in family[:3]}
    family_names = {box.text().split(" → ", 1)[0] for _member_id, box in family}
    review.reason_edit.setText("vendor prefix")
    calls: list[Path] = []

    def spy(file_path: Path, **kwargs: object):
        calls.append(file_path)
        return load_well(file_path, **kwargs)

    monkeypatch.setattr("polish_ui.window.load_well", spy)
    assert QtWidgets.QApplication.activeModalWidget() is None
    review.apply_button.click()
    assert QtWidgets.QApplication.activeModalWidget() is None
    assert calls == []
    payload = json.loads(session_path(path).read_text(encoding="utf-8"))
    assert len(payload["decisions"]) == 1
    decision = payload["decisions"][0]
    assert decision["batch_id"]
    assert set(decision["excluded"]) == set(excluded)
    for number in (2, 3, 4):
        assert window.rail.item(number).text().split("\n", 1)[0].endswith("Out of date: an earlier input changed")
    for number in (0, 1):
        assert "Out of date" not in window.rail.item(number).text().split("\n", 1)[0]
    notice = next(item for item in window.queue.findings_shown() if item.check == "mnemonic_unrecognised")
    window.queue.select_finding(notice.id)
    _press(window.queue.tree, "B")
    assert review.isVisible()
    assert review.apply_button.isEnabled() is False
    assert review.rerun_line.text() == "Re-run first (Ctrl+R): an earlier answer changes these items."
    assert review.rerun_line.isVisible()
    review_text = "\n".join(
        [
            review.action.text(),
            review.why.text(),
            review.count.text(),
            "\n".join(_not_affected_lines(review)),
            review.file_only.text(),
            review.rerun_line.text(),
            review.apply_button.text(),
            *(box.text() for _member_id, box in review.member_checks()[:12]),
        ]
    )
    assert _contains_code(review_text, codes) is None
    _press(window, "Esc")
    assert QtWidgets.QApplication.activeModalWidget() is None
    _press(window.queue.tree, "Ctrl+R")
    assert QtWidgets.QApplication.activeModalWidget() is None
    assert calls
    by_mnemonic = {}
    for row in range(window.table.rowCount()):
        by_mnemonic[window.table.item(row, 2).text()] = window.table.item(row, 6).text()
    for name in family_names - excluded_names:
        assert by_mnemonic[name] == "Identified from a published source"
    for name in excluded_names:
        assert by_mnemonic[name] == "Not identified"


def test_an_acknowledgement_on_a_fresh_load_writes_one_batch_and_marks_nothing(window, tmp_path: Path):
    path = _copy_lfp(tmp_path)
    window.open_path(path)
    notices = [item for item in window.queue.findings_shown() if item.check == "mnemonic_unrecognised"]
    window.resize(1500, 900)
    window.show()
    window.queue.select_finding(notices[0].id)
    window.queue.tree.setFocus()
    QtWidgets.QApplication.instance().processEvents()
    _press(window.queue.tree, "B")
    review = window.queue.review
    assert review.isVisible()
    QtWidgets.QApplication.instance().processEvents()
    left = _not_affected_lines(review)
    assert left
    assert len(left) == len(review._proposal.not_affected)
    assert len(left) > 6
    assert all("Removing the prefix would identify this curve" in line for line in left)
    assert review.not_affected.verticalScrollBar().maximum() > 0
    row_height = review.member_checks()[0][1].sizeHint().height()
    assert row_height > 0
    assert review.member_scroll.viewport().height() >= 6 * row_height
    review.not_affected_button.setChecked(False)
    assert review.not_affected.isHidden()
    review.not_affected_button.setChecked(True)
    assert review.not_affected.isVisible()
    kept = len(review.member_checks())
    assert kept == len(notices) - len(left)
    review.apply_button.click()
    payload = json.loads(session_path(path).read_text(encoding="utf-8"))
    assert len(payload["decisions"]) == kept
    assert len({item["batch_id"] for item in payload["decisions"]}) == 1
    assert str(kept) in window.queue.pending.text()
    for number in range(5):
        assert "Out of date" not in window.rail.item(number).text().split("\n", 1)[0]


def test_a_null_choice_marks_the_depth_view_until_rerun(window, tmp_path: Path):
    path = _write(tmp_path, _null_body())
    window.open_path(path)
    window.queue.select_finding(_finding(window, "null_undeclared").id)
    window.queue.select_option("-999.25")
    window.queue.reason_edit.setText("the file uses -999.25")
    window.show()
    QtWidgets.QApplication.instance().processEvents()
    window.queue.record_button.click()
    QtWidgets.QApplication.instance().processEvents()
    assert window.depth_summary.text().startswith("Out of date")
    assert window.depth_summary.font().italic()
    headers = [window.table.horizontalHeaderItem(column).text() for column in range(window.table.columnCount())]
    for column in (2, 3, 4, 5, 6, 7, 8, 9, 10):
        assert headers[column].endswith(" (out of date)")
    for column in (0, 1):
        assert not headers[column].endswith(" (out of date)")
    assert window.table.item(0, 2).font().italic()
    assert window.tracks_stale.isVisible()
    assert window.tracks_stale.text().startswith("Out of date")
    assert "These tracks are from the last run." in window.tracks_stale.text()
    codes = _display_codes()
    assert _contains_code(window.depth_summary.text(), codes) is None
    assert _contains_code(" ".join(headers), codes) is None
    window.queue.tree.setFocus()
    _press(window.queue.tree, "Ctrl+R")
    assert not window.depth_summary.text().startswith("Out of date")
    assert window.depth_summary.font().italic() is False
    cleared = [window.table.horizontalHeaderItem(column).text() for column in range(window.table.columnCount())]
    assert all("out of date" not in text for text in cleared)
    assert window.table.item(0, 2).font().italic() is False
    assert window.tracks_stale.isHidden()


def test_enter_in_the_reason_box_returns_focus_to_the_findings_list(window, tmp_path: Path):
    path = _write(tmp_path, _null_body())
    window.open_path(path)
    window.show()
    window.queue.select_finding(_finding(window, "null_undeclared").id)
    window.queue.tree.setFocus()
    QtWidgets.QApplication.instance().processEvents()
    _press(window.queue.tree, "1")
    window.queue.reason_edit.setText("the file uses -999.25")
    _press(window.queue.reason_edit, "Enter")
    QtWidgets.QApplication.instance().processEvents()
    assert QtWidgets.QApplication.focusWidget() is window.queue.tree
    assert session_path(path).exists()
