"""Export review and the read-only write. UXC10, D79, D83, D19, D100, D102."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import jsonschema
import pytest
from PySide6 import QtGui, QtWidgets

from polish.decisions.session import session_path
from polish.model.states import UserAction, permitted_actions
from polish_ui import wording
from polish_ui.window import MainWindow
from tests.ui.conftest import dispose
from tests.ui.test_shell import (
    _contains_code,
    _display_codes,
    _finding,
    _las,
    _rail,
    _record_option,
    _write,
)

_FORCE = re.compile(r"force|anyway|override", re.IGNORECASE)
_SCHEMA = Path(__file__).resolve().parents[2] / "polish" / "provenance" / "schema" / "review.schema.json"


@pytest.fixture
def window(qapp, tmp_path: Path):
    shell = MainWindow(app_data=tmp_path / "app", local_tables_directory=tmp_path / "tables", synchronous=True)
    yield shell
    dispose(shell)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _open_rows(window: MainWindow) -> list:
    found = []
    for finding in window.queue.findings_shown():
        if not permitted_actions(finding.block_type):
            continue
        if not window.queue.select_finding(finding.id):
            continue
        item = window.queue.tree.currentItem()
        if item is not None and "[Open]" in item.text(0):
            found.append(finding)
    return found


def _dispose_open(window: MainWindow) -> None:
    for _ in range(24):
        items = _open_rows(window)
        if not items:
            return
        finding = items[0]
        assert window.queue.select_finding(finding.id)
        actions = window.queue.offered_actions()
        if "ACKNOWLEDGE" in actions:
            index = window.queue.action_box.findData(UserAction.ACKNOWLEDGE)
            window.queue.action_box.setCurrentIndex(index)
            window.queue.record_button.click()
        elif "CHOOSE_OPTION" in actions and window.queue.option_labels():
            option = window.queue.option_labels()[0]
            window.queue.action_box.setCurrentIndex(window.queue.action_box.findData(UserAction.CHOOSE_OPTION))
            assert window.queue.select_option(option)
            window.queue.reason_edit.setText("this well uses that option")
            window.queue.record_button.click()
        elif "DEFER" in actions:
            window.queue.action_box.setCurrentIndex(window.queue.action_box.findData(UserAction.DEFER))
            window.queue.reason_edit.setText("later")
            window.queue.record_button.click()
        else:
            raise AssertionError(f"No disposition for {finding.check}: {actions}")
        assert window.queue.message.text() == ""
    raise AssertionError("Open findings remained after disposing them.")


def _scenario6_body() -> str:
    return _las(
        strt="102.0",
        stop="100.0",
        step="-0.5",
        data="102.0 54.0 84.0\n101.5 53.0 83.0\n101.0 52.0 82.0\n",
        null_line="",
    )


def _action_texts(window: MainWindow) -> list[str]:
    texts: list[str] = []
    for button in window.findChildren(QtWidgets.QPushButton):
        texts.append(button.text())
    for action in window.findChildren(QtGui.QAction):
        texts.append(action.text())
    for box in window.findChildren(QtWidgets.QComboBox):
        for index in range(box.count()):
            texts.append(box.itemText(index))
    bar = window.menuBar()
    for action in bar.actions():
        texts.append(action.text())
        menu = action.menu()
        if menu is not None:
            for item in menu.actions():
                texts.append(item.text())
    return texts


def test_scenario_6_shows_the_recorded_choice_and_keeps_write_disabled(window, tmp_path: Path):
    path = _write(tmp_path, _scenario6_body())
    window.open_path(path)
    window.queue.select_finding(_finding(window, "null_undeclared").id)
    option = window.queue.option_labels()[0]
    _record_option(window, "null_undeclared", option, "the file uses that null")
    assert window.queue.select_finding(_finding(window, "null_undeclared").id)
    assert "[Resolved]" in window.queue.tree.currentItem().text(0)
    rail = _rail(window)
    assert "Out of date" in rail[0]
    assert "Out of date" in rail[1]
    window.tabs.setCurrentWidget(window.export_panel)
    text = window.export_panel.visible_text()
    assert wording.RERUN_RECOVERY in text
    depth = _finding(window, "depth_bottom_up")
    assert depth.message in text
    cannot = text.split(wording.HEADING_CANNOT, 1)[1]
    assert depth.message in cannot
    assert window.export_panel.write_button.isEnabled() is False
    for shown in _action_texts(window):
        assert _FORCE.search(shown) is None, shown


def test_a_permitted_review_writes_the_files_and_reports_a_failed_write(
    window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    path = _write(tmp_path, _las())
    before = _sha256(path)
    window.open_path(path)
    _dispose_open(window)
    window.rerun()
    window.tabs.setCurrentWidget(window.export_panel)
    assert window.export_panel.write_button.isEnabled()
    destination = tmp_path / "review" / "well.polish-review.md"
    destination.parent.mkdir()
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getSaveFileName",
        lambda *_args, **_kwargs: (str(destination), ""),
    )
    monkeypatch.setattr(window, "_confirm_review_write", lambda *_args, **_kwargs: True)
    window.export_panel.write_button.click()
    markdown = destination
    json_path = destination.with_suffix(".json")
    copy_path = destination.with_name(destination.stem + ".session.json")
    assert markdown.is_file()
    assert json_path.is_file()
    assert copy_path.is_file()
    assert _sha256(path) == before
    jsonschema.validate(json.loads(json_path.read_text(encoding="utf-8")), json.loads(_SCHEMA.read_text(encoding="utf-8")))
    status = window.statusBar().currentMessage()
    assert markdown.name in status
    assert json_path.name in status
    assert copy_path.name in status

    def boom(*_args, **_kwargs):
        raise OSError("write failed")

    monkeypatch.setattr("polish_ui.window.write_review", boom)
    window.export_panel.write_button.click()
    assert "could not be written" in window.statusBar().currentMessage()


def test_review_completed_and_export_blocked_are_independent(window, tmp_path: Path):
    path = _write(tmp_path, _las(null_line="", data="100.0 -999.25 80.0\n100.5 51.0 81.0\n101.0 52.0 82.0\n101.5 53.0 83.0\n102.0 54.0 84.0\n"))
    window.open_path(path)
    _record_option(window, "null_undeclared", "-999.25", "the file uses -999.25")
    _dispose_open(window)
    assert window.review_fact.text() == wording.REVIEW_DONE
    assert window.export_fact.text().startswith("Export is blocked until this is corrected:")
    assert wording.EXPORT_PERMITTED not in window.export_fact.text()
    assert window.export_panel.write_button.isEnabled() is False


def test_no_run_shows_nothing_to_review(window, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert window.review_fact.text() == wording.REVIEW_NONE
    assert wording.REVIEW_DONE not in window.review_fact.text()
    assert wording.EXPORT_PERMITTED not in window.export_fact.text()
    assert window.export_panel.write_button.isEnabled() is False
    assert wording.REVIEW_NONE in window.export_panel.visible_text()

    def engine_fault(*_args, **_kwargs):
        raise KeyError("No ~ sections found. Is this a LAS file?")

    monkeypatch.setattr("polish_ui.loading.run_well", engine_fault)
    unread = _write(tmp_path, "not a well\n", name="unread.las")
    window.open_path(unread)
    assert window.review_fact.text() == wording.REVIEW_NONE
    assert window.export_panel.write_button.isEnabled() is False
    monkeypatch.undo()

    unclassified = tmp_path / "wrap.las"
    unclassified.write_text(
        "~VERSION INFORMATION\nVERS. 2.0 : CWLS\nWRAP. MAYBE : WRAP\n~WELL INFORMATION\n"
        "STRT.M 0.0 : START\nSTOP.M 1.0 : STOP\nSTEP.M 1.0 : STEP\nNULL. -999.25 : NULL\n"
        "~CURVE INFORMATION\nDEPT.M : DEPTH\nGR.GAPI : GAMMA\n~A\n0.0 1.0\n1.0 2.0\n",
        encoding="utf-8",
        newline="\n",
    )
    window.open_path(unclassified)
    assert window.headline.text().startswith("Unclassified at Stage 0.")
    assert window.review_fact.text() == wording.REVIEW_NONE
    assert window.export_panel.write_button.isEnabled() is False
    shown = window.export_panel.visible_text()
    assert wording.REVIEW_NONE in shown
    assert window._result is not None and window._result.partial is not None
    for finding in window._result.partial.findings:
        assert finding.message in shown


def test_the_strip_and_the_tab_show_words_and_keep_reasons_on_tooltips(window, tmp_path: Path):
    path = _write(tmp_path, _scenario6_body())
    window.open_path(path)
    window.queue.select_finding(_finding(window, "null_undeclared").id)
    option = window.queue.option_labels()[0]
    _record_option(window, "null_undeclared", option, "the file uses that null")
    codes = _display_codes()
    strip = "\n".join(
        [
            window.review_fact.text(),
            window.export_fact.text(),
            window.export_review_button.text(),
        ]
    )
    assert _contains_code(strip, codes) is None
    window.tabs.setCurrentWidget(window.export_panel)
    visible = window.export_panel.visible_text()
    assert _contains_code(visible, codes) is None
    tips = window.export_panel.tooltips()
    assert tips
    assert any(_contains_code(tip, codes) or "stage-" in tip or "s0" in tip for tip in tips)
