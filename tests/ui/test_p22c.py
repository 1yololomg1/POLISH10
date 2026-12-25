"""Depth index in the window, and the export-review wording. D108, D100, UXC9, UXC10.

A curve that is not the index and has no family rule stays NOT_ELIGIBLE, with
its not_validated item: tests/stages/test_s04_validity.py
test_curve_with_no_family_rule_is_not_passed.
"""

from __future__ import annotations

from pathlib import Path

from polish.model.states import ValidationOutcome
from polish.model.words import words
from polish_ui import wording
from polish_ui.window import MainWindow
from tests.ui.conftest import dispose
from tests.ui.test_p22 import _dispose_open
from tests.ui.test_shell import _las, _rail, _write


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
