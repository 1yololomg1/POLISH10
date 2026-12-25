"""A saved well always opens again. D96, D98, D48.

Helpers come from tests/pipeline/test_run_well.py. RHOB with unit GAPI is
bulk density whose unit does not match. APPLE with unit API is an
unrecognised name whose unit text has two meanings.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from polish.decisions.apply import apply_decision, current_decisions, listed_options
from polish.decisions.session import (
    CHECKS,
    choose_changed_file,
    load_session,
    outstanding,
    save_session,
    session_path,
)
from polish.decisions.versions import versions_in_force
from polish.deps import stamp_run
from polish.model.findings import finding_key
from polish.model.ids import FileHash
from polish.model.states import BlockType, CurveRole, UserAction
from polish.provenance.review import export_records, review_permission
from tests.pipeline.test_run_well import (
    _choose,
    _curve,
    _finding,
    _map,
    _outstanding_ids,
    _run,
    _well,
)


def _outstanding_items(session):
    return [item for group in outstanding(session).values() for item in group]


def _close_outstanding(session):
    """Give every outstanding finding a terminal disposition. D79, D86.

    The changed-file question is left for choose_changed_file. A mapping
    warning is acknowledged. An ambiguous finding takes the first option it
    lists, or is deferred when it lists none.
    """

    for _ in range(12):
        items = [item for item in _outstanding_items(session) if item.check != "session_file_changed"]
        if not items:
            return session
        progressed = False
        for item in items:
            allowed = item.block_type
            if allowed is BlockType.INFORMATIONAL or allowed is BlockType.RULE_DEPENDENT_WARNING:
                session = apply_decision(session, item, UserAction.ACKNOWLEDGE)
                progressed = True
            elif allowed is BlockType.AMBIGUOUS_INTERPRETATION:
                options = listed_options(item)
                if options:
                    session = apply_decision(
                        session,
                        item,
                        UserAction.CHOOSE_OPTION,
                        reason="this well uses that option",
                        chosen_option=options[0],
                    )
                else:
                    session = apply_decision(session, item, UserAction.DEFER, reason="not now")
                progressed = True
        if not progressed:
            names = [(item.check, item.block_type.value) for item in items]
            raise AssertionError(f"Outstanding findings could not be closed: {names}")
    raise AssertionError("Outstanding findings were still open after closing them.")


def _reopen(path: Path, tables: Path, app: Path):
    return _run(path, tables, app)


def _five_reopens_stay_closed(path: Path, tables: Path, app: Path) -> None:
    for _ in range(5):
        again = _reopen(path, tables, app)
        assert _outstanding_items(again.session_load.session) == []


def _acknowledge_save_and_reopen(path: Path, tables: Path, app: Path, run):
    closed = _close_outstanding(run.session_load.session)
    save_session(closed)
    opened = _reopen(path, tables, app)
    assert _outstanding_items(opened.session_load.session) == []
    _five_reopens_stay_closed(path, tables, app)
    return opened


def test_a_reasked_mapping_can_be_corrected_and_the_well_opens(tmp_path: Path):
    path, tables, app = _well(tmp_path, [("RHOB", "GAPI")])
    first = _reopen(path, tables, app)
    warning = _finding(first.units, "unit_incompatible_with_family", "RHOB")
    mapped = _map(
        first.session_load.session,
        warning,
        "SONIC_COMPRESSIONAL",
        role=CurveRole.MEASURED_LOG.value,
    )
    save_session(mapped)
    asked = _reopen(path, tables, app)
    held_id = mapped.decisions[-1].decision_id
    assert held_id in asked.session_load.session.held_ids
    assert asked.reasked[0].decision_id == held_id
    reasked_warning = _finding(asked.units, "unit_incompatible_with_family", "RHOB")
    corrected = _map(asked.session_load.session, reasked_warning, "GAMMA_RAY_TOTAL")
    assert corrected.decisions[-1].supersedes == held_id
    save_session(corrected)
    payload = json.loads(session_path(path).read_text(encoding="utf-8"))
    assert "asked_again" not in payload
    assert all("asked_again" not in item for item in payload["decisions"])
    used = _reopen(path, tables, app)
    rhob = _curve(used.identification, "RHOB")
    assert rhob.family_id == "GAMMA_RAY_TOTAL"
    assert not any(
        item.check == "unit_incompatible_with_family" and item.evidence.as_dict().get("mnemonic") == "RHOB"
        for item in used.units.findings
    )
    mapping_questions = [
        item
        for item in _outstanding_items(used.session_load.session)
        if item.check == "unit_incompatible_with_family" and item.evidence.as_dict().get("mnemonic") == "RHOB"
    ]
    assert mapping_questions == []
    _acknowledge_save_and_reopen(path, tables, app, used)


def test_an_unmatched_unit_choice_stays_acknowledged_and_the_well_opens(tmp_path: Path):
    path, tables, app = _well(tmp_path, [("APPLE", "API")])
    first = _reopen(path, tables, app)
    question = _finding(first.units, "unit_unresolved", "APPLE")
    chosen = _choose(first.session_load.session, question, "GAPI", "gamma api units")
    save_session(chosen)
    applied = _reopen(path, tables, app)
    notice = _finding(applied.identification, "mnemonic_unrecognised", "APPLE")
    mapped = _map(applied.session_load.session, notice, "GAMMA_RAY_TOTAL")
    save_session(mapped)
    unmatched = _reopen(path, tables, app)
    unmatched_notices = [
        item for item in unmatched.session_load.reported if item.check == "session_decision_unmatched"
    ]
    assert len(unmatched_notices) == 1
    opened = _acknowledge_save_and_reopen(path, tables, app, unmatched)
    assert not any(item.check == "session_decision_unmatched" for item in opened.session_load.reported)
    notice_answers = [
        item
        for item in opened.session_load.session.decisions
        if item.finding_id.split(".")[1] in CHECKS
    ]
    assert notice_answers
    assert all(item.decision_id not in opened.session_load.session.held_ids for item in notice_answers)


@pytest.mark.parametrize("option", ["USE_SAVED_DECISIONS", "START_FRESH"])
def test_a_changed_file_choice_can_be_acknowledged_and_the_well_opens(tmp_path: Path, option: str):
    path, tables, app = _well(tmp_path, [("APPLE", "API")])
    first = _reopen(path, tables, app)
    closed = _close_outstanding(first.session_load.session)
    save_session(closed)
    answered = _reopen(path, tables, app)
    closed = _close_outstanding(answered.session_load.session)
    save_session(closed)
    ready = _reopen(path, tables, app)
    assert _outstanding_items(ready.session_load.session) == []
    text = path.read_text(encoding="utf-8")
    edited = text.replace(": APPLE\n", ": APPLE edited\n", 1)
    assert edited != text
    path.write_text(edited, encoding="utf-8", newline="\n")
    held = _reopen(path, tables, app)
    assert held.session_load.session.hold is True
    chosen = choose_changed_file(held.session_load.session, option)
    save_session(chosen.session)
    after = _reopen(path, tables, app)
    opened = _acknowledge_save_and_reopen(path, tables, app, after)
    assert opened.session_load.session.hold is False
    assert not any(item.check == "session_decision_unmatched" for item in opened.session_load.reported)


def test_two_unlinked_answers_open_and_the_later_one_is_considered(tmp_path: Path):
    path, tables, app = _well(tmp_path, [("APPLE", "UNK")])
    first = _reopen(path, tables, app)
    notice = _finding(first.identification, "mnemonic_unrecognised", "APPLE")
    earlier = _map(first.session_load.session, notice, "BULK_DENSITY")
    later_record = replace(
        earlier.decisions[-1],
        decision_id="dec-later-unlinked-answer",
        family_id="GAMMA_RAY_TOTAL",
        chosen_option="GAMMA_RAY_TOTAL",
        role="MEASURED_LOG",
        supersedes=None,
    )
    saved = save_session(replace(earlier, decisions=earlier.decisions + (later_record,)))
    before = saved.read_bytes()
    opened = _reopen(path, tables, app)
    assert saved.read_bytes() == before
    current = current_decisions(opened.session_load.session.decisions, opened.session_load.session.held_ids)
    assert current[notice.id].decision_id == later_record.decision_id
    assert earlier.decisions[-1].decision_id in opened.session_load.session.held_ids
    assert earlier.decisions[-1].decision_id not in {
        item.evidence.as_dict().get("decision_id") for item in opened.session_load.reported
    }
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace(": APPLE\n", ": APPLE edited\n", 1), encoding="utf-8", newline="\n")
    held = _reopen(path, tables, app)
    assert held.session_load.session.hold is True
    chosen = choose_changed_file(held.session_load.session, "USE_SAVED_DECISIONS")
    assert chosen.session.hold is False
    applied_families = [item.family_id for item in chosen.applied if item.finding_id == notice.id]
    assert applied_families == ["GAMMA_RAY_TOTAL"]
    save_session(chosen.session)
    again = _reopen(path, tables, app)
    assert _curve(again.identification, "APPLE").family_id == "GAMMA_RAY_TOTAL"


def test_a_replay_failure_leaves_the_session_file_in_place(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path, tables, app = _well(tmp_path, [("APPLE", "API")])
    first = _reopen(path, tables, app)
    notice = _finding(first.identification, "mnemonic_unrecognised", "APPLE")
    saved = apply_decision(first.session_load.session, notice, UserAction.DEFER, reason="not now")
    written = save_session(saved)
    original = written.read_bytes()
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace(": APPLE\n", ": APPLE edited\n", 1), encoding="utf-8", newline="\n")
    held = _reopen(path, tables, app)
    assert held.session_load.session.hold is True

    def _fail(*_args, **_kwargs):
        raise RuntimeError("replay failed")

    monkeypatch.setattr("polish.decisions.session._replay", _fail)
    with pytest.raises(RuntimeError, match="replay failed"):
        choose_changed_file(held.session_load.session, "USE_SAVED_DECISIONS")
    assert session_path(path).is_file()
    assert session_path(path).read_bytes() == original
    assert list(path.parent.glob("*.polish-session.*.json")) == []


def test_an_answer_corrected_twice_before_a_rerun_is_used_and_not_asked_again(tmp_path: Path):
    """A second correction before a re-run keeps the first-asked digest. D96, D98."""

    path, tables, app = _well(tmp_path, [("RHOB", "GAPI")])
    first = _reopen(path, tables, app)
    warning = _finding(first.units, "unit_incompatible_with_family", "RHOB")
    mapped = _map(
        first.session_load.session,
        warning,
        "SONIC_COMPRESSIONAL",
        role=CurveRole.MEASURED_LOG.value,
    )
    save_session(mapped)
    asked = _reopen(path, tables, app)
    held_id = mapped.decisions[-1].decision_id
    assert held_id in asked.session_load.session.asked_again
    reasked_warning = _finding(asked.units, "unit_incompatible_with_family", "RHOB")
    first_correction = _map(asked.session_load.session, reasked_warning, "GAMMA_RAY_TOTAL")
    first_id = first_correction.decisions[-1].decision_id
    assert first_id in first_correction.asked_again
    second_correction = _map(first_correction, reasked_warning, "BULK_DENSITY")
    second = second_correction.decisions[-1]
    assert second.supersedes == first_id
    assert second.evidence_digest == mapped.decisions[-1].evidence_digest
    assert second.decision_id in second_correction.asked_again
    save_session(second_correction)
    used = _reopen(path, tables, app)
    rhob = _curve(used.identification, "RHOB")
    assert rhob.family_id == "BULK_DENSITY"
    mapping_questions = [
        item
        for item in _outstanding_items(used.session_load.session)
        if item.check == "unit_incompatible_with_family" and item.evidence.as_dict().get("mnemonic") == "RHOB"
    ]
    assert mapping_questions == []
    assert second.decision_id not in used.session_load.session.held_ids


def test_an_acknowledged_notice_stays_in_session_findings_after_three_reopens(tmp_path: Path):
    """An acknowledged session notice stays in the list, with its answer in force. D96."""

    path, tables, app = _well(tmp_path, [("APPLE", "API")])
    first = _reopen(path, tables, app)
    question = _finding(first.units, "unit_unresolved", "APPLE")
    chosen = _choose(first.session_load.session, question, "GAPI", "gamma api units")
    save_session(chosen)
    applied = _reopen(path, tables, app)
    notice = _finding(applied.identification, "mnemonic_unrecognised", "APPLE")
    mapped = _map(applied.session_load.session, notice, "GAMMA_RAY_TOTAL")
    save_session(mapped)
    unmatched = _reopen(path, tables, app)
    unmatched_notices = [
        item for item in unmatched.session_load.reported if item.check == "session_decision_unmatched"
    ]
    assert len(unmatched_notices) == 1
    session_notice = unmatched_notices[0]
    acknowledged = apply_decision(unmatched.session_load.session, session_notice, UserAction.ACKNOWLEDGE)
    closed = _close_outstanding(acknowledged)
    save_session(closed)
    opened = unmatched
    for _ in range(3):
        opened = _reopen(path, tables, app)
        kept = [item for item in opened.session_load.session.findings if item.id == session_notice.id]
        assert len(kept) == 1
        current = current_decisions(opened.session_load.session.decisions, opened.session_load.session.held_ids)
        answer = current.get(session_notice.id)
        assert answer is not None
        assert answer.action is UserAction.ACKNOWLEDGE
        assert session_notice.id not in {item.id for item in opened.session_load.reported}
        assert _outstanding_items(opened.session_load.session) == []


def test_load_session_does_not_rewrite_two_unlinked_answers(tmp_path: Path):
    path, tables, app = _well(tmp_path, [("APPLE", "UNK")])
    first = _reopen(path, tables, app)
    notice = _finding(first.identification, "mnemonic_unrecognised", "APPLE")
    earlier = _map(first.session_load.session, notice, "BULK_DENSITY")
    later_record = replace(
        earlier.decisions[-1],
        decision_id="dec-later-unlinked-answer",
        family_id="GAMMA_RAY_TOTAL",
        chosen_option="GAMMA_RAY_TOTAL",
        role="MEASURED_LOG",
        supersedes=None,
    )
    saved = save_session(replace(earlier, decisions=earlier.decisions + (later_record,)))
    before = saved.read_bytes()
    loaded = load_session(path, first.findings, app_data=app)
    assert saved.read_bytes() == before
    current = current_decisions(loaded.session.decisions, loaded.session.held_ids)
    assert current[notice.id].decision_id == later_record.decision_id
    assert earlier.decisions[-1].decision_id in loaded.session.held_ids
    assert notice.id not in _outstanding_ids(loaded.session)


def test_an_old_depth_acknowledgement_is_reported_and_export_follows(tmp_path: Path):
    """An answer to the depth curve's old not_validated item is not applied. D96, D108.

    The session file is written here. No old commit is checked out. The
    identity is the one Stage 4 used: column and mnemonic.
    """

    path, tables, app = _well(tmp_path, [("GR", "GAPI"), ("DT", "US/FT")])
    old_id = finding_key(4, "not_validated", (("column", "0"), ("mnemonic", "DEPT")))
    payload = {
        "schema_version": "3",
        "file_hash": FileHash.from_path(path).hex_digest,
        "input_name": path.name,
        "decisions": [
            {
                "decision_id": "dec-old-dept-not-validated",
                "finding_id": old_id,
                "action": "ACKNOWLEDGE",
                "issue_disposition": "ACCEPTED",
                "reason": "",
                "chosen_option": None,
                "scope": "THIS_ITEM",
                "actor": "USER",
                "timestamp": "2026-12-20T12:00:00+00:00",
                "app_version": "0.0.0",
                "versions_in_force": dict(versions_in_force()),
                "supersedes": None,
                "evidence_digest": "ab" * 32,
                "family_id": None,
                "user_label": None,
                "role": None,
                "batch_id": None,
                "excluded": [],
            }
        ],
    }
    stored = session_path(path)
    stored.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    opened = _reopen(path, tables, app)
    unmatched = [item for item in opened.session_load.reported if item.check == "session_decision_unmatched"]
    assert len(unmatched) == 1
    assert old_id in unmatched[0].message
    acknowledged = apply_decision(opened.session_load.session, unmatched[0], UserAction.ACKNOWLEDGE)
    save_session(_close_outstanding(acknowledged))
    again = _reopen(path, tables, app)
    permission = review_permission(again.session_load.session, export_records(stamp_run(again), again.session_load.session))
    assert permission.allowed is True
