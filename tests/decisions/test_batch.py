"""Batch proposals and the records they write. D103, UXC4, D35, D82.

A preview writes nothing. A strip is one decision on the prefix group.
Acknowledging like notices is one batch of per-item records.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from polish.decisions.apply import apply_decision
from polish.decisions.batch import BatchKind, commit_batch, propose_acknowledgement, propose_prefix_strip
from polish.decisions.session import choose_changed_file, load_session, open_session, save_session, session_path
from polish.model.findings import DecisionScope, Evidence, FindingRecord, finding_key
from polish.model.ids import CurveRef, DatasetId, FileHash
from polish.model.states import BlockType, IssueDisposition, UserAction
from polish.stages.s00_ingest import ingest
from polish.stages.s01_depth import classify
from polish.stages.s02_identify import identify

_WHEN = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)


def _las(specs: list[tuple[str, str]]) -> str:
    lines = ["DEPT.M : DEPTH"]
    for mnemonic, unit in specs:
        lines.append(f"{mnemonic}.{unit} : {mnemonic}")
    curves = "\n".join(lines) + "\n"
    width = 1 + len(specs)
    rows = [" ".join(["0.0"] + ["1.0"] * (width - 1)), " ".join(["1.0"] + ["2.0"] * (width - 1))]
    return (
        "~VERSION INFORMATION\nVERS. 2.0 : CWLS\nWRAP. NO : WRAP\n~WELL INFORMATION\n"
        "STRT.M 0.0 : START\nSTOP.M 1.0 : STOP\nSTEP.M 1.0 : STEP\nNULL. -999.25 : NULL\n"
        "~CURVE INFORMATION\n"
        f"{curves}~A\n" + "\n".join(rows) + "\n"
    )


def _identified(path: Path, local: Path):
    ingested = ingest(path, read_at=_WHEN)
    assert ingested.dataset is not None
    depth = classify(ingested)
    return ingested, identify(ingested, depth, local_tables_directory=local)


def _write(tmp_path: Path, specs: list[tuple[str, str]]) -> tuple[Path, object, object]:
    path = tmp_path / "well.las"
    path.write_text(_las(specs), encoding="utf-8", newline="\n")
    ingested, identified = _identified(path, tmp_path / "no-local")
    return path, ingested, identified


def _notice(mnemonic: str, column: str) -> FindingRecord:
    identity = (("column", column), ("mnemonic", mnemonic))
    return FindingRecord(
        id=finding_key(2, "mnemonic_unrecognised", identity),
        stage=2,
        check="mnemonic_unrecognised",
        identity=identity,
        block_type=BlockType.RULE_DEPENDENT_WARNING,
        subject_refs=(),
        evidence=Evidence(BlockType.RULE_DEPENDENT_WARNING.value, (("mnemonic", mnemonic), ("preserved", True))),
        message=f"Mnemonic {mnemonic} is not recognised.",
        created_at=_WHEN,
    )


def test_a_proposal_does_not_change_the_session(tmp_path: Path):
    path, ingested, identified = _write(tmp_path, [("LFP_GR", "GAPI"), ("LFP_NOPE", "UNK"), ("LFP_APPLE", "UNK")])
    session = open_session(path, identified.findings)
    group = next(item for item in identified.findings if item.check == "prefix_group")
    before = session.decisions
    proposal = propose_prefix_strip(session, group, ingested.dataset.curves)
    assert session.decisions is before
    assert proposal.kind is BatchKind.PREFIX_STRIP
    notices = [item for item in identified.findings if item.check == "mnemonic_unrecognised"]
    ack = propose_acknowledgement(session, notices[0], ingested.dataset.curves)
    assert session.decisions is before
    assert ack.kind is BatchKind.ACKNOWLEDGE
    with pytest.raises(ValueError, match="no strip"):
        propose_prefix_strip(session, notices[0], ingested.dataset.curves)


def test_a_strip_and_an_acknowledgement_write_the_records_each_kind_requires(tmp_path: Path):
    path, ingested, identified = _write(tmp_path, [("LFP_GR", "GAPI"), ("LFP_NOPE", "UNK"), ("LFP_APPLE", "UNK")])
    session = open_session(path, identified.findings)
    group = next(item for item in identified.findings if item.check == "prefix_group")
    proposal = propose_prefix_strip(session, group, ingested.dataset.curves)
    family = [item for item in proposal.members if item.would_family is not None]
    assert family and any(item.would_family is None for item in proposal.members)
    excluded = frozenset({family[0].member_id})
    stripped = commit_batch(session, proposal, excluded=excluded, reason="vendor prefix", timestamp=_WHEN)
    record = stripped.decisions[-1]
    assert record.action is UserAction.CHOOSE_OPTION
    assert record.chosen_option == "Strip LFP_"
    assert record.scope is DecisionScope.DETECTED_GROUP
    assert record.batch_id
    assert record.excluded == (family[0].member_id,)
    assert record.disposition.reason == "vendor prefix"
    assert record.disposition.issue_disposition is IssueDisposition.RESOLVED
    assert record.evidence_digest
    assert record.input_file_hash == session.file_hash
    again = commit_batch(stripped, proposal, reason="changed the exclusions", timestamp=_WHEN)
    assert again.decisions[-1].supersedes == record.decision_id
    notices = [item for item in identified.findings if item.check == "mnemonic_unrecognised"]
    ack_proposal = propose_acknowledgement(session, notices[0], ingested.dataset.curves)
    left_out = frozenset({ack_proposal.members[0].member_id})
    acknowledged = commit_batch(session, ack_proposal, excluded=left_out, reason="", timestamp=_WHEN)
    written = acknowledged.decisions[len(session.decisions) :]
    assert written
    assert all(item.action is UserAction.ACKNOWLEDGE for item in written)
    assert all(item.scope is DecisionScope.ALL_MATCHING_IN_FILE for item in written)
    assert len({item.batch_id for item in written}) == 1
    assert len({item.timestamp for item in written}) == 1
    assert all(item.excluded == () for item in written)
    assert all(item.disposition.issue_disposition is IssueDisposition.ACCEPTED for item in written)
    assert {item.finding_id for item in written} == {item.finding_id for item in ack_proposal.members if item.member_id not in left_out}


def test_a_batch_refuses_a_bad_exclusion_an_empty_strip_reason_and_a_decided_member(tmp_path: Path):
    path, ingested, identified = _write(tmp_path, [("LFP_GR", "GAPI"), ("LFP_NOPE", "UNK"), ("LFP_APPLE", "UNK")])
    session = open_session(path, identified.findings)
    group = next(item for item in identified.findings if item.check == "prefix_group")
    proposal = propose_prefix_strip(session, group, ingested.dataset.curves)
    with pytest.raises(ValueError, match="not in this proposal"):
        commit_batch(session, proposal, excluded=frozenset({"not-a-member"}), reason="vendor prefix")
    with pytest.raises(ValueError, match="At least one member"):
        commit_batch(session, proposal, excluded=frozenset(item.member_id for item in proposal.members), reason="vendor prefix")
    with pytest.raises(ValueError, match="reason"):
        commit_batch(session, proposal, reason="")
    with pytest.raises(ValueError, match="batch review"):
        apply_decision(
            session,
            group,
            UserAction.CHOOSE_OPTION,
            reason="vendor prefix",
            chosen_option="Strip LFP_",
        )
    notices = [item for item in identified.findings if item.check == "mnemonic_unrecognised"]
    ack = propose_acknowledgement(session, notices[0], ingested.dataset.curves)
    member_ids = {item.finding_id for item in ack.members}
    target = next(item for item in notices if item.id in member_ids)
    decided = apply_decision(session, target, UserAction.ACKNOWLEDGE, timestamp=_WHEN)
    with pytest.raises(ValueError, match="decided since"):
        commit_batch(decided, ack, timestamp=_WHEN)


def test_schema_3_round_trips_and_schema_2_loads_and_schema_1_is_refused(tmp_path: Path):
    path, ingested, identified = _write(tmp_path, [("LFP_GR", "GAPI"), ("LFP_NOPE", "UNK")])
    session = open_session(path, identified.findings)
    group = next(item for item in identified.findings if item.check == "prefix_group")
    proposal = propose_prefix_strip(session, group, ingested.dataset.curves)
    excluded = next(item.member_id for item in proposal.members if item.would_family is None)
    saved_session = commit_batch(session, proposal, excluded=frozenset({excluded}), reason="vendor prefix", timestamp=_WHEN)
    saved = save_session(saved_session)
    payload = json.loads(saved.read_text(encoding="utf-8"))
    assert payload["schema_version"] == "3"
    stored = payload["decisions"][0]
    assert stored["batch_id"] == saved_session.decisions[0].batch_id
    assert stored["excluded"] == [excluded]
    loaded = load_session(path, identified.findings, app_data=tmp_path / "app")
    assert loaded.session.decisions[0].batch_id == stored["batch_id"]
    assert loaded.session.decisions[0].excluded == (excluded,)
    version_2 = json.loads(saved.read_text(encoding="utf-8"))
    version_2["schema_version"] = "2"
    for item in version_2["decisions"]:
        item.pop("batch_id")
        item.pop("excluded")
        item["scope"] = "THIS_ITEM"
    saved.write_text(json.dumps(version_2), encoding="utf-8", newline="\n")
    # A schema 2 decision has no batch fields. THIS_ITEM is what schema 2 recorded.
    older = load_session(path, identified.findings, app_data=tmp_path / "app")
    assert older.session.decisions[0].batch_id is None
    assert older.session.decisions[0].excluded == ()
    session_path(path).write_text(
        json.dumps(
            {
                "schema_version": "1",
                "file_hash": "a" * 64,
                "input_name": path.name,
                "decisions": [],
            }
        ),
        encoding="utf-8",
        newline="\n",
    )
    with pytest.raises(ValueError, match="'1'"):
        load_session(path, ())


def test_use_saved_decisions_keeps_the_batch_fields_and_a_real_strip_is_reported(tmp_path: Path):
    path = tmp_path / "well.las"
    path.write_text(_las([("APPLE", "UNK"), ("PEAR", "UNK")]), encoding="utf-8", newline="\n")
    first, second = _notice("APPLE", "1"), _notice("PEAR", "2")
    session = open_session(path, (first, second))
    # These two notices are not about a prefix. The batch id is what must survive.
    proposal = propose_acknowledgement(session, first, ())
    recorded = commit_batch(session, proposal, reason="seen", timestamp=_WHEN)
    save_session(recorded)
    original_batch = recorded.decisions[0].batch_id
    original_excluded = recorded.decisions[0].excluded
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("1.0", "1.5", 1), encoding="utf-8", newline="\n")
    held = load_session(path, (first, second), app_data=tmp_path / "app")
    assert held.session.hold is True
    chosen = choose_changed_file(held.session, "USE_SAVED_DECISIONS", timestamp=_WHEN)
    assert len(chosen.applied) == 2
    assert all(item.batch_id == original_batch for item in chosen.applied)
    assert all(item.excluded == original_excluded for item in chosen.applied)

    real = tmp_path / "real"
    real.mkdir()
    real_path, _ingested, identified = _write(real, [("LFP_GR", "GAPI")])
    group = next(item for item in identified.findings if item.check == "prefix_group")
    strip = propose_prefix_strip(open_session(real_path, identified.findings), group, _ingested.dataset.curves)
    saved_strip = commit_batch(
        open_session(real_path, identified.findings),
        strip,
        reason="vendor prefix",
        timestamp=_WHEN,
    )
    save_session(saved_strip)
    real_path.write_text(real_path.read_text(encoding="utf-8").replace("1.0", "1.5", 1), encoding="utf-8", newline="\n")
    _again, again_identified = _identified(real_path, real / "no-local")
    again_group = next(item for item in again_identified.findings if item.check == "prefix_group")
    assert again_group.id == group.id
    assert again_group.evidence.as_dict() != group.evidence.as_dict()
    reloaded = load_session(real_path, again_identified.findings, app_data=real / "app")
    assert reloaded.session.hold is True
    answered = choose_changed_file(reloaded.session, "USE_SAVED_DECISIONS", timestamp=_WHEN)
    assert all(item.finding_id != group.id for item in answered.applied)
    reported = [item for item in answered.reported if item.check == "session_decision_evidence_changed"]
    assert len(reported) == 1
    assert reported[0].evidence.as_dict()["finding_id"] == group.id


def test_curve_ref_parse_is_the_inverse_of_str():
    source = CurveRef(DatasetId.for_source(FileHash("ab" * 32)), 0)
    child = CurveRef(DatasetId.for_child(source.dataset_id, "derived"), 12)
    assert CurveRef.parse(str(source)) == source
    assert CurveRef.parse(str(child)) == child
    with pytest.raises(ValueError):
        CurveRef.parse("not-a-curve")
