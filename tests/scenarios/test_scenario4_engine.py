"""Scenario 4, engine: one prefix strip and one acknowledgement batch on 159-19A. D103, UXC4.

Counts are computed from the golden facts and from the finding. They are not
typed in as literals. The preview writes nothing.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from polish.decisions.batch import commit_batch, propose_acknowledgement, propose_prefix_strip
from polish.decisions.session import outstanding, save_session
from polish.deps import freshness, stamp_run
from polish.model.states import DependencyState, EvidenceTier
from polish.pipeline.run import run_well

_WHEN = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
_REPO = Path(__file__).resolve().parents[2]
_FIXTURE = _REPO / "tests" / "fixtures" / "159-19A_LFP.las"
_FACTS = _REPO / "tests" / "golden" / "159-19A_LFP.facts.json"


def _open_count(session) -> int:
    return sum(len(group) for group in outstanding(session).values())


def _stage(records, number: int):
    found = [record for record in records if record.dependency_id == f"stage-{number}"]
    assert len(found) == 1
    return found[0]


def test_scenario_4_strips_the_prefix_and_acknowledges_the_notices_that_remain(tmp_path: Path):
    facts = json.loads(_FACTS.read_text(encoding="utf-8"))
    lfp_count = sum(1 for curve in facts["curves"] if str(curve["mnemonic"]).startswith("LFP_"))
    path = tmp_path / _FIXTURE.name
    shutil.copy(_FIXTURE, path)
    tables = tmp_path / "tables"
    app = tmp_path / "app"
    tables.mkdir()
    app.mkdir()
    first = run_well(path, read_at=_WHEN, local_tables_directory=tables, app_data=app)
    assert first.identification is not None and first.ingest.dataset is not None
    group = next(item for item in first.identification.findings if item.check == "prefix_group")
    evidence = json.loads(str(group.evidence.as_dict()["stripped_matches"]))
    evidence_with = sum(1 for row in evidence if row["would_match_family"])
    evidence_without = sum(1 for row in evidence if not row["would_match_family"])
    session = first.session_load.session
    curves = first.ingest.dataset.curves
    before = session.decisions
    proposal = propose_prefix_strip(session, group, curves)
    assert session.decisions is before
    assert len(proposal.members) == lfp_count
    assert len(proposal.not_affected) == 1
    assert not str(proposal.not_affected[0].mnemonic).startswith("LFP_")
    with_family = [item for item in proposal.members if item.would_family is not None]
    without_family = [item for item in proposal.members if item.would_family is None]
    assert len(with_family) == evidence_with
    assert len(without_family) == evidence_without
    notice = next(item for item in session.findings if item.check == "mnemonic_unrecognised")
    before_ack = propose_acknowledgement(session, notice, curves)
    assert len(before_ack.not_affected) == evidence_with
    assert all(item.reason == "Removing the prefix would identify this curve" for item in before_ack.not_affected)
    assert len(before_ack.members) == lfp_count - evidence_with

    excluded_members = with_family[:3]
    excluded = frozenset(item.member_id for item in excluded_members)
    excluded_names = {item.mnemonic for item in excluded_members}
    committed = commit_batch(session, proposal, excluded=excluded, reason="vendor prefix", timestamp=_WHEN)
    save_session(committed)
    stamped = freshness(stamp_run(first), committed)
    for number in (2, 3, 4):
        assert _stage(stamped, number).state is DependencyState.STALE
    for number in (0, 1):
        assert _stage(stamped, number).state is DependencyState.CURRENT

    again = run_well(path, read_at=_WHEN, local_tables_directory=tables, app_data=app)
    assert again.identification is not None
    identified = {
        item.mnemonic: item
        for item in again.identification.curves
        if item.mnemonic in {member.mnemonic for member in with_family}
    }
    kept_names = {item.mnemonic for item in with_family} - excluded_names
    for name in kept_names:
        curve = identified[name]
        assert curve.evidence_tier is EvidenceTier.CITED
        assert curve.decision_id == committed.decisions[-1].decision_id
        assert any(step.rule == "prefix_stripped" and step.applied for step in curve.trace)
    for name in excluded_names:
        assert any(
            item.check == "mnemonic_unrecognised" and item.evidence.as_dict().get("mnemonic") == name
            for item in again.identification.findings
        )
        assert identified[name].evidence_tier is not EvidenceTier.CITED
    strip_applied = [item for item in again.applied if item.decision_id == committed.decisions[-1].decision_id]
    assert len(strip_applied) == 1
    assert any(item.check == "prefix_group" for item in again.findings)
    in_force = [
        item
        for item in again.session_load.session.decisions
        if item.decision_id == committed.decisions[-1].decision_id and item.decision_id not in again.session_load.session.held_ids
    ]
    assert len(in_force) == 1
    current = freshness(stamp_run(again), again.session_load.session)
    assert all(record.state is DependencyState.CURRENT for record in current if record.dependency_id.startswith("stage-"))

    open_notices = [item for item in again.session_load.session.findings if item.check == "mnemonic_unrecognised"]
    # outstanding is the open ones. The proposal must cover every open notice of this check.
    open_ids = {
        item.id
        for group_items in outstanding(again.session_load.session).values()
        for item in group_items
        if item.check == "mnemonic_unrecognised"
    }
    after_ack = propose_acknowledgement(again.session_load.session, open_notices[0], again.ingest.dataset.curves)
    assert {item.finding_id for item in after_ack.members} == open_ids
    assert after_ack.not_affected == ()
    open_before = _open_count(again.session_load.session)
    acknowledged = commit_batch(again.session_load.session, after_ack, reason="", timestamp=_WHEN)
    written = acknowledged.decisions[len(again.session_load.session.decisions) :]
    assert len(written) == len(after_ack.members)
    assert len({item.batch_id for item in written}) == 1
    assert _open_count(acknowledged) == open_before - len(written)
    after_fresh = freshness(stamp_run(again), acknowledged)
    assert all(record.state is DependencyState.CURRENT for record in after_fresh if record.dependency_id.startswith("stage-"))

    counts = {
        "prefix_members": len(proposal.members),
        "not_affected": len(proposal.not_affected),
        "with_family": len(with_family),
        "without_family": len(without_family),
        "excluded": len(excluded_members),
        "identified_by_strip": len(kept_names),
        "acknowledge_before_members": len(before_ack.members),
        "acknowledge_before_left_out": len(before_ack.not_affected),
        "acknowledge_after_members": len(after_ack.members),
        "acknowledge_records": len(written),
        "open_before_acknowledge": open_before,
        "open_after_acknowledge": _open_count(acknowledged),
    }
    print("SCENARIO4_COUNTS " + json.dumps(counts))
    print("SCENARIO4_DECISION " + json.dumps(json.loads(save_session(committed).read_text(encoding="utf-8"))["decisions"][0]))
    assert counts["prefix_members"] == lfp_count
    assert list(tables.iterdir()) == []
    assert list(app.iterdir()) == []
