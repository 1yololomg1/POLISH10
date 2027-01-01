"""Scenario 3: a unit answer recorded after Stage 4 has run. D80, D102, UXC3.

The kept validity result is not recomputed. Export stays blocked while the
stage is stale, and a later run on purpose is what clears it.
"""

from __future__ import annotations

import inspect

from polish.decisions.session import save_session
from polish.deps import freshness, stamp_run
from polish.model.states import DependencyState, IssueDisposition, export_permission
from tests.pipeline.test_run_well import _choose, _finding, _run, _well


def test_a_unit_answer_makes_stage_4_stale_until_the_well_is_run_again(tmp_path):
    path, tables, app = _well(tmp_path, [("APPLE", "API")])
    plain = _run(path, tables, app)
    assert plain.validity is not None
    kept = plain.validity
    kept_gaps = tuple(curve.gaps for curve in kept.curves)
    question = _finding(plain.units, "unit_unresolved", "APPLE")
    saved = _choose(plain.session_load.session, question, "GAPI", "gamma api units")
    save_session(saved)
    decision_id = saved.decisions[-1].decision_id
    records = freshness(stamp_run(plain), saved)
    stage4 = _stage(records, 4)
    assert stage4.state is DependencyState.STALE
    assert stage4.affects_export is True
    assert decision_id in stage4.cause
    assert _stage(records, 0).state is DependencyState.CURRENT
    assert _stage(records, 1).state is DependencyState.CURRENT
    assert tuple(curve.gaps for curve in kept.curves) == kept_gaps
    for before, curve in zip(kept_gaps, kept.curves, strict=True):
        assert curve.gaps is before
    assert "STALE" not in IssueDisposition.__members__
    permission = export_permission((), records)
    assert permission.allowed is False
    assert any(decision_id in reason for reason in permission.reasons)
    assert list(inspect.signature(export_permission).parameters) == ["findings", "dependency_states"]

    again = _run(path, tables, app)
    cleared = _stage(freshness(stamp_run(again), again.session_load.session), 4)
    assert cleared.state is DependencyState.CURRENT
    assert again.validity is not kept
    for before, curve in zip(kept_gaps, kept.curves, strict=True):
        assert curve.gaps is before
    assert any(item.decision_id == decision_id for item in again.session_load.session.decisions)


def _stage(records, number: int):
    found = [record for record in records if record.dependency_id == f"stage-{number}"]
    assert len(found) == 1
    return found[0]
