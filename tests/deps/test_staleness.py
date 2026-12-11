"""Stamps, freshness, and the one depth-parameter declaration. D80, D102, C4, UXC3.

APPLE is the unrecognised curve the pipeline tests build. Selectors are
compared as sets, so the order a result records is not the order a session
stores.
"""

from __future__ import annotations

import ast
import inspect
from datetime import datetime, timezone
from pathlib import Path

from polish.decisions.apply import apply_decision
from polish.decisions.batch import commit_batch, propose_prefix_strip
from polish.decisions.session import save_session
from polish.decisions.versions import versions_in_force
from polish.deps import (
    ImpactSummary,
    ResultStamp,
    StampedRun,
    freshness,
    impact_summary,
    parameter_records,
    stale_stage_numbers,
    stamp_run,
)
from polish.model.findings import DecisionActor, DecisionScope
from polish.model.states import (
    CurveRole,
    DependencyRecord,
    DependencyState,
    IssueDisposition,
    StageStatus,
    UserAction,
    permitted_actions,
)
from polish.stages.runner import RegisteredStage, Runner, StageOutcome
from polish.stages.s01_depth import DerivedQuantity
from polish.stages.s03_units import declare_depth_conversion
from tests.arch.builders import source_dataset, stage_contract
from tests.pipeline.test_run_well import _choose, _finding, _las, _map, _roots, _run, _well

_WHEN = datetime(2026, 10, 29, 18, 0, tzinfo=timezone.utc)
_PUBLIC = (
    "ResultStamp",
    "StampedRun",
    "ImpactSummary",
    "stamp_run",
    "freshness",
    "parameter_records",
    "stale_stage_numbers",
    "impact_summary",
)
_PRESENTATION = ("zoom", "pan", "track-order", "track_order", "overlay", "legend", "preset")


def _records(run):
    return freshness(stamp_run(run), run.session_load.session)


def _expect_current(run, held: frozenset[str] = frozenset()) -> None:
    """Every stage is current. A held decision is stale. Anything else stops the test."""

    records = _records(run)
    assert records
    assert all(record.affects_export is True for record in records)
    unexpected = [
        (record.dependency_id, record.cause)
        for record in records
        if record.dependency_id not in held and record.state is not DependencyState.CURRENT
    ]
    assert unexpected == []
    for record in records:
        if record.dependency_id in held:
            assert record.state is DependencyState.STALE
            assert record.cause


def _stage(records, number: int):
    found = [record for record in records if record.dependency_id == f"stage-{number}"]
    assert len(found) == 1
    return found[0]


def _by_id(records, decision_id: str):
    found = [record for record in records if record.dependency_id == decision_id]
    assert len(found) == 1
    return found[0]


def test_public_names_are_the_staleness_list_and_not_presentation():
    import polish.deps as deps

    assert tuple(deps.__all__) == _PUBLIC
    for name in _PUBLIC:
        assert hasattr(deps, name)
    for name in _PUBLIC:
        assert name not in _PRESENTATION
    assert "STALE" not in IssueDisposition.__members__


def test_deps_does_not_assign_stage_status_or_run_a_stage():
    """The package reports staleness. The runner is what marks a stage. D80, D102."""

    root = Path(__file__).resolve().parents[2] / "polish" / "deps"
    forbidden = {"ingest", "classify", "identify", "interpret", "assess", "run_well", "Runner"}
    for path in sorted(root.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == "StageStatus":
                raise AssertionError(f"{path.name} names StageStatus")
            if isinstance(node, ast.Attribute) and node.attr == "StageStatus":
                raise AssertionError(f"{path.name} names StageStatus")
        for node in tree.body:
            if not isinstance(node, ast.FunctionDef) or node.name != "freshness":
                continue
            for inner in ast.walk(node):
                called = _called_name(inner)
                assert called != "declare_depth_conversion"
        for node in ast.walk(tree):
            called = _called_name(node)
            assert called not in forbidden


def _called_name(node: ast.AST) -> str | None:
    if not isinstance(node, ast.Call):
        return None
    if isinstance(node.func, ast.Name):
        return node.func.id
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return None


def test_a_run_checked_against_its_own_session_is_current(tmp_path: Path):
    """Selectors on the run's own session match the stamp. A held answer does not. D102."""

    mapped_root = tmp_path / "mapped"
    mapped_root.mkdir()
    path, tables, app = _well(mapped_root, [("APPLE", "API")])
    first = _run(path, tables, app)
    notice = _finding(first.identification, "mnemonic_unrecognised", "APPLE")
    mapped = _map(first.session_load.session, notice, "BULK_DENSITY")
    save_session(mapped)
    asked = _run(path, tables, app)
    question = _finding(asked.units, "unit_unresolved", "APPLE")
    saved = _choose(asked.session_load.session, question, "GAPI", "gamma api on the mapped curve")
    save_session(saved)
    both = _run(path, tables, app)
    _expect_current(both)
    stamp = stamp_run(both)
    assert stamp.stamps[0].answers == ()
    assert next(item for item in stamp.stamps if item.stage == 4).answers == ()
    assert next(item for item in stamp.stamps if item.stage == 4).given == frozenset()

    null_root = tmp_path / "null"
    null_root.mkdir()
    null_path = null_root / "well.las"
    null_path.write_text(_missing_null(), encoding="utf-8", newline="\n")
    opened = _run(null_path, tables, app)
    null_question = next(item for item in opened.ingest.findings if item.check == "null_undeclared")
    chosen_null = _choose(opened.session_load.session, null_question, "-999.25", "the file uses -999.25")
    save_session(chosen_null)
    null_run = _run(null_path, tables, app)
    _expect_current(null_run)
    null_stamp = next(item for item in stamp_run(null_run).stamps if item.stage == 0)
    assert null_stamp.answers == (chosen_null.decisions[-1].decision_id,)
    assert null_stamp.given == frozenset({chosen_null.decisions[-1].decision_id})

    depth_root = tmp_path / "depth"
    depth_root.mkdir()
    depth_path = depth_root / "well.las"
    depth_path.write_text(_blank_depth_unit(), encoding="utf-8", newline="\n")
    depth_first = _run(depth_path, tables, app)
    depth_question = next(item for item in depth_first.depth.findings if item.check == "depth_unit_unrecognised")
    chosen_depth = _choose(depth_first.session_load.session, depth_question, "FT", "the depth is in feet")
    save_session(chosen_depth)
    depth_run = _run(depth_path, tables, app)
    _expect_current(depth_run)
    depth_stamp = next(item for item in stamp_run(depth_run).stamps if item.stage == 1)
    assert depth_stamp.answers == (chosen_depth.decisions[-1].decision_id,)

    _expect_current(_default_well(tmp_path / "defaults", tables, app))

    reasked_root = tmp_path / "reasked"
    reasked_root.mkdir()
    reasked_path, reasked_tables, reasked_app = _well(reasked_root, [("RHOB", "GAPI")])
    warned = _run(reasked_path, reasked_tables, reasked_app)
    warning = _finding(warned.units, "unit_incompatible_with_family", "RHOB")
    mapped_rhob = _map(
        warned.session_load.session,
        warning,
        "SONIC_COMPRESSIONAL",
        role=CurveRole.MEASURED_LOG.value,
    )
    save_session(mapped_rhob)
    reasked = _run(reasked_path, reasked_tables, reasked_app)
    held_id = mapped_rhob.decisions[-1].decision_id
    assert held_id in reasked.session_load.session.held_ids
    assert reasked.reasked[0].decision_id == held_id
    stage2 = next(item for item in stamp_run(reasked).stamps if item.stage == 2)
    assert held_id in stage2.answers
    assert held_id not in stage2.given
    _expect_current(reasked, held=frozenset({held_id}))

    strip_root = tmp_path / "strip"
    strip_root.mkdir()
    strip_path, strip_tables, strip_app = _well(strip_root, [("LFP_GR", "GAPI")])
    opened_strip = _run(strip_path, strip_tables, strip_app)
    group = next(item for item in opened_strip.identification.findings if item.check == "prefix_group")
    proposal = propose_prefix_strip(opened_strip.session_load.session, group, opened_strip.ingest.dataset.curves)
    chosen_strip = commit_batch(
        opened_strip.session_load.session,
        proposal,
        reason="vendor prefix",
        timestamp=_WHEN,
    )
    save_session(chosen_strip)
    strip_run = _run(strip_path, strip_tables, strip_app)
    _expect_current(strip_run)
    strip_id = chosen_strip.decisions[-1].decision_id
    stage2_strip = next(item for item in stamp_run(strip_run).stamps if item.stage == 2)
    assert stage2_strip.answers.count(strip_id) == 1
    assert strip_id in stage2_strip.given


def test_a_default_pass_stays_current_after_an_acknowledgement(tmp_path: Path):
    tables, app = _roots(tmp_path)
    run = _default_well(tmp_path / "second", tables, app)
    default = next(
        item for item in run.session_load.session.decisions if item.actor is DecisionActor.DEFAULT_APPLIED
    )
    finding = next(item for item in run.session_load.session.findings if item.check == "vers_parsed_as_2")
    updated = apply_decision(run.session_load.session, finding, UserAction.ACKNOWLEDGE)
    save_session(updated)
    assert any(item.decision_id == default.decision_id for item in updated.decisions)
    records = freshness(stamp_run(run), updated)
    assert all(
        record.state is DependencyState.CURRENT
        for record in records
        if record.dependency_id.startswith("stage-")
    )
    assert _by_id(records, default.decision_id).state is DependencyState.CURRENT


def test_an_acknowledgement_does_not_make_a_stage_stale(tmp_path: Path):
    path, tables, app = _well(tmp_path, [("APPLE", "API")])
    run = _run(path, tables, app)
    finding = next(
        item
        for item in run.session_load.session.findings
        if item.stage == 4 and UserAction.ACKNOWLEDGE in permitted_actions(item.block_type)
    )
    updated = apply_decision(run.session_load.session, finding, UserAction.ACKNOWLEDGE)
    save_session(updated)
    records = freshness(stamp_run(run), updated)
    assert all(
        record.state is DependencyState.CURRENT
        for record in records
        if record.dependency_id.startswith("stage-")
    )
    new_id = updated.decisions[-1].decision_id
    assert _by_id(records, new_id).state is DependencyState.CURRENT


def test_selector_order_does_not_make_a_stage_stale(tmp_path: Path):
    path, tables, app = _well(tmp_path, [("PEAR", "API"), ("APPLE", "API")])
    first = _run(path, tables, app)
    apple = _finding(first.identification, "mnemonic_unrecognised", "APPLE")
    pear = _finding(first.identification, "mnemonic_unrecognised", "PEAR")
    session = _map(first.session_load.session, apple, "BULK_DENSITY")
    session = _map(session, pear, "GAMMA_RAY_TOTAL")
    save_session(session)
    run = _run(path, tables, app)
    apple_id = session.decisions[0].decision_id
    pear_id = session.decisions[1].decision_id
    stage2 = next(item for item in stamp_run(run).stamps if item.stage == 2)
    assert stage2.answers.index(pear_id) < stage2.answers.index(apple_id)
    assert tuple(item.decision_id for item in run.session_load.session.decisions) == (apple_id, pear_id)
    assert stage2.answers != tuple(item.decision_id for item in run.session_load.session.decisions)
    _expect_current(run)


def test_an_applied_answer_whose_question_is_gone_stays_current(tmp_path: Path):
    path, tables, app = _well(tmp_path, [("APPLE", "API")])
    first = _run(path, tables, app)
    question = _finding(first.units, "unit_unresolved", "APPLE")
    saved = _choose(first.session_load.session, question, "GAPI", "gamma api units")
    save_session(saved)
    run = _run(path, tables, app)
    decision_id = saved.decisions[-1].decision_id
    assert any(item.decision_id == decision_id for item in run.applied)
    assert not any(
        item.check == "unit_unresolved" and item.evidence.as_dict().get("mnemonic") == "APPLE"
        for item in run.units.findings
    )
    assert _by_id(_records(run), decision_id).state is DependencyState.CURRENT


def test_a_changed_table_version_makes_the_stamp_stale_and_does_not_rewrite_the_answer(tmp_path: Path):
    path, tables, app = _well(tmp_path, [("APPLE", "API")])
    first = _run(path, tables, app)
    question = _finding(first.units, "unit_unresolved", "APPLE")
    saved = _choose(first.session_load.session, question, "GAPI", "gamma api units")
    save_session(saved)
    run = _run(path, tables, app)
    decision = run.session_load.session.decisions[-1]
    before = decision.versions_in_force
    stamped = stamp_run(run)
    pairs = list(versions_in_force())
    name, old = pairs[0]
    new = old + "-changed"
    pairs[0] = (name, new)
    records = freshness(stamped, run.session_load.session, versions=tuple(pairs))
    built = {item.decision_id for item in run.session_load.session.decisions}
    checked = [
        record
        for record in records
        if record.dependency_id.startswith("stage-") or record.dependency_id in built
    ]
    assert checked
    assert all(record.state is DependencyState.STALE for record in checked)
    for record in checked:
        assert name in record.cause
        assert old in record.cause
        assert new in record.cause
    assert decision.versions_in_force == before
    wrong = list(pairs)
    wrong[0] = ("not-a-table", new)
    try:
        freshness(stamped, run.session_load.session, versions=tuple(wrong))
    except ValueError:
        return
    raise AssertionError("A version name that is not in force was accepted.")


def test_a_superseded_unit_choice_is_stale_and_the_mapping_stays_current(tmp_path: Path):
    path, tables, app = _well(tmp_path, [("APPLE", "API")])
    first = _run(path, tables, app)
    notice = _finding(first.identification, "mnemonic_unrecognised", "APPLE")
    mapped = _map(first.session_load.session, notice, "BULK_DENSITY")
    save_session(mapped)
    asked = _run(path, tables, app)
    question = _finding(asked.units, "unit_unresolved", "APPLE")
    saved = _choose(asked.session_load.session, question, "GAPI", "gamma api on the mapped curve")
    save_session(saved)
    run = _run(path, tables, app)
    mapping_id = mapped.decisions[-1].decision_id
    unit_id = saved.decisions[-1].decision_id
    session = run.session_load.session
    unit = next(item for item in session.decisions if item.decision_id == unit_id)
    finding = next(item for item in session.findings if item.id == unit.finding_id)
    disposition = unit.disposition
    updated = _choose(session, finding, "API", "api gravity instead")
    save_session(updated)
    records = freshness(stamp_run(run), updated)
    assert _by_id(records, mapping_id).state is DependencyState.CURRENT
    kept = next(item for item in updated.decisions if item.decision_id == unit_id)
    assert kept.disposition == disposition
    stale = _by_id(records, unit_id)
    assert stale.state is DependencyState.STALE
    new_id = updated.decisions[-1].decision_id
    assert unit_id in stale.cause and new_id in stale.cause
    assert _by_id(records, new_id).state is DependencyState.CURRENT


def test_a_step_derived_in_feet_is_stale_under_metres_and_current_under_feet():
    step = DerivedQuantity("observed_step", "0.5", "FT")
    depth = _depth(step)
    assert parameter_records(depth, None) == ()
    feet = parameter_records(depth, "FT")
    assert len(feet) == 1
    assert feet[0].dependency_id == "observed_step"
    assert feet[0].state is DependencyState.CURRENT
    assert feet[0].cause == ""
    assert feet[0].affects_export is True
    declaration = declare_depth_conversion(step, "M")
    metres = parameter_records(depth, "M")
    assert len(metres) == 2
    assert metres[0].state is DependencyState.STALE
    assert metres[0].cause == declaration.reason
    assert metres[1].dependency_id == "stage-1"
    assert metres[1].state is DependencyState.STALE
    assert metres[1].cause == declaration.reason
    assert metres[1].affects_export is True


def test_stale_stage_numbers_are_what_the_runner_refuses_to_call(tmp_path: Path):
    stale = parameter_records(_depth(DerivedQuantity("observed_step", "0.5", "FT")), "M")[-1]
    assert stale.dependency_id == "stage-1"
    record_stage = DependencyRecord("stage-4", DependencyState.STALE, True, "decision dec-x changed")
    assert stale_stage_numbers((record_stage,)) == frozenset({4})
    assert stale_stage_numbers((stale,)) == frozenset({1})
    parameter = DependencyRecord("observed_step", DependencyState.STALE, True, "a step changed")
    assert stale_stage_numbers((parameter,)) == frozenset()
    path = tmp_path / "in.las"
    path.write_bytes(b"~V\n")
    called: list[int] = []

    def run(_context: object) -> StageOutcome:
        called.append(1)
        return StageOutcome(StageStatus.COMPLETE, ())

    def unmet(_context: object) -> tuple[str, ...]:
        return ()

    stages = (
        RegisteredStage(stage_contract(4), run, unmet),
        RegisteredStage(stage_contract(5, depends_on=(4,)), run, unmet),
    )
    results = Runner(stages).run(source_dataset(path), upstream_stale=stale_stage_numbers((record_stage,)))
    assert called == []
    assert results[0].status is StageStatus.STALE
    assert results[1].status is StageStatus.STALE


def test_impact_summary_names_the_trigger_and_the_recovery(tmp_path: Path):
    path, tables, app = _well(tmp_path, [("APPLE", "API")])
    first = _run(path, tables, app)
    question = _finding(first.units, "unit_unresolved", "APPLE")
    saved = _choose(first.session_load.session, question, "GAPI", "gamma api units")
    records = freshness(stamp_run(first), saved)
    decision_id = saved.decisions[-1].decision_id
    summary = impact_summary(decision_id, records)
    assert isinstance(summary, ImpactSummary)
    assert summary.trigger == decision_id
    assert 4 in summary.stages
    assert 0 not in summary.stages
    assert summary.decision_count == len(summary.decisions)
    assert summary.data_altered == "No data has been altered"
    assert summary.export_blocked is True
    assert "re-run stage 4" in summary.recovery
    assert decision_id not in summary.decisions
    assert list(inspect.signature(stamp_run).parameters) == ["well_run"]
    assert isinstance(stamp_run(first), StampedRun)
    assert isinstance(stamp_run(first).stamps[0], ResultStamp)


def _default_well(directory: Path, tables: Path, app: Path):
    directory.mkdir(parents=True, exist_ok=True)
    first = directory / "first.las"
    second = directory / "second.las"
    body = _las([("GR_MAIN", "GAPI"), ("GR_REF", "GAPI")])
    first.write_text(body, encoding="utf-8", newline="\n")
    opened = _run(first, tables, app)
    question = next(item for item in opened.identification.findings if item.check == "pass_default")
    saved = apply_decision(
        opened.session_load.session,
        question,
        UserAction.CHOOSE_OPTION,
        reason="use the main pass on every well",
        chosen_option="main pass",
        scope=DecisionScope.LOCAL_RULE,
        app_data=app,
        timestamp=_WHEN,
    )
    save_session(saved)
    second.write_text(body, encoding="utf-8", newline="\n")
    run = _run(second, tables, app)
    assert any(item.actor is DecisionActor.DEFAULT_APPLIED for item in run.session_load.session.decisions)
    return run


def _depth(step: DerivedQuantity):
    return type(
        "Depth",
        (),
        {
            "declared_step": None,
            "observed_step": step,
            "corrected_step": None,
            "recorded_strt": None,
            "recorded_stop": None,
            "displacement": None,
            "primary_standard_step": None,
        },
    )()


def _missing_null() -> str:
    return (
        "~VERSION INFORMATION\nVERS. 2.0 : CWLS\nWRAP. NO : WRAP\n"
        "~WELL INFORMATION\nSTRT.M 0.0 : START\nSTOP.M 1.0 : STOP\nSTEP.M 1.0 : STEP\n"
        "~CURVE INFORMATION\nDEPT.M : DEPTH\nGR.GAPI : GAMMA\n~A\n"
        "0.0 -999.25\n1.0 40.0\n"
    )


def _blank_depth_unit() -> str:
    return (
        "~VERSION INFORMATION\n"
        "VERS. 2.0 : CWLS\n"
        "WRAP. NO : WRAP\n"
        "~WELL INFORMATION\n"
        "STRT.FT 0.0 : START\n"
        "STOP.FT 1.0 : STOP\n"
        "STEP.FT 0.5 : STEP\n"
        "NULL. -999.25 : NULL\n"
        "~CURVE INFORMATION\n"
        "DEPT. : DEPTH\n"
        "GR.GAPI : GAMMA\n"
        "~A\n"
        "0.0 1.0\n"
        "0.5 2.0\n"
        "1.0 3.0\n"
    )
