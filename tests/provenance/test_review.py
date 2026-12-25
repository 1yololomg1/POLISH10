"""Review report, export records, and writing the read-only export. D95, D102, D17, D19."""

from __future__ import annotations

import json
import os
from pathlib import Path

import jsonschema
import pytest

from polish.decisions.apply import apply_decision, listed_options
from polish.decisions.batch import commit_batch, propose_prefix_strip
from polish.decisions.session import save_session, session_path
from polish.decisions.versions import versions_in_force
from polish.deps import freshness, stamp_run
from polish.model.findings import DecisionScope
from polish.model.states import BlockType, DependencyState, UserAction, permitted_actions
from polish.pipeline.run import run_well
from polish.provenance.describe import OutputRefused, build_report
from polish.provenance.review import (
    REVIEW_NOTICE,
    ReviewWriteFailed,
    build_review,
    export_records,
    review_permission,
    write_review,
)
from tests.pipeline.test_run_well import _choose, _finding, _las, _roots, _run, _well
from tests.pipeline.test_saved_well_reopens import _close_outstanding

_REPO = Path(__file__).resolve().parents[2]
_SCHEMA = _REPO / "polish" / "provenance" / "schema" / "review.schema.json"


def _schema() -> dict:
    return json.loads(_SCHEMA.read_text(encoding="utf-8"))


def _folder_texts(path: Path) -> tuple[str, ...]:
    return (str(path), path.as_posix(), str(path.resolve()), path.resolve().as_posix())


def _assert_no_folder(text: str, folder: Path) -> None:
    for item in _folder_texts(folder):
        assert item not in text


def _findings(document: dict) -> list[dict]:
    return [finding for group in document["findings_by_block"] for finding in group["findings"]]


def _closed_run(path: Path, tables: Path, app: Path):
    first = _run(path, tables, app)
    save_session(_close_outstanding(first.session_load.session))
    return _run(path, tables, app)


def _review_of(run, tables: Path):
    records = export_records(stamp_run(run), run.session_load.session)
    return build_review(run, run.session_load.session, records, local_tables_directory=tables), records


def test_a_changed_answer_does_not_lock_export(tmp_path: Path):
    path, tables, app = _well(tmp_path, [("GR", "GAPI"), ("DT", "US/FT")])
    first = _run(path, tables, app)
    notices = [
        item
        for item in first.session_load.session.findings
        if item.block_type is BlockType.INFORMATIONAL and permitted_actions(item.block_type)
    ]
    assert len(notices) >= 2
    session = first.session_load.session
    session = apply_decision(session, notices[0], UserAction.ACKNOWLEDGE)
    session = apply_decision(session, notices[0], UserAction.ACKNOWLEDGE)
    session = apply_decision(session, notices[1], UserAction.DEFER, reason="later")
    session = apply_decision(session, notices[1], UserAction.ACKNOWLEDGE)
    session = _close_outstanding(session)
    save_session(session)
    run = _run(path, tables, app)
    stamped = stamp_run(run)
    records = export_records(stamped, run.session_load.session)
    permission = review_permission(run.session_load.session, records)
    assert permission.allowed is True
    unfiltered = freshness(stamped, run.session_load.session)
    blocked = review_permission(run.session_load.session, unfiltered)
    assert blocked.allowed is False


def test_a_stale_answer_in_force_still_blocks_export(tmp_path: Path):
    path, tables, app = _well(tmp_path, [("APPLE", "API")])
    first = _run(path, tables, app)
    question = _finding(first.units, "unit_unresolved", "APPLE")
    saved = _choose(first.session_load.session, question, "GAPI", "gamma api units")
    save_session(saved)
    run = _run(path, tables, app)
    stamped = stamp_run(run)
    pairs = list(versions_in_force())
    name, old = pairs[0]
    pairs[0] = (name, old + "-changed")
    records = export_records(stamped, run.session_load.session, versions=tuple(pairs))
    permission = review_permission(run.session_load.session, records)
    assert permission.allowed is False
    current_ids = {item.decision_id for item in run.session_load.session.decisions}
    stale_answers = [
        record
        for record in records
        if record.dependency_id in current_ids and record.state is DependencyState.STALE
    ]
    assert stale_answers


def test_build_review_records_decisions_and_hides_folder_paths(tmp_path: Path):
    tables, app = _roots(tmp_path)
    path = tmp_path / "well.las"
    path.write_text(
        _las([("GR", "GAPI"), ("DT", "US/FT")])
        .replace("NULL. -999.25 : NULL\n", "")
        .replace("0.0 1.0 1.0\n", "0.0 -999.25 1.0\n"),
        encoding="utf-8",
        newline="\n",
    )
    first = _run(path, tables, app)
    session = first.session_load.session
    null_question = next(item for item in session.findings if item.check == "null_undeclared")
    session = apply_decision(
        session,
        null_question,
        UserAction.CHOOSE_OPTION,
        reason="the file uses -999.25",
        chosen_option="-999.25",
    )
    notice = next(item for item in session.findings if item.check == "vers_parsed_as_2")
    session = apply_decision(session, notice, UserAction.ACKNOWLEDGE)
    deferred = next(item for item in session.findings if item.check == "pass2_description_whitespace")
    session = apply_decision(session, deferred, UserAction.DEFER, reason="look at this later")
    save_session(_close_outstanding(session))
    run = _run(path, tables, app)
    report, _records = _review_of(run, tables)
    document = report.document
    jsonschema.validate(document, _schema())
    assert document["schema_version"] == "polish-review/1"
    assert document["notice"] == REVIEW_NOTICE
    null_rows = [finding for finding in _findings(document) if finding["id"] == null_question.id]
    assert len(null_rows) == 1
    assert null_rows[0]["decision"] is not None
    assert null_rows[0]["decision"]["chosen_option"] == "-999.25"
    notice_rows = [finding for finding in _findings(document) if finding["id"] == notice.id]
    assert notice_rows[0]["decision"]["action"] == "ACKNOWLEDGE"
    deferred_ids = {item["id"] for item in document["deferred"]}
    assert deferred.id in deferred_ids
    assert any(item["reason"] == "look at this later" for item in document["deferred"])
    markdown = report.markdown()
    json_text = report.json_text()
    assert "curve:source:" not in markdown
    assert "Your decision is required" not in markdown
    assert "No pass choice applies to this file." in markdown
    _assert_no_folder(markdown, tmp_path)
    _assert_no_folder(json_text, tmp_path)
    assert document["file"]["name"] == path.name
    describe = build_report(path, local_tables_directory=tables)
    assert describe.document["schema_version"] == "polish-describe/1"

    dup = tmp_path / "dup"
    dup.mkdir()
    tables2, app2 = _roots(dup)
    dup_path = dup / "dup.las"
    dup_path.write_text(
        (
            "~VERSION INFORMATION\nVERS. 2.0 : CWLS\nWRAP. NO : WRAP\n~WELL INFORMATION\n"
            "STRT.M 0.0 : START\nSTOP.M 1.0 : STOP\nSTEP.M 1.0 : STEP\nNULL. -999.25 : NULL\n"
            "~CURVE INFORMATION\nDEPT.M : DEPTH\nGR.GAPI : GAMMA\nGR.GAPI : GAMMA AGAIN\n"
            "~A\n0.0 1.0 2.0\n1.0 3.0 4.0\n"
        ),
        encoding="utf-8",
        newline="\n",
    )
    dup_run = _closed_run(dup_path, tables2, app2)
    dup_report, _dup_records = _review_of(dup_run, tables2)
    subjects = {
        finding["subject_words"]
        for finding in _findings(dup_report.document)
        if finding["subject_words"].startswith("GR (column")
    }
    assert len(subjects) >= 2
    jsonschema.validate(dup_report.document, _schema())

    strip_dir = tmp_path / "strip"
    strip_dir.mkdir()
    strip_tables, strip_app = _roots(strip_dir)
    strip_path = strip_dir / "strip.las"
    strip_path.write_text(
        _las([("LFP_GR", "GAPI"), ("LFP_NOPE", "UNK"), ("LFP_APPLE", "UNK")]),
        encoding="utf-8",
        newline="\n",
    )
    strip_first = run_well(strip_path, local_tables_directory=strip_tables, app_data=strip_app)
    group = next(item for item in strip_first.session_load.session.findings if item.check == "prefix_group")
    proposal = propose_prefix_strip(
        strip_first.session_load.session, group, strip_first.ingest.dataset.curves
    )
    family = [item for item in proposal.members if item.would_family is not None]
    assert family
    stripped = commit_batch(
        strip_first.session_load.session,
        proposal,
        excluded=frozenset({family[0].member_id}),
        reason="vendor prefix",
    )
    save_session(_close_outstanding(stripped))
    strip_run = run_well(strip_path, local_tables_directory=strip_tables, app_data=strip_app)
    strip_report, _strip_records = _review_of(strip_run, strip_tables)
    assert strip_report.document["prefix_strips"]
    assert strip_report.document["prefix_strips"][0]["excluded"]
    assert "curve:source:" not in strip_report.markdown()
    jsonschema.validate(strip_report.document, _schema())

    default_dir = tmp_path / "defaults"
    default_dir.mkdir()
    default_tables, default_app = _roots(default_dir)
    first_well = default_dir / "one.las"
    first_well.write_text(_las([("GR_MAIN", "GAPI"), ("GR_REF", "GAPI")]), encoding="utf-8", newline="\n")
    opened = run_well(first_well, local_tables_directory=default_tables, app_data=default_app)
    question = next(
        item for item in opened.session_load.session.findings if "passes" in item.evidence.as_dict()
    )
    saved_rule = apply_decision(
        opened.session_load.session,
        question,
        UserAction.CHOOSE_OPTION,
        reason="this family uses the main pass",
        chosen_option=listed_options(question)[0],
        scope=DecisionScope.LOCAL_RULE,
        app_data=default_app,
    )
    save_session(saved_rule)
    second_well = default_dir / "two.las"
    second_well.write_text(_las([("GR_MAIN", "GAPI"), ("GR_REF", "GAPI")]), encoding="utf-8", newline="\n")
    second = run_well(second_well, local_tables_directory=default_tables, app_data=default_app)
    defaults = [
        item for item in second.session_load.session.decisions if item.actor.value == "DEFAULT_APPLIED"
    ]
    assert defaults
    save_session(_close_outstanding(second.session_load.session))
    second = run_well(second_well, local_tables_directory=default_tables, app_data=default_app)
    default_report, _default_records = _review_of(second, default_tables)
    default_rows = [
        finding
        for finding in _findings(default_report.document)
        if finding["decision"] is not None and finding["decision"]["recorded_by"] == "All-wells default"
    ]
    assert default_rows
    assert "Applied" in default_report.markdown()
    jsonschema.validate(default_report.document, _schema())


def test_write_review_refuses_protected_paths_and_writes_atomically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    path, tables, app = _well(tmp_path, [("GR", "GAPI")])
    run = _closed_run(path, tables, app)
    report, _records = _review_of(run, tables)
    stored = session_path(path)
    before_bytes = path.read_bytes()
    before_mtime = path.stat().st_mtime_ns
    with pytest.raises(OutputRefused):
        write_review(report, path, stored, path)
    with pytest.raises(OutputRefused):
        write_review(report, path, stored, stored)
    json_on_session = stored.with_suffix(".md")
    with pytest.raises(OutputRefused):
        write_review(report, path, stored, json_on_session)
    copy_source = tmp_path / "copy-source"
    copy_source.mkdir()
    copy_tables, copy_app = _roots(copy_source)
    named_input = copy_source / "named.session.json"
    named_input.write_bytes(path.read_bytes())
    named_run = _closed_run(named_input, copy_tables, copy_app)
    named_report, _named_records = _review_of(named_run, copy_tables)
    with pytest.raises(OutputRefused):
        write_review(named_report, named_input, session_path(named_input), copy_source / "named.md")
    json_input_dir = tmp_path / "json-input"
    json_input_dir.mkdir()
    json_tables, json_app = _roots(json_input_dir)
    json_input = json_input_dir / "named.json"
    json_input.write_bytes(path.read_bytes())
    json_run = _closed_run(json_input, json_tables, json_app)
    json_report, _json_records = _review_of(json_run, json_tables)
    with pytest.raises(OutputRefused):
        write_review(json_report, json_input, session_path(json_input), json_input_dir / "named.md")

    markdown = tmp_path / "out" / "review.md"
    written = write_review(report, path, stored, markdown)
    assert markdown.is_file()
    json_path = markdown.with_suffix(".json")
    copy_path = markdown.with_name(markdown.stem + ".session.json")
    assert json_path.is_file()
    assert copy_path.read_bytes() == stored.read_bytes()
    jsonschema.validate(json.loads(json_path.read_text(encoding="utf-8")), _schema())
    assert path.read_bytes() == before_bytes
    assert path.stat().st_mtime_ns == before_mtime
    with pytest.raises(OutputRefused):
        write_review(report, path, stored, markdown)
    dotted = tmp_path / "15_9-19.A"
    dotted_written = write_review(report, path, stored, dotted)
    assert (tmp_path / "15_9-19.A.md").is_file()
    assert any(item.name == "15_9-19.A.md" for item in dotted_written)

    existing_md = tmp_path / "keep.md"
    existing_md.write_text("keep me\n", encoding="utf-8")
    existing_json = existing_md.with_suffix(".json")

    def boom(*_args, **_kwargs):
        raise OSError("temporary write failed")

    monkeypatch.setattr(Path, "write_bytes", boom)
    with pytest.raises(ReviewWriteFailed):
        write_review(report, path, stored, existing_md, overwrite=True)
    assert existing_md.read_text(encoding="utf-8") == "keep me\n"
    assert not existing_json.exists()
    monkeypatch.undo()

    calls = {"n": 0}
    real_replace = os.replace

    def fail_second(src, dst):
        calls["n"] += 1
        if calls["n"] == 2:
            raise OSError("file open in another program")
        return real_replace(src, dst)

    target = tmp_path / "partial.md"
    monkeypatch.setattr(os, "replace", fail_second)
    with pytest.raises(ReviewWriteFailed, match="Already replaced") as caught:
        write_review(report, path, stored, target)
    assert caught.value.replaced
    assert target.is_file()
    monkeypatch.undo()
    assert written
