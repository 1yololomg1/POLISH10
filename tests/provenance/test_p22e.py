"""Review-report wording, not-verified sentences, and version 0.1.0. D95, D100, D110.

Glossary INFORMATIONAL words: tests/governance/test_words.py
test_glossary_wording_matches_words.
Describe still names files in Not verified: tests/provenance/test_describe.py
test_each_fixture_validates_and_matches_golden_facts.
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path

import jsonschema

import polish
from polish.decisions.session import save_session, session_path
from polish.deps import freshness, stamp_run
from polish.model.states import DependencyState
from polish.model.words import WORDS
from polish.provenance.describe import _not_verified
from polish.provenance.review import build_review, export_records
from tests.pipeline.test_run_well import _roots, _run
from tests.pipeline.test_saved_well_reopens import _close_outstanding

_REPO = Path(__file__).resolve().parents[2]
_SCHEMA = _REPO / "polish" / "provenance" / "schema" / "review.schema.json"
_ENGINE_TIER_NAMES = frozenset({"CITED", "OBSERVED", "USER_DEFINED"})
_HANDLE = re.compile(r"\b(?:OD-\d+|UXC\d+|D\d+)\b")


def _schema() -> dict:
    return json.loads(_SCHEMA.read_text(encoding="utf-8"))


def _sample_well() -> str:
    rows = []
    for index in range(40):
        depth = 1000.0 + index * 0.5
        gr = -999.25 if 20 <= index <= 24 else 45.0 + index
        rows.append(f"{depth:.1f} {gr:.2f} 1.20 10.00 {120.0 + index:.2f}")
    return (
        "~VERSION INFORMATION\n"
        "VERS. 2.0 : CWLS\n"
        "WRAP. NO : WRAP\n"
        "~WELL INFORMATION\n"
        "STRT.M 1000.0 : START\n"
        "STOP.M 1019.5 : STOP\n"
        "STEP.M 0.5 : STEP\n"
        "NULL. -999.25 : NULL\n"
        "~CURVE INFORMATION\n"
        "DEPT.M : DEPTH\n"
        "GR.GAPI : GAMMA\n"
        "RM.OHMM : MUD\n"
        "APPLE.API : APPLE\n"
        "DTS.US/FT : SHEAR\n"
        "~A\n"
        + "\n".join(rows)
        + "\n"
    )


def _closed_review(tmp_path: Path):
    tables, app = _roots(tmp_path)
    path = tmp_path / "well.las"
    path.write_text(_sample_well(), encoding="utf-8", newline="\n")
    first = _run(path, tables, app)
    save_session(_close_outstanding(first.session_load.session))
    run = _run(path, tables, app)
    records = export_records(stamp_run(run), run.session_load.session)
    report = build_review(run, run.session_load.session, records, local_tables_directory=tables)
    return report, path


def test_review_markdown_uses_plain_words_and_the_gap_heading(tmp_path: Path):
    """The review Markdown uses glossary words. The JSON keeps the codes. D100, D110."""

    report, _path = _closed_review(tmp_path)
    markdown = report.markdown()
    jsonschema.validate(report.document, _schema())
    for member in WORDS:
        if member.name in _ENGINE_TIER_NAMES:
            continue
        assert re.search(rf"\b{re.escape(member.name)}\b", markdown) is None, member.name
    assert _HANDLE.search(markdown) is None
    assert "### GR, 1010.00 to 1012.00 M, 5 samples" in markdown
    assert "POLISH has no agreed limit yet for a short dropout or for a tool that was not run" in markdown
    assert "## Ingest" in markdown
    assert "## Stage 0" not in markdown
    assert "Total gamma ray (GAMMA_RAY_TOTAL)" in markdown
    assert "- Dimension:" not in markdown
    assert "Qualifiers: none recorded" not in markdown
    assert "POLISH: 0.1.0" in markdown
    assert "qualifier tokens:" in markdown


def test_every_unverified_file_has_its_own_sentence(tmp_path: Path):
    """Each file _not_verified() returns has its own review-report sentence. D110."""

    report, _path = _closed_review(tmp_path)
    markdown = report.markdown()
    sentences = {
        "null_comparison.json": (
            "How POLISH compares values with the file's NULL has not been checked against the CWLS LAS specification."
        ),
        "null_sentinels.json": (
            "The list of common NULL values POLISH warns about has not been checked against the CWLS LAS specification."
        ),
    }
    files = []
    for item in _not_verified():
        name = str(item["file"])
        if name not in files:
            files.append(name)
    assert files
    for name in files:
        expected = sentences.get(name, f"{name}: not verified.")
        assert expected in markdown
        assert name not in expected or expected == f"{name}: not verified."


def test_package_version_is_0_1_0_and_an_old_session_is_not_out_of_date(tmp_path: Path):
    """pyproject.toml and polish.__version__ agree. A 0.0.0 session stays current. D102, D110."""

    project = tomllib.loads((_REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert project["project"]["version"] == polish.__version__ == "0.1.0"
    tables, app = _roots(tmp_path)
    path = tmp_path / "well.las"
    path.write_text(_sample_well(), encoding="utf-8", newline="\n")
    first = _run(path, tables, app)
    save_session(_close_outstanding(first.session_load.session))
    stored = session_path(path)
    payload = json.loads(stored.read_text(encoding="utf-8"))
    assert payload["decisions"]
    for item in payload["decisions"]:
        item["app_version"] = "0.0.0"
    stored.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    opened = _run(path, tables, app)
    records = freshness(stamp_run(opened), opened.session_load.session)
    stale = [record for record in records if record.state is DependencyState.STALE]
    assert stale == []
