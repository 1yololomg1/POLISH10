"""Glossary wording cells match polish.model.words. D100, D97."""

from __future__ import annotations

import re
from enum import Enum
from pathlib import Path

import pytest

from polish.model.dataset import DepthDirection, DepthRegularity
from polish.model.states import (
    BlockType,
    CurveRole,
    DependencyState,
    EvidenceTier,
    GapClass,
    GapFillOutcome,
    IssueDisposition,
    MethodOutcome,
    OutputInclusion,
    ProcessingEligibility,
    SampleStatus,
    StageStatus,
    UnitInterpretation,
    UserAction,
    ValidationOutcome,
)
from polish.model.words import WORDS, words
from tests.governance.test_consistency import _copy, _read, _rewrite

_REPO = Path(__file__).resolve().parents[2]
_ENUMS = {
    "curve_role": CurveRole,
    "evidence_tier": EvidenceTier,
    "processing_eligibility": ProcessingEligibility,
    "unit_interpretation": UnitInterpretation,
    "validation_outcome": ValidationOutcome,
    "sample_status": SampleStatus,
    "output_inclusion": OutputInclusion,
    "gap_class": GapClass,
    "gap_fill_outcome": GapFillOutcome,
    "method_outcome": MethodOutcome,
    "block_type": BlockType,
    "issue_disposition": IssueDisposition,
    "dependency_state": DependencyState,
    "stage_status": StageStatus,
    "user_action": UserAction,
    "depth_direction": DepthDirection,
    "depth_regularity": DepthRegularity,
}


def _fail(path: Path, item: str, detail: str) -> None:
    raise AssertionError(f"{path.as_posix()}: {item}: {detail}")


def _glossary_wording(text: str) -> dict[tuple[str, str], str]:
    """Wording cells, with a trailing Avoid sentence removed. Keyed by section and code."""

    found: dict[tuple[str, str], str] = {}
    section = ""
    in_table = False
    for line in text.splitlines():
        if line.startswith("## "):
            section = line[3:].strip()
            in_table = False
            continue
        if not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if not cells or set(cells[0]) <= set("-: "):
            continue
        if cells[0] == "Value" and "Preferred user-facing wording" in cells:
            in_table = True
            continue
        if not in_table:
            continue
        match = re.fullmatch(r"`([A-Z][A-Z0-9_]*)`", cells[0])
        if match is None or len(cells) < 4:
            continue
        found[(section, match.group(1))] = re.sub(r"\.\s*Avoid\b.*$", "", cells[3]).strip()
    return found


def check_display_words(root: Path) -> None:
    """Every glossary wording cell equals WORDS, and none still says it is unspecified. D100."""

    glossary_path = root / "docs" / "governing" / "state_glossary.md"
    text = _read(glossary_path)
    if "Not specified" in text:
        _fail(glossary_path, "Not specified", "a wording cell is still unspecified")
    published = _glossary_wording(text)
    members = [member for enum in _ENUMS.values() for member in enum]
    if set(WORDS) != set(members):
        _fail(glossary_path, "WORDS", "the map is not exactly the window enums")
    for section, enum in _ENUMS.items():
        for member in enum:
            cell = published.get((section, member.name))
            sentence = words(member)
            if cell is None:
                _fail(glossary_path, member.name, "wording cell is missing")
            if cell != sentence:
                _fail(glossary_path, member.name, f"wording {cell!r} is not {sentence!r}")


def test_glossary_wording_matches_words() -> None:
    """The glossary wording column is the window's words. D100."""

    check_display_words(_REPO)


def test_words_raises_when_a_member_has_no_words() -> None:
    """A member with no sentence raises. The code is not returned. D100."""

    class _Odd(Enum):
        NOPE = "NOPE"

    with pytest.raises(KeyError, match="NOPE"):
        words(_Odd.NOPE)


def test_words_check_fails_when_a_cell_changes(tmp_path: Path) -> None:
    glossary = _copy(tmp_path, "docs/governing/state_glossary.md")
    _rewrite(glossary, _read(glossary).replace("Not run yet", "Has not started", 1))
    with pytest.raises(AssertionError, match=r"NOT_RUN"):
        check_display_words(tmp_path)
