"""Stage lines use glossary words, not the raw codes. D100, D98."""

from __future__ import annotations

import re

from polish.model.dataset import DepthDirection, DepthRegularity
from polish.model.states import StageStatus, ValidationOutcome
from polish.model.words import words
from polish.pipeline.run import stage_line
from polish.stages.s01_depth import DepthAxisResult, DerivedQuantity
from polish.stages.s04_validity import ValidityResult


def _codes(*enums: type) -> tuple[str, ...]:
    return tuple(member.value for enum in enums for member in enum)


def test_stage_1_and_stage_4_lines_do_not_print_the_codes() -> None:
    depth = DepthAxisResult(
        status=StageStatus.COMPLETE,
        findings=(),
        direction=DepthDirection.ASCENDING,
        regularity=DepthRegularity.REGULAR,
        declared_step=DerivedQuantity("declared_step", "0.1524", "M"),
        observed_step=None,
        corrected_step=None,
        recorded_strt=None,
        recorded_stop=None,
        displacement=None,
        alias=None,
        primary_standard_step=None,
        depth_unit="M",
        depth_unit_decision_id=None,
    )
    line = stage_line(1, depth)
    assert line == "Stage 1: Depth increases down the file. Evenly spaced. Step 0.1524 M."
    banned = _codes(DepthDirection, DepthRegularity, ValidationOutcome)
    assert not any(re.search(rf"\b{re.escape(code)}\b", line) for code in banned)

    unset = DepthAxisResult(
        status=StageStatus.COMPLETE,
        findings=(),
        direction=None,
        regularity=None,
        declared_step=None,
        observed_step=None,
        corrected_step=None,
        recorded_strt=None,
        recorded_stop=None,
        displacement=None,
        alias=None,
        primary_standard_step=None,
        depth_unit=None,
        depth_unit_decision_id=None,
    )
    missing = stage_line(1, unset)
    assert missing == "Stage 1: Direction not set. Regularity not set. Step not set."
    assert not any(re.search(rf"\b{re.escape(code)}\b", missing) for code in banned)

    empty = ValidityResult(
        status=StageStatus.COMPLETE,
        findings=(),
        curves=(),
        library_version="v1",
    )
    assert stage_line(4, empty) == "Stage 4: no curves"

    class _Curve:
        def __init__(self, outcome: ValidationOutcome, version: str | None) -> None:
            self.outcome = outcome
            self.rule_set_version = version

    grouped = ValidityResult(
        status=StageStatus.COMPLETE,
        findings=(),
        curves=(
            _Curve(ValidationOutcome.PASSED, "1"),
            _Curve(ValidationOutcome.NOT_ELIGIBLE, None),
            _Curve(ValidationOutcome.NOT_ELIGIBLE, None),
        ),
        library_version="v1",
    )
    grouped_line = stage_line(4, grouped)
    assert grouped_line == (
        "Stage 4: Validated against rule set v1: 1 curve; Not automatically validated: 2 curves"
    )
    assert not any(re.search(rf"\b{re.escape(code)}\b", grouped_line) for code in banned)
    assert words(ValidationOutcome.NOT_ELIGIBLE) == "Not automatically validated"
