"""Display words for every code the window can show. D100, UXC2, UXC9.

The glossary's wording column is the only source. ``words`` raises for a
member that has none. Nothing falls back to the code.

Structure
---------
WORDS
    One sentence for each member of the enums the window shows.
words
    Look up that sentence.
STAGE_NAMES, structural_sentence, validation_wording, action_past, scope_sentence,
finding_kind, TRACE_TABLE_WORDS, TRACE_RULE_WORDS, trace_step_sentence,
trace_step_codes
    Stage titles, the two UXC sentences that name a stage or a rule set,
    past-tense action words for the review report, where a decision applies,
    the short kind words for a notice, a question, and a rule warning, and
    the match-trace steps in words.
"""

from __future__ import annotations

from enum import Enum

from polish.model.dataset import DepthDirection, DepthRegularity
from polish.model.findings import DecisionScope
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

# Title-case names for Stages 0-10. The shell's STAGES tuple is this list.
# UXC2's structural sentence is built from the name of the stage that refused.
STAGE_NAMES = (
    "Ingest",
    "Depth Axis",
    "Identification",
    "Units",
    "Validity",
    "Resampling",
    "Derivation",
    "Gap Filling",
    "Denoising",
    "Manifest",
    "Export",
)

# Glossary wording column, approved 3 Dec 2026 (D100). Block-type cells omit
# the trailing "Avoid …" sentence. PASSED and REFUSED_STRUCTURAL keep the
# glossary templates; validation_wording and structural_sentence fill them in.
WORDS: dict[Enum, str] = {
    CurveRole.INDEX: "Depth index",
    CurveRole.MEASURED_LOG: "Measured log",
    CurveRole.DRILLING: "Drilling measurement",
    CurveRole.ANCILLARY: "Supporting data: shown, not processed",
    CurveRole.SYNTHETIC_SOURCE: "Vendor-computed: never treated as measured",
    CurveRole.GEOMETRIC_REFERENCE: "Geometric reference (TVD)",
    CurveRole.UNKNOWN: "Role not established",
    EvidenceTier.CITED: "Identified from a published source",
    EvidenceTier.OBSERVED: "Identified from the file",
    EvidenceTier.USER_DEFINED: "User-mapped — not identified by POLISH",
    EvidenceTier.PROPOSED: "Suggested by POLISH, not confirmed",
    EvidenceTier.NO_MATCH: "Not identified",
    ProcessingEligibility.ELIGIBLE: "Can be processed",
    ProcessingEligibility.NOT_ELIGIBLE_NO_FAMILY: "Not processed: no curve family",
    ProcessingEligibility.NOT_ELIGIBLE_LOW_TIER: "Not processed: identification not confirmed",
    ProcessingEligibility.NOT_ELIGIBLE_UNIT_UNRESOLVED: "Not processed: unit not resolved",
    ProcessingEligibility.NOT_ELIGIBLE_ROLE: "Not processed: role excludes it",
    UnitInterpretation.RECOGNISED: "Unit recognised",
    UnitInterpretation.ABSENT: "No unit in the file",
    UnitInterpretation.EMPTY: "Unit field blank",
    UnitInterpretation.UNRECOGNISED: "Unit not recognised",
    UnitInterpretation.INCOMPATIBLE_WITH_FAMILY: "Unit does not fit this curve family",
    ValidationOutcome.PASSED: "Validated against rule set vX.Y",
    ValidationOutcome.PLAUSIBILITY_WARNING: "Plausibility warning",
    ValidationOutcome.HARD_VIOLATION_EXCLUDED: "Measured value excluded from processing",
    ValidationOutcome.NOT_ELIGIBLE: "Not automatically validated",
    ValidationOutcome.PENDING: "Validation pending",
    ValidationOutcome.NOT_APPLICABLE: "Validation method not applicable",
    ValidationOutcome.CHECKED_BY_DEPTH_AXIS: "Checked by Depth Axis",
    SampleStatus.MEASURED: "Measured value",
    SampleStatus.INVALID: "Outside a hard limit",
    SampleStatus.ABSENT: "No value",
    SampleStatus.CREATED: "Created by POLISH",
    SampleStatus.CHANGED: "Changed by POLISH",
    SampleStatus.RESAMPLED: "Resampled",
    OutputInclusion.PENDING_DECISION: "Keep or exclude: not decided",
    OutputInclusion.EXCLUDED: "Left out of the processed file",
    OutputInclusion.KEPT: "Kept in the processed file",
    GapClass.OUTSIDE_INTERVAL: "Outside the logged interval",
    GapClass.TOOL_ABSENCE_EVIDENCED: "Likely tool not run here (shared gap)",
    GapClass.DROPOUT: "Short dropout",
    GapClass.AMBIGUOUS: "Unexplained gap",
    GapFillOutcome.NOT_REQUESTED: "Not filled: not requested",
    GapFillOutcome.FILLED: "Filled by POLISH",
    GapFillOutcome.REFUSED: "Not filled: POLISH declined (reason shown)",
    GapFillOutcome.NOT_FILLABLE: "Cannot be filled",
    MethodOutcome.RUN: "Run",
    MethodOutcome.NOT_RUN_PRECONDITION: "This method was not run",
    MethodOutcome.NOT_RUN_NOT_REQUESTED: "Not requested",
    BlockType.INFORMATIONAL: "Notice: acknowledge or defer it before export",
    BlockType.AMBIGUOUS_INTERPRETATION: "Your decision is required",
    BlockType.RULE_DEPENDENT_WARNING: "Map explicitly to continue this analysis",
    BlockType.SCIENTIFIC_PRECONDITION_FAILURE: "This method was not run",
    BlockType.STRUCTURAL_DATA_FAILURE: "This file cannot proceed past Depth Axis",
    BlockType.EXPORT_CONFORMANCE_FAILURE: "Export is blocked until this is corrected",
    IssueDisposition.UNDISPOSITIONED: "Open",
    IssueDisposition.RESOLVED: "Resolved",
    IssueDisposition.ACCEPTED: "Acknowledged",
    IssueDisposition.DEFERRED: "Deferred",
    IssueDisposition.DECLINED_BY_POLISH: "Not done by POLISH",
    DependencyState.CURRENT: "Up to date",
    DependencyState.STALE: "Out of date: an earlier input changed",
    StageStatus.NOT_RUN: "Not run yet",
    StageStatus.RUNNING: "Running",
    StageStatus.COMPLETE: "Done",
    StageStatus.STALE: "Out of date: an earlier input changed",
    StageStatus.BLOCKED: "Blocked",
    StageStatus.REFUSED_STRUCTURAL: "This file cannot proceed past Depth Axis",
    UserAction.ACKNOWLEDGE: "Acknowledge",
    UserAction.DEFER: "Defer (reason required)",
    UserAction.CHOOSE_OPTION: "Choose (reason required)",
    UserAction.REJECT_PROPOSAL: "Reject POLISH's proposal (reason required)",
    UserAction.MAP_EXPLICITLY: "Map explicitly (reason required)",
    DepthDirection.ASCENDING: "Depth increases down the file",
    DepthDirection.DESCENDING: "Depth decreases down the file (bottom-up log)",
    DepthRegularity.REGULAR: "Evenly spaced",
    DepthRegularity.IRREGULAR: "Unevenly spaced",
}


def words(member: Enum) -> str:
    """The glossary wording for one enum member. D100.

    Raises
    ------
    KeyError
        ``member`` has no approved words. The code is not substituted.
    """

    try:
        return WORDS[member]
    except KeyError:
        raise KeyError(f"{member!r} has no display words") from None


def structural_sentence(stage_name: str) -> str:
    """UXC2 structural stop, naming the stage that refused. UXC2, D100.

    The glossary's "past Depth Axis" sentence is this rule for Stage 1, which
    is the worked example. A Stage 0 refusal names Ingest.
    """

    return f"This file cannot proceed past {stage_name}"


def validation_wording(outcome: ValidationOutcome, rule_set_version: str | None) -> str:
    """The UXC9 status sentence for one validation outcome. UXC9, D100."""

    if outcome is ValidationOutcome.PASSED:
        if not rule_set_version:
            return "PASSED (no rule-set version recorded)"
        return f"Validated against rule set v{rule_set_version}"
    return words(outcome)


def action_past(action: UserAction) -> str:
    """The past-tense words for one recorded action in the review report. D100, D95.

    ``words()`` gives the button text. The report names what was recorded.
    These sentences are not added to ``WORDS``: that table stays equal to
    the glossary.
    """

    phrases = {
        UserAction.ACKNOWLEDGE: "Acknowledged",
        UserAction.DEFER: "Deferred",
        UserAction.CHOOSE_OPTION: "Option chosen",
        UserAction.REJECT_PROPOSAL: "Proposal rejected",
        UserAction.MAP_EXPLICITLY: "Mapped explicitly",
    }
    return phrases[action]


# Short kind words for the export review and the review-report headings.
# Not added to WORDS: that table stays equal to the glossary. D100, UXC10.
_FINDING_KIND = {
    BlockType.INFORMATIONAL: ("Notice", "Notices"),
    BlockType.AMBIGUOUS_INTERPRETATION: ("Question", "Questions"),
    BlockType.RULE_DEPENDENT_WARNING: ("Rule warning", "Rule warnings"),
}


def finding_kind(block: BlockType, *, plural: bool = False) -> str:
    """The short kind word for a notice, a question, or a rule warning. D100, UXC10.

    ``plural`` is the review-report heading. The singular is the waiting row.
    """

    try:
        singular, many = _FINDING_KIND[block]
    except KeyError:
        raise KeyError(f"{block!r} has no finding-kind words") from None
    return many if plural else singular


def scope_sentence(scope: DecisionScope) -> str:
    """Where a decision applies, in the words DecisionScope already documents. D91, D103, D105."""

    phrases = {
        DecisionScope.THIS_ITEM: "This well",
        DecisionScope.LOCAL_RULE: "All wells",
        DecisionScope.DETECTED_GROUP: "This file only",
        DecisionScope.ALL_MATCHING_IN_FILE: "Every matching item in this file",
        DecisionScope.SELECTED_ITEMS: "Selected items",
    }
    return phrases[scope]


# Stage 2 trace codes, in words. A code with no entry is shown as itself. D100, D31, D110.
TRACE_TABLE_WORDS = {
    "shipped_mnemonics": "Shipped mnemonic table",
    "local_mnemonics": "Local mnemonic table",
    "unchanged_mnemonics": "Names kept as written",
    "qualifier_tokens": "Qualifier token table",
    "session_mapping": "Mapping recorded for this well",
    "vendor_prefixes": "Vendor prefix table",
    "stage_1": "Stage 1 depth",
}
TRACE_RULE_WORDS = {
    "exact": "mnemonic as written",
    "qualifier_split": "trailing qualifier removed",
    "local_shipped_clash": "local name clashes with the shipped table",
    "unchanged": "not offered for mapping",
    "similarity": "near spelling",
    "no_match": "no table entry",
    "map_explicitly": "mapped for this well",
    "prefix_strip_proposal": "prefix strip proposed",
    "prefix_stripped": "prefix removed",
    "index": "depth reference",
}


def _trace_name(book: dict[str, str], code: str) -> str:
    """The words for one trace code. An unknown or blank entry stays the code. D100."""

    text = book.get(code, "")
    if text.strip() == "":
        return code
    return text


def trace_step_sentence(table: str, entry: str, rule: str, applied: bool) -> str:
    """One match-trace step in words. The codes stay on the tooltip. D31, D100, D105, D110."""

    state = "applied" if applied else "not applied"
    table_words = _trace_name(TRACE_TABLE_WORDS, table)
    rule_words = _trace_name(TRACE_RULE_WORDS, rule)
    return f"{table_words}, {entry}, {rule_words}, {state}"


def trace_step_codes(table: str, entry: str, rule: str, applied: bool) -> str:
    """The trace codes for the tooltip: table, entry, rule, and whether it was applied. D100."""

    state = "applied" if applied else "not applied"
    return f"{table}, {entry}, {rule}, {state}"
