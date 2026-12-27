"""Sentences the window builds around the glossary words. D100, UXC1, UXC2, UXC9.

The words come from the glossary through ``polish.model.words`` (D100).
This module keeps the block sentence (a structural stop names its own stage),
the export effect, and what each action does. It does not invent a sentence
for a code.
"""

from __future__ import annotations

from polish.model.states import BlockType, GapClass, IssueDisposition, SampleStatus, UserAction
from polish.model.words import STAGE_NAMES, scope_sentence, structural_sentence, validation_wording, words

__all__ = [
    "ACTION_ORDER",
    "ACTION_RESULT",
    "BLOCK_WORDING",
    "EXPORT_EFFECT",
    "NO_MNEMONIC",
    "NO_OPTIONS",
    "STAGE_NAMES",
    "VIEW_ONLY",
    "block_sentence",
    "structural_sentence",
    "validation_wording",
    "words",
    "COVERAGE_NOT_RUN",
    "NO_CURVE_OF_THAT_KIND",
    "NO_WATER_SATURATION_FAMILY",
    "COVERAGE_DETAIL",
    "NO_FAMILY",
    "FAMILY_NAME_NOT_IN_THE_TABLE",
    "other_header",
    "stack_header",
    "coverage_legend",
    "coverage_gutter_sentence",
    "coverage_hover",
    "coverage_gap_names",
    "curve_header_tip",
    "CURVE_HIDDEN",
    "EMPTY_SLOT_IS_NOT_OUTSIDE",
    "NO_DECISION_FOR_CURVE",
    "NO_DECISION_FOR_ITEM",
    "NO_SESSION_OPEN",
    "REPLACED_BY_LATER",
    "HELD_EVIDENCE_CHANGED",
    "LEFT_OUT_OF_DECISION",
    "NO_USER_ACTION",
    "NO_OPTION_CHOSEN",
    "SELECT_A_SAMPLE",
    "WHOLE_FILE",
    "NO_MEASURED_SAMPLES",
    "GO_TO_NO_TRACKS",
    "GO_TO_NO_SAMPLES",
    "GO_TO_NO_INTERVAL",
    "GO_TO_WHOLE_FILE",
    "REFUSAL_RESULT_STRUCTURAL",
    "REFUSAL_RESULT_KEPT",
    "REFUSAL_RESULT_GAP",
    "REFUSAL_GAP_TITLE",
    "NOT_VALIDATED_COUNT",
    "NOT_VALIDATED_GROUP_REASON",
    "REFUSALS_NONE",
    "REFUSAL_INTERVAL",
    "REFUSAL_REASON",
    "REFUSAL_RESULT_LABEL",
    "REFUSAL_EXPORT",
    "CHOSEN_UNIT_NOT_RECORDED",
    "UNIT_NOT_RECORDED",
    "chosen_unit_label",
    "values_left_off_log",
    "scope_sentence",
    "TRACE_TABLE_WORDS",
    "TRACE_RULE_WORDS",
    "trace_step_sentence",
    "trace_step_codes",
]


def block_sentence(block: BlockType, stage_name: str) -> str:
    """The sentence shown for one finding. UXC2, D100.

    A structural finding uses ``structural_sentence`` with its own stage.
    """

    if block is BlockType.STRUCTURAL_DATA_FAILURE:
        return structural_sentence(stage_name)
    return BLOCK_WORDING[block]


# state_glossary.md, block_type table, without the trailing "Avoid …" sentence.
# STRUCTURAL_DATA_FAILURE here is the Stage 1 template. Display goes through
# block_sentence so a refusal at another stage names that stage.
BLOCK_WORDING = {block: words(block) for block in BlockType}

# state_glossary.md, "Block type, actions, disposition, export" table, Export effect column.
EXPORT_EFFECT = {
    BlockType.INFORMATIONAL: "Blocks only until dispositioned",
    BlockType.AMBIGUOUS_INTERPRETATION: "Blocks until dispositioned; deferrals listed in the export",
    BlockType.RULE_DEPENDENT_WARNING: "Blocks until dispositioned",
    BlockType.SCIENTIFIC_PRECONDITION_FAILURE: "Does not block export; recorded in refusals",
    BlockType.STRUCTURAL_DATA_FAILURE: "Blocks export; workflow stops at that stage",
    BlockType.EXPORT_CONFORMANCE_FAILURE: "Blocks until the condition no longer holds",
}

# Same table, Resulting disposition column.
ACTION_RESULT = {
    UserAction.ACKNOWLEDGE: IssueDisposition.ACCEPTED,
    UserAction.DEFER: IssueDisposition.DEFERRED,
    UserAction.CHOOSE_OPTION: IssueDisposition.RESOLVED,
    UserAction.REJECT_PROPOSAL: IssueDisposition.RESOLVED,
    UserAction.MAP_EXPLICITLY: IssueDisposition.RESOLVED,
}

# The order actions are listed in. Not a recommendation.
ACTION_ORDER = (
    UserAction.CHOOSE_OPTION,
    UserAction.MAP_EXPLICITLY,
    UserAction.ACKNOWLEDGE,
    UserAction.REJECT_PROPOSAL,
    UserAction.DEFER,
)

VIEW_ONLY = "View only. No disposition clears this finding."
NO_OPTIONS = "Choose is not offered: this finding lists no options."
NO_MNEMONIC = "Map explicitly is not offered: this finding is not about one named curve."
CHOOSE_THROUGH_BATCH = "Choose through the batch review (B)."
NO_BATCH = "No batch for this item."
BATCH_BUTTON = "Batch review (B)"
THIS_FILE_ONLY = "This file only. No other well is changed."
REASON_REQUIRED_INLINE = "Not recorded. A reason is required."
RERUN_BEFORE_BATCH = "Re-run first (Ctrl+R): an earlier answer changes these items."
DEPTH_OUT_OF_DATE = "Out of date: an earlier input changed. "
TRACKS_OUT_OF_DATE = "Out of date: an earlier input changed. These tracks are from the last run."
HEADER_OUT_OF_DATE = " (out of date)"
STAYS_NOT_IDENTIFIED = "stays not identified"
CANCEL_BATCH = "Cancel"


def strip_batch_line(prefix: str) -> str:
    """The queue line that points a prefix group at the review. D103, UXC4."""

    return f"Strip {prefix} from these curves: batch review (B)."


def strip_action(prefix: str) -> str:
    """The strip review's action line. D103, UXC4."""

    return f"Strip the prefix {prefix} and look the names up again"


def strip_why(prefix: str, version: str) -> str:
    """Why the prefix group's curves belong together. D103, UXC4."""

    return f"They share the recognised prefix {prefix} (vendor prefix table, version {version})."


def acknowledge_action() -> str:
    """The acknowledgement review's action line. D103, UXC4."""

    return "Acknowledge these items"


def acknowledge_why(block_words: str, stage: str, stage_name: str) -> str:
    """Why like notices belong together. D103, UXC4."""

    return f"They are the same kind of notice: {block_words}, from Stage {stage} {stage_name}."


def strip_member_line(mnemonic: str, family: str | None, matched: str | None, role_words: str | None) -> str:
    """One strip row. A member with no family stays not identified. D103, UXC4."""

    if family is None:
        return f"{mnemonic} → {STAYS_NOT_IDENTIFIED}"
    return f"{mnemonic} → {family} ({matched}), {role_words}"


def apply_curves(count: int) -> str:
    """The strip commit button. D103, UXC4."""

    return f"Apply to {count} curves"


def acknowledge_items(count: int) -> str:
    """The acknowledgement commit button. D103, UXC4."""

    return f"Acknowledge {count} items"


def not_affected_heading(count: int) -> str:
    """The disclosure for curves or notices the batch leaves as they are. D103, UXC4."""

    return f"Not affected ({count})"


def batch_count(kind_curves: bool, count: int) -> str:
    """The exact member count. D103, UXC4."""

    noun = "curves" if kind_curves else "items"
    return f"{count} {noun}"


def strip_count(members: int, identified: int) -> str:
    """How many curves the strip identifies, and how many stay not identified. D103, UXC4.

    ``identified`` is the members whose stripped name has a family.
    """

    staying = members - identified
    return f"{members} curves: stripping identifies {identified}; {staying} stay not identified."


# Coverage strip sentences. State names inside them are glossary words (D100, D104).
COVERAGE_NOT_RUN = "No coverage: validity did not run."
NO_CURVE_OF_THAT_KIND = "No curve of that kind is in the file."
NO_WATER_SATURATION_FAMILY = "POLISH has no water-saturation family yet, so it cannot find Sw."
COVERAGE_DETAIL = "Invalid values and other detail are in the hover readout of the log tracks."
NO_FAMILY = "No family"
FAMILY_NAME_NOT_IN_THE_TABLE = "The family name is not in the table."


def other_header(count: int) -> str:
    """The opening stack's header. D104."""

    return f"Other {count}"


def stack_header(count: int) -> str:
    """Header of a stack the user made. D104."""

    return f"{count} curves"


def coverage_gutter_sentence() -> str:
    """Created, changed, and resampled as one sentence. D100, D104.

    The legend's black-gutter row shows this. The three names are glossary
    words, joined here and nowhere else.
    """

    created = words(SampleStatus.CREATED)
    changed = words(SampleStatus.CHANGED)
    resampled = words(SampleStatus.RESAMPLED)
    return f"{created}, {changed}, and {resampled}."


def coverage_legend() -> str:
    """The full legend text, kept as the legend's tooltip. D100, D104, UXC6.

    The visible legend is four swatch rows. This paragraph still names every
    gap class and where the finer detail lives, so a hover can say it.
    The body does not separate created, changed, resampled, and invalid.
    The last sentence says where that detail is.
    """

    gap_names = ", ".join(
        words(item) for item in (GapClass.AMBIGUOUS, GapClass.DROPOUT, GapClass.TOOL_ABSENCE_EVIDENCED)
    )
    changed_names = ", ".join(
        words(item) for item in (SampleStatus.CREATED, SampleStatus.CHANGED, SampleStatus.RESAMPLED)
    )
    return (
        f"{words(SampleStatus.MEASURED)}: solid in the curve colour. "
        f"{gap_names}: diagonal lines. "
        f"{words(GapClass.OUTSIDE_INTERVAL)}: blank. "
        f"{changed_names}: black edge. "
        f"{COVERAGE_DETAIL} "
        f"{EMPTY_SLOT_IS_NOT_OUTSIDE}"
    )


def coverage_hover(name: str, depth: str, unit: str, states: str) -> str:
    """The curve or the stack, the depth, and the state words. D100, D104."""

    place = f"depth {depth}"
    if unit:
        place = f"{place} {unit}"
    return f"{name}, {place}, {states}"


def coverage_gap_names(names: tuple[str, ...]) -> str:
    """Members with a gap at one row: five names, then how many remain. D104."""

    if not names:
        return ""
    shown = names[:5]
    rest = len(names) - len(shown)
    listed = ", ".join(shown)
    if rest:
        return f"{listed} and {rest} more"
    return listed


def curve_header_tip(mnemonic: str, slot: str, family_words: str) -> str:
    """Full mnemonic, slot name, and family words. D104."""

    return f"{mnemonic}\n{slot}\n{family_words}"


# Track and record sentences. The glossary words stay in words(). D105, D100, C7.
CURVE_HIDDEN = "This curve is hidden."
EMPTY_SLOT_IS_NOT_OUTSIDE = (
    "An empty slot has a grey italic header and a light grey outline. That is not outside the logged interval."
)
INVALID_VALUE_MARK = "An x mark is an invalid value."
NO_DECISION_FOR_CURVE = "No decision recorded for this curve."
NO_DECISION_FOR_ITEM = "No decision recorded for this item yet."
NO_SESSION_OPEN = "No session is open for this file, so no decision can be recorded."
REPLACED_BY_LATER = "Replaced by a later decision."
HELD_EVIDENCE_CHANGED = "Held: the evidence changed after this was recorded."
LEFT_OUT_OF_DECISION = "This curve was left out of that decision."
NO_USER_ACTION = "No user action."
NO_OPTION_CHOSEN = "No option was chosen."
SELECT_A_SAMPLE = "Select a sample on a track."
WHOLE_FILE = "the whole file"
NO_MEASURED_SAMPLES = "no measured samples"
GO_TO_NO_TRACKS = "No tracks are drawn for this file."
GO_TO_NO_SAMPLES = "This curve has no measured samples, so there is no depth to go to."
GO_TO_NO_INTERVAL = "Validity has not run, so this curve's measured interval is not known."
GO_TO_WHOLE_FILE = "This item is about the whole file, so it has no single depth."
REFUSAL_RESULT_STRUCTURAL = (
    "No tracks are drawn for this file. POLISH changed no values, and the file on disk is unchanged."
)
REFUSAL_RESULT_KEPT = "Original samples are unchanged and stay visible."
REFUSAL_RESULT_GAP = "The gap stays open. Original samples are unchanged and stay visible."
REFUSAL_GAP_TITLE = "Interior gap on {mnemonic} will not be filled"
NOT_VALIDATED_COUNT = "Not automatically validated: {n} curves"
NOT_VALIDATED_GROUP_REASON = "{reason}. Evidence that would make them eligible: {evidence}"
REFUSALS_NONE = "POLISH declined nothing in this file."
REFUSAL_INTERVAL = "Interval"
REFUSAL_REASON = "Reason"
REFUSAL_RESULT_LABEL = "Result"
REFUSAL_EXPORT = "Export effect"
CHOSEN_UNIT_NOT_RECORDED = "Chosen unit not recorded"
UNIT_NOT_RECORDED = "not recorded"


def chosen_unit_label(unit: str) -> str:
    """The axis label when Stage 3 applied a unit choice. C7.3, D105.

    The plotted values are not converted. The label says the unit was chosen.
    """

    return f"{unit} (chosen)"


def values_left_off_log(count: int) -> str:
    """How many values a log axis does not draw. D105, F7."""

    if count == 1:
        return "1 value at or below zero is left off this log axis."
    return f"{count} values at or below zero are left off this log axis."


# Stage 2 trace codes, in words. A code with no entry is shown as itself. D100, D31.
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
    """One match-trace step in words. The codes stay on the tooltip. D31, D100, D105."""

    state = "applied" if applied else "not applied"
    table_words = _trace_name(TRACE_TABLE_WORDS, table)
    rule_words = _trace_name(TRACE_RULE_WORDS, rule)
    return f"{table_words}, {entry}, {rule_words}, {state}"


def trace_step_codes(table: str, entry: str, rule: str, applied: bool) -> str:
    """The trace codes for the tooltip: table, entry, rule, and whether it was applied. D100."""

    state = "applied" if applied else "not applied"
    return f"{table}, {entry}, {rule}, {state}"


# Export review. D79, D83, D100, UXC10. Counts of one use "has" and "reason".
REVIEW_NONE = "Nothing to review yet."
REVIEW_DONE = "Review completed: every item has a disposition."
EXPORT_PERMITTED = "Export permitted."
EXPORT_PROFILE_READ_ONLY = "Read-only review: report, QC images and session file. No data values are written."
ACTIVE_DATASET_SOURCE = "The source file. No derived dataset exists yet."
NO_TRANSFORMATIONS = "None - no values have been altered."
STALE_ANSWER = "Recorded under older rules. Record it again."
REVIEW_UNCHECKED = "Export could not be checked."
WRITE_REVIEW = "Write review files..."
EXPORT_REVIEW_BUTTON = "Export review (Ctrl+E)"
RERUN_RECOVERY = "Re-run (Ctrl+R)"
GO_TO_ITEMS = "Go to items"
WRITE_BUTTON = "Write"
CANCEL_BUTTON = "Cancel"
INPUT_NOT_WRITTEN = "The input file is not opened for writing."
WRITE_IS_INPUT = "That name would write the input file. Choose another name."
WRITE_IS_SESSION = "That name would write the live session file. Choose another name."
HEADING_PROFILE = "Export profile"
HEADING_SOURCE = "Source"
HEADING_DATASET = "Active dataset"
HEADING_CHANGES = "Changes to values"
HEADING_WAITING = "Waiting for a disposition"
HEADING_DEFERRED = "Deferred"
HEADING_CANNOT = "Cannot be overridden"
HEADING_OUT_OF_DATE = "Out of date"
HEADING_FILES = "Files that will be written"
NOTHING_WAITING = "No item is waiting for a disposition."
NOTHING_DEFERRED = "No item is deferred."
NOTHING_CANNOT = "None."
NOTHING_OUT_OF_DATE = "Nothing is out of date."
CONFIRM_WRITE_TITLE = "Write review files"


def review_open(count: int) -> str:
    """The strip sentence when items still have no disposition. UXC10, D100."""

    if count == 1:
        return "Review not completed: 1 item has no disposition."
    return f"Review not completed: {count} items have no disposition."


def export_blocked(count: int) -> str:
    """The strip sentence when export is blocked. UXC2, UXC10, D100."""

    if count == 1:
        return "Export is blocked until this is corrected: 1 reason."
    return f"Export is blocked until this is corrected: {count} reasons."


def files_written(names: tuple[str, ...]) -> str:
    """The status-bar sentence after a successful write. D19, D83."""

    return "Wrote " + ", ".join(names) + "."


def write_failed(names: tuple[str, ...]) -> str:
    """The sentence when writing the review files fails. D19."""

    if not names:
        return "The review files could not be written."
    return "The review files could not be written. Already replaced: " + ", ".join(names) + "."


QC_IMAGE_FAILED = "The QC image could not be drawn. Nothing was written."
QC_HEADER_NOTICE = "POLISH QC image - read-only review. No values have been altered."
INTERVAL_IMAGE_ON_SCREEN = "Also write an image of the range on screen"


def interval_image_checkbox(top: float, bottom: float, unit: str) -> str:
    """The export-review checkbox for the range on screen. D109, D100."""

    return f"{INTERVAL_IMAGE_ON_SCREEN}: {top:.2f} to {bottom:.2f} {unit}"


def qc_header_lines(
    *,
    file_name: str,
    sha256: str,
    version: str,
    written_at: object,
    top: float,
    bottom: float,
    unit: str,
    full_well: bool,
    well_top: float,
    well_bottom: float,
) -> tuple[str, ...]:
    """The lines printed on the QC image header. File names only. D109, D100, D17."""

    stamp = written_at
    offset = stamp.strftime("%z")
    if len(offset) == 5:
        offset = f"{offset[:3]}:{offset[3:]}"
    when = stamp.strftime("%Y-%m-%d %H:%M")
    lines = [
        QC_HEADER_NOTICE,
        f"File: {file_name}",
        f"SHA-256: {sha256}",
        f"POLISH {version}, written {when} {offset}",
    ]
    if full_well:
        lines.append(f"Interval: full well, {top:.2f} to {bottom:.2f} {unit}")
    else:
        lines.append(f"Interval: {top:.2f} to {bottom:.2f} {unit}, chosen on screen")
        lines.append(
            f"Coverage strip: full well, {well_top:.2f} to {well_bottom:.2f} {unit}. The frame marks the interval."
        )
    return tuple(lines)


def confirm_write(names: tuple[str, ...], replacing: tuple[str, ...], folder: str) -> str:
    """The confirmation text listing the files to write and the folder. D83, D19.

    The folder is named on screen only. The report still names files, not folders.
    """

    lines = [f"These files will be written to {folder}:", *names]
    if replacing:
        lines.append("These files will be replaced:")
        lines.extend(replacing)
    lines.append(INPUT_NOT_WRITTEN)
    return "\n".join(lines)
