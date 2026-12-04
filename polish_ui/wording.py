"""Sentences the window builds around the glossary words. D100, UXC1, UXC2, UXC9.

The words come from the glossary through ``polish.model.words`` (D100).
This module keeps the block sentence (a structural stop names its own stage),
the export effect, and what each action does. It does not invent a sentence
for a code.
"""

from __future__ import annotations

from polish.model.states import BlockType, IssueDisposition, UserAction
from polish.model.words import STAGE_NAMES, structural_sentence, validation_wording, words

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
