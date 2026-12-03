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
