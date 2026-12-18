"""Refusal cards for the queue's second tab. D29, D86, D100, D106, UXC7.

No toolkit. One card for each structural refusal, scientific-precondition
refusal, curve that was not validated, and gap that will not be filled.
Nothing else becomes a card. Building the cards records nothing.

Structure
---------
RefusalCard
    The five lines UXC7 requires, plus the finding the selection goes to.
refusal_cards
    Those cards, grouped and ordered.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from polish.model.ids import CurveRef, SampleRef
from polish.model.states import BlockType, ValidationOutcome
from polish.model.words import STAGE_NAMES, structural_sentence, words
from polish_ui import wording
from polish_ui.subject import subject_interval, subject_words

# Display order. Within a group the sort is stage, then curve column, then top depth.
_STRUCTURAL = 0
_PRECONDITION = 1
_NOT_VALIDATED = 2
_GAP = 3


class RefusalCard:
    """One refusal, in the UXC7 shape. D106, UXC7.

    ``interval`` is the subject sentence. ``tip`` carries the check, the
    block type, and the finding id, which stay off the visible lines.
    """

    __slots__ = (
        "finding_id",
        "stage",
        "title",
        "interval",
        "reason",
        "result",
        "export_effect",
        "tip",
    )

    def __init__(
        self,
        finding_id: str,
        stage: int,
        title: str,
        interval: str,
        reason: str,
        result: str,
        export_effect: str,
        tip: str,
    ) -> None:
        self.finding_id = finding_id
        self.stage = stage
        self.title = title
        self.interval = interval
        self.reason = reason
        self.result = result
        self.export_effect = export_effect
        self.tip = tip


def refusal_cards(findings: Sequence[object], run: object) -> tuple[RefusalCard, ...]:
    """One card per refusal in ``findings``, in group order. D106, UXC7.

    ``run`` is the load the queue is showing. It may be None when the file
    stopped at ingest. Cards are not styled here.
    """

    names = _names(run)
    grouped: dict[int, list[object]] = {0: [], 1: [], 2: [], 3: []}
    for finding in findings:
        group = _group(finding)
        if group is None:
            continue
        grouped[group].append(finding)
    cards: list[RefusalCard] = []
    for group in (_STRUCTURAL, _PRECONDITION, _NOT_VALIDATED, _GAP):
        members = sorted(grouped[group], key=lambda item: _order(item, run))
        for finding in members:
            cards.append(_card(finding, run, names, group))
    return tuple(cards)


def _group(finding: object) -> int | None:
    if finding.block_type is BlockType.STRUCTURAL_DATA_FAILURE:
        return _STRUCTURAL
    if finding.block_type is BlockType.SCIENTIFIC_PRECONDITION_FAILURE:
        return _PRECONDITION
    if finding.check == "not_validated":
        return _NOT_VALIDATED
    if finding.check == "tool_absence_gap":
        return _GAP
    return None


def _card(finding: object, run: object, names: dict[int, str], group: int) -> RefusalCard:
    if group == _STRUCTURAL:
        result = wording.REFUSAL_RESULT_STRUCTURAL
    elif group == _GAP:
        result = wording.REFUSAL_RESULT_GAP
    else:
        result = wording.REFUSAL_RESULT_KEPT
    return RefusalCard(
        finding.id,
        finding.stage,
        _title(finding, names, group),
        subject_words(finding, run, names),
        finding.message,
        result,
        f"{wording.EXPORT_EFFECT[finding.block_type]}.",
        f"{finding.check} {finding.block_type.value} {finding.id}",
    )


def _title(finding: object, names: dict[int, str], group: int) -> str:
    if group == _STRUCTURAL:
        return structural_sentence(STAGE_NAMES[finding.stage])
    if group == _PRECONDITION:
        return words(BlockType.SCIENTIFIC_PRECONDITION_FAILURE)
    mnemonic = _mnemonic(finding, names)
    if group == _NOT_VALIDATED:
        return f"{words(ValidationOutcome.NOT_ELIGIBLE)}: {mnemonic}"
    return wording.REFUSAL_GAP_TITLE.format(mnemonic=mnemonic)


def _mnemonic(finding: object, names: dict[int, str]) -> str:
    for ref in finding.subject_refs:
        column = None
        if isinstance(ref, CurveRef):
            column = ref.column_index
        elif isinstance(ref, SampleRef):
            column = ref.curve_ref.column_index
        if column is not None and column in names:
            return names[column]
    text = finding.evidence.as_dict().get("mnemonic")
    if isinstance(text, str):
        return text
    return ""


def _order(finding: object, run: object) -> tuple[int, int, float]:
    column = _first_column(finding)
    interval = subject_interval(finding, run)
    top = math.inf if interval is None else interval[0]
    return (finding.stage, -1 if column is None else column, top)


def _first_column(finding: object) -> int | None:
    for ref in finding.subject_refs:
        if isinstance(ref, CurveRef):
            return ref.column_index
        if isinstance(ref, SampleRef):
            return ref.curve_ref.column_index
    return None


def _names(run: object) -> dict[int, str]:
    """Column to original mnemonic, the same map the queue builds. D100."""

    if run is None:
        return {}
    ingest = getattr(run, "ingest", None)
    dataset = None if ingest is None else getattr(ingest, "dataset", None)
    if dataset is None:
        return {}
    return {curve.ref.column_index: curve.original_mnemonic for curve in dataset.curves}
