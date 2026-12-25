"""Refusal cards for the queue's second tab. D29, D86, D100, D106, UXC7.

No toolkit. One card for each structural refusal, scientific-precondition
refusal, and gap that will not be filled. Curves that were not validated
share a card when they share a reason and the evidence that would make
them eligible. Nothing else becomes a card. Building the cards records nothing.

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
    block type, and every finding id, which stay off the visible lines.
    ``finding_id`` is empty when the card names several curves, so selecting
    it does not go to a depth. ``stages`` are the stages of its findings.
    A card is out of date when one of those stages is.
    """

    __slots__ = (
        "finding_id",
        "stage",
        "stages",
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
        stages: tuple[int, ...] = (),
    ) -> None:
        self.finding_id = finding_id
        self.stage = stage
        self.stages = stages if stages else (stage,)
        self.title = title
        self.interval = interval
        self.reason = reason
        self.result = result
        self.export_effect = export_effect
        self.tip = tip


def refusal_cards(findings: Sequence[object], run: object) -> tuple[RefusalCard, ...]:
    """The refusal cards for ``findings``, in group order. D106, UXC7.

    Structural, scientific-precondition, and gap refusals are one card each.
    Curves that were not validated are one card per distinct reason and
    eligibility evidence. ``run`` is the load the queue is showing. It may
    be None when the file stopped at ingest. Cards are not styled here.
    """

    names = _names(run)
    grouped: dict[int, list[object]] = {0: [], 1: [], 2: [], 3: []}
    for finding in findings:
        group = _group(finding)
        if group is None:
            continue
        grouped[group].append(finding)
    cards: list[RefusalCard] = []
    for group in (_STRUCTURAL, _PRECONDITION):
        members = sorted(grouped[group], key=lambda item: _order(item, run))
        for finding in members:
            cards.append(_card(finding, run, names, group))
    cards.extend(_not_validated_cards(grouped[_NOT_VALIDATED], run, names))
    for finding in sorted(grouped[_GAP], key=lambda item: _order(item, run)):
        cards.append(_card(finding, run, names, _GAP))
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
        # A structural refusal stops the whole file, whatever it names.
        interval = wording.WHOLE_FILE
    elif group == _GAP:
        result = wording.REFUSAL_RESULT_GAP
        interval = subject_words(finding, run, names)
    else:
        result = wording.REFUSAL_RESULT_KEPT
        interval = subject_words(finding, run, names)
    return RefusalCard(
        finding.id,
        finding.stage,
        _title(finding, names, group),
        interval,
        finding.message,
        result,
        f"{wording.EXPORT_EFFECT[finding.block_type]}.",
        f"{finding.check} {finding.block_type.value} {finding.id}",
        (finding.stage,),
    )


def _not_validated_cards(findings: Sequence[object], run: object, names: dict[int, str]) -> list[RefusalCard]:
    """One card per distinct reason and eligibility evidence. D106, UXC7.

    Members are already one finding per curve. The pair is the evidence
    ``reason`` and ``eligibility_evidence`` Stage 4 stored. A missing value
    is an empty string, so it still groups with the same absence. Findings
    are ordered as the other groups are, so a card's names follow that order
    and the cards follow their earliest curve.
    """

    buckets: dict[tuple[str, str], list[object]] = {}
    order: list[tuple[str, str]] = []
    for finding in sorted(findings, key=lambda item: _order(item, run)):
        fields = finding.evidence.as_dict()
        reason = fields.get("reason")
        evidence = fields.get("eligibility_evidence")
        key = (reason if isinstance(reason, str) else "", evidence if isinstance(evidence, str) else "")
        if key not in buckets:
            order.append(key)
            buckets[key] = []
        buckets[key].append(finding)
    return [_not_validated_card(buckets[key], names, key) for key in order]


def _not_validated_card(
    members: Sequence[object],
    names: dict[int, str],
    key: tuple[str, str],
) -> RefusalCard:
    """One not-validated card. A single curve keeps the finding's message. D106, UXC7."""

    reason, evidence = key
    curve_names = [name for name in (_mnemonic(item, names) for item in members) if name]
    if len(members) == 1:
        title = f"{words(ValidationOutcome.NOT_ELIGIBLE)}: {curve_names[0] if curve_names else ''}"
        reason_line = members[0].message
        finding_id = members[0].id
    else:
        title = wording.NOT_VALIDATED_COUNT.format(n=len(members))
        reason_line = wording.NOT_VALIDATED_GROUP_REASON.format(
            reason=_lead_capital(reason),
            evidence=evidence,
        )
        finding_id = ""
    stages: list[int] = []
    for item in members:
        if item.stage not in stages:
            stages.append(item.stage)
    first = members[0]
    identities = " ".join(item.id for item in members)
    return RefusalCard(
        finding_id,
        stages[0],
        title,
        ", ".join(curve_names),
        reason_line,
        wording.REFUSAL_RESULT_KEPT,
        f"{wording.EXPORT_EFFECT[first.block_type]}.",
        f"{first.check} {first.block_type.value} {identities}",
        tuple(stages),
    )


def _lead_capital(text: str) -> str:
    """The first letter capitalised, and the rest left as written. D100."""

    if text == "":
        return text
    return text[0].upper() + text[1:]


def _title(finding: object, names: dict[int, str], group: int) -> str:
    """Title for a structural, precondition, or gap card. Not-validated titles are built with the group. D106."""

    if group == _STRUCTURAL:
        return structural_sentence(STAGE_NAMES[finding.stage])
    if group == _PRECONDITION:
        return words(BlockType.SCIENTIFIC_PRECONDITION_FAILURE)
    return wording.REFUSAL_GAP_TITLE.format(mnemonic=_mnemonic(finding, names))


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
