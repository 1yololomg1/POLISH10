"""The detail and record pane for one selected sample. D84, D100, D105, UXC5.

Clicking a curve track selects the actual sample nearest the click. This pane
states that sample, the curve's validation and identification, its units, and
the decisions whose finding names the curve. Words come from words() and
wording.py. Codes stay on the tooltips. Selecting a sample writes nothing.

Structure
---------
RecordLine
    One visible sentence and the codes that belong on its tooltip.
sample_line
    The same sentence the hover readout uses for one sample.
record_lines
    The pane's lines for one sample of one curve.
finding_record_lines
    The pane's lines for one queue item. Nothing is recorded.
RecordPane
    A fixed-height pane. Its contents scroll inside that height.
    Word-wrapped lines keep the height the wrap needs.
"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6 import QtCore, QtWidgets

from polish.model.ids import CurveRef
from polish.model.words import STAGE_NAMES, words
from polish.render import annotate
from polish.tables.loader import load_shipped_tables
from polish_ui import wording
from polish_ui.evidence_text import render_evidence
from polish_ui.subject import subject_words
from polish_ui.theme import DETAIL_HEIGHT


@dataclass(frozen=True)
class RecordLine:
    """One line of the record pane. D100, D105."""

    text: str
    tip: str


def sample_line(run: object, column: int, sample_index: int) -> RecordLine:
    """Depth, value, unit, status, inclusion, and the rules that marked the sample. D78, D100.

    This is the hover sentence. The status codes are the tooltip.
    """

    dataset = run.ingest.dataset
    curve = dataset.curves[column]
    mark = None if run.validity is None else run.validity.curves[column].samples[sample_index]
    note = annotate(
        dataset.grid.values,
        curve.values,
        sample_index,
        depth_unit=dataset.grid.unit,
        unit=curve.original_unit,
        status=None if mark is None else mark.status,
        output_inclusion=None if mark is None else mark.output_inclusion,
        invalid_rules=() if mark is None else mark.invalid_rules,
    )
    value = "no value" if note.value is None else f"{note.value:g} {note.unit}".strip()
    status = "sample status not assessed" if note.status is None else words(note.status)
    parts = [
        f"Sample {note.sample_index}",
        f"depth {note.depth:g} {note.depth_unit}".strip(),
        f"{curve.original_mnemonic} {value}",
        status,
    ]
    codes: list[str] = []
    if note.status is not None:
        codes.append(note.status.value)
    if note.output_inclusion is not None:
        parts.append(words(note.output_inclusion))
        codes.append(note.output_inclusion.value)
    if note.invalid_rules:
        parts.append("marked by " + ", ".join(note.invalid_rules))
    return RecordLine(" · ".join(parts), " ".join(codes))


def finding_record_lines(
    finding: object,
    session: object,
    run: object,
    mnemonics: dict[int, str],
) -> tuple[RecordLine, ...]:
    """The selected item's record. Presentation only. D29, D86, D100, UXC2, UXC5.

    Decisions are the ones on ``session`` for this finding, oldest first.
    ``session`` None is a file that stopped before a session existed. Codes
    stay on the tooltips, as they do for a curve's decisions.
    """

    lines = [
        RecordLine(finding.message, f"{finding.check} {finding.id}"),
        RecordLine(f"Stage: {STAGE_NAMES[finding.stage]}", ""),
        RecordLine(
            f"Meaning: {wording.block_sentence(finding.block_type, STAGE_NAMES[finding.stage])}",
            finding.block_type.value,
        ),
        RecordLine(f"About: {subject_words(finding, run, mnemonics)}", ""),
        RecordLine("Evidence:", ""),
    ]
    rendered = render_evidence(finding.evidence.fields, mnemonics)
    if rendered:
        lines.extend(RecordLine(line, "") for line in rendered.splitlines())
    if session is None:
        lines.append(RecordLine(wording.NO_SESSION_OPEN, ""))
        return tuple(lines)
    matched = [item for item in session.decisions if item.finding_id == finding.id]
    matched.sort(key=lambda item: item.timestamp)
    if not matched:
        lines.append(RecordLine(wording.NO_DECISION_FOR_ITEM, ""))
        return tuple(lines)
    superseded = {item.supersedes for item in session.decisions if item.supersedes}
    for decision in matched:
        if decision.action is None:
            lines.append(RecordLine(f"Action: {wording.NO_USER_ACTION}", ""))
        else:
            lines.append(RecordLine(f"Action: {words(decision.action)}", decision.action.value))
        if decision.chosen_option:
            lines.append(RecordLine(f"Chosen option: {decision.chosen_option}", ""))
        else:
            lines.append(RecordLine(f"Chosen option: {wording.NO_OPTION_CHOSEN}", ""))
        reason = decision.disposition.reason
        if reason:
            lines.append(RecordLine(f"Reason: {reason}", ""))
        lines.append(RecordLine(f"Scope: {wording.scope_sentence(decision.scope)}", decision.scope.value))
        lines.append(RecordLine(f"Recorded: {decision.timestamp.isoformat()}", ""))
        if decision.decision_id in superseded:
            lines.append(RecordLine(wording.REPLACED_BY_LATER, ""))
        if decision.decision_id in session.held_ids:
            lines.append(RecordLine(wording.HELD_EVIDENCE_CHANGED, ""))
    return tuple(lines)


def record_lines(run: object, column: int, sample_index: int) -> tuple[RecordLine, ...]:
    """The record for one sample: sample, validation, identification, units, decisions. D84, D105.

    A decision is listed when its finding, in ``run.findings``, has this curve
    in ``subject_refs``. A prefix decision that names the curve in ``excluded``
    says the curve was left out. With no such decision, the pane says so.
    """

    lines = [sample_line(run, column, sample_index)]
    lines.extend(_validation(run, column))
    lines.extend(_identification(run, column))
    lines.extend(_units(run, column))
    lines.extend(_decisions(run, column))
    return tuple(lines)


def _validation(run: object, column: int) -> list[RecordLine]:
    assessed = None if run.validity is None else run.validity.curves[column]
    if assessed is None:
        return [RecordLine("Validation not run.", "")]
    text = wording.validation_wording(assessed.outcome, assessed.rule_set_version)
    lines = [RecordLine(text, assessed.outcome.value)]
    lines.append(RecordLine(f"Rule library {run.validity.library_version}", ""))
    return lines


def _identification(run: object, column: int) -> list[RecordLine]:
    identified = None if run.identification is None else run.identification.curves[column]
    if identified is None:
        return [RecordLine("Identification not run.", "")]
    family_words, family_id = _family_words(identified.family_id)
    lines = [
        RecordLine(f"Family: {family_words}", family_id),
        RecordLine(f"Role: {words(identified.role)}", identified.role.value),
        RecordLine(f"Evidence: {words(identified.evidence_tier)}", identified.evidence_tier.value),
    ]
    if identified.label:
        lines.append(RecordLine(f"Label: {identified.label}", ""))
    for step in identified.trace:
        lines.append(
            RecordLine(
                wording.trace_step_sentence(step.table, step.entry, step.rule, step.applied),
                wording.trace_step_codes(step.table, step.entry, step.rule, step.applied),
            )
        )
    return lines


def _family_words(family_id: str | None) -> tuple[str, str]:
    if family_id is None:
        return wording.NO_FAMILY, ""
    record = load_shipped_tables().family(family_id)
    if record is None:
        return wording.FAMILY_NAME_NOT_IN_THE_TABLE, family_id
    return record.display_name, family_id


def _units(run: object, column: int) -> list[RecordLine]:
    interpreted = None if run.units is None else run.units.curves[column]
    if interpreted is None:
        return [RecordLine("Units not run.", "")]
    written = interpreted.declared_unit if interpreted.declared_unit else wording.UNIT_NOT_RECORDED
    canonical = interpreted.canonical_unit if interpreted.canonical_unit else wording.UNIT_NOT_RECORDED
    return [
        RecordLine(f"Unit as written: {written}", ""),
        RecordLine(f"Unit interpretation: {words(interpreted.outcome)}", interpreted.outcome.value),
        RecordLine(f"Canonical unit: {canonical}", ""),
    ]


def _decisions(run: object, column: int) -> list[RecordLine]:
    identified = None if run.identification is None else run.identification.curves[column]
    curve = None if identified is None else identified.curve
    if not isinstance(curve, CurveRef):
        return [RecordLine(wording.NO_DECISION_FOR_CURVE, "")]
    findings = {item.id: item for item in run.findings}
    lines: list[RecordLine] = []
    reference = str(curve)
    for decision in run.applied:
        finding = findings.get(decision.finding_id)
        if finding is None:
            continue
        if not any(isinstance(ref, CurveRef) and ref == curve for ref in finding.subject_refs):
            continue
        if decision.action is None:
            lines.append(RecordLine(f"Action: {wording.NO_USER_ACTION}", ""))
        else:
            lines.append(RecordLine(f"Action: {words(decision.action)}", decision.action.value))
        if decision.chosen_option:
            lines.append(RecordLine(f"Chosen option: {decision.chosen_option}", ""))
        else:
            lines.append(RecordLine(f"Chosen option: {wording.NO_OPTION_CHOSEN}", ""))
        lines.append(RecordLine(f"Scope: {wording.scope_sentence(decision.scope)}", decision.scope.value))
        lines.append(RecordLine(f"Recorded: {decision.timestamp.isoformat()}", ""))
        if reference in decision.excluded:
            lines.append(RecordLine(wording.LEFT_OUT_OF_DECISION, ""))
    if not lines:
        return [RecordLine(wording.NO_DECISION_FOR_CURVE, "")]
    return lines


class RecordPane(QtWidgets.QScrollArea):
    """Fixed-height record. The lines scroll inside it. D84, D105, UXC5.

    Finding records and sample records both come through ``show_lines``.
    """

    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(DETAIL_HEIGHT)
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setFrameShape(QtWidgets.QFrame.Shape.StyledPanel)
        # A short record stays at the top. The default alignment centres it.
        self.setAlignment(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignTop)
        self._host = QtWidgets.QWidget()
        policy = self._host.sizePolicy()
        policy.setVerticalPolicy(QtWidgets.QSizePolicy.Policy.Minimum)
        policy.setHeightForWidth(True)
        self._host.setSizePolicy(policy)
        self._layout = QtWidgets.QVBoxLayout(self._host)
        self._layout.setContentsMargins(6, 6, 6, 6)
        self._layout.setSpacing(2)
        self.setWidget(self._host)
        self._labels: list[QtWidgets.QLabel] = []
        self._fitting = False
        self.show_lines((RecordLine(wording.SELECT_A_SAMPLE, ""),))

    def show_lines(self, lines: tuple[RecordLine, ...]) -> None:
        """Replace the pane with these sentences. D105, UXC5."""

        while self._layout.count():
            taken = self._layout.takeAt(0)
            widget = taken.widget()
            if widget is not None:
                widget.setParent(None)
        self._labels = []
        for line in lines:
            label = QtWidgets.QLabel(line.text)
            label.setWordWrap(True)
            label.setToolTip(line.tip)
            label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
            label_policy = label.sizePolicy()
            # Preferred may shrink. A wrapped line must keep its full height.
            label_policy.setVerticalPolicy(QtWidgets.QSizePolicy.Policy.Minimum)
            label_policy.setHeightForWidth(True)
            label.setSizePolicy(label_policy)
            self._layout.addWidget(label)
            self._labels.append(label)
        self._layout.addStretch(1)
        self._fit_to_text()

    def resizeEvent(self, event) -> None:
        """Refit after the viewport width changes, because the wrap changes with it. UXC5."""

        super().resizeEvent(event)
        self._fit_to_text()

    def _fit_to_text(self) -> None:
        """Lock each line to the height of its wrap, and let the pane scroll. UXC5.

        ``setWidgetResizable`` sizes the body to the viewport. The layout then
        has only ``DETAIL_HEIGHT`` to share, and a word-wrapped label's
        minimum is about one line, so every line is crushed below the height
        of its text and the lines paint over each other. Locking each line to
        ``heightForWidth``, and the body to their sum, makes a long record
        taller than the viewport. The scroll bar is that difference.
        """

        if self._fitting:
            return
        width = self.viewport().width()
        if width <= 0 or not self._labels:
            return
        self._fitting = True
        try:
            margins = self._layout.contentsMargins()
            inner = max(1, width - margins.left() - margins.right())
            total = margins.top() + margins.bottom()
            spacing = self._layout.spacing()
            for index, label in enumerate(self._labels):
                height = label.heightForWidth(inner)
                if height < 1:
                    height = label.sizeHint().height()
                if label.minimumHeight() != height or label.maximumHeight() != height:
                    label.setMinimumHeight(height)
                    label.setMaximumHeight(height)
                total += height
                if index:
                    total += spacing
            if self._host.minimumHeight() != total:
                self._host.setMinimumHeight(total)
        finally:
            self._fitting = False

    def visible_text(self) -> str:
        """The sentences, without the tooltip codes. D100."""

        return "\n".join(label.text() for label in self._labels)

    def tooltip_text(self) -> str:
        """The codes kept off the sentences. D100."""

        return "\n".join(label.toolTip() for label in self._labels)
