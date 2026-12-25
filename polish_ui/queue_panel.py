"""Findings queue: a side panel, never a dialog. D79, D81, D86, D100, D102, UXC2, UXC3.

Every item is shown the same way, in the same place: what POLISH observed,
what it means, what you may do, what happens next. The words are the glossary
sentences (D100). The code is the tooltip. Only the actions the engine permits
and can carry out for that finding are offered. A question with six options
or fewer shows them as radio buttons. More than six keeps the dropdown.

An out-of-date finding keeps its row. The text gains "(Out of date)" and the
row is italic. The impact summary replaces the pending line, and Go to items
selects the first marked row (UXC3, D102).
"""

from __future__ import annotations

import html
from collections.abc import Mapping

from PySide6 import QtCore, QtWidgets

from polish.decisions import Session
from polish.decisions.apply import current_decisions, listed_options
from polish.model.dataset import Curve
from polish.model.findings import FindingRecord
from polish.model.mapping import roles_stated_by_family
from polish.model.states import BlockType, IssueDisposition, UserAction, permitted_actions
from polish.tables.loader import load_shipped_tables
from polish.model.words import words
from polish_ui import wording
from polish_ui.batch_review import BatchReview
from polish_ui.evidence_text import render_evidence

# The family box starts here for every finding and every well. Record is
# refused until the user moves off it (P18.6).
CHOOSE_FAMILY = "Choose a family"

# A question with this many options or fewer is drawn as radio buttons, so a
# grab shows every option. More than this keeps the dropdown. P13k-b.
_RADIO_OPTIONS = 6

_FINDING_ROLE = QtCore.Qt.ItemDataRole.UserRole


def usable_actions(finding: FindingRecord) -> tuple[tuple[UserAction, ...], tuple[str, ...]]:
    """Actions to offer for one finding, and the reason any permitted one is left out.

    The permitted set is ``permitted_actions`` (the glossary matrix).
    CHOOSE_OPTION is left out when the finding lists no options, and
    MAP_EXPLICITLY when the finding carries no mnemonic, because the engine
    refuses both. The reason is shown to the user. Nothing is hidden silently.
    """

    permitted = permitted_actions(finding.block_type)
    evidence = finding.evidence.as_dict()
    offered: list[UserAction] = []
    notes: list[str] = []
    for action in wording.ACTION_ORDER:
        if action not in permitted:
            continue
        if action is UserAction.CHOOSE_OPTION and finding.check == "prefix_group":
            notes.append(wording.CHOOSE_THROUGH_BATCH)
            continue
        if action is UserAction.CHOOSE_OPTION and not listed_options(finding):
            notes.append(wording.NO_OPTIONS)
            continue
        if action is UserAction.MAP_EXPLICITLY and not isinstance(evidence.get("mnemonic"), str):
            notes.append(wording.NO_MNEMONIC)
            continue
        offered.append(action)
    return tuple(offered), tuple(notes)


class QueuePanel(QtWidgets.QWidget):
    """The queue list, the item detail, and the inline action form."""

    decision_requested = QtCore.Signal(object, object, dict)
    batch_requested = QtCore.Signal()
    batch_commit_requested = QtCore.Signal(object, object, str)
    items_changed = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._stale_stages: frozenset[int] = frozenset()
        self._stale_causes: dict[int, str] = {}
        self._session: Session | None = None
        self._mnemonics: dict[int, str] = {}
        self._shipped = load_shipped_tables()
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.currentItemChanged.connect(self._show_current)
        self.detail = QtWidgets.QTextBrowser()
        self.detail.setOpenLinks(False)
        self.action_box = QtWidgets.QComboBox()
        self.action_box.currentIndexChanged.connect(self._show_fields)
        self.option_box = QtWidgets.QComboBox()
        self.option_radios = QtWidgets.QWidget()
        self._option_layout = QtWidgets.QVBoxLayout(self.option_radios)
        self._option_layout.setContentsMargins(0, 0, 0, 0)
        self._option_group = QtWidgets.QButtonGroup(self)
        self.options = QtWidgets.QWidget()
        options_layout = QtWidgets.QVBoxLayout(self.options)
        options_layout.setContentsMargins(0, 0, 0, 0)
        options_layout.addWidget(self.option_radios)
        options_layout.addWidget(self.option_box)
        self.family_box = QtWidgets.QComboBox()
        self.family_box.addItem(CHOOSE_FAMILY)
        self.family_box.addItems(sorted(record.id for record in self._shipped.families))
        self.family_box.currentIndexChanged.connect(self._show_roles)
        self.role_box = QtWidgets.QComboBox()
        self.label_edit = QtWidgets.QLineEdit()
        self.label_edit.setPlaceholderText("Your own name for the curve (optional)")
        self.reason_edit = QtWidgets.QLineEdit()
        self.reason_edit.setPlaceholderText("Reason (required)")
        self.record_button = QtWidgets.QPushButton("Record for this well")
        self.record_button.clicked.connect(self._request)
        self.message = QtWidgets.QLabel("")
        self.message.setWordWrap(True)
        self.pending = QtWidgets.QLabel("")
        self.pending.setWordWrap(True)
        self.pending.hide()
        self.rerun_button = QtWidgets.QPushButton("Re-run (Ctrl+R)")
        self.go_to_items_button = QtWidgets.QPushButton("Go to items")
        self.go_to_items_button.clicked.connect(self.go_to_first_marked)
        self.go_to_items_button.hide()

        self.form = QtWidgets.QWidget()
        form = QtWidgets.QFormLayout(self.form)
        form.setContentsMargins(0, 0, 0, 0)
        form.addRow("Action", self.action_box)
        form.addRow("Option", self.options)
        form.addRow("Family", self.family_box)
        form.addRow("Role", self.role_box)
        form.addRow("Label", self.label_edit)
        form.addRow("Reason", self.reason_edit)
        form.addRow(self.record_button)
        self._form_layout = form
        # View-only items hide the form. Keeping its size holds the detail
        # pane in the same place for every block type (supplement 4.1).
        form_policy = self.form.sizePolicy()
        form_policy.setRetainSizeWhenHidden(True)
        self.form.setSizePolicy(form_policy)

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(QtWidgets.QLabel("Findings"))
        layout.addWidget(self.tree, 2)
        self.batch_button = QtWidgets.QPushButton(wording.BATCH_BUTTON)
        self.batch_button.clicked.connect(self.batch_requested.emit)
        self.batch_button.hide()
        self.review = BatchReview()
        self.review.hide()
        self.review.cancelled.connect(self.close_review)
        self.review.commit_requested.connect(self.batch_commit_requested.emit)
        layout.addWidget(self.detail, 3)
        layout.addWidget(self.batch_button)
        layout.addWidget(self.review, 3)
        layout.addWidget(self.form)
        layout.addWidget(self.message)
        pending_row = QtWidgets.QWidget()
        pending_layout = QtWidgets.QHBoxLayout(pending_row)
        pending_layout.setContentsMargins(0, 0, 0, 0)
        pending_layout.addWidget(self.pending, 1)
        pending_layout.addWidget(self.rerun_button)
        pending_layout.addWidget(self.go_to_items_button)
        layout.addWidget(pending_row)
        # One height for every finding, so the detail pane does not move when
        # a finding shows fewer fields or none (supplement 4.1). The starting
        # size hint is the empty form. The tall layouts are measured below.
        self._form_measured_on_screen = False
        self._lock_form_height()
        self._show_current(None, None)

    def showEvent(self, event) -> None:
        """Measure again once the style is applied. Supplement 4.1, UXC2.

        The first measurement runs before the form is on screen. A shown
        form can be a few pixels taller. Nothing is selected yet on that
        first show, so rebuilding the sample rows does not disturb a finding.
        """

        super().showEvent(event)
        if self._form_measured_on_screen:
            return
        self._form_measured_on_screen = True
        if self.selected_finding() is not None:
            return
        self._lock_form_height()

    def _lock_form_height(self) -> None:
        """Hold the form at the taller of six radios and the mapping rows. UXC2.

        Six option radios, and Family, Role and Label, are the tall layouts
        the form can take. A shorter fixed height clips the radios. The
        height stays fixed afterwards, so the detail pane does not move.
        """

        radio_height = self._measure_form(radios=True)
        mapping_height = self._measure_form(radios=False)
        self._clear_options()
        self._set_row_visible(self.options, True)
        self._set_row_visible(self.family_box, True)
        self._set_row_visible(self.role_box, True)
        self._set_row_visible(self.label_edit, True)
        self._set_row_visible(self.reason_edit, True)
        self.form.setFixedHeight(max(radio_height, mapping_height))

    def _measure_form(self, *, radios: bool) -> int:
        """The form's size hint for one of the two tall layouts. UXC2."""

        if radios:
            self._show_options(tuple(str(index + 1) for index in range(_RADIO_OPTIONS)))
            self._set_row_visible(self.options, True)
            self._set_row_visible(self.family_box, False)
            self._set_row_visible(self.role_box, False)
            self._set_row_visible(self.label_edit, False)
            self._set_row_visible(self.reason_edit, True)
        else:
            self._clear_options()
            self._set_row_visible(self.options, False)
            self._set_row_visible(self.family_box, True)
            self._set_row_visible(self.role_box, True)
            self._set_row_visible(self.label_edit, True)
            self._set_row_visible(self.reason_edit, True)
        self.form.ensurePolished()
        self._form_layout.activate()
        return self.form.sizeHint().height()

    def set_items(
        self,
        findings: tuple[FindingRecord, ...],
        session: Session | None,
        curves: tuple[Curve, ...] = (),
    ) -> None:
        """Show these findings. ``session`` is None when no decision can be recorded.

        ``curves`` are the loaded dataset's curves, used to name a curve
        reference by column and mnemonic. The family, role, option, label and
        reason fields are cleared for the new file (P18.6).
        """

        self.review.hide()
        self._session = session
        self._mnemonics = {curve.ref.column_index: curve.original_mnemonic for curve in curves}
        self._stale_stages = frozenset()
        self._stale_causes = {}
        self.go_to_items_button.hide()
        self.form.setEnabled(True)
        current = {} if session is None else current_decisions(session.decisions, session.held_ids)
        self.tree.clear()
        self.message.setText("")
        for block in BlockType:
            members = [item for item in findings if item.block_type is block]
            if not members:
                continue
            names = {wording.STAGE_NAMES[item.stage] for item in members}
            stage_name = names.pop() if len(names) == 1 else wording.STAGE_NAMES[members[0].stage]
            heading = wording.block_sentence(block, stage_name)
            group = QtWidgets.QTreeWidgetItem([f"{heading} ({len(members)})"])
            group.setToolTip(0, block.value)
            self.tree.addTopLevelItem(group)
            for finding in members:
                decision = current.get(finding.id)
                state = IssueDisposition.UNDISPOSITIONED if decision is None else decision.disposition.issue_disposition
                child = self._finding_item(finding, state)
                group.addChild(child)
            group.setExpanded(True)
        self._show_current(None, None)
        self.items_changed.emit()

    def _finding_item(self, finding: FindingRecord, state: IssueDisposition) -> QtWidgets.QTreeWidgetItem:
        """One finding row: disposition words in the text, the code on the tooltip. D100."""

        child = QtWidgets.QTreeWidgetItem([""])
        self._paint_finding(child, finding, state)
        return child

    def _paint_finding(self, child: QtWidgets.QTreeWidgetItem, finding: FindingRecord, state: IssueDisposition) -> None:
        """Write one row, keeping an out-of-date mark when its stage is stale. D100, D102, UXC3."""

        stale = finding.stage in self._stale_stages
        prefix = "(Out of date) " if stale else ""
        child.setText(0, f"{prefix}[{words(state)}] Stage {finding.stage}: {finding.message}")
        tip = state.value
        if stale:
            tip = f"{tip}\nOut of date: {self._stale_causes.get(finding.stage, '')}"
        child.setToolTip(0, tip)
        font = self.tree.font()
        font.setItalic(stale)
        child.setFont(0, font)
        child.setData(0, _FINDING_ROLE, (finding, state))

    def mark_out_of_date(self, stages: tuple[int, ...], causes: Mapping[int, str]) -> None:
        """Mark findings of these stages in place. The list is not rebuilt. D102, UXC3."""

        self._stale_stages = frozenset(stages)
        self._stale_causes = {number: causes[number] for number in causes}
        self._repaint_findings()

    def clear_out_of_date(self) -> None:
        """Remove out-of-date marks. The list is not rebuilt. D102."""

        self._stale_stages = frozenset()
        self._stale_causes = {}
        self.go_to_items_button.hide()
        self._repaint_findings()

    def show_impact(self, text: str) -> None:
        """Show the impact summary in place of the pending line. UXC3, D102."""

        self.pending.setText(text)
        self.pending.show()
        self.go_to_items_button.show()

    def go_to_first_marked(self) -> None:
        """Select the first out-of-date finding, in display order. UXC3, D102."""

        for child in self._finding_items():
            finding, _state = child.data(0, _FINDING_ROLE)
            if finding.stage in self._stale_stages:
                self.select_finding(finding.id)
                return

    def _repaint_findings(self) -> None:
        for child in self._finding_items():
            finding, state = child.data(0, _FINDING_ROLE)
            self._paint_finding(child, finding, state)

    def set_pending_count(self, count: int) -> None:
        """Show how many decisions were saved since this run. Hidden at zero. D100."""

        self.go_to_items_button.hide()
        if count <= 0:
            self.pending.hide()
            self.pending.setText("")
            return
        noun = "decision" if count == 1 else "decisions"
        self.pending.setText(
            f"{count} {noun} recorded and saved since this run. "
            "Choices and mappings change the results only when you re-run."
        )
        self.pending.show()

    def relabel(self, session: Session) -> None:
        """Replace disposition labels from ``session`` without rebuilding the list. D100.

        Order, messages, and which rows exist stay as they are. An out-of-date
        mark stays with its stage. The detail pane is left for the caller to
        refresh after it moves the selection.
        """

        current = current_decisions(session.decisions, session.held_ids)
        for index in range(self.tree.topLevelItemCount()):
            group = self.tree.topLevelItem(index)
            for row in range(group.childCount()):
                child = group.child(row)
                finding, _state = child.data(0, _FINDING_ROLE)
                decision = current.get(finding.id)
                state = IssueDisposition.UNDISPOSITIONED if decision is None else decision.disposition.issue_disposition
                self._paint_finding(child, finding, state)

    def next_open_id(self, after_id: str) -> str | None:
        """The next undispositioned finding after ``after_id``, in display order. D100."""

        passed = False
        for index in range(self.tree.topLevelItemCount()):
            group = self.tree.topLevelItem(index)
            for row in range(group.childCount()):
                finding, state = group.child(row).data(0, _FINDING_ROLE)
                if not passed:
                    if finding.id == after_id:
                        passed = True
                    continue
                if state is IssueDisposition.UNDISPOSITIONED:
                    return finding.id
        return None

    def curve_names(self) -> dict[int, str]:
        """Column to the original mnemonic, as the rows name curves. D100."""

        return dict(self._mnemonics)

    def selected_finding(self) -> FindingRecord | None:
        """The finding on the selected row, or None when a heading or nothing is selected."""

        current = self._current()
        if current is None:
            return None
        return current[0]

    def move_finding(self, delta: int) -> bool:
        """Select the next or previous finding, skipping group headings. D100.

        With nothing selected, a positive ``delta`` selects the first finding.
        Returns False when there is no finding to select.
        """

        items = self._finding_items()
        if not items:
            return False
        current = self.tree.currentItem()
        if current not in items:
            if delta > 0:
                self.tree.setCurrentItem(items[0])
                return True
            return False
        index = items.index(current) + delta
        if index < 0 or index >= len(items):
            return True
        self.tree.setCurrentItem(items[index])
        return True

    def _finding_items(self) -> list[QtWidgets.QTreeWidgetItem]:
        items: list[QtWidgets.QTreeWidgetItem] = []
        for index in range(self.tree.topLevelItemCount()):
            group = self.tree.topLevelItem(index)
            for row in range(group.childCount()):
                items.append(group.child(row))
        return items

    def select_action(self, action: UserAction) -> bool:
        """Show ``action`` in the form. False when it is not offered. D100."""

        index = self.action_box.findData(action)
        if index < 0:
            return False
        self.form.show()
        self.action_box.setCurrentIndex(index)
        return True

    def close_form(self) -> None:
        """Clear the form and hide it. Nothing is recorded. D100."""

        self._reset_choices()
        self.form.hide()

    def findings_shown(self) -> list[FindingRecord]:
        """The findings in the list, in display order."""

        found: list[FindingRecord] = []
        for index in range(self.tree.topLevelItemCount()):
            group = self.tree.topLevelItem(index)
            for row in range(group.childCount()):
                found.append(group.child(row).data(0, _FINDING_ROLE)[0])
        return found

    def select_finding(self, finding_id: str) -> bool:
        """Select the item with this finding id. False when it is not listed."""

        for index in range(self.tree.topLevelItemCount()):
            group = self.tree.topLevelItem(index)
            for row in range(group.childCount()):
                child = group.child(row)
                if child.data(0, _FINDING_ROLE)[0].id == finding_id:
                    self.tree.setCurrentItem(child)
                    return True
        return False

    def offered_actions(self) -> list[str]:
        """The action tokens the form currently offers."""

        return [self.action_box.itemData(index).value for index in range(self.action_box.count())]

    def show_message(self, text: str) -> None:
        """Show a refusal or a save failure inline. No dialog is opened."""

        self.message.setText(text)

    def set_form_enabled(self, enabled: bool, reason: str = "") -> None:
        """Let the form take input, or refuse it while a load runs. P21.7, D47.

        ``reason`` is one line, shown under the form when input is refused.
        """

        self.form.setEnabled(enabled)
        if not enabled:
            self.message.setText(reason)

    def has_batch(self, finding: FindingRecord) -> bool:
        """True when this listed item can open a batch review. D103, UXC4.

        A prefix group opens the strip review. Any other item opens the
        acknowledgement review when the list holds at least two open notices
        of the same check and block type, and acknowledge is permitted.
        """

        if self._session is None:
            return False
        if finding.check == "prefix_group":
            return True
        if UserAction.ACKNOWLEDGE not in permitted_actions(finding.block_type):
            return False
        return self._open_like(finding) >= 2

    def show_review(self, proposal: object, *, stale: bool) -> None:
        """Show the review in place of the detail and the action form. D103, UXC4."""

        from polish.decisions.batch import BatchProposal

        if not isinstance(proposal, BatchProposal):
            raise TypeError("proposal must be a BatchProposal.")
        self.detail.hide()
        self.batch_button.hide()
        self.form.hide()
        self.review.show_proposal(proposal, stale=stale)
        self.review.show()

    def close_review(self) -> None:
        """Close the review without recording and restore the item. D103, UXC4."""

        if not self.review.isVisible():
            return
        self.review.hide()
        self._show_current(self.tree.currentItem(), None)

    def review_is_open(self) -> bool:
        """True while the batch review is on screen."""

        return self.review.isVisible()

    def _open_like(self, finding: FindingRecord) -> int:
        terminal = {
            IssueDisposition.RESOLVED,
            IssueDisposition.ACCEPTED,
            IssueDisposition.DEFERRED,
            IssueDisposition.DECLINED_BY_POLISH,
        }
        count = 0
        for child in self._finding_items():
            other, state = child.data(0, _FINDING_ROLE)
            if other.check != finding.check or other.block_type is not finding.block_type:
                continue
            if state in terminal:
                continue
            count += 1
        return count

    def _current(self) -> tuple[FindingRecord, IssueDisposition] | None:
        item = self.tree.currentItem()
        if item is None:
            return None
        return item.data(0, _FINDING_ROLE)

    def _show_current(self, _now: object, _before: object) -> None:
        if self.review.isVisible():
            self.review.hide()
        selected = self._current()
        self.action_box.blockSignals(True)
        self.action_box.clear()
        self.action_box.blockSignals(False)
        self.message.setText("")
        self._reset_choices()
        if selected is None:
            self.detail.setHtml("<p>Select a finding.</p>")
            self.detail.show()
            self.form.setVisible(False)
            self.batch_button.hide()
            return
        finding, state = selected
        offered, notes = usable_actions(finding)
        if self._session is None:
            offered, notes = (), (wording.NO_SESSION_OPEN,)
        may_do: list[str] = [words(action) for action in offered] + list(notes)
        if finding.check == "prefix_group":
            prefix = finding.evidence.as_dict().get("prefix")
            if isinstance(prefix, str) and prefix.strip() != "":
                may_do.append(wording.strip_batch_line(prefix))
        if not permitted_actions(finding.block_type):
            may_do = [wording.VIEW_ONLY]
        evidence = render_evidence(finding.evidence.fields, self._mnemonics)
        evidence_html = "".join(f"<br>{html.escape(line)}" for line in evidence.split("\n") if line)
        results = "; ".join(
            f"{words(action)} → {words(wording.ACTION_RESULT[action])}" for action in offered
        )
        meaning = wording.block_sentence(finding.block_type, wording.STAGE_NAMES[finding.stage])
        self.detail.show()
        self.detail.setHtml(
            "<p><b>WHAT POLISH OBSERVED</b><br>"
            f"{html.escape(finding.message)}{evidence_html}</p>"
            "<p><b>WHAT IT MEANS</b><br>"
            f"{html.escape(meaning)}</p>"
            "<p><b>WHAT YOU MAY DO</b><br>"
            f"{'<br>'.join(html.escape(line) for line in may_do)}</p>"
            "<p><b>WHAT HAPPENS NEXT</b><br>"
            f"Current disposition: {html.escape(words(state))}.<br>"
            f"{html.escape(wording.EXPORT_EFFECT[finding.block_type])}."
            f"{'<br>' + html.escape(results) if results else ''}</p>"
        )
        codes = [finding.block_type.value, state.value]
        codes.extend(action.value for action in offered)
        self.detail.setToolTip(" ".join(codes))
        self.batch_button.setVisible(self.has_batch(finding))
        self.form.setVisible(bool(offered))
        if not offered:
            return
        self.action_box.blockSignals(True)
        for action in offered:
            self.action_box.addItem(words(action), action)
            self.action_box.setItemData(
                self.action_box.count() - 1,
                action.value,
                QtCore.Qt.ItemDataRole.ToolTipRole,
            )
        self.action_box.blockSignals(False)
        self._show_options(listed_options(finding))
        self._show_roles()
        self._show_fields()

    def _reset_choices(self) -> None:
        """Clear the entry fields. The family box returns to "Choose a family". P18.6."""

        self.family_box.blockSignals(True)
        self.family_box.setCurrentIndex(0)
        self.family_box.blockSignals(False)
        self._clear_options()
        self.role_box.clear()
        self.label_edit.clear()
        self.reason_edit.clear()

    def option_labels(self) -> list[str]:
        """The options currently shown, in order. Empty when none are shown."""

        labels = [button.text() for button in self._option_group.buttons()]
        if labels:
            return labels
        return [self.option_box.itemText(index) for index in range(self.option_box.count())]

    def select_option(self, text: str) -> bool:
        """Select this option. False when it is not shown."""

        for button in self._option_group.buttons():
            if button.text() == text:
                button.setChecked(True)
                return True
        index = self.option_box.findText(text)
        if index < 0:
            return False
        self.option_box.setCurrentIndex(index)
        return True

    def chosen_option(self) -> str:
        """The option that Record will store."""

        button = self._option_group.checkedButton()
        if button is not None:
            return button.text()
        return self.option_box.currentText()

    def _clear_options(self) -> None:
        for button in list(self._option_group.buttons()):
            self._option_group.removeButton(button)
            self._option_layout.removeWidget(button)
            button.setParent(None)
            button.deleteLater()
        self.option_box.clear()

    def _show_options(self, labels: tuple[str, ...]) -> None:
        """Radio buttons for six options or fewer. A dropdown above that. P13k-b."""

        self._clear_options()
        if len(labels) <= _RADIO_OPTIONS:
            self.option_box.hide()
            self.option_radios.show()
            for index, label in enumerate(labels):
                button = QtWidgets.QRadioButton(label)
                button.setChecked(index == 0)
                self._option_group.addButton(button)
                self._option_layout.addWidget(button)
            return
        self.option_radios.hide()
        self.option_box.show()
        self.option_box.addItems(list(labels))

    def _set_row_visible(self, widget: QtWidgets.QWidget, visible: bool) -> None:
        self._form_layout.setRowVisible(widget, visible)

    def _show_fields(self) -> None:
        action = self.action_box.currentData()
        if action is None:
            self.action_box.setToolTip("")
            return
        self.action_box.setToolTip(action.value)
        mapping = action is UserAction.MAP_EXPLICITLY
        self._set_row_visible(self.options, action is UserAction.CHOOSE_OPTION)
        self._set_row_visible(self.family_box, mapping)
        self._set_row_visible(self.role_box, mapping and self.role_box.count() > 1)
        self._set_row_visible(self.label_edit, mapping)
        self._set_row_visible(self.reason_edit, action is not UserAction.ACKNOWLEDGE)

    def _show_roles(self) -> None:
        family = self.family_box.currentText()
        self.role_box.clear()
        if family == CHOOSE_FAMILY:
            if self.action_box.currentData() is UserAction.MAP_EXPLICITLY:
                self._set_row_visible(self.role_box, False)
            return
        roles = roles_stated_by_family(self._shipped, family)
        for role in roles:
            self.role_box.addItem(words(role), role)
            self.role_box.setItemData(
                self.role_box.count() - 1,
                role.value,
                QtCore.Qt.ItemDataRole.ToolTipRole,
            )
        if self.action_box.currentData() is UserAction.MAP_EXPLICITLY:
            self._set_row_visible(self.role_box, self.role_box.count() > 1)

    def _request(self) -> None:
        selected = self._current()
        action = self.action_box.currentData()
        if selected is None or action is None:
            return
        fields: dict[str, str | None] = {}
        if action is not UserAction.ACKNOWLEDGE:
            fields["reason"] = self.reason_edit.text().strip()
        if action is UserAction.CHOOSE_OPTION:
            fields["chosen_option"] = self.chosen_option()
        if action is UserAction.MAP_EXPLICITLY:
            if self.family_box.currentText() == CHOOSE_FAMILY:
                self.show_message("Choose a family before recording.")
                return
            fields["family_id"] = self.family_box.currentText()
            label = self.label_edit.text().strip()
            fields["user_label"] = label if label else None
            if self.role_box.count() > 1:
                fields["role"] = self.role_box.currentData().value
        self.decision_requested.emit(selected[0], action, fields)
