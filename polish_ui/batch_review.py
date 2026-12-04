"""The batch review, in place of the item detail and the action form. D103, UXC4.

The findings list stays where it is. Cancel and Esc close the review without
recording. The copy is wording.py.

Structure
---------
BatchReview
    The action, why the members belong together, the exact count, every
    member with a tick box, the curves or notices not affected, the
    this-file line, a reason box, and one commit button.
"""

from __future__ import annotations

from polish.decisions.batch import BatchKind, BatchProposal
from polish.model.states import BlockType, CurveRole
from polish.model.words import words
from polish_ui import wording

from PySide6 import QtCore, QtWidgets


class BatchReview(QtWidgets.QWidget):
    """One batch, reviewed before it is recorded. D103, UXC4."""

    commit_requested = QtCore.Signal(object, object, str)
    cancelled = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._proposal: BatchProposal | None = None
        self._stale = False
        self._boxes: list[tuple[str, QtWidgets.QCheckBox]] = []
        self.action = QtWidgets.QLabel("")
        self.action.setWordWrap(True)
        self.why = QtWidgets.QLabel("")
        self.why.setWordWrap(True)
        self.count = QtWidgets.QLabel("")
        self.count.setWordWrap(True)
        self.members = QtWidgets.QWidget()
        self._member_layout = QtWidgets.QVBoxLayout(self.members)
        self._member_layout.setContentsMargins(0, 0, 0, 0)
        self.member_scroll = QtWidgets.QScrollArea()
        self.member_scroll.setWidgetResizable(True)
        self.member_scroll.setWidget(self.members)
        self.not_affected_button = QtWidgets.QToolButton()
        self.not_affected_button.setCheckable(True)
        self.not_affected_button.setChecked(True)
        self.not_affected_button.toggled.connect(self._toggle_not_affected)
        self.not_affected = QtWidgets.QLabel("")
        self.not_affected.setWordWrap(True)
        self.not_affected.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.file_only = QtWidgets.QLabel(wording.THIS_FILE_ONLY)
        self.file_only.setWordWrap(True)
        self.reason_edit = QtWidgets.QLineEdit()
        self.rerun_line = QtWidgets.QLabel(wording.RERUN_BEFORE_BATCH)
        self.rerun_line.setWordWrap(True)
        self.rerun_line.hide()
        self.message = QtWidgets.QLabel("")
        self.message.setWordWrap(True)
        self.apply_button = QtWidgets.QPushButton("")
        self.apply_button.clicked.connect(self._apply)
        self.cancel_button = QtWidgets.QPushButton(wording.CANCEL_BATCH)
        self.cancel_button.clicked.connect(self.cancelled.emit)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.action)
        layout.addWidget(self.why)
        layout.addWidget(self.count)
        layout.addWidget(self.member_scroll, 1)
        layout.addWidget(self.not_affected_button)
        layout.addWidget(self.not_affected)
        layout.addWidget(self.file_only)
        layout.addWidget(self.reason_edit)
        layout.addWidget(self.rerun_line)
        layout.addWidget(self.message)
        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(self.apply_button)
        buttons.addWidget(self.cancel_button)
        layout.addLayout(buttons)

    def show_proposal(self, proposal: BatchProposal, *, stale: bool) -> None:
        """Fill the review from a proposal. A stale member disables the button. D103, UXC4."""

        self._proposal = proposal
        self._stale = stale
        self.message.setText("")
        self.reason_edit.clear()
        strip = proposal.kind is BatchKind.PREFIX_STRIP
        grouped = dict(proposal.grouping)
        if strip:
            prefix = grouped["prefix"]
            self.action.setText(wording.strip_action(prefix))
            self.why.setText(wording.strip_why(prefix, grouped["table_version"]))
            self.reason_edit.setPlaceholderText("Reason (required)")
        else:
            block_words = words(BlockType(grouped["block_type"]))
            self.action.setText(wording.acknowledge_action())
            self.why.setText(wording.acknowledge_why(block_words, grouped["stage"], grouped["stage_name"]))
            self.reason_edit.setPlaceholderText("Reason (optional)")
        self.count.setText(wording.batch_count(strip, len(proposal.members)))
        self._fill_members(proposal)
        lines = []
        for item in proposal.not_affected:
            name = item.mnemonic if item.mnemonic else "this curve"
            lines.append(f"{name}: {item.reason}")
        self.not_affected.setText("\n".join(lines))
        self.not_affected_button.setText(wording.not_affected_heading(len(proposal.not_affected)))
        self.not_affected_button.setChecked(True)
        self.not_affected.setVisible(bool(lines))
        self.rerun_line.setVisible(stale)
        self._refresh_button()

    def member_checks(self) -> list[tuple[str, QtWidgets.QCheckBox]]:
        """Member id and its tick box, in proposal order."""

        return list(self._boxes)

    def excluded_ids(self) -> frozenset[str]:
        """Member ids whose boxes are clear."""

        return frozenset(member_id for member_id, box in self._boxes if not box.isChecked())

    def _fill_members(self, proposal: BatchProposal) -> None:
        while self._member_layout.count():
            item = self._member_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        self._boxes = []
        for member in proposal.members:
            if proposal.kind is BatchKind.PREFIX_STRIP:
                role_words = None if member.would_role is None else words(CurveRole(member.would_role))
                text = wording.strip_member_line(
                    member.mnemonic or "",
                    member.would_family,
                    member.would_mnemonic,
                    role_words,
                )
            else:
                text = member.message
            box = QtWidgets.QCheckBox(text)
            box.setChecked(True)
            box.toggled.connect(self._refresh_button)
            self._member_layout.addWidget(box)
            self._boxes.append((member.member_id, box))

    def _toggle_not_affected(self, open_list: bool) -> None:
        self.not_affected.setVisible(open_list and bool(self.not_affected.text()))

    def _kept(self) -> int:
        return sum(1 for _member_id, box in self._boxes if box.isChecked())

    def _refresh_button(self) -> None:
        proposal = self._proposal
        if proposal is None:
            return
        kept = self._kept()
        if proposal.kind is BatchKind.PREFIX_STRIP:
            self.apply_button.setText(wording.apply_curves(kept))
        else:
            self.apply_button.setText(wording.acknowledge_items(kept))
        self.apply_button.setEnabled(kept > 0 and not self._stale)

    def _apply(self) -> None:
        proposal = self._proposal
        if proposal is None or not self.apply_button.isEnabled():
            return
        reason = self.reason_edit.text()
        if proposal.kind is BatchKind.PREFIX_STRIP and reason.strip() == "":
            self.message.setText(wording.REASON_REQUIRED_INLINE)
            return
        self.message.setText("")
        self.commit_requested.emit(proposal, self.excluded_ids(), reason)
