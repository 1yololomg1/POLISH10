"""The refusals tab. D106, UXC7, UXC3, UXC5.

A list and, under it, the selected card in one fixed shape. Not styled as
an error: no colour of its own, no icon, the queue's font. Selecting a card
is presentation only.

Structure
---------
RefusalsPanel
    The list, the card, and the out-of-date mark.
"""

from __future__ import annotations

from collections.abc import Mapping

from PySide6 import QtCore, QtWidgets

from polish.model.findings import FindingRecord
from polish_ui import wording
from polish_ui.refusals import RefusalCard

# The same row mark the findings list uses. D102, UXC3.
_OUT_OF_DATE = "(Out of date) "


class RefusalsPanel(QtWidgets.QWidget):
    """Refusals beside the findings list. D106, UXC7."""

    finding_selected = QtCore.Signal(object)
    count_changed = QtCore.Signal(int)

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._cards: tuple[RefusalCard, ...] = ()
        self._findings: dict[str, FindingRecord] = {}
        self._stale: frozenset[int] = frozenset()
        self._causes: dict[int, str] = {}
        self.list = QtWidgets.QListWidget()
        self.list.currentRowChanged.connect(self._show_row)
        self.detail = QtWidgets.QLabel("")
        self.detail.setWordWrap(True)
        self.detail.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.list, 2)
        layout.addWidget(self.detail, 3)
        self._show_empty()

    def count(self) -> int:
        """How many cards are listed, including zero. D106."""

        return len(self._cards)

    def cards(self) -> tuple[RefusalCard, ...]:
        """The cards in list order. D106."""

        return self._cards

    def set_cards(
        self,
        cards: tuple[RefusalCard, ...],
        findings: Mapping[str, FindingRecord],
        *,
        announce: bool = True,
    ) -> None:
        """Show these cards. ``announce`` selects the first one. D106, UXC5.

        A load passes ``announce`` False, so opening a file does not move
        the depth view. Marks from the previous file are cleared.
        """

        self._cards = tuple(cards)
        self._findings = dict(findings)
        self._stale = frozenset()
        self._causes = {}
        self.list.blockSignals(True)
        self.list.clear()
        for card in self._cards:
            self.list.addItem(self._item(card))
        self.list.blockSignals(False)
        if self._cards and announce:
            self.list.setCurrentRow(0)
        elif not self._cards:
            self._show_empty()
        else:
            self.detail.setText("")
            self.detail.setToolTip("")
        self.count_changed.emit(len(self._cards))

    def mark_out_of_date(self, stages: tuple[int, ...], causes: Mapping[int, str]) -> None:
        """Mark cards from these stages, with the queue's words, in italic. D102, UXC3."""

        self._stale = frozenset(stages)
        self._causes = {number: causes[number] for number in causes}
        self._repaint()

    def clear_out_of_date(self) -> None:
        """Remove the out-of-date marks. D102."""

        self._stale = frozenset()
        self._causes = {}
        self._repaint()

    def _repaint(self) -> None:
        for row, card in enumerate(self._cards):
            item = self.list.item(row)
            if item is None:
                continue
            self._paint(item, card)

    def _item(self, card: RefusalCard) -> QtWidgets.QListWidgetItem:
        item = QtWidgets.QListWidgetItem()
        self._paint(item, card)
        return item

    def _paint(self, item: QtWidgets.QListWidgetItem, card: RefusalCard) -> None:
        stale = card.stage in self._stale
        title = f"{_OUT_OF_DATE}{card.title}" if stale else card.title
        item.setText(f"{title}\n{card.interval}")
        tip = card.tip
        if stale:
            tip = f"{tip}\nOut of date: {self._causes.get(card.stage, '')}"
        item.setToolTip(tip)
        font = self.list.font()
        font.setItalic(stale)
        item.setFont(font)
        item.setData(QtCore.Qt.ItemDataRole.UserRole, card.finding_id)

    def _show_row(self, row: int) -> None:
        if row < 0 or row >= len(self._cards):
            if not self._cards:
                self._show_empty()
            return
        card = self._cards[row]
        self.detail.setText(
            "\n".join(
                (
                    card.title,
                    f"{wording.REFUSAL_INTERVAL}: {card.interval}",
                    f"{wording.REFUSAL_REASON}: {card.reason}",
                    f"{wording.REFUSAL_RESULT_LABEL}: {card.result}",
                    f"{wording.REFUSAL_EXPORT}: {card.export_effect}",
                )
            )
        )
        self.detail.setToolTip(card.tip)
        finding = self._findings.get(card.finding_id)
        if finding is not None:
            self.finding_selected.emit(finding)

    def _show_empty(self) -> None:
        self.detail.setText(wording.REFUSALS_NONE)
        self.detail.setToolTip("")
