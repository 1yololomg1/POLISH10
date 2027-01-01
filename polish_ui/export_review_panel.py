"""The export review tab. UXC10, D79, D83, D100, D102.

The tab lists the read-only profile, the source, waiting items, deferred
items, findings that cannot be overridden, out-of-date stages and answers,
and the files a write would create. Codes and engine reasons stay on the
tooltip. Write is enabled only when the window says the permission allows.
"""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from polish.decisions.apply import current_decisions
from polish.decisions.session import Session
from polish.model.states import BlockType, IssueDisposition
from polish.model.words import STAGE_NAMES, finding_kind
from polish.pipeline.run import WellRun
from polish_ui import wording
from polish_ui.loading import ReviewState
from polish_ui.theme import QUEUE_WIDTH


class _WrappingCheckBox(QtWidgets.QCheckBox):
    """Checkbox whose sentence wraps to the export-review tab. D109, D100.

    The queue region is QUEUE_WIDTH wide, which is narrower than the interval
    sentence on one line. The sentence wraps so the whole range stays visible.
    """

    def __init__(self, text: str, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding,
            QtWidgets.QSizePolicy.Policy.Minimum,
        )

    def setText(self, text: str) -> None:
        super().setText(text)
        self.updateGeometry()
        self._fit_height()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        self._fit_height()

    def _fit_height(self) -> None:
        """Give the wrapped sentence the height it needs. D109."""

        if self.width() <= 1:
            return
        needed = self.heightForWidth(self.width())
        if self.minimumHeight() != needed:
            self.setMinimumHeight(needed)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        """Height needed to wrap the sentence into ``width``. D109."""

        text_width = self._text_width(width)
        bounds = self.fontMetrics().boundingRect(
            QtCore.QRect(0, 0, text_width, 10_000),
            int(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.TextFlag.TextWordWrap),
            self.text(),
        )
        option = QtWidgets.QStyleOptionButton()
        self.initStyleOption(option)
        indicator = self.style().subElementRect(
            QtWidgets.QStyle.SubElement.SE_CheckBoxIndicator, option, self
        )
        return max(indicator.height(), bounds.height()) + 4

    def sizeHint(self) -> QtCore.QSize:
        """Laid-out width, and the height that width needs. D109."""

        width = self.width() if self.width() > 1 else QUEUE_WIDTH
        return QtCore.QSize(width, self.heightForWidth(width))

    def minimumSizeHint(self) -> QtCore.QSize:
        return self.sizeHint()

    def hitButton(self, pos: QtCore.QPoint) -> bool:
        return self.rect().contains(pos)

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        painter = QtWidgets.QStylePainter(self)
        option = QtWidgets.QStyleOptionButton()
        self.initStyleOption(option)
        option.text = ""
        painter.drawControl(QtWidgets.QStyle.ControlElement.CE_CheckBox, option)
        contents = self.style().subElementRect(
            QtWidgets.QStyle.SubElement.SE_CheckBoxContents, option, self
        )
        group = (
            QtGui.QPalette.ColorGroup.Active
            if self.isEnabled()
            else QtGui.QPalette.ColorGroup.Disabled
        )
        painter.setPen(self.palette().color(group, QtGui.QPalette.ColorRole.WindowText))
        painter.drawText(
            contents,
            int(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter | QtCore.Qt.TextFlag.TextWordWrap),
            self.text(),
        )

    def _text_width(self, width: int) -> int:
        option = QtWidgets.QStyleOptionButton()
        self.initStyleOption(option)
        contents = self.style().subElementRect(
            QtWidgets.QStyle.SubElement.SE_CheckBoxContents, option, self
        )
        spare = max(self.width() - contents.width(), 0) if self.width() > 1 else 24
        return max(width - spare, 1)


class ExportReviewPanel(QtWidgets.QWidget):
    """Scrollable export review. UXC10."""

    write_requested = QtCore.Signal()
    rerun_requested = QtCore.Signal()
    go_to_items_requested = QtCore.Signal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self._body = QtWidgets.QWidget()
        self._layout = QtWidgets.QVBoxLayout(self._body)
        self._layout.setContentsMargins(8, 8, 8, 8)
        self._layout.setSpacing(6)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self._body)
        scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.write_button = QtWidgets.QPushButton(wording.WRITE_REVIEW)
        self.write_button.setEnabled(False)
        self.write_button.clicked.connect(self.write_requested.emit)
        self.interval_box = _WrappingCheckBox(wording.INTERVAL_IMAGE_ON_SCREEN)
        self.interval_box.setChecked(False)
        self.interval_box.setEnabled(False)
        checkbox_row = QtWidgets.QWidget()
        checkbox_layout = QtWidgets.QHBoxLayout(checkbox_row)
        checkbox_layout.setContentsMargins(8, 4, 8, 0)
        checkbox_layout.addWidget(self.interval_box, 1)
        write_row = QtWidgets.QWidget()
        write_layout = QtWidgets.QHBoxLayout(write_row)
        write_layout.setContentsMargins(8, 0, 8, 4)
        write_layout.addStretch(1)
        write_layout.addWidget(self.write_button)
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll, 1)
        outer.addWidget(checkbox_row)
        outer.addWidget(write_row)
        self._file_labels: list[QtWidgets.QLabel] = []
        self.show_none()

    def show_none(self, stage0_messages: tuple[str, ...] = ()) -> None:
        """No run: nothing to review. Write stays disabled. UXC10."""

        self._clear()
        self._file_labels = []
        self._add_text(wording.REVIEW_NONE)
        for message in stage0_messages:
            self._add_text(message)
        self._layout.addStretch(1)
        self.write_button.setEnabled(False)
        self.reset_interval_box()

    def reset_interval_box(self) -> None:
        """Unchecked and disabled until the tracks show less than the full well. D109."""

        self.interval_box.setChecked(False)
        self.interval_box.setEnabled(False)
        self.interval_box.setText(wording.INTERVAL_IMAGE_ON_SCREEN)

    def set_interval_box(self, *, enabled: bool, text: str, uncheck: bool = False) -> None:
        """Update the interval checkbox without rebuilding the review list. D109."""

        self.interval_box.setText(text)
        self.interval_box.setEnabled(enabled)
        if uncheck or not enabled:
            self.interval_box.setChecked(False)

    def set_file_names(self, file_names: tuple[str, ...]) -> None:
        """Replace the file-name labels under Files that will be written. D109, UXC10."""

        heading_shown = any(label.text() == wording.HEADING_FILES for label in self._body.findChildren(QtWidgets.QLabel))
        if not heading_shown:
            return
        for label in self._file_labels:
            self._layout.removeWidget(label)
            label.hide()
            label.setParent(None)
            label.deleteLater()
        self._file_labels = []
        stretch = None
        if self._layout.count():
            item = self._layout.itemAt(self._layout.count() - 1)
            if item is not None and item.spacerItem() is not None:
                stretch = self._layout.takeAt(self._layout.count() - 1)
        for name in file_names:
            label = QtWidgets.QLabel(name)
            label.setWordWrap(True)
            label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
            self._layout.addWidget(label)
            self._file_labels.append(label)
        if stretch is not None:
            self._layout.addItem(stretch)
        else:
            self._layout.addStretch(1)

    def show_review(
        self,
        run: WellRun,
        session: Session,
        state: ReviewState,
        file_names: tuple[str, ...],
        *,
        write_enabled: bool,
    ) -> None:
        """Fill the review from the run, the session, and ``review_state``. UXC10, D100."""

        self._clear()
        self._heading(wording.HEADING_PROFILE)
        self._add_text(wording.EXPORT_PROFILE_READ_ONLY)
        self._heading(wording.HEADING_SOURCE)
        source = run.ingest.source_file
        self._add_text(source.path.name)
        self._add_text(f"{source.size_bytes} bytes")
        self._add_text(source.file_hash.hex_digest)
        self._heading(wording.HEADING_DATASET)
        self._add_text(wording.ACTIVE_DATASET_SOURCE)
        self._heading(wording.HEADING_CHANGES)
        self._add_text(wording.NO_TRANSFORMATIONS)
        if state.unchecked:
            self._add_text(wording.REVIEW_UNCHECKED)
        current = current_decisions(session.decisions, session.held_ids)
        reasons = {finding.id: reason for finding, reason in state.blocking_findings}
        record_reasons = {record.dependency_id: reason for record, reason in state.blocking_records}

        self._heading(wording.HEADING_WAITING)
        if not state.waiting:
            self._add_text(wording.NOTHING_WAITING)
        for finding in state.waiting:
            self._finding_row(finding, reasons.get(finding.id), finding_kind(finding.block_type))

        self._heading(wording.HEADING_DEFERRED)
        deferred = []
        for finding in session.findings:
            decision = current.get(finding.id)
            if decision is not None and decision.disposition.issue_disposition is IssueDisposition.DEFERRED:
                deferred.append((finding, decision.disposition.reason))
        if not deferred:
            self._add_text(wording.NOTHING_DEFERRED)
        for finding, reason in deferred:
            self._add_text(finding.message)
            if reason:
                self._add_text(reason)

        self._heading(wording.HEADING_CANNOT)
        blocked = [
            finding
            for finding in session.findings
            if finding.block_type
            in {BlockType.STRUCTURAL_DATA_FAILURE, BlockType.EXPORT_CONFORMANCE_FAILURE}
        ]
        if not blocked:
            self._add_text(wording.NOTHING_CANNOT)
        for finding in blocked:
            shown = wording.block_sentence(finding.block_type, STAGE_NAMES[finding.stage])
            self._finding_row(finding, reasons.get(finding.id), shown)

        self._heading(wording.HEADING_OUT_OF_DATE)
        stale_stages = [
            record
            for record, _reason in state.blocking_records
            if record.dependency_id.startswith("stage-")
        ]
        stale_answers = [
            record
            for record, _reason in state.blocking_records
            if not record.dependency_id.startswith("stage-")
        ]
        if not stale_stages and not stale_answers:
            self._add_text(wording.NOTHING_OUT_OF_DATE)
        findings_by_id = {item.id: item for item in session.findings}
        decisions_by_id = {item.decision_id: item for item in session.decisions}
        for record in stale_stages:
            number_text = record.dependency_id.removeprefix("stage-")
            name = STAGE_NAMES[int(number_text)] if number_text.isdecimal() else record.dependency_id
            row = QtWidgets.QWidget()
            line = QtWidgets.QHBoxLayout(row)
            line.setContentsMargins(0, 0, 0, 0)
            label = QtWidgets.QLabel(name)
            label.setWordWrap(True)
            label.setToolTip(record_reasons.get(record.dependency_id, record.cause))
            rerun = QtWidgets.QPushButton(wording.RERUN_RECOVERY)
            rerun.clicked.connect(self.rerun_requested.emit)
            go = QtWidgets.QPushButton(wording.GO_TO_ITEMS)
            go.clicked.connect(self.go_to_items_requested.emit)
            line.addWidget(label, 1)
            line.addWidget(rerun)
            line.addWidget(go)
            self._layout.addWidget(row)
        for record in stale_answers:
            decision = decisions_by_id.get(record.dependency_id)
            answered = None if decision is None else findings_by_id.get(decision.finding_id)
            text = wording.STALE_ANSWER if answered is None else f"{answered.message} {wording.STALE_ANSWER}"
            label = QtWidgets.QLabel(text)
            label.setWordWrap(True)
            label.setToolTip(record_reasons.get(record.dependency_id, record.cause))
            self._layout.addWidget(label)

        self._heading(wording.HEADING_FILES)
        self._file_labels = []
        for name in file_names:
            label = QtWidgets.QLabel(name)
            label.setWordWrap(True)
            label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
            self._layout.addWidget(label)
            self._file_labels.append(label)
        self._layout.addStretch(1)
        self.write_button.setEnabled(write_enabled)

    def visible_text(self) -> str:
        """Every label and button text on the tab, for tests. D100."""

        parts: list[str] = [self.write_button.text(), self.interval_box.text()]
        for label in self._body.findChildren(QtWidgets.QLabel):
            parts.append(label.text())
        for button in self._body.findChildren(QtWidgets.QPushButton):
            parts.append(button.text())
        return "\n".join(parts)

    def tooltips(self) -> tuple[str, ...]:
        """Tooltips on the tab. D100."""

        found: list[str] = []
        for widget in self._body.findChildren(QtWidgets.QWidget):
            tip = widget.toolTip()
            if tip:
                found.append(tip)
        return tuple(found)

    def _finding_row(self, finding: object, reason: str | None, shown: str) -> None:
        message = getattr(finding, "message")
        label = QtWidgets.QLabel(f"{message} ({shown})")
        label.setWordWrap(True)
        if reason:
            label.setToolTip(reason)
        self._layout.addWidget(label)

    def _heading(self, text: str) -> None:
        label = QtWidgets.QLabel(text)
        font = label.font()
        font.setBold(True)
        label.setFont(font)
        label.setWordWrap(True)
        self._layout.addWidget(label)

    def _add_text(self, text: str) -> None:
        label = QtWidgets.QLabel(text)
        label.setWordWrap(True)
        label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self._layout.addWidget(label)

    def _clear(self) -> None:
        self._file_labels = []
        while self._layout.count():
            item = self._layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.setParent(None)
                widget.deleteLater()
