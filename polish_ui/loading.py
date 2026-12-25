"""Run the engine for the interface, and record one decision. D98, D47, D48, D79, D102.

The interface keeps no decision state of its own. A decision goes through
polish.decisions and is saved beside the well (D47). The well is run again
when the user asks (Re-run), not after every decision. This-well decisions
are recorded here, and batches for this file go through the review (D103,
UXC4). No batch applies to another well.

Staleness is read here and nowhere else in the interface (D102, UXC3).
``stamp_load`` stamps a finished run. ``out_of_date`` compares that stamp
with the saved session. ``review_state`` is the export review's only
freshness read. None of them runs a stage.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from polish.decisions import (
    Session,
    SessionNotWritten,
    apply_decision,
    choose_changed_file,
    save_session,
)
from polish.decisions.apply import current_decisions
from polish.decisions.batch import BatchProposal, commit_batch, propose_acknowledgement, propose_prefix_strip
from polish.model.dataset import Curve
from polish.deps import StampedRun, freshness, impact_summary, stale_stage_numbers, stamp_run
from polish.model.findings import FindingRecord, project_for_export
from polish.model.states import (
    DependencyRecord,
    ExportPermission,
    UserAction,
    export_permission,
    permitted_actions,
)
from polish.pipeline.run import ProgressHook, WellRun, run_well, stage_lines
from polish.provenance.review import export_records, review_permission
from polish.stages.s00_ingest import IngestResult, UnclassifiedIngest

__all__ = [
    "LoadResult",
    "OutOfDate",
    "RecordedDecision",
    "ReviewState",
    "SessionNotWritten",
    "finished_stage_lines",
    "load_well",
    "out_of_date",
    "record_batch",
    "record_decision",
    "review_acknowledgement",
    "review_prefix_strip",
    "review_state",
    "stamp_load",
]


@dataclass(frozen=True)
class RecordedDecision:
    """One decision saved beside the well. D47.

    ``session`` is the session that was written. The caller keeps it until a
    reload of that save replaces it, so a second decision is not built on the
    session from before the save.
    """

    path: Path
    session: Session


@dataclass(frozen=True)
class LoadResult:
    """What one load produced. Exactly one of ``run``, ``unclassified``, ``error`` is set.

    ``partial`` is the Stage 0 result carried by an unclassified halt.
    """

    path: Path
    run: WellRun | None
    unclassified: str | None
    partial: IngestResult | None
    error: str | None


def finished_stage_lines(run: object) -> tuple[str, ...]:
    """One headline line for each stage the run produced. D98.

    The sentences are the ones the progress hook reports. This does not
    re-run the well.
    """

    if not isinstance(run, WellRun):
        raise TypeError("run must be a WellRun.")
    return stage_lines(run)


def load_well(
    path: Path,
    *,
    app_data: Path | None = None,
    local_tables_directory: Path | None = None,
    progress: ProgressHook | None = None,
) -> LoadResult:
    """Run Stages 0-4 with the saved answers. Writes nothing (D98).

    ``progress`` is the optional hook ``run_well`` calls as each stage starts
    and finishes. The window turns those calls into a signal. None reports
    nothing.
    """

    file_path = Path(path)
    try:
        run = run_well(
            file_path,
            app_data=app_data,
            local_tables_directory=local_tables_directory,
            progress=progress,
        )
    except UnclassifiedIngest as exc:
        return LoadResult(file_path, None, str(exc), exc.partial, None)
    except (OSError, ValueError, TypeError) as exc:
        return LoadResult(file_path, None, None, None, f"{type(exc).__name__}: {exc}")
    except Exception as exc:  # noqa: BLE001 - the window must report, never hang
        # Anything else the engine lets escape. Left uncaught it kills the load
        # thread and the window sits on "Running". The window says the file was
        # not read and names the error.
        return LoadResult(
            file_path,
            None,
            None,
            None,
            f"Unexpected error while reading, {type(exc).__name__}: {exc}",
        )
    return LoadResult(file_path, run, None, None, None)


def record_decision(
    session: Session,
    finding: FindingRecord,
    action: UserAction,
    *,
    reason: str = "",
    chosen_option: str | None = None,
    family_id: str | None = None,
    user_label: str | None = None,
    role: str | None = None,
    app_data: Path | None = None,
) -> RecordedDecision:
    """Record one this-well decision and save the session beside the well. D47, D48.

    The changed-file question is answered through ``choose_changed_file``,
    which keeps the old session file before the new one is written.

    Returns
    -------
    RecordedDecision
        The session file that was written, and the session that was written to it.

    Raises
    ------
    ValueError
        The engine refused the action, option, family, or role.
    SessionNotWritten
        The session could not be written. Its finding says why.
    """

    if finding.check == "session_file_changed" and action is UserAction.CHOOSE_OPTION:
        if chosen_option is None:
            raise ValueError("CHOOSE_OPTION requires a chosen option.")
        loaded = choose_changed_file(session, chosen_option)
        return RecordedDecision(save_session(loaded.session), loaded.session)
    updated = apply_decision(
        session,
        finding,
        action,
        reason=reason,
        chosen_option=chosen_option,
        family_id=family_id,
        user_label=user_label,
        role=role,
        app_data=app_data,
    )
    return RecordedDecision(save_session(updated), updated)


def review_prefix_strip(session: Session, finding: FindingRecord, curves: tuple[Curve, ...]) -> BatchProposal:
    """The strip preview for one prefix group. Writes nothing. D103, UXC4."""

    return propose_prefix_strip(session, finding, curves)


def review_acknowledgement(session: Session, finding: FindingRecord, curves: tuple[Curve, ...]) -> BatchProposal:
    """The acknowledgement preview for like open notices. Writes nothing. D103, UXC4."""

    return propose_acknowledgement(session, finding, curves)


def record_batch(
    session: Session,
    proposal: BatchProposal,
    excluded: frozenset[str],
    reason: str,
) -> RecordedDecision:
    """Record one this-file batch and save the session beside the well. D47, D103.

    A batch writes nothing to app-data. The session file is the only write.

    Returns
    -------
    RecordedDecision
        The session file that was written, and the session that was written to it.
    """

    updated = commit_batch(session, proposal, excluded=excluded, reason=reason)
    if not isinstance(updated, Session):
        raise TypeError("commit_batch must return a Session.")
    return RecordedDecision(save_session(updated), updated)


@dataclass(frozen=True)
class OutOfDate:
    """What a saved session made stale, without running a stage. D102, UXC3.

    ``stale_stages`` is ascending. ``causes`` maps a stage number to that
    stage record's cause. ``related`` is the stale decision ids from each
    recorded decision's impact summary, in order, without repeats.
    ``data_altered`` is the engine's sentence when the summaries set one.
    ``export_blocked`` is true when any of those summaries blocks export.
    """

    stale_stages: tuple[int, ...]
    causes: Mapping[int, str]
    related: tuple[str, ...]
    data_altered: str | None
    export_blocked: bool

    def __post_init__(self) -> None:
        if type(self.stale_stages) is not tuple or any(type(number) is not int for number in self.stale_stages):
            raise TypeError("stale_stages must be a tuple of stage numbers.")
        if self.stale_stages != tuple(sorted(set(self.stale_stages))):
            raise ValueError("stale_stages must be ascending and unique.")
        if not isinstance(self.causes, Mapping):
            raise TypeError("causes must map a stage number to its cause.")
        copied = {int(number): cause for number, cause in self.causes.items()}
        if any(not isinstance(cause, str) for cause in copied.values()):
            raise TypeError("causes must map a stage number to a str.")
        object.__setattr__(self, "causes", MappingProxyType(copied))
        if type(self.related) is not tuple or any(not isinstance(item, str) or item.strip() == "" for item in self.related):
            raise TypeError("related must be a tuple of decision ids.")
        if self.data_altered is not None and not isinstance(self.data_altered, str):
            raise TypeError("data_altered must be a str or None.")
        if type(self.export_blocked) is not bool:
            raise TypeError("export_blocked must be a bool.")


def stamp_load(run: WellRun) -> StampedRun:
    """Stamp one finished run. D102.

    The stamp is what a later record is compared with. This does not run
    the well again.

    Raises
    ------
    TypeError
        ``run`` is not a WellRun.
    """

    if not isinstance(run, WellRun):
        raise TypeError("run must be a WellRun.")
    return stamp_run(run)


def out_of_date(stamped: StampedRun, session: Session, recorded_ids: tuple[str, ...]) -> OutOfDate:
    """Compare a stamp with the session saved since the run. D102, UXC3.

    ``recorded_ids`` are the decision ids recorded after that run, in session
    order. The result names the stale stages, each stage's cause, and the
    related decisions. It does not run a stage.

    Raises
    ------
    ValueError
        The stamp and the session cannot be compared.
    TypeError
        An argument has the wrong type.
    """

    if not isinstance(stamped, StampedRun):
        raise TypeError("stamped must be a StampedRun.")
    if not isinstance(session, Session):
        raise TypeError("session must be a Session.")
    if type(recorded_ids) is not tuple or any(not isinstance(item, str) or item.strip() == "" for item in recorded_ids):
        raise TypeError("recorded_ids must be a tuple of decision ids.")
    records = freshness(stamped, session)
    causes: dict[int, str] = {}
    for record in records:
        number = _stage_number(record.dependency_id)
        if number is not None:
            causes[number] = record.cause
    related: list[str] = []
    seen: set[str] = set()
    summaries = []
    for decision_id in recorded_ids:
        summary = impact_summary(decision_id, records)
        summaries.append(summary)
        for decision in summary.decisions:
            if decision not in seen:
                seen.add(decision)
                related.append(decision)
    altered = summaries[0].data_altered if summaries else None
    if any(item.data_altered != altered for item in summaries):
        altered = None
    blocked = any(item.export_blocked for item in summaries)
    return OutOfDate(
        tuple(sorted(stale_stage_numbers(records))),
        causes,
        tuple(related),
        altered,
        blocked,
    )


@dataclass(frozen=True)
class ReviewState:
    """Export permission, waiting items, and the findings and records that block. D79, D80, D102, UXC10.

    ``waiting`` are findings with permitted actions and no decision in force.
    Each blocking pair is one finding or one record that
    ``export_permission`` refuses on its own, with that call's reason.
    ``unchecked`` is true when the freshness check raised.
    """

    permission: ExportPermission
    records: tuple[DependencyRecord, ...]
    waiting: tuple[FindingRecord, ...]
    blocking_findings: tuple[tuple[FindingRecord, str], ...]
    blocking_records: tuple[tuple[DependencyRecord, str], ...]
    unchecked: bool

    def __post_init__(self) -> None:
        if not isinstance(self.permission, ExportPermission):
            raise TypeError("permission must be an ExportPermission.")
        if type(self.records) is not tuple or any(not isinstance(item, DependencyRecord) for item in self.records):
            raise TypeError("records must be a tuple of DependencyRecord.")
        if type(self.waiting) is not tuple or any(not isinstance(item, FindingRecord) for item in self.waiting):
            raise TypeError("waiting must be a tuple of FindingRecord.")
        if type(self.unchecked) is not bool:
            raise TypeError("unchecked must be a bool.")


def review_state(stamped: StampedRun, session: Session) -> ReviewState:
    """Read export readiness for the session a decision would be recorded against. D79, D80, D102, UXC10.

    Calls ``export_records`` and ``review_permission``. Each blocking finding
    and record is found by calling ``export_permission`` on that one alone.
    If the freshness check raises, export is blocked and ``unchecked`` is true.
    This does not run a stage.
    """

    if not isinstance(stamped, StampedRun):
        raise TypeError("stamped must be a StampedRun.")
    if not isinstance(session, Session):
        raise TypeError("session must be a Session.")
    current = current_decisions(session.decisions, session.held_ids)
    waiting = tuple(
        item
        for item in session.findings
        if permitted_actions(item.block_type) and current.get(item.id) is None
    )
    try:
        records = export_records(stamped, session)
        permission = review_permission(session, records)
    except (TypeError, ValueError):
        blocked = ExportPermission(False, ("The freshness check could not be completed.",))
        return ReviewState(blocked, (), waiting, (), (), True)
    blocking_findings: list[tuple[FindingRecord, str]] = []
    for finding in session.findings:
        projected = project_for_export(finding, current.get(finding.id))
        alone = export_permission((projected,), ())
        if not alone.allowed and alone.reasons:
            blocking_findings.append((finding, alone.reasons[0]))
    blocking_records: list[tuple[DependencyRecord, str]] = []
    for record in records:
        alone = export_permission((), (record,))
        if not alone.allowed and alone.reasons:
            blocking_records.append((record, alone.reasons[0]))
    return ReviewState(
        permission,
        records,
        waiting,
        tuple(blocking_findings),
        tuple(blocking_records),
        False,
    )


def _stage_number(dependency_id: str) -> int | None:
    """The stage number in ``stage-{n}``, or None when the id is not a stage."""

    prefix = "stage-"
    if not dependency_id.startswith(prefix):
        return None
    number = dependency_id.removeprefix(prefix)
    if not number.isdigit():
        return None
    return int(number)
