"""Run the engine for the interface, and record one decision. D98, D47, D48, D79.

The interface keeps no decision state of its own. A decision goes through
polish.decisions and is saved beside the well (D47). The well is run again
when the user asks (Re-run), not after every decision. Only this-well
decisions (THIS_ITEM) are recorded here. "All wells" needs the scope preview
of UXC4, which is not built.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from polish.decisions import (
    Session,
    SessionNotWritten,
    apply_decision,
    choose_changed_file,
    save_session,
)
from polish.model.findings import FindingRecord
from polish.model.states import UserAction
from polish.pipeline.run import ProgressHook, WellRun, run_well, stage_lines
from polish.stages.s00_ingest import IngestResult, UnclassifiedIngest

__all__ = [
    "LoadResult",
    "RecordedDecision",
    "SessionNotWritten",
    "finished_stage_lines",
    "load_well",
    "record_decision",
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
