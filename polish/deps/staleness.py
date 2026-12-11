"""Stamp what a stage result was built from, and report what is now out of date.

D80, D102, UXC3, C4. A stamp records the answers a result itself records, the
decision ids its selectors were given, the rule and table versions, and the
upstream results. freshness compares that stamp with a session. It does not
run a stage, rewrite a decision, or write a file. Unchanged answers stay
current. A decision the selectors were not given does not make a stage stale.

Structure
---------
ResultStamp, StampedRun
    The stamp of one run. ``answers`` is what the result records. ``given``
    is what the selectors returned on the run's own session. Comparisons
    use ``given``.
freshness
    One dependency record per stage that ran, then one per decision.
parameter_records
    Depth-derived quantities. The only parameter declaration.
stale_stage_numbers
    Stage numbers whose records are stale. The runner applies them.
impact_summary
    Stages and decisions whose cause names one trigger.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from polish.decisions.apply import (
    current_decisions,
    depth_unit_choices,
    explicit_mappings,
    null_choices,
    pass_choices,
    prefix_choices,
    unit_choices,
)
from polish.decisions.session import Session
from polish.decisions.versions import versions_in_force
from polish.model.findings import DecisionRecord
from polish.model.states import DependencyRecord, DependencyState
from polish.pipeline.run import WellRun
from polish.stages.s00_ingest import CONTRACT as _INGEST_CONTRACT
from polish.stages.s01_depth import CONTRACT as _DEPTH_CONTRACT
from polish.stages.s02_identify import CONTRACT as _IDENTIFY_CONTRACT
from polish.stages.s03_units import CONTRACT as _UNITS_CONTRACT
from polish.stages.s04_validity import CONTRACT as _VALIDITY_CONTRACT

# Stages 0-4 already declare their contracts. Stages 5-10 have none here.
_CONTRACTS = {
    0: _INGEST_CONTRACT,
    1: _DEPTH_CONTRACT,
    2: _IDENTIFY_CONTRACT,
    3: _UNITS_CONTRACT,
    4: _VALIDITY_CONTRACT,
}
_STAGE_ATTRS = (
    (0, "ingest"),
    (1, "depth"),
    (2, "identification"),
    (3, "units"),
    (4, "validity"),
)
_DEPTH_FIELDS = (
    "declared_step",
    "observed_step",
    "corrected_step",
    "recorded_strt",
    "recorded_stop",
    "displacement",
    "primary_standard_step",
)
_STAGE_ID = re.compile(r"stage-(\d+)")
_DATA_ALTERED = "No data has been altered"


@dataclass(frozen=True)
class ResultStamp:
    """What one stage result was built from. D80, D102.

    ``answers`` are the decision ids the result records, in result order.
    ``given`` are the decision ids the stage's selectors returned on the
    session that run loaded. ``upstream`` is ``(stage number, that stage's
    given)`` for each stage this one depends on. ``versions`` is the rule
    library and the shipped tables at the time of the stamp.
    """

    stage: int
    answers: tuple[str, ...]
    versions: tuple[tuple[str, str], ...]
    upstream: tuple[tuple[int, frozenset[str]], ...]
    given: frozenset[str]

    def __post_init__(self) -> None:
        if type(self.stage) is not int or self.stage not in range(5):
            raise ValueError("stage must be 0, 1, 2, 3, or 4.")
        if type(self.answers) is not tuple or any(not _text(item) for item in self.answers):
            raise TypeError("answers must be a tuple of decision ids.")
        _version_pairs(self.versions, "versions")
        if type(self.upstream) is not tuple:
            raise TypeError("upstream must be a tuple of (stage, given) pairs.")
        for pair in self.upstream:
            if type(pair) is not tuple or len(pair) != 2:
                raise TypeError("upstream must be a tuple of (stage, given) pairs.")
            number, given = pair
            if type(number) is not int or number not in range(5):
                raise ValueError("An upstream stage must be 0, 1, 2, 3, or 4.")
            if type(given) is not frozenset or any(not _text(item) for item in given):
                raise TypeError("An upstream given set must be a frozenset of decision ids.")
        if type(self.given) is not frozenset or any(not _text(item) for item in self.given):
            raise TypeError("given must be a frozenset of decision ids.")


@dataclass(frozen=True)
class StampedRun:
    """A run and the stamp of each stage that ran. D80, D102.

    The well run is kept. Its stage results are not copied and are not run again.
    """

    well_run: WellRun
    stamps: tuple[ResultStamp, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.well_run, WellRun):
            raise TypeError("well_run must be a WellRun.")
        if type(self.stamps) is not tuple or any(not isinstance(item, ResultStamp) for item in self.stamps):
            raise TypeError("stamps must be a tuple of ResultStamp.")
        stages = tuple(item.stage for item in self.stamps)
        if stages != tuple(sorted(set(stages))):
            raise ValueError("stamps must be one per stage, in stage order.")


@dataclass(frozen=True)
class ImpactSummary:
    """What one trigger made stale. D102, UXC3.

    ``stages`` are ascending. ``decisions`` keep the order of the records
    that were given. ``data_altered`` is the read-only sentence when every
    included stage is in 0-4. ``recovery`` names a re-run for each stage and
    a re-disposition for each decision.
    """

    trigger: str
    stages: tuple[int, ...]
    decisions: tuple[str, ...]
    decision_count: int
    data_altered: str
    export_blocked: bool
    recovery: tuple[str, ...]

    def __post_init__(self) -> None:
        if not _text(self.trigger):
            raise ValueError("trigger must be a non-empty string.")
        if type(self.stages) is not tuple or any(type(item) is not int for item in self.stages):
            raise TypeError("stages must be a tuple of stage numbers.")
        if tuple(sorted(self.stages)) != self.stages or len(set(self.stages)) != len(self.stages):
            raise ValueError("stages must be ascending and unique.")
        if type(self.decisions) is not tuple or any(not _text(item) for item in self.decisions):
            raise TypeError("decisions must be a tuple of decision ids.")
        if type(self.decision_count) is not int or self.decision_count != len(self.decisions):
            raise ValueError("decision_count must be the number of decisions.")
        if not _text(self.data_altered):
            raise ValueError("data_altered must be a non-empty string.")
        if type(self.export_blocked) is not bool:
            raise TypeError("export_blocked must be a bool.")
        if type(self.recovery) is not tuple or any(not _text(item) for item in self.recovery):
            raise TypeError("recovery must be a tuple of non-empty strings.")


def stamp_run(well_run: WellRun) -> StampedRun:
    """Stamp each stage result that ran. D80, D102.

    A stage that did not run is skipped. ``given`` is read from the run's
    own session, through the selectors that stage is given. Nothing is run
    again and nothing is written.

    Raises
    ------
    TypeError
        ``well_run`` is not a WellRun.
    ValueError
        A stage depends on a stage that did not run, or a choice has no
        decision id.
    """

    if not isinstance(well_run, WellRun):
        raise TypeError("well_run must be a WellRun.")
    session = well_run.session_load.session
    versions = versions_in_force()
    ran: list[tuple[int, object]] = []
    given_by_stage: dict[int, frozenset[str]] = {}
    for number, attr in _STAGE_ATTRS:
        result = getattr(well_run, attr)
        if result is None:
            continue
        ran.append((number, result))
        given_by_stage[number] = _selector_ids(session, number)
    stamps: list[ResultStamp] = []
    for number, result in ran:
        upstream: list[tuple[int, frozenset[str]]] = []
        for dependency in _CONTRACTS[number].depends_on_stages:
            if dependency not in given_by_stage:
                raise ValueError(f"Stage {number} depends on stage {dependency}, which did not run.")
            upstream.append((dependency, given_by_stage[dependency]))
        stamps.append(
            ResultStamp(
                stage=number,
                answers=_recorded_answers(number, result),
                versions=versions,
                upstream=tuple(upstream),
                given=given_by_stage[number],
            )
        )
    return StampedRun(well_run, tuple(stamps))


def freshness(
    stamped: StampedRun,
    session: Session,
    *,
    versions: tuple[tuple[str, str], ...] | None = None,
) -> tuple[DependencyRecord, ...]:
    """Compare a stamp with a session. D80, D102.

    One record per stamped stage, in stage order, then one per decision in
    session order. ``versions`` None reads ``versions_in_force``. A provided
    tuple is compared as given: its names must be the names
    ``versions_in_force`` returns, in that order. A stage is stale when a
    version differs, or when the selectors return a different set from
    ``given``, for this stage or for an upstream stage. An answer is current
    when it is in force, its versions match by name, and it is not held.
    Every record blocks export. This does not run a stage or rewrite a record.

    Raises
    ------
    TypeError
        ``stamped`` or ``session`` has the wrong type.
    ValueError
        A version name is present on only one side, or the provided names
        are not the loader names in loader order.
    """

    if not isinstance(stamped, StampedRun):
        raise TypeError("stamped must be a StampedRun.")
    if not isinstance(session, Session):
        raise TypeError("session must be a Session.")
    compared, order = _compared_versions(versions)
    records: list[DependencyRecord] = []
    for stamp in stamped.stamps:
        cause = _stage_cause(stamp, session, compared, order)
        records.append(_dependency(f"stage-{stamp.stage}", cause))
    for decision in session.decisions:
        records.append(_dependency(decision.decision_id, _answer_cause(decision, session, compared, order)))
    return tuple(records)


def parameter_records(depth: object, depth_unit: str | None) -> tuple[DependencyRecord, ...]:
    """Declare the depth-derived parameters. C4, D80, D102.

    ``depth_unit`` None means the unit to check is not set: nothing is
    declared and ``declare_depth_conversion`` is not called. Otherwise each
    quantity that is present is declared, in field order. A stale quantity
    is followed by one stage-1 record when any quantity is stale. No other
    parameter is declared.

    Raises
    ------
    TypeError
        ``depth_unit`` is not a string and is not None.
    """

    if depth_unit is None:
        return ()
    if not isinstance(depth_unit, str):
        raise TypeError("depth_unit must be a str or None.")
    from polish.stages.s03_units import declare_depth_conversion

    records: list[DependencyRecord] = []
    stale_causes: list[str] = []
    for name in _DEPTH_FIELDS:
        quantity = getattr(depth, name)
        if quantity is None:
            continue
        declaration = declare_depth_conversion(quantity, depth_unit)
        if declaration.invalidated:
            records.append(_dependency(quantity.name, declaration.reason))
            stale_causes.append(declaration.reason)
        else:
            records.append(_dependency(quantity.name, ""))
    if stale_causes:
        records.append(_dependency("stage-1", " ".join(stale_causes)))
    return tuple(records)


def stale_stage_numbers(records: Iterable[DependencyRecord]) -> frozenset[int]:
    """Stage numbers whose dependency record is stale. D80, D102.

    A parameter id is not a stage number. The result is what a caller passes
    to ``Runner.run`` as ``upstream_stale``. This does not mark another stage
    and does not copy the runner's stale check.

    Raises
    ------
    TypeError
        ``records`` contains something other than a DependencyRecord.
    """

    found: set[int] = set()
    for record in records:
        if not isinstance(record, DependencyRecord):
            raise TypeError("records must contain DependencyRecord instances.")
        match = _STAGE_ID.fullmatch(record.dependency_id)
        if match is not None and record.state is DependencyState.STALE:
            found.add(int(match.group(1)))
    return frozenset(found)


def impact_summary(trigger: str, records: Iterable[DependencyRecord]) -> ImpactSummary:
    """The stale stages and decisions whose cause names ``trigger``. D102, UXC3.

    Current records are left out. Stage numbers are ascending. Decision ids
    keep the order of ``records``. A stage above 4 is refused: no sentence
    is invented for data that a later stage could alter. Building the
    summary does not run a stage.

    Raises
    ------
    TypeError
        ``records`` contains something other than a DependencyRecord.
    ValueError
        ``trigger`` is empty, or an included stage is above 4.
    """

    if not _text(trigger):
        raise ValueError("trigger must be a non-empty string.")
    stage_numbers: list[int] = []
    decision_ids: list[str] = []
    included: list[DependencyRecord] = []
    for record in records:
        if not isinstance(record, DependencyRecord):
            raise TypeError("records must contain DependencyRecord instances.")
        if record.state is not DependencyState.STALE or trigger not in record.cause:
            continue
        included.append(record)
        match = _STAGE_ID.fullmatch(record.dependency_id)
        if match is not None:
            stage_numbers.append(int(match.group(1)))
        else:
            decision_ids.append(record.dependency_id)
    stages = tuple(sorted(set(stage_numbers)))
    above = [number for number in stages if number > 4]
    if above:
        raise ValueError(f"Stage {above[0]} is above 4. No data_altered sentence is defined for it.")
    decisions = tuple(decision_ids)
    recovery = tuple(f"re-run stage {number}" for number in stages)
    recovery += tuple(f"re-disposition {decision_id}" for decision_id in decisions)
    return ImpactSummary(
        trigger=trigger,
        stages=stages,
        decisions=decisions,
        decision_count=len(decisions),
        data_altered=_DATA_ALTERED,
        export_blocked=any(record.affects_export for record in included),
        recovery=recovery,
    )


def _stage_cause(
    stamp: ResultStamp,
    session: Session,
    compared: tuple[tuple[str, str], ...],
    order: tuple[str, ...],
) -> str:
    """Version parts, then this stage's answer parts, then each upstream stage."""

    parts = _version_parts(stamp.versions, compared, order)
    now = _selector_ids(session, stamp.stage)
    if stamp.given != now:
        parts.extend(_decision_parts(session, stamp.given, now))
    for number, stamped_ids in stamp.upstream:
        upstream_now = _selector_ids(session, number)
        if stamped_ids != upstream_now:
            parts.extend(_decision_parts(session, stamped_ids, upstream_now))
    return _join(parts)


def _answer_cause(
    decision: DecisionRecord,
    session: Session,
    compared: tuple[tuple[str, str], ...],
    order: tuple[str, ...],
) -> str:
    """Version parts, then the successor sentence when the decision is not in force."""

    parts = _version_parts(decision.versions_in_force, compared, order)
    current = current_decisions(session.decisions, session.held_ids)
    in_force = (
        decision.decision_id not in session.held_ids
        and current.get(decision.finding_id) is not None
        and current[decision.finding_id].decision_id == decision.decision_id
    )
    if not in_force:
        successor = current.get(decision.finding_id)
        if successor is not None and successor.decision_id != decision.decision_id:
            parts.append(f"decision {decision.decision_id} changed to {successor.decision_id}")
        else:
            parts.append(f"decision {decision.decision_id} changed")
    return _join(parts)


def _decision_parts(session: Session, stamped_ids: frozenset[str], now_ids: frozenset[str]) -> list[str]:
    """How ``stamped_ids`` and the selector ids differ, in session order. D102.

    A successor named in ``decision {old} changed to {new}`` gets no
    ``decision {new} changed`` part of its own. The same part is not repeated.
    """

    current = current_decisions(session.decisions, session.held_ids)
    successors: dict[str, str] = {}
    for decision in session.decisions:
        if decision.decision_id not in stamped_ids:
            continue
        successor = current.get(decision.finding_id)
        if successor is not None and successor.decision_id != decision.decision_id:
            successors[decision.decision_id] = successor.decision_id
    named_new = set(successors.values())
    seen: set[str] = set()
    parts: list[str] = []

    def add(part: str) -> None:
        if part not in parts:
            parts.append(part)

    for decision in session.decisions:
        decision_id = decision.decision_id
        seen.add(decision_id)
        if decision_id in successors:
            add(f"decision {decision_id} changed to {successors[decision_id]}")
        elif decision_id in stamped_ids and decision_id not in now_ids:
            add(f"decision {decision_id} changed")
        elif decision_id in now_ids and decision_id not in stamped_ids and decision_id not in named_new:
            add(f"decision {decision_id} changed")
    for decision_id in sorted(stamped_ids - seen):
        add(f"decision {decision_id} changed")
    if stamped_ids != now_ids and not parts:
        raise ValueError("The selector ids differ and no cause part was found.")
    return parts


def _selector_ids(session: Session, stage: int) -> frozenset[str]:
    """Decision ids the stage's selectors return now. D102.

    Stage 0 reads NULL choices, stage 1 depth-unit choices, stage 2 mappings,
    prefix strips and pass choices, stage 3 unit choices. Stage 4 is given none.
    """

    if stage == 0:
        choices: tuple[object, ...] = null_choices(session)
    elif stage == 1:
        choices = depth_unit_choices(session)
    elif stage == 2:
        choices = explicit_mappings(session) + prefix_choices(session) + pass_choices(session)
    elif stage == 3:
        choices = unit_choices(session)
    elif stage == 4:
        return frozenset()
    else:
        raise ValueError(f"Stage {stage} has no staleness selectors.")
    return _decision_ids(choices)


def _decision_ids(choices: tuple[object, ...] | Iterable[object]) -> frozenset[str]:
    found: list[str] = []
    for choice in choices:
        decision_id = getattr(choice, "decision_id", None)
        if not _text(decision_id):
            raise ValueError("A choice has no decision id.")
        found.append(decision_id)
    return frozenset(found)


def _recorded_answers(stage: int, result: object) -> tuple[str, ...]:
    """Decision ids the result records, in result order, skipping None. D102."""

    if stage == 0:
        return _one_id(getattr(result, "null_decision_id"))
    if stage == 1:
        return _one_id(getattr(result, "depth_unit_decision_id"))
    if stage == 2:
        recorded: list[str] = []
        seen: set[str] = set()

        def add(decision_id: str) -> None:
            if decision_id in seen:
                return
            seen.add(decision_id)
            recorded.append(decision_id)

        for item in result.curves:
            if item.decision_id is not None:
                add(item.decision_id)
        for item in result.prefix_strips:
            add(item.decision_id)
        for item in result.default_passes:
            add(item.decision_id)
        return tuple(recorded)
    if stage == 3:
        return tuple(item.decision_id for item in result.curves if item.decision_id is not None)
    return ()


def _one_id(decision_id: object) -> tuple[str, ...]:
    if decision_id is None:
        return ()
    if not _text(decision_id):
        raise ValueError("A recorded answer must be a decision id or None.")
    return (decision_id,)


def _compared_versions(
    versions: tuple[tuple[str, str], ...] | None,
) -> tuple[tuple[tuple[str, str], ...], tuple[str, ...]]:
    """The versions to compare, and the loader name order. D102.

    None reads the loaders. A provided tuple must name the same tables in
    the same order. Nothing is filled in when a name is missing.
    """

    live = versions_in_force()
    order = tuple(name for name, _version in live)
    if versions is None:
        return live, order
    _version_pairs(versions, "versions")
    names = tuple(name for name, _version in versions)
    if names != order:
        raise ValueError("versions names must be the names versions_in_force() returns, in that order.")
    return versions, order


def _version_parts(
    stamped: tuple[tuple[str, str], ...],
    compared: tuple[tuple[str, str], ...],
    order: tuple[str, ...],
) -> list[str]:
    """``{name} changed from {old} to {new}``, in loader order. D102."""

    left = _version_map(stamped)
    right = _version_map(compared)
    if set(left) != set(right):
        missing = ", ".join(sorted(set(left) ^ set(right)))
        raise ValueError(f"A version name is present on only one side: {missing}.")
    parts: list[str] = []
    for name in order:
        if name not in left or name not in right:
            raise ValueError(f"A version name is present on only one side: {name}.")
        if left[name] != right[name]:
            parts.append(f"{name} changed from {left[name]} to {right[name]}")
    return parts


def _version_map(pairs: tuple[tuple[str, str], ...]) -> dict[str, str]:
    mapped: dict[str, str] = {}
    for name, version in pairs:
        if name in mapped:
            raise ValueError(f"Duplicate version name {name!r}.")
        mapped[name] = version
    return mapped


def _version_pairs(pairs: object, label: str) -> None:
    if type(pairs) is not tuple or not pairs:
        raise TypeError(f"{label} must be a tuple of (name, version) pairs.")
    for pair in pairs:
        if type(pair) is not tuple or len(pair) != 2 or not _text(pair[0]) or not _text(pair[1]):
            raise TypeError(f"{label} must be a tuple of (name, version) pairs.")


def _dependency(dependency_id: str, cause: str) -> DependencyRecord:
    """One record. A non-empty cause is stale, and export is blocked. D102."""

    state = DependencyState.STALE if cause else DependencyState.CURRENT
    return DependencyRecord(dependency_id, state, True, cause)


def _join(parts: list[str]) -> str:
    """One space between parts. A repeated part is kept once, in first-seen order."""

    seen: set[str] = set()
    ordered: list[str] = []
    for part in parts:
        if part in seen:
            continue
        seen.add(part)
        ordered.append(part)
    return " ".join(ordered)


def _text(value: object) -> bool:
    return isinstance(value, str) and value.strip() != ""
