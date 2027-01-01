"""Batch proposals and the one way a group scope is recorded. D103, UXC4, D35, D82.

A prefix strip is one decision on the prefix group. Acknowledging like
notices is one batch of per-item records that share a batch id. Neither
call writes a file or app-data. ``commit_batch`` is the only way
DETECTED_GROUP and ALL_MATCHING_IN_FILE are recorded.

Structure
---------
BatchKind, BatchMember, NotAffected, BatchProposal
    The preview. Building one changes nothing.
propose_prefix_strip, propose_acknowledgement
    Pure previews. A finding with no batch is refused.
commit_batch
    Append the records. A strip supersedes a decision already in force.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum

import polish
from polish.decisions.versions import versions_in_force
from polish.model.dataset import Curve
from polish.model.findings import (
    DecisionActor,
    DecisionRecord,
    DecisionScope,
    FindingRecord,
    evidence_digest,
)
from polish.model.ids import CurveRef
from polish.model.states import (
    BlockType,
    Disposition,
    IssueDisposition,
    UserAction,
    permitted_actions,
)

_WOULD_IDENTIFY = "Removing the prefix would identify this curve"
_MAPPED_STAYS = "Mapped by you; the mapping stays"
_OWN_NAME = "Identified by its own name; the prefix stays"


class BatchKind(Enum):
    """Which batch the review is. D103.

    Lives here, not on the state schema: the states snapshot does not gain a
    member for a batch.
    """

    PREFIX_STRIP = "PREFIX_STRIP"
    ACKNOWLEDGE = "ACKNOWLEDGE"


def _nonempty(text: str | None) -> bool:
    return isinstance(text, str) and text.strip() != ""


@dataclass(frozen=True)
class BatchMember:
    """One curve or notice the batch would record. D103, UXC4.

    ``member_id`` is the curve reference text for a strip and the finding id
    for an acknowledgement. The ``would_`` fields are set for a strip only.
    A member whose match has no family has ``would_family`` None.
    """

    member_id: str
    finding_id: str
    curve: CurveRef | None
    mnemonic: str | None
    message: str
    would_family: str | None
    would_mnemonic: str | None
    would_role: str | None
    would_tier: str | None

    def __post_init__(self) -> None:
        if not _nonempty(self.member_id) or not _nonempty(self.finding_id):
            raise ValueError("A batch member needs a member id and a finding id.")
        if self.curve is not None and not isinstance(self.curve, CurveRef):
            raise TypeError("curve must be a CurveRef or None.")
        if self.mnemonic is not None and not isinstance(self.mnemonic, str):
            raise TypeError("mnemonic must be a str or None.")
        if not _nonempty(self.message):
            raise ValueError("A batch member needs a message.")
        for name in ("would_family", "would_mnemonic", "would_role", "would_tier"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, str):
                raise TypeError(f"{name} must be a str or None.")


@dataclass(frozen=True)
class NotAffected:
    """One curve or notice the batch does not change, and why. D103, UXC4."""

    curve: CurveRef | None
    mnemonic: str | None
    finding_id: str | None
    reason: str

    def __post_init__(self) -> None:
        if self.curve is not None and not isinstance(self.curve, CurveRef):
            raise TypeError("curve must be a CurveRef or None.")
        if self.mnemonic is not None and not isinstance(self.mnemonic, str):
            raise TypeError("mnemonic must be a str or None.")
        if self.finding_id is not None and not _nonempty(self.finding_id):
            raise ValueError("finding_id must be a finding id or None.")
        if not _nonempty(self.reason):
            raise ValueError("A curve that is not affected needs a reason.")


@dataclass(frozen=True)
class BatchProposal:
    """A preview of one batch. Building it writes nothing. D103, UXC4.

    ``grouping`` is (name, value) pairs: prefix, table and table version for
    a strip; check, block type and stage for an acknowledgement.
    ``finding_ids`` are the findings the records will name before the caller
    leaves any member out.
    """

    kind: BatchKind
    action: UserAction
    scope: DecisionScope
    finding_ids: tuple[str, ...]
    grouping: tuple[tuple[str, str], ...]
    members: tuple[BatchMember, ...]
    not_affected: tuple[NotAffected, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.kind, BatchKind):
            raise TypeError("kind must be a BatchKind.")
        if not isinstance(self.action, UserAction):
            raise TypeError("action must be a UserAction.")
        if not isinstance(self.scope, DecisionScope):
            raise TypeError("scope must be a DecisionScope.")
        if type(self.finding_ids) is not tuple or not self.finding_ids:
            raise ValueError("A batch names the findings it would record.")
        if any(not _nonempty(item) for item in self.finding_ids):
            raise ValueError("A finding id is a non-empty string.")
        if type(self.grouping) is not tuple or not self.grouping:
            raise ValueError("A batch names why its members belong together.")
        for pair in self.grouping:
            if type(pair) is not tuple or len(pair) != 2 or not all(isinstance(item, str) for item in pair):
                raise TypeError("grouping is (name, value) pairs of strings.")
            if not _nonempty(pair[0]) or not _nonempty(pair[1]):
                raise ValueError("A grouping name and its value are non-empty.")
        if type(self.members) is not tuple or not self.members:
            raise ValueError("A batch lists its members.")
        if any(not isinstance(item, BatchMember) for item in self.members):
            raise TypeError("members must be BatchMember values.")
        if type(self.not_affected) is not tuple or any(not isinstance(item, NotAffected) for item in self.not_affected):
            raise TypeError("not_affected must be a tuple of NotAffected.")
        if self.kind is BatchKind.PREFIX_STRIP:
            if self.action is not UserAction.CHOOSE_OPTION or self.scope is not DecisionScope.DETECTED_GROUP:
                raise ValueError("A prefix strip is one choice on the detected group.")
        elif self.action is not UserAction.ACKNOWLEDGE or self.scope is not DecisionScope.ALL_MATCHING_IN_FILE:
            raise ValueError("An acknowledgement batch is one acknowledge on every matching item in this file.")


def propose_prefix_strip(session: object, finding: FindingRecord, curves: tuple[Curve, ...]) -> BatchProposal:
    """Preview stripping one prefix group. Writes nothing. D103, UXC4, D35, D91.

    The finding must be a ``prefix_group`` in ``session``. Members are that
    finding's members, except a curve an explicit mapping in force maps.
    That curve is not affected, with the reason "Mapped by you; the mapping
    stays", and it is not a member row. A curve that has the prefix but is
    not a member is not affected, with the reason "Identified by its own
    name; the prefix stays". Every other curve of the file is not affected,
    with the reason "No {prefix} prefix".

    Raises
    ------
    ValueError
        The finding is not a prefix group in this session, or no member row remains.
    """

    _session(session)
    _curves(curves)
    if not isinstance(finding, FindingRecord) or finding.check != "prefix_group":
        raise ValueError("This finding is not a prefix group, so there is no strip to review.")
    stored = _in_session(session, finding)
    evidence = stored.evidence.as_dict()
    prefix = evidence.get("prefix")
    version = evidence.get("table_version")
    if not isinstance(prefix, str) or not _nonempty(prefix) or not isinstance(version, str) or not _nonempty(version):
        raise ValueError("This prefix group has no prefix to strip, so there is no batch.")
    rows = _object_list(evidence.get("stripped_matches"), "stripped_matches")
    member_texts = _string_list(evidence.get("members"), "members")
    by_curve = {}
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("curve"), str):
            raise ValueError("A stripped match needs a curve reference.")
        by_curve[row["curve"]] = row
    members: list[BatchMember] = []
    for text in member_texts:
        row = by_curve.get(text)
        if row is None:
            raise ValueError(f"Prefix member {text} has no stripped match.")
        family = row.get("would_match_family")
        family_text = family if isinstance(family, str) and family.strip() != "" else None
        mnemonic = row.get("mnemonic")
        if not isinstance(mnemonic, str) or mnemonic.strip() == "":
            raise ValueError("A prefix member needs its mnemonic.")
        members.append(
            BatchMember(
                member_id=text,
                finding_id=stored.id,
                curve=CurveRef.parse(text),
                mnemonic=mnemonic,
                message=mnemonic,
                would_family=family_text,
                would_mnemonic=_optional_text(row.get("would_match_mnemonic")),
                would_role=_optional_text(row.get("would_match_role")),
                would_tier=_optional_text(row.get("would_match_tier")),
            )
        )
    if not members:
        raise ValueError("This prefix group has no members, so there is no batch.")
    from polish.decisions.apply import explicit_mappings

    mapped_curves = {item.curve for item in explicit_mappings(session)}
    member_rows = [item for item in members if item.curve not in mapped_curves]
    mapped_aside = [item for item in members if item.curve in mapped_curves]
    if not member_rows:
        raise ValueError("This prefix group has no members, so there is no batch.")
    shown = {item.member_id for item in member_rows}
    held_back = {item.member_id for item in mapped_aside}
    not_affected_rows = [
        NotAffected(item.curve, item.mnemonic, None, _MAPPED_STAYS) for item in mapped_aside
    ]
    for curve in curves:
        text = str(curve.ref)
        if text in shown or text in held_back:
            continue
        if curve.original_mnemonic.strip().upper().startswith(prefix.strip().upper()):
            reason = _OWN_NAME
        else:
            reason = f"No {prefix} prefix"
        not_affected_rows.append(NotAffected(curve.ref, curve.original_mnemonic, None, reason))
    return BatchProposal(
        BatchKind.PREFIX_STRIP,
        UserAction.CHOOSE_OPTION,
        DecisionScope.DETECTED_GROUP,
        (stored.id,),
        (("prefix", prefix), ("table", "vendor prefix table"), ("table_version", version)),
        tuple(member_rows),
        tuple(not_affected_rows),
    )


def propose_acknowledgement(session: object, finding: FindingRecord, curves: tuple[Curve, ...]) -> BatchProposal:
    """Preview acknowledging like open notices in this file. Writes nothing. D103, UXC4.

    Members are the session's open findings with the same check and block
    type, where acknowledge is permitted. There must be at least two after
    the curves a prefix would identify are left out. A left-out finding is
    not affected, with the reason "Removing the prefix would identify this
    curve". That exception does not apply when the group's decision in force
    rejects the prefix or excludes the curve.

    Raises
    ------
    ValueError
        Acknowledge is not permitted, or fewer than two notices remain.
    """

    _session(session)
    _curves(curves)
    if not isinstance(finding, FindingRecord):
        raise TypeError("finding must be a FindingRecord.")
    if UserAction.ACKNOWLEDGE not in permitted_actions(finding.block_type):
        raise ValueError(
            f"Acknowledge is not permitted for this item ({finding.block_type.value}), so there is no batch."
        )
    stored = _in_session(session, finding)
    from polish.decisions.session import outstanding

    open_items = [
        item
        for item in outstanding(session).get(stored.block_type, ())
        if item.check == stored.check
    ]
    if len(open_items) < 2:
        raise ValueError("Fewer than two open notices of this kind, so there is no batch.")
    blocked = _prefix_would_identify(session)
    members: list[BatchMember] = []
    left_out: list[NotAffected] = []
    by_column = {curve.ref.column_index: curve.original_mnemonic for curve in curves}
    for item in open_items:
        curve = _subject_curve(item)
        if curve is not None and curve in blocked:
            mnemonic = by_column.get(curve.column_index)
            if mnemonic is None:
                raw = item.evidence.as_dict().get("mnemonic")
                mnemonic = raw if isinstance(raw, str) else None
            left_out.append(NotAffected(curve, mnemonic, item.id, _WOULD_IDENTIFY))
            continue
        mnemonic_text = item.evidence.as_dict().get("mnemonic")
        members.append(
            BatchMember(
                member_id=item.id,
                finding_id=item.id,
                curve=curve,
                mnemonic=mnemonic_text if isinstance(mnemonic_text, str) else None,
                message=item.message,
                would_family=None,
                would_mnemonic=None,
                would_role=None,
                would_tier=None,
            )
        )
    if len(members) < 2:
        raise ValueError(
            "Fewer than two open notices of this kind remain after leaving out curves a prefix would identify, "
            "so there is no batch."
        )
    stage_name = _stage_name(stored.stage)
    return BatchProposal(
        BatchKind.ACKNOWLEDGE,
        UserAction.ACKNOWLEDGE,
        DecisionScope.ALL_MATCHING_IN_FILE,
        tuple(item.finding_id for item in members),
        (
            ("check", stored.check),
            ("block_type", stored.block_type.value),
            ("stage", str(stored.stage)),
            ("stage_name", stage_name),
        ),
        tuple(members),
        tuple(left_out),
    )


def commit_batch(
    session: object,
    proposal: BatchProposal,
    *,
    excluded: frozenset[str] = frozenset(),
    reason: str = "",
    timestamp: datetime | None = None,
) -> object:
    """Record one batch. Writes nothing to app-data. D103, UXC4, D35, D82, D96, D98.

    A new record replaces the answer in force or, when there is none, the
    last answer on that finding that nothing supersedes. A prefix strip that
    replaces an answer in ``asked_again`` keeps that answer's evidence digest
    and the new record's id joins ``asked_again``.

    ``excluded`` holds member ids. At least one member must remain. A strip
    is one CHOOSE_OPTION on the group, scope DETECTED_GROUP, with a new
    batch id, the excluded curve references, and a required reason. It
    supersedes a decision already in force on that group. An acknowledgement
    is one ACKNOWLEDGE per kept member, scope ALL_MATCHING_IN_FILE, sharing
    one batch id, timestamp and reason. The reason is optional. Each kept
    acknowledge member must still be open.

    Returns
    -------
    Session
        A new session with the records appended.

    Raises
    ------
    ValueError
        A non-member is excluded, every member is excluded, a strip has no
        reason, or an acknowledge member was decided since the proposal.
    """

    from polish.decisions.apply import _decision_to_replace, _replacement_digest, listed_options
    from polish.decisions.session import Session

    if not isinstance(session, Session):
        raise TypeError("session must be a Session.")
    if not isinstance(proposal, BatchProposal):
        raise TypeError("proposal must be a BatchProposal.")
    if type(excluded) is not frozenset or any(not isinstance(item, str) for item in excluded):
        raise TypeError("excluded must be a frozenset of member ids.")
    if not isinstance(reason, str):
        raise TypeError("reason must be a str.")
    known = {member.member_id for member in proposal.members}
    unknown = excluded - known
    if unknown:
        raise ValueError("An excluded member is not in this proposal.")
    kept = tuple(member for member in proposal.members if member.member_id not in excluded)
    if not kept:
        raise ValueError("At least one member must remain.")
    when = datetime.now(timezone.utc) if timestamp is None else timestamp
    if not isinstance(when, datetime):
        raise TypeError("timestamp must be a datetime or None.")
    versions = versions_in_force()
    batch_id = f"batch-{uuid.uuid4().hex}"
    by_id = {item.id: item for item in session.findings}
    if proposal.kind is BatchKind.PREFIX_STRIP:
        if reason.strip() == "":
            raise ValueError("A prefix strip requires a reason.")
        finding = by_id.get(proposal.finding_ids[0])
        if finding is None:
            raise ValueError("The prefix group is not in this session.")
        option = f"Strip {_group_value(proposal, 'prefix')}"
        if option not in listed_options(finding):
            raise ValueError(f"{option!r} is not an option this finding lists.")
        previous = _decision_to_replace(session.decisions, session.held_ids, finding.id)
        excluded_refs = tuple(member.member_id for member in proposal.members if member.member_id in excluded)
        record = _record(
            finding,
            UserAction.CHOOSE_OPTION,
            IssueDisposition.RESOLVED,
            reason,
            option,
            DecisionScope.DETECTED_GROUP,
            when,
            versions,
            session.file_hash,
            None if previous is None else previous.decision_id,
            batch_id,
            excluded_refs,
            _replacement_digest(finding, previous, session.asked_again),
        )
        records = (record,)
        asked_again = session.asked_again
        if previous is not None and previous.decision_id in session.asked_again:
            asked_again = asked_again | frozenset({record.decision_id})
    else:
        open_ids = _open_ids(session)
        records_list: list[DecisionRecord] = []
        for member in kept:
            finding = by_id.get(member.finding_id)
            if finding is None or finding.id not in open_ids:
                shown = member.finding_id if finding is None else finding.id
                raise ValueError(f"Finding {shown} was decided since this proposal was built.")
            previous = _decision_to_replace(session.decisions, session.held_ids, finding.id)
            records_list.append(
                _record(
                    finding,
                    UserAction.ACKNOWLEDGE,
                    IssueDisposition.ACCEPTED,
                    reason,
                    None,
                    DecisionScope.ALL_MATCHING_IN_FILE,
                    when,
                    versions,
                    session.file_hash,
                    None if previous is None else previous.decision_id,
                    batch_id,
                    (),
                    evidence_digest(finding),
                )
            )
        records = tuple(records_list)
        asked_again = session.asked_again
    return Session(
        schema_version=session.schema_version,
        input_path=session.input_path,
        file_hash=session.file_hash,
        decisions=session.decisions + records,
        findings=session.findings,
        held_ids=session.held_ids,
        hold=session.hold,
        asked_again=asked_again,
    )


def _record(
    finding: FindingRecord,
    action: UserAction,
    issue: IssueDisposition,
    reason: str,
    option: str | None,
    scope: DecisionScope,
    when: datetime,
    versions: tuple[tuple[str, str], ...],
    file_hash: object,
    supersedes: str | None,
    batch_id: str,
    excluded: tuple[str, ...],
    digest: str,
) -> DecisionRecord:
    return DecisionRecord(
        decision_id=f"dec-{uuid.uuid4().hex}",
        finding_id=finding.id,
        disposition=Disposition(issue, reason),
        action=action,
        chosen_option=option,
        scope=scope,
        actor=DecisionActor.USER,
        timestamp=when,
        app_version=polish.__version__,
        versions_in_force=versions,
        input_file_hash=file_hash,
        supersedes=supersedes,
        evidence_digest=digest,
        batch_id=batch_id,
        excluded=excluded,
    )


def _session(session: object) -> None:
    from polish.decisions.session import Session

    if not isinstance(session, Session):
        raise TypeError("session must be a Session.")


def _curves(curves: tuple[Curve, ...]) -> None:
    if type(curves) is not tuple or any(not isinstance(item, Curve) for item in curves):
        raise TypeError("curves must be a tuple of Curve.")


def _in_session(session: object, finding: FindingRecord) -> FindingRecord:
    found = [item for item in session.findings if item.id == finding.id]
    if not found:
        raise ValueError("This finding is not in the session, so there is no batch.")
    return found[0]


def _optional_text(value: object) -> str | None:
    if value is None:
        return None
    if isinstance(value, str) and value.strip() != "":
        return value
    return None


def _string_list(value: object, what: str) -> tuple[str, ...]:
    payload = _json_list(value, what)
    if not all(isinstance(item, str) and item.strip() != "" for item in payload):
        raise ValueError(f"{what} must be a list of non-empty strings.")
    return tuple(payload)


def _object_list(value: object, what: str) -> list[object]:
    return _json_list(value, what)


def _json_list(value: object, what: str) -> list[object]:
    if not isinstance(value, str):
        raise ValueError(f"{what} must be JSON text.")
    payload = json.loads(value)
    if not isinstance(payload, list):
        raise ValueError(f"{what} must be a JSON list.")
    return payload


def _subject_curve(finding: FindingRecord) -> CurveRef | None:
    curves = [ref for ref in finding.subject_refs if isinstance(ref, CurveRef)]
    if len(curves) != 1:
        return None
    return curves[0]


def _prefix_would_identify(session: object) -> set[CurveRef]:
    """Curves a prefix group would identify, unless that prefix is decided against. D103."""

    from polish.decisions.apply import current_decisions

    current = current_decisions(session.decisions, session.held_ids)
    blocked: set[CurveRef] = set()
    for finding in session.findings:
        if finding.check != "prefix_group" or finding.block_type is not BlockType.AMBIGUOUS_INTERPRETATION:
            continue
        evidence = finding.evidence.as_dict()
        if "stripped_matches" not in evidence:
            continue
        decision = current.get(finding.id)
        rejected = decision is not None and decision.action is UserAction.REJECT_PROPOSAL
        excluded = set() if decision is None else set(decision.excluded)
        if rejected:
            continue
        for row in _object_list(evidence.get("stripped_matches"), "stripped_matches"):
            if not isinstance(row, dict):
                continue
            family = row.get("would_match_family")
            text = row.get("curve")
            if not isinstance(family, str) or family.strip() == "" or not isinstance(text, str):
                continue
            if text in excluded:
                continue
            blocked.add(CurveRef.parse(text))
    return blocked


def _open_ids(session: object) -> set[str]:
    from polish.decisions.session import outstanding

    return {item.id for group in outstanding(session).values() for item in group}


def _group_value(proposal: BatchProposal, name: str) -> str:
    for key, value in proposal.grouping:
        if key == name:
            return value
    raise ValueError(f"This proposal has no {name}.")


def _stage_name(stage: int) -> str:
    from polish.model.words import STAGE_NAMES

    if stage < 0 or stage >= len(STAGE_NAMES):
        raise ValueError(f"Stage {stage} has no name.")
    return STAGE_NAMES[stage]
