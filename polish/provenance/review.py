"""Review report: the run the window shows, with the session's decisions applied.

D95 as amended, D79, D86, D100 as amended, D102 as amended, D17, D19, D14, D109, D110, UXC2, UXC10.

Structure
---------
export_records
    freshness() without the records of decisions that are not in force.
review_permission
    export_permission on the session findings the queue shows.
build_review
    One ReviewReport from a WellRun, the session, and those records.
write_review
    Markdown, JSON, and a byte-for-byte session copy. The input is not opened
    for writing.

The describe report stays decision-free. This report names files, not folders.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from polish.decisions.apply import current_decisions
from polish.decisions.session import Session, session_path
from polish.deps.staleness import StampedRun, freshness
from polish.model.dataset import DepthDirection, DepthRegularity
from polish.model.findings import DecisionActor, DecisionRecord, FindingRecord, project_for_export
from polish.model.ids import CurveRef, DatasetId, FileHash
from polish.model.states import (
    BlockType,
    CurveRole,
    DependencyRecord,
    EvidenceTier,
    ExportPermission,
    GapClass,
    GapFillOutcome,
    IssueDisposition,
    ProcessingEligibility,
    StageStatus,
    UnitInterpretation,
    ValidationOutcome,
    export_permission,
    permitted_actions,
)
from polish.model.words import (
    STAGE_NAMES,
    action_past,
    finding_kind,
    scope_sentence,
    structural_sentence,
    trace_step_sentence,
    validation_wording,
    words,
)
from polish.pipeline.run import WellRun
from polish.provenance.describe import (
    OutputRefused,
    _BLOCK,
    _REFUSAL_BLOCKS,
    _assemble,
    _counted,
    _refusal_reason,
    _sentence,
)
from polish.tables.loader import default_local_tables_directory, load_shipped_tables

SCHEMA_VERSION = "polish-review/2"
REVIEW_NOTICE = "This report shows POLISH's reading with the decisions in the session applied."
NO_PASS_CHOICE = "No pass choice applies to this file."
DECLINED_NONE = "POLISH declined nothing in this file."
AMBIGUOUS_GAP_REASON = (
    "POLISH has no agreed limit yet for a short dropout or for a tool that was not run, "
    "so it does not guess which this is."
)
_NOT_VERIFIED_SENTENCES = {
    "null_comparison.json": (
        "How POLISH compares values with the file's NULL has not been checked against the CWLS LAS specification."
    ),
    "null_sentinels.json": (
        "The list of common NULL values POLISH warns about has not been checked against the CWLS LAS specification."
    ),
}

_FINDING_HEADINGS = {
    BlockType.INFORMATIONAL: finding_kind(BlockType.INFORMATIONAL, plural=True),
    BlockType.AMBIGUOUS_INTERPRETATION: finding_kind(BlockType.AMBIGUOUS_INTERPRETATION, plural=True),
    BlockType.RULE_DEPENDENT_WARNING: finding_kind(BlockType.RULE_DEPENDENT_WARNING, plural=True),
    BlockType.SCIENTIFIC_PRECONDITION_FAILURE: "Methods not run",
    BlockType.STRUCTURAL_DATA_FAILURE: "File failures",
    BlockType.EXPORT_CONFORMANCE_FAILURE: "Export failures",
}


class ReviewWriteFailed(Exception):
    """A review file could not be written. ``replaced`` names files already replaced. D19."""

    def __init__(self, message: str, replaced: tuple[Path, ...] = ()) -> None:
        super().__init__(message)
        self.replaced = replaced


@dataclass(frozen=True)
class ReviewImage:
    """One QC image for the review report. The engine holds no Qt. D109, D17.

    ``png`` is the PNG bytes. ``tracks`` is each track's header and column,
    in order, with None for an empty or hidden slot.
    """

    png: bytes
    width: int
    height: int
    top: float
    bottom: float
    depth_unit: str
    full_well: bool
    tracks: tuple[tuple[str, int | None], ...]


@dataclass(frozen=True)
class ReviewReport:
    """One review result. Markdown is rendered from ``document``. D95.

    ``document`` is the JSON object. The Markdown is the human report.
    """

    document: dict[str, object]

    def json_text(self) -> str:
        """JSON text for the review JSON file. NaN is an error, not a token. D95."""

        return json.dumps(self.document, indent=2, ensure_ascii=False, allow_nan=False) + "\n"

    def markdown(self) -> str:
        """Markdown text for the review Markdown file. The first two lines are fixed. D95."""

        return _markdown(self.document)


def export_records(
    stamped: StampedRun,
    session: Session,
    *,
    versions: tuple[tuple[str, str], ...] | None = None,
) -> tuple[DependencyRecord, ...]:
    """Freshness records that can block export. D80, D102.

    ``freshness`` is unchanged. This drops the records of decisions that are
    not in force: a replaced answer is history, and a held answer's question
    or notice is what blocks. ``versions`` is passed through to ``freshness``.
    """

    if not isinstance(stamped, StampedRun):
        raise TypeError("stamped must be a StampedRun.")
    if not isinstance(session, Session):
        raise TypeError("session must be a Session.")
    records = freshness(stamped, session, versions=versions)
    in_force = {
        item.decision_id for item in current_decisions(session.decisions, session.held_ids).values()
    }
    kept: list[DependencyRecord] = []
    for record in records:
        if record.dependency_id.startswith("stage-") or record.dependency_id in in_force:
            kept.append(record)
    return tuple(kept)


def review_permission(session: Session, records: tuple[DependencyRecord, ...]) -> ExportPermission:
    """Whether this session may export, from the findings the queue shows. D79, D86, D80.

    ``session.findings`` includes questions an answer has settled and the
    session's own notices. Each finding is projected with the decision in
    force, or with none.
    """

    if not isinstance(session, Session):
        raise TypeError("session must be a Session.")
    if type(records) is not tuple or any(not isinstance(item, DependencyRecord) for item in records):
        raise TypeError("records must be a tuple of DependencyRecord.")
    current = current_decisions(session.decisions, session.held_ids)
    findings = [project_for_export(item, current.get(item.id)) for item in session.findings]
    return export_permission(findings, records)


def qc_image_path(report_path: Path | str, *, full_well: bool) -> Path:
    """The QC image path beside the review Markdown. D109, D19.

    ``full_well`` chooses ``<report stem>.qc-full-well.png`` or
    ``<report stem>.qc-interval.png``.
    """

    markdown_path = _markdown_path(Path(report_path))
    suffix = ".qc-full-well.png" if full_well else ".qc-interval.png"
    return markdown_path.with_name(markdown_path.stem + suffix)


def build_review(
    run: WellRun,
    session: Session,
    records: tuple[DependencyRecord, ...],
    *,
    local_tables_directory: Path | None = None,
    images: tuple[ReviewImage, ...] = (),
    report_path: Path | str | None = None,
) -> ReviewReport:
    """Build the review report from the run's own results. D95, D79, D96, D100, D102, D109.

    Reuses describe's assembly of the stage results. Findings, refusals and
    the result line come from ``session.findings``. File names replace folder
    paths. Does not write. ``images`` and ``report_path`` name the QC images
    in the report. With no images, ``qc_images`` is an empty list.
    """

    if not isinstance(run, WellRun):
        raise TypeError("run must be a WellRun.")
    if not isinstance(session, Session):
        raise TypeError("session must be a Session.")
    if type(records) is not tuple or any(not isinstance(item, DependencyRecord) for item in records):
        raise TypeError("records must be a tuple of DependencyRecord.")
    if type(images) is not tuple or any(not isinstance(item, ReviewImage) for item in images):
        raise TypeError("images must be a tuple of ReviewImage.")
    if images and report_path is None:
        raise TypeError("report_path is required when images are given.")
    tables = local_tables_directory if local_tables_directory is not None else default_local_tables_directory()
    assembled = _assemble(
        run.ingest,
        run.depth,
        run.identification,
        run.units,
        run.validity,
        tables,
        unclassified=None,
    )
    document = dict(assembled.document)
    names = _curve_names(run)
    current = current_decisions(session.decisions, session.held_ids)
    grouped, refusals, deferred, open_count = _session_findings(session, current, names)
    permission = review_permission(session, records)
    refusal_reason = _refusal_reason(run.ingest, run.depth, run.identification, run.units, run.validity)
    structural = refusal_reason is not None
    source_name = run.ingest.source_file.path.name
    document["schema_version"] = SCHEMA_VERSION
    document["notice"] = REVIEW_NOTICE
    document["structural_refusal"] = structural
    document["file"] = {
        "name": source_name,
        "sha256": run.ingest.source_file.file_hash.hex_digest,
        "size_bytes": run.ingest.source_file.size_bytes,
    }
    stage0 = dict(document["stage0"])
    stage0["path"] = source_name
    document["stage0"] = stage0
    tables_doc = dict(document["local_tables"])
    tables_path = tables_doc.get("path")
    tables_doc["path"] = None if not isinstance(tables_path, str) else Path(tables_path).name
    document["local_tables"] = tables_doc
    document["findings_by_block"] = grouped
    document["refusals"] = refusals
    document["deferred"] = deferred
    if structural:
        result = f"Refused: {refusal_reason}"
    else:
        curve_count = 0 if run.ingest.dataset is None else len(run.ingest.dataset.curves)
        declined = len(_declined_rows(document))
        result = (
            f"Read: {_counted(curve_count, 'curve', 'curves')}, "
            f"{_counted(open_count, 'open question', 'open questions')}, "
            f"{declined} not done by POLISH"
        )
    document["result"] = result
    document["default_passes"] = _pass_rows(run, names)
    document["prefix_strips"] = _strip_rows(run, names)
    document["session"] = _session_identity(session)
    document["export"] = {"allowed": permission.allowed, "reasons": list(permission.reasons)}
    document["qc_images"] = _qc_image_rows(images, report_path)
    return ReviewReport(document)


def planned_review_files(
    report_path: Path | str,
    session_file: Path | str | None,
    *,
    images: tuple[ReviewImage, ...] = (),
) -> tuple[Path, ...]:
    """The Markdown, JSON, session-copy and QC image paths ``write_review`` would write. D19, D95, D109."""

    markdown_path = _markdown_path(Path(report_path))
    files = [markdown_path, markdown_path.with_suffix(".json")]
    if session_file is not None:
        files.append(markdown_path.with_name(markdown_path.stem + ".session.json"))
    for image in images:
        files.append(qc_image_path(markdown_path, full_well=image.full_well))
    return tuple(files)


def write_review(
    report: ReviewReport,
    source: Path | str,
    session_file: Path | str | None,
    report_path: Path | str,
    *,
    overwrite: bool = False,
    images: tuple[ReviewImage, ...] = (),
) -> tuple[Path, ...]:
    """Write the Markdown, the JSON, a session copy, and any QC images. D17, D19, D83, D95, D109.

    ``report_path`` is the Markdown file the user named. ``.md`` is added
    unless the name already ends in ``.md``. The JSON is written beside it.
    When ``session_file`` is not None, a byte-for-byte copy is written as
    ``<report stem>.session.json``. Each image is written under the name
    ``qc_image_path`` gives. A target that is the input or the live
    session file is refused. An existing target is refused unless
    ``overwrite``. Every file is written to a temporary name first, then
    replaced. A failed temporary write changes no target. A later replace
    failure names the files already replaced. With no images, the files
    written are the same as before this row.
    """

    if not isinstance(report, ReviewReport):
        raise TypeError("report must be a ReviewReport")
    if type(overwrite) is not bool:
        raise TypeError("overwrite must be a bool")
    if type(images) is not tuple or any(not isinstance(item, ReviewImage) for item in images):
        raise TypeError("images must be a tuple of ReviewImage.")
    input_path = Path(source).resolve()
    live_session = session_path(Path(source)).resolve()
    markdown_path = _markdown_path(Path(report_path))
    json_path = markdown_path.with_suffix(".json")
    targets: list[tuple[Path, bytes]] = [
        (markdown_path, report.markdown().encode("utf-8")),
        (json_path, report.json_text().encode("utf-8")),
    ]
    session_copy: Path | None = None
    if session_file is not None:
        session_source = Path(session_file)
        session_copy = markdown_path.with_name(markdown_path.stem + ".session.json")
        targets.append((session_copy, session_source.read_bytes()))
    for image in images:
        targets.append((qc_image_path(markdown_path, full_well=image.full_well), image.png))
    named = Path(report_path).resolve()
    resolved = [(path.resolve(), payload) for path, payload in targets]
    protected = ((input_path, "the input file"), (live_session, "the live session file"))
    for candidate in (named, *(path for path, _payload in resolved)):
        for protected_path, label in protected:
            if candidate == protected_path:
                raise OutputRefused(f"The report path is {label}: {protected_path}")
    if not overwrite:
        existing = [path for path, _payload in resolved if path.exists()]
        if existing:
            names = ", ".join(str(path) for path in existing)
            raise OutputRefused(f"The report already exists: {names}")
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    _replace_all(resolved)
    written = tuple(path for path, _payload in resolved)
    return written


def _markdown_path(report_path: Path) -> Path:
    """The Markdown path. A well name may contain dots. D19."""

    if report_path.name.endswith(".md"):
        return report_path
    return report_path.with_name(report_path.name + ".md")


def _session_identity(session: Session) -> dict[str, str] | None:
    """Name and SHA-256 of the session file's bytes, or None when there is none. D47, D95."""

    stored = session_path(session.input_path)
    if not stored.is_file():
        return None
    digest = hashlib.sha256(stored.read_bytes()).hexdigest()
    return {"name": stored.name, "sha256": digest}


def _curve_names(run: WellRun) -> dict[str, str]:
    """Mnemonic and column for each curve reference. D30, D100."""

    names: dict[str, str] = {}
    if run.ingest.dataset is not None:
        for curve in run.ingest.dataset.curves:
            names[str(curve.ref)] = f"{curve.original_mnemonic} (column {curve.ref.column_index})"
        return names
    dataset_id = DatasetId.for_source(run.ingest.source_file.file_hash)
    for curve in run.ingest.audit.curves:
        ref = CurveRef(dataset_id, curve.column_index)
        names[str(ref)] = f"{curve.mnemonic} (column {curve.column_index})"
    return names


def _review_block_wording(block: BlockType, stage: object) -> str:
    """The block sentence. A structural stop names the stage that refused. UXC2, D100."""

    if block is BlockType.STRUCTURAL_DATA_FAILURE:
        if type(stage) is not int or stage < 0 or stage >= len(STAGE_NAMES):
            raise ValueError(f"A structural finding names stage {stage!r}.")
        return structural_sentence(STAGE_NAMES[stage])
    return _sentence(_BLOCK, block.value, "block type")


def _subject_words(finding: FindingRecord, names: dict[str, str]) -> str:
    """The curves a finding names, or the whole file. D30, D100."""

    labels: list[str] = []
    for ref in finding.subject_refs:
        if isinstance(ref, CurveRef):
            label = names.get(str(ref))
            if label is None:
                label = f"column {ref.column_index}"
            labels.append(label)
        elif isinstance(ref, FileHash):
            continue
    if not labels:
        return "the whole file"
    return ", ".join(labels)


def _decision_document(decision: DecisionRecord) -> dict[str, object]:
    """One decision in the review JSON. Codes stay. D79, D95, D100."""

    recorded_by = "User" if decision.actor is DecisionActor.USER else "All-wells default"
    action_code = None if decision.action is None else decision.action.value
    action_words = None if decision.action is None else action_past(decision.action)
    return {
        "decision_id": decision.decision_id,
        "action": action_code,
        "action_words": action_words,
        "chosen_option": decision.chosen_option,
        "family_id": decision.family_id,
        "role": decision.role,
        "user_label": decision.user_label,
        "reason": decision.disposition.reason,
        "scope": decision.scope.value,
        "scope_words": scope_sentence(decision.scope),
        "recorded_by": recorded_by,
        "time": decision.timestamp.isoformat(),
        "batch_id": decision.batch_id,
        "excluded": list(decision.excluded),
    }


def _session_findings(
    session: Session,
    current: dict[str, DecisionRecord],
    names: dict[str, str],
) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]], int]:
    """Findings, refusals, deferred items, and the open count from the session. D79, D86, D95."""

    grouped_members: dict[BlockType, list[dict[str, object]]] = {block: [] for block in BlockType}
    refusals: list[dict[str, object]] = []
    deferred: list[dict[str, object]] = []
    open_count = 0
    for finding in session.findings:
        decision = current.get(finding.id)
        if decision is None:
            disposition = IssueDisposition.UNDISPOSITIONED
        else:
            disposition = decision.disposition.issue_disposition
        if permitted_actions(finding.block_type) and decision is None:
            open_count += 1
        row = {
            "id": finding.id,
            "stage": finding.stage,
            "subjects": [str(ref) for ref in finding.subject_refs],
            "subject_words": _subject_words(finding, names),
            "message": finding.message,
            "disposition": words(disposition),
            "disposition_code": disposition.value,
            "decision": None if decision is None else _decision_document(decision),
            "evidence": {key: value for key, value in finding.evidence.fields},
        }
        grouped_members[finding.block_type].append(row)
        if finding.block_type in _REFUSAL_BLOCKS:
            refusals.append(
                {
                    "id": finding.id,
                    "stage": finding.stage,
                    "block_type": finding.block_type.value,
                    "wording": _review_block_wording(finding.block_type, finding.stage),
                    "message": finding.message,
                }
            )
        if decision is not None and disposition is IssueDisposition.DEFERRED:
            deferred.append(
                {
                    "id": finding.id,
                    "message": finding.message,
                    "reason": decision.disposition.reason,
                }
            )
    grouped: list[dict[str, object]] = []
    for block in BlockType:
        members = grouped_members[block]
        if not members:
            continue
        grouped.append(
            {
                "block_type": block.value,
                "wording": _review_block_wording(block, members[0]["stage"]),
                "findings": members,
            }
        )
    return grouped, refusals, deferred, open_count


def _pass_rows(run: WellRun, names: dict[str, str]) -> list[dict[str, object]]:
    """Default passes from the identification result. D94, D95."""

    if run.identification is None:
        return []
    rows: list[dict[str, object]] = []
    for item in run.identification.default_passes:
        rows.append(
            {
                "family_id": item.family_id,
                "pass_name": item.pass_name,
                "curves": [str(ref) for ref in item.curves],
                "curve_words": [_name_of(ref, names) for ref in item.curves],
                "decision_id": item.decision_id,
            }
        )
    return rows


def _strip_rows(run: WellRun, names: dict[str, str]) -> list[dict[str, object]]:
    """Prefix strips from the identification result. D103, D95."""

    if run.identification is None:
        return []
    rows: list[dict[str, object]] = []
    for item in run.identification.prefix_strips:
        rows.append(
            {
                "prefix": item.prefix,
                "decision_id": item.decision_id,
                "identified": [str(ref) for ref in item.identified],
                "identified_words": [_name_of(ref, names) for ref in item.identified],
                "excluded": [str(ref) for ref in item.excluded],
                "excluded_words": [_name_of(ref, names) for ref in item.excluded],
            }
        )
    return rows


def _name_of(ref: CurveRef, names: dict[str, str]) -> str:
    label = names.get(str(ref))
    if label is None:
        return f"column {ref.column_index}"
    return label


def _replace_all(targets: list[tuple[Path, bytes]]) -> None:
    """Write every temporary file, then replace. D19.

    A failed temporary write removes the temporaries and leaves every target
    unchanged. A failed replace names the files already replaced.
    """

    temporaries: list[Path] = []
    try:
        for path, payload in targets:
            temporary = path.with_name(f".{path.name}.partial")
            temporaries.append(temporary)
            temporary.write_bytes(payload)
    except Exception as exc:
        for temporary in temporaries:
            if temporary.exists():
                temporary.unlink()
        raise ReviewWriteFailed("The review files could not be written. No target was changed.") from exc
    replaced: list[Path] = []
    try:
        for (path, _payload), temporary in zip(targets, temporaries, strict=True):
            os.replace(temporary, path)
            replaced.append(path)
    except Exception as exc:
        for temporary in temporaries:
            if temporary.exists():
                temporary.unlink()
        named = ", ".join(str(path) for path in replaced) if replaced else "none"
        raise ReviewWriteFailed(
            f"The review files could not be written. Already replaced: {named}.",
            tuple(replaced),
        ) from exc


def _markdown(document: dict[str, object]) -> str:
    """Human report. Describe's layout, with the review differences. D95, D100."""

    lines: list[str] = [str(document["result"]), str(document["notice"]), ""]
    _file_section(lines, document)
    _review_stage0_section(lines, document)
    _review_depth_section(lines, document)
    _review_curve_section(lines, document)
    _review_units_section(lines, document)
    _review_validity_section(lines, document)
    _review_gap_section(lines, document)
    _passes_section(lines, document)
    _strips_section(lines, document)
    _findings_section(lines, document)
    _review_refusal_section(lines, document)
    _deferred_section(lines, document)
    _session_section(lines, document)
    _export_section(lines, document)
    _qc_images_section(lines, document)
    _review_version_section(lines, document)
    _review_unverified_section(lines, document)
    _tables_section(lines, document)
    _review_missing_section(lines, document)
    _review_run_section(lines, document)
    return "\n".join(lines) + "\n"


def _file_section(lines: list[str], document: dict[str, object]) -> None:
    file_info = document["file"]
    lines.append("## File identity")
    lines.append(f"- Name: {file_info['name']}")
    lines.append(f"- SHA-256: {file_info['sha256']}")
    lines.append(f"- Size: {file_info['size_bytes']} bytes")
    lines.append("")


def _review_depth_section(lines: list[str], document: dict[str, object]) -> None:
    """Depth axis. The alias names the curve, not its reference. D95, D100."""

    lines.append(f"## {STAGE_NAMES[1]}")
    depth = document["depth"]
    if depth is None:
        lines.append(f"Not run. {_review_stage_reason(document, 1)}")
        lines.append("")
        return
    lines.append(f"- Status: {_stage_status_words(depth['status'], 1)}")
    lines.append(f"- Direction: {_optional_words(DepthDirection, depth['direction'])}")
    lines.append(f"- Regularity: {_optional_words(DepthRegularity, depth['regularity'])}")
    lines.append(f"- Depth unit: {_shown(depth['depth_unit'])}")
    for key, label in (
        ("declared_step", "Declared step"),
        ("observed_step", "Observed step"),
        ("corrected_step", "Corrected step"),
        ("recorded_strt", "Recorded STRT"),
        ("recorded_stop", "Recorded STOP"),
        ("displacement", "Displacement"),
        ("primary_standard_step", "Primary standard step"),
    ):
        lines.append(f"- {label}: {_review_quantity_text(depth[key])}")
    alias = depth["alias"]
    if alias is None:
        lines.append("- Alias: not recorded")
    else:
        lines.append(f"- Alias: {alias['canonical_name']} from {_alias_words(document, alias['source'])}")
    lines.append("")


def _alias_words(document: dict[str, object], source: object) -> str:
    """The depth alias curve by mnemonic and column. D30, D100."""

    if not isinstance(source, str) or not source.startswith("curve:"):
        return "the depth curve"
    column_text = source.rsplit("#", 1)[-1]
    if not column_text.isdecimal():
        return "the depth curve"
    column = int(column_text)
    curves = document["curves"]
    if isinstance(curves, list):
        for curve in curves:
            if isinstance(curve, dict) and curve.get("column") == column:
                mnemonic = curve.get("mnemonic")
                if isinstance(mnemonic, str) and mnemonic.strip() != "":
                    return f"{mnemonic} (column {column})"
    return f"column {column}"


def _passes_section(lines: list[str], document: dict[str, object]) -> None:
    lines.append("## Default passes")
    passes = document["default_passes"]
    if not passes:
        lines.append(NO_PASS_CHOICE)
        lines.append("")
        return
    for item in passes:
        curves = ", ".join(item["curve_words"]) if item["curve_words"] else "none"
        lines.append(
            f"- {item['family_id']}: {item['pass_name']}. Curves: {curves}. ({item['decision_id']})"
        )
    lines.append("")


def _strips_section(lines: list[str], document: dict[str, object]) -> None:
    lines.append("## Prefix strips")
    strips = document["prefix_strips"]
    if not strips:
        lines.append("No prefix strip applies to this file.")
        lines.append("")
        return
    for item in strips:
        identified = ", ".join(item["identified_words"]) if item["identified_words"] else "none"
        excluded = ", ".join(item["excluded_words"]) if item["excluded_words"] else "none"
        lines.append(
            f"- {item['prefix']}: identified {identified}; excluded {excluded}. ({item['decision_id']})"
        )
    lines.append("")


def _findings_section(lines: list[str], document: dict[str, object]) -> None:
    lines.append("## Findings")
    groups = document["findings_by_block"]
    if not groups:
        lines.append("No findings were recorded.")
        lines.append("")
        return
    by_code = {group["block_type"]: group for group in groups}
    for block in BlockType:
        group = by_code.get(block.value)
        if group is None:
            continue
        lines.append(f"### {_FINDING_HEADINGS[block]}")
        for finding in group["findings"]:
            lines.append(f"- {finding['message']}")
            lines.append(f"  {finding['subject_words']}")
            lines.append(f"  {_decision_line(finding)}")
        lines.append("")


def _decision_line(finding: dict[str, object]) -> str:
    """The decision line. The decision id is last, in brackets. D95, D100."""

    decision = finding["decision"]
    disposition = finding["disposition"]
    if decision is None:
        return str(disposition)
    recorded = "Applied" if decision["recorded_by"] == "All-wells default" else "Recorded"
    if decision["action"] == "MAP_EXPLICITLY":
        role_words = words(CurveRole(str(decision["role"]))) if decision["role"] else ""
        first = f"Mapped explicitly to {decision['family_id']}, {role_words}"
        if decision["user_label"]:
            first = f"{first}, label {decision['user_label']}"
        parts = [first, str(decision["scope_words"]), f"{recorded} {_decision_time(decision['time'])}"]
    else:
        action = decision["action_words"] if decision["action_words"] else disposition
        parts = [str(action), str(decision["scope_words"]), f"{recorded} {_decision_time(decision['time'])}"]
        if decision["chosen_option"]:
            parts.append(f"option {decision['chosen_option']}")
    if decision["reason"]:
        parts.append(str(decision["reason"]))
    parts.append(f"({decision['decision_id']})")
    return ". ".join(parts[:-1]) + f" {parts[-1]}"


def _review_refusal_section(lines: list[str], document: dict[str, object]) -> None:
    """What POLISH declined, matching the window tab of that name. D106, D110."""

    lines.append(f"## {words(IssueDisposition.DECLINED_BY_POLISH)}")
    rows = _declined_rows(document)
    if not rows:
        lines.append(DECLINED_NONE)
        lines.append("")
        return
    for row in rows:
        lines.append(f"- {row}")
    lines.append("")


def _deferred_section(lines: list[str], document: dict[str, object]) -> None:
    lines.append("## Deferred")
    deferred = document["deferred"]
    if not deferred:
        lines.append("No deferred items.")
        lines.append("")
        return
    for item in deferred:
        lines.append(f"- {item['message']}")
        lines.append(f"  Reason: {item['reason']}")
    lines.append("")


def _session_section(lines: list[str], document: dict[str, object]) -> None:
    lines.append("## Session")
    session = document["session"]
    if session is None:
        lines.append("No session file.")
    else:
        lines.append(f"- Name: {session['name']}")
        lines.append(f"- SHA-256: {session['sha256']}")
    lines.append("")


def _export_section(lines: list[str], document: dict[str, object]) -> None:
    lines.append("## Export")
    export = document["export"]
    if export["allowed"] is True:
        lines.append("Export permitted.")
    else:
        reasons = export["reasons"]
        count = len(reasons)
        if count == 1:
            lines.append("Export is blocked until this is corrected: 1 reason.")
        else:
            lines.append(f"Export is blocked until this is corrected: {count} reasons.")
    lines.append("")


def _qc_image_rows(
    images: tuple[ReviewImage, ...],
    report_path: Path | str | None,
) -> list[dict[str, object]]:
    """The qc_images list. File names, not folders. D109, D95."""

    rows: list[dict[str, object]] = []
    for image in images:
        name = qc_image_path(report_path, full_well=image.full_well).name
        rows.append(
            {
                "file": name,
                "sha256": hashlib.sha256(image.png).hexdigest(),
                "interval": {
                    "top": image.top,
                    "bottom": image.bottom,
                    "unit": image.depth_unit,
                    "full_well": image.full_well,
                },
                "width": image.width,
                "height": image.height,
                "tracks": [{"header": header, "column": column} for header, column in image.tracks],
            }
        )
    return rows


def _qc_images_section(lines: list[str], document: dict[str, object]) -> None:
    """Name each QC image with its SHA-256, interval, and an angle-bracket link. D109, D95."""

    lines.append("## QC images")
    images = document["qc_images"]
    if not images:
        lines.append("No QC image was written.")
        lines.append("")
        return
    for item in images:
        interval = item["interval"]
        kind = "full well" if interval["full_well"] else "chosen on screen"
        lines.append(
            f"- {item['file']}: SHA-256 {item['sha256']}. "
            f"Interval: {kind}, {interval['top']:.2f} to {interval['bottom']:.2f} {interval['unit']}."
        )
        alt = "QC image, full well" if interval["full_well"] else "QC image, chosen on screen"
        lines.append(f"![{alt}](<{item['file']}>)")
    lines.append("")


def _tables_section(lines: list[str], document: dict[str, object]) -> None:
    tables = document["local_tables"]
    lines.append("## Local tables")
    lines.append(f"- Name: {_shown(tables['path'])}")
    lines.append(f"- Found: {'yes' if tables['found'] else 'no'}")
    lines.append(f"- Read: {'yes' if tables['read'] else 'no'}")
    lines.append("")


def _shown(value: object) -> str:
    if value is None or value == "":
        return "not recorded"
    return str(value)


def _review_quantity_text(value: dict[str, str] | None) -> str:
    if value is None:
        return "not recorded"
    unit = f" {value['unit']}" if value["unit"] else ""
    return f"{value['text']}{unit}"


def _optional_words(enum_cls: type, code: object) -> str:
    """Glossary words for a stored code, or not recorded. D100, D110."""

    if code is None or code == "":
        return "not recorded"
    return words(enum_cls(str(code)))


def _stage_status_words(status: object, stage: int) -> str:
    """Stage status in glossary words. A structural refusal names its stage. D100, UXC2, D110."""

    if status == StageStatus.REFUSED_STRUCTURAL.value:
        return structural_sentence(STAGE_NAMES[stage])
    return words(StageStatus(str(status)))


def _review_stage_reason(document: dict[str, object], number: int) -> str:
    for row in document["stages"]:
        if row["stage"] == number:
            if row["reason"]:
                return str(row["reason"])
            return f"{STAGE_NAMES[number]} status is {_stage_status_words(row['status'], number)}."
    return f"{STAGE_NAMES[number]} was not recorded."


def _review_stage_status(document: dict[str, object], number: int) -> str | None:
    for row in document["stages"]:
        if row["stage"] == number:
            return str(row["status"])
    return None


def _decision_time(value: object) -> str:
    """A decision time as YYYY-MM-DD HH:MM UTC. D110."""

    stamp = datetime.fromisoformat(str(value))
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    return stamp.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _family_line(family_id: object) -> str:
    """Display name and family id from the shipped family table. D110."""

    if family_id is None or family_id == "":
        return "not recorded"
    record = load_shipped_tables().family(str(family_id))
    if record is None:
        return str(family_id)
    return f"{record.display_name} ({family_id})"


def _lead_capital(text: str) -> str:
    """The first letter capitalised, and the rest left as written. D100, D110."""

    if text == "":
        return text
    return text[0].upper() + text[1:]


def _refusal_row(item: dict[str, object]) -> str:
    """The refusal's wording, then its message. An empty part is left out. D106, D110."""

    wording = item.get("wording")
    message = item.get("message")
    lead = wording if isinstance(wording, str) else ""
    body = message if isinstance(message, str) else ""
    if lead and body:
        return f"{lead}: {body}"
    if lead:
        return lead
    return body


def _curve_row(names: str, reason: str, evidence: str) -> str:
    """One not-validated row. An empty part is left out. D106, D110."""

    lead = words(ValidationOutcome.NOT_ELIGIBLE)
    if names:
        lead = f"{lead}: {names}"
    parts = [lead]
    if reason:
        parts.append(_lead_capital(reason))
    if evidence:
        parts.append(f"Evidence that would make them eligible: {evidence}")
    return ". ".join(parts)


def _declined_rows(document: dict[str, object]) -> list[str]:
    """Rows the Not done by POLISH section lists, from the review document. D106, D110.

    Each refusal, one row for each distinct validity reason and evidence, and
    each gap whose class is TOOL_ABSENCE_EVIDENCED. The count matches the tab.
    """

    rows: list[str] = []
    refusals = document["refusals"]
    if isinstance(refusals, list):
        for item in refusals:
            if isinstance(item, dict):
                rows.append(_refusal_row(item))
    grouped: dict[tuple[str, str], list[str]] = {}
    order: list[tuple[str, str]] = []
    ineligible = document["non_eligibility"]
    if isinstance(ineligible, list):
        for item in ineligible:
            if not isinstance(item, dict) or item.get("field") != "validity":
                continue
            reason = item.get("reason")
            evidence = item.get("evidence")
            key = (
                reason if isinstance(reason, str) else "",
                evidence if isinstance(evidence, str) else "",
            )
            if key not in grouped:
                order.append(key)
                grouped[key] = []
            mnemonic = item.get("mnemonic")
            grouped[key].append(str(mnemonic) if isinstance(mnemonic, str) else "")
    for key in order:
        reason, evidence = key
        names = ", ".join(name for name in grouped[key] if name)
        rows.append(_curve_row(names, reason, evidence))
    gaps = document["gap_inventory"]
    unit = ""
    depth = document["depth"]
    if isinstance(depth, dict) and isinstance(depth.get("depth_unit"), str):
        unit = depth["depth_unit"]
    if isinstance(gaps, list):
        for gap in gaps:
            if not isinstance(gap, dict) or gap.get("class") != GapClass.TOOL_ABSENCE_EVIDENCED.value:
                continue
            count = int(gap["sample_end"]) - int(gap["sample_start"])
            heading = (
                f"{gap['mnemonic']}, {float(gap['depth_at_start']):.2f} to "
                f"{float(gap['depth_at_end']):.2f}"
            )
            if unit:
                heading = f"{heading} {unit}"
            noun = "sample" if count == 1 else "samples"
            rows.append(f"Gap not filled: {heading}, {count} {noun}")
    return rows


def _review_stage0_section(lines: list[str], document: dict[str, object]) -> None:
    """Ingest, with STAGE_NAMES and glossary status words. D100, D110."""

    stage0 = document["stage0"]
    encoding = stage0["encoding"]
    lines.append(f"## {STAGE_NAMES[0]}")
    lines.append(f"- Status: {_stage_status_words(stage0['status'], 0)}")
    name = "not recorded" if encoding["name"] is None else encoding["name"]
    lines.append(f"- Encoding: {name} ({encoding['method']})")
    lines.append(f"- VERS: {_shown(stage0['vers'])}")
    lines.append(f"- WRAP: {_shown(stage0['wrap'])}")
    null = stage0["null"]
    lines.append(f"- NULL: {_shown(null['text'])}")
    lines.append(f"- STRT: {_header_depth(stage0['strt'])}")
    lines.append(f"- STOP: {_header_depth(stage0['stop'])}")
    lines.append(f"- STEP: {_header_depth(stage0['step'])}")
    if document["unclassified"] is True:
        lines.append(f"- Unclassified: {document['unclassified_message']}")
    lines.append("")


def _header_depth(item: dict[str, object]) -> str:
    text = _shown(item["text"])
    unit = item["unit"]
    if unit:
        return f"{text} {unit}"
    return text


def _review_curve_section(lines: list[str], document: dict[str, object]) -> None:
    """Curves with glossary words, family display names, and match-trace sentences. D100, D110."""

    lines.append("## Curves")
    curves = document["curves"]
    if not curves:
        lines.append("No curves were recorded.")
        lines.append("")
        return
    for curve in curves:
        lines.append(f"### Column {curve['column']} — {curve['mnemonic']}")
        lines.append(f"- Unit as written: {_shown(curve['unit_as_written'])}")
        description = curve["description"]
        if description:
            lines.append(f"- Description: {description}")
        identified = curve["identification"]
        if identified is None:
            lines.append("- Identification was not run.")
        else:
            lines.append(f"- Family: {_family_line(identified['family_id'])}")
            qualifiers = identified["qualifiers"]
            if qualifiers:
                rendered = ", ".join(f"{item['token']} ({item['name']})" for item in qualifiers)
                lines.append(f"- Qualifiers: {rendered}")
            lines.append(f"- Role: {_optional_words(CurveRole, identified['role'])}")
            lines.append(f"- Tier: {_optional_words(EvidenceTier, identified['tier'])}")
            lines.append(f"- Eligibility: {_optional_words(ProcessingEligibility, identified['eligibility'])}")
            if identified["label"]:
                lines.append(f"- Label: {identified['label']}")
            if identified["user_label"]:
                lines.append(f"- User label: {identified['user_label']}")
            trace = identified["trace"]
            if not trace:
                lines.append("- Match trace: none recorded")
            else:
                lines.append("- Match trace:")
                for step in trace:
                    lines.append(
                        "  - "
                        + trace_step_sentence(step["table"], step["entry"], step["rule"], bool(step["applied"]))
                    )
        lines.append("")


def _review_units_section(lines: list[str], document: dict[str, object]) -> None:
    """Units with glossary words. The Dimension line is left out. D100, D110."""

    lines.append(f"## {STAGE_NAMES[3]}")
    if _review_stage_status(document, 3) != "COMPLETE":
        lines.append(f"Not run. {_review_stage_reason(document, 3)}")
        lines.append("")
        return
    if not document["curves"]:
        lines.append("No curves were recorded.")
        lines.append("")
        return
    for curve in document["curves"]:
        units = curve["units"]
        lines.append(f"### {curve['mnemonic']}")
        lines.append(f"- Outcome: {_optional_words(UnitInterpretation, units['outcome'])}")
        lines.append(f"- Canonical unit: {_shown(units['canonical_unit'])}")
        lines.append(f"- Eligibility: {_optional_words(ProcessingEligibility, units['eligibility'])}")
        lines.append("")


def _review_validity_section(lines: list[str], document: dict[str, object]) -> None:
    """Validity with validation_wording. D100, UXC9, D110."""

    lines.append(f"## {STAGE_NAMES[4]}")
    if _review_stage_status(document, 4) != "COMPLETE":
        lines.append(f"Not run. {_review_stage_reason(document, 4)}")
        lines.append("")
        return
    if not document["curves"]:
        lines.append("No curves were recorded.")
        lines.append("")
        return
    for curve in document["curves"]:
        validity = curve["validity"]
        outcome = ValidationOutcome(str(validity["outcome"]))
        version = validity["rule_set_version"]
        lines.append(f"### {curve['mnemonic']}")
        lines.append(f"- {validation_wording(outcome, None if version is None else str(version))}")
        if validity["ineligibility_reason"]:
            lines.append(f"- Reason: {validity['ineligibility_reason']}")
        if validity["eligibility_evidence"]:
            lines.append(f"- Evidence: {validity['eligibility_evidence']}")
        applied = validity["family_rules_applied"]
        if applied:
            lines.append("- Family rules applied: " + ", ".join(applied))
        lines.append("")


def _review_gap_section(lines: list[str], document: dict[str, object]) -> None:
    """Gap inventory with depths, sample count, and glossary words. D100, D110."""

    lines.append("## Gap inventory")
    gaps = document["gap_inventory"]
    if not gaps:
        if document["depth"] is None or _review_stage_status(document, 4) != "COMPLETE":
            lines.append(f"Not run. {_review_stage_reason(document, 4)}")
        else:
            lines.append("No gaps.")
        lines.append("")
        return
    unit = ""
    depth = document["depth"]
    if isinstance(depth, dict) and isinstance(depth.get("depth_unit"), str) and depth["depth_unit"]:
        unit = f" {depth['depth_unit']}"
    for gap in gaps:
        count = int(gap["sample_end"]) - int(gap["sample_start"])
        noun = "sample" if count == 1 else "samples"
        lines.append(
            f"### {gap['mnemonic']}, {float(gap['depth_at_start']):.2f} to "
            f"{float(gap['depth_at_end']):.2f}{unit}, {count} {noun}"
        )
        lines.append(f"- Class: {_optional_words(GapClass, gap['class'])}")
        if gap["class"] == GapClass.AMBIGUOUS.value:
            lines.append(f"- Reason: {AMBIGUOUS_GAP_REASON}")
        else:
            lines.append(f"- Evidence: {gap['evidence']}")
        lines.append(f"- Confidence: {gap['confidence']}")
        lines.append(f"- Fill: {_optional_words(GapFillOutcome, gap['fill_outcome'])}")
        lines.append("")


def _review_version_section(lines: list[str], document: dict[str, object]) -> None:
    """POLISH version and table names without underscores. D110."""

    versions = document["versions"]
    lines.append("## Versions")
    lines.append(f"- POLISH: {versions['app']}")
    for item in versions["in_force"]:
        name = str(item["name"]).replace("_", " ")
        lines.append(f"- {name}: {item['version']}")
    lines.append("")


def _review_unverified_section(lines: list[str], document: dict[str, object]) -> None:
    """Not-verified files, each with its own sentence. D110."""

    lines.append("## Not verified")
    seen: list[str] = []
    for item in document["not_verified"]:
        name = str(item["file"])
        if name in seen:
            continue
        seen.append(name)
        sentence = _NOT_VERIFIED_SENTENCES.get(name)
        if sentence is None:
            lines.append(f"- {name}: not verified.")
        else:
            lines.append(f"- {sentence}")
    lines.append("")


def _review_missing_section(lines: list[str], document: dict[str, object]) -> None:
    lines.append("## Not available from the engine")
    missing = document["not_available_from_the_engine"]
    if not missing:
        lines.append("None.")
    else:
        for item in missing:
            lines.append(f"- {item}")
    lines.append("")


def _review_run_section(lines: list[str], document: dict[str, object]) -> None:
    """The Stages list, named with STAGE_NAMES. D100, D110."""

    lines.append("## Stages")
    for row in document["stages"]:
        stage = int(row["stage"])
        name = STAGE_NAMES[stage]
        status = _stage_status_words(row["status"], stage)
        if row["reason"]:
            lines.append(f"- {name}: {status}. {row['reason']}")
        else:
            lines.append(f"- {name}: {status}")
    lines.append("")

