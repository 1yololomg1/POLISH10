"""QC images in the review write and the Mapped explicitly line. D109, D95, D19, D17."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import jsonschema
import pytest

from polish.decisions.session import save_session, session_path
from polish.pipeline.run import run_well
from polish.provenance.describe import OutputRefused
from polish.provenance.review import (
    ReviewImage,
    ReviewWriteFailed,
    build_review,
    export_records,
    qc_image_path,
    write_review,
)
from polish.deps import stamp_run
from tests.pipeline.test_run_well import _finding, _map, _roots, _well
from tests.pipeline.test_saved_well_reopens import _close_outstanding
from tests.provenance.test_review import _closed_run

_REPO = Path(__file__).resolve().parents[2]
_SCHEMA = _REPO / "polish" / "provenance" / "schema" / "review.schema.json"


def _image(*, full_well: bool, png: bytes = b"\x89PNG\r\n\x1a\nfake") -> ReviewImage:
    return ReviewImage(
        png=png,
        width=10,
        height=20,
        top=1000.0,
        bottom=1019.5,
        depth_unit="M",
        full_well=full_well,
        tracks=(("GR", 1), ("Sw", None)),
    )


def test_write_review_with_images_is_atomic_and_lists_matching_hashes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Failed temporary write, existing files, hashes, schema, and angle-bracket links. D109, D19."""

    path, tables, app = _well(tmp_path, [("GR", "GAPI")])
    run = _closed_run(path, tables, app)
    stored = session_path(path)
    png = b"\x89PNG\r\n\x1a\nimage-bytes"
    images = (_image(full_well=True, png=png),)
    markdown = tmp_path / "out" / "30_3-5 S.polish-review.md"
    report = build_review(
        run,
        run.session_load.session,
        export_records(stamp_run(run), run.session_load.session),
        local_tables_directory=tables,
        images=images,
        report_path=markdown,
    )
    document = report.document
    jsonschema.validate(document, json.loads(_SCHEMA.read_text(encoding="utf-8")))
    written = write_review(report, path, stored, markdown, images=images)
    image_path = qc_image_path(markdown, full_well=True)
    assert image_path.is_file()
    assert image_path.read_bytes() == png
    listed = document["qc_images"][0]
    assert listed["file"] == image_path.name
    assert listed["sha256"] == hashlib.sha256(image_path.read_bytes()).hexdigest()
    written_json = json.loads(markdown.with_suffix(".json").read_text(encoding="utf-8"))
    assert written_json["qc_images"][0]["file"] == image_path.name
    assert written_json["qc_images"][0]["sha256"] == hashlib.sha256(image_path.read_bytes()).hexdigest()
    markdown_text = markdown.read_text(encoding="utf-8")
    assert "## QC images" in markdown_text
    assert f"![QC image, full well](<{image_path.name}>)" in markdown_text
    assert " " in image_path.name

    existing = tmp_path / "keep" / "well.polish-review.md"
    existing.parent.mkdir()
    keep_image = qc_image_path(existing, full_well=True)
    keep_image.write_bytes(b"keep-me")
    report2 = build_review(
        run,
        run.session_load.session,
        export_records(stamp_run(run), run.session_load.session),
        local_tables_directory=tables,
        images=images,
        report_path=existing,
    )
    with pytest.raises(OutputRefused):
        write_review(report2, path, stored, existing, images=images)
    assert keep_image.read_bytes() == b"keep-me"

    target = tmp_path / "atomic" / "well.polish-review.md"
    target.parent.mkdir()
    report3 = build_review(
        run,
        run.session_load.session,
        export_records(stamp_run(run), run.session_load.session),
        local_tables_directory=tables,
        images=images,
        report_path=target,
    )

    def boom(*_args, **_kwargs):
        raise OSError("temporary write failed")

    monkeypatch.setattr(Path, "write_bytes", boom)
    with pytest.raises(ReviewWriteFailed):
        write_review(report3, path, stored, target, images=images)
    assert not target.exists()
    assert not qc_image_path(target, full_well=True).exists()
    monkeypatch.undo()
    assert written


def test_mapped_explicitly_line_names_family_role_and_label(tmp_path: Path):
    """Mapped explicitly to family, role words, and label when there is one. D95, D100."""

    path, tables, app = _well(tmp_path, [("APPLE", "GAPI"), ("DT", "US/FT")])
    first = run_well(path, local_tables_directory=tables, app_data=app)
    notice = _finding(first.identification, "mnemonic_unrecognised", "APPLE")
    mapped = _map(first.session_load.session, notice, "GAMMA_RAY_TOTAL")
    save_session(_close_outstanding(mapped))
    run = run_well(path, local_tables_directory=tables, app_data=app)
    records = export_records(stamp_run(run), run.session_load.session)
    report = build_review(run, run.session_load.session, records, local_tables_directory=tables)
    markdown = report.markdown()
    assert "Mapped explicitly to GAMMA_RAY_TOTAL," in markdown
    assert "option GAMMA_RAY_TOTAL" not in markdown
    mapped_rows = [
        finding
        for group in report.document["findings_by_block"]
        for finding in group["findings"]
        if finding["decision"] is not None and finding["decision"]["action"] == "MAP_EXPLICITLY"
    ]
    assert mapped_rows
    line_bits = markdown.split("Mapped explicitly to GAMMA_RAY_TOTAL,", 1)[1]
    assert "Measured log" in line_bits.split("\n", 1)[0]
