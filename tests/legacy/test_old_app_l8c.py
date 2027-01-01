"""Load Multiple Files keeps the well on screen when no new file is loaded.

The monolith is not imported. The harness is tests/legacy/test_old_app_l6_switch.py:
_open_host, _write_pair, _run_on_screen, _screen, and _assert_records. That host
has the real set_active_well. Wells A and B are loaded with A active, then a
third file C is offered to Load Multiple Files.

Structure:
- _load_ab loads A and B and returns the host and both well ids.
- _write_c writes the third file.
- The limit and size tests refuse C, then run A, pick B, and pick A again.
- The read-failure test raises after the screen was cleared.
- The last test lets C load, and C becomes active.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest

from tests.legacy import test_old_app_l5 as l5
from tests.legacy import test_old_app_l6_switch as l6

_C_GR = [11.0, 12.0, 13.0]


def _write_c(tmp_path: Path) -> Path:
    """A third well, distinct from A and B."""
    file_c = tmp_path / "well_c.las"
    l5._write_las(
        file_c,
        "WELL_C",
        [("DEPTH", "M", "Depth"), ("GR", "API", "Gamma")],
        [[2000.0, 11.0], [2001.0, 12.0], [2002.0, 13.0]],
    )
    return file_c


def _load_ab(tmp_path: Path):
    """Load wells A and B. A is the well left active."""
    file_a, file_b = l6._write_pair(tmp_path)
    host = l6._open_host()
    l6._FileDialog.paths = (str(file_a), str(file_b))
    host.load_multiple_files()
    l6._require_loaded(host, "well A")
    well_a = l6._stored_id(host, file_a, "well A")
    well_b = l6._stored_id(host, file_b, "well B")
    if host.active_well_id != well_a:
        pytest.fail("well A is not active after A and B were loaded")
    l6._require_gap(host)
    return host, file_a, file_b, well_a, well_b


def _stored_paths(host) -> set[str]:
    found = set()
    for dataset in host.well_datasets.values():
        stored = dataset.get("file_path", "")
        if stored:
            found.add(os.path.normcase(str(Path(str(stored)).resolve())))
    return found


def _assert_c_not_loaded(host, file_c: Path) -> None:
    wanted = os.path.normcase(str(file_c.resolve()))
    if wanted in _stored_paths(host):
        pytest.fail("well C was stored")


def _assert_a_on_screen(host) -> None:
    frame = host.current_data
    if not isinstance(frame, pd.DataFrame) or "GR" not in frame.columns:
        pytest.fail("well A is not on screen")
    got = [float(value) for value in frame["GR"].tolist()]
    wanted = [row[1] for row in l6._A_ROWS]
    if got != wanted:
        pytest.fail(f"well A gamma on screen is {got}, not {wanted}")
    l6._require_gap(host)


def _run_a_then_pick_b_then_a(host, well_a: str, well_b: str, file_a: Path) -> None:
    """Run the well on screen, leave it, and pick it again."""
    l6._require_gap(host)
    l6._run_on_screen(host)
    before = l6._screen(host)
    host.set_active_well(well_b)
    l6._require_b_on_screen(host)
    host.set_active_well(well_a)
    pd.testing.assert_frame_equal(host.processed_data, before["processed_data"])
    l6._assert_records(host, before, well_a, file_a)


def test_well_limit_keeps_a_active_and_its_later_run(tmp_path):
    """Two wells are loaded and the limit is 2. C is refused. A stays active, and a later run of A comes back."""
    host, file_a, _file_b, well_a, well_b = _load_ab(tmp_path)
    file_c = _write_c(tmp_path)
    host.MAX_ACTIVE_WELLS = 2
    l6._Yes.errors.clear()
    l6._FileDialog.paths = (str(file_c),)
    host.load_multiple_files()
    _assert_c_not_loaded(host, file_c)
    if host.active_well_id != well_a:
        pytest.fail(f"well A is not active after C was refused: {host.active_well_id!r}")
    _assert_a_on_screen(host)
    _run_a_then_pick_b_then_a(host, well_a, well_b, file_a)


def test_size_refusal_keeps_a_active_and_its_later_run(tmp_path):
    """Answering No to the size of C skips it. A stays active, and a later run of A comes back."""
    host, file_a, _file_b, well_a, well_b = _load_ab(tmp_path)
    file_c = _write_c(tmp_path)
    wanted = os.path.normcase(str(file_c.resolve()))

    def _refuse_c(filepath):
        return os.path.normcase(str(Path(str(filepath)).resolve())) != wanted

    host.check_file_size_warning = _refuse_c
    l6._FileDialog.paths = (str(file_c),)
    host.load_multiple_files()
    _assert_c_not_loaded(host, file_c)
    if host.active_well_id != well_a:
        pytest.fail(f"well A is not active after C was skipped: {host.active_well_id!r}")
    _assert_a_on_screen(host)
    _run_a_then_pick_b_then_a(host, well_a, well_b, file_a)


def test_read_failure_puts_a_back_on_screen(tmp_path):
    """Reading C raises after the screen was cleared. A is active and its own data is back."""
    host, _file_a, _file_b, well_a, _well_b = _load_ab(tmp_path)
    file_c = _write_c(tmp_path)

    def _raise(_filepath):
        raise OSError("cannot read well C")

    host.load_las_file = _raise
    l6._Yes.errors.clear()
    l6._FileDialog.paths = (str(file_c),)
    host.load_multiple_files()
    _assert_c_not_loaded(host, file_c)
    if not l6._Yes.errors:
        pytest.fail("the failed read of C was not reported")
    if host.active_well_id != well_a:
        pytest.fail(f"well A is not active after C failed to read: {host.active_well_id!r}")
    _assert_a_on_screen(host)


def test_loaded_c_becomes_active(tmp_path):
    """When C loads, C becomes the active well."""
    host, _file_a, _file_b, well_a, well_b = _load_ab(tmp_path)
    file_c = _write_c(tmp_path)
    l6._Yes.errors.clear()
    l6._FileDialog.paths = (str(file_c),)
    host.load_multiple_files()
    l6._require_loaded(host, "well C")
    well_c = l6._stored_id(host, file_c, "well C")
    if well_a not in host.well_datasets or well_b not in host.well_datasets:
        pytest.fail("loading C dropped a well that was already loaded")
    if host.active_well_id != well_c:
        pytest.fail(f"well C is not active after it loaded: {host.active_well_id!r}")
    frame = host.current_data
    if not isinstance(frame, pd.DataFrame) or "GR" not in frame.columns:
        pytest.fail("well C is not on screen")
    got = [float(value) for value in frame["GR"].tolist()]
    if got != _C_GR:
        pytest.fail(f"well C gamma on screen is {got}, not {_C_GR}")
