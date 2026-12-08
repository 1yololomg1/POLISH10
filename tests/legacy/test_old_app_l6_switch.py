"""A well that was run, left, and picked again comes back without its run.

Two paths, both through the buttons. Load Multiple Files stores each well as
it was at load, and the first well stays active. The Load button asks before
it clears the screen, then stores the new file. Neither path stores the well
that was on screen. set_active_well puts the stored record back.

The monolith is not imported. load_multiple_files and reset_application_state
are compiled out of it the same way tests/legacy/test_old_app_l5c.py loads its
helpers. The host, the run, and the LAS writer come from the L5 modules.

Structure:
- _load_fns compiles the two button paths that are not already on the L5c host.
- _FileDialog answers Load Multiple Files. _Yes answers the unsaved-data question.
- _open_host builds the L5c host and binds the app's own reset.
- _write_pair writes well A (renamed curves, one gap) and well B (shared GR).
- _run_on_screen is the Process-button state: the L5 run, then one marked curve.
- The two tests leave that well and pick it again.
"""

from __future__ import annotations

import ast
import copy
import os
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from core.error_handler import ErrorSeverity
from tests.legacy import test_old_app_l5 as l5
from tests.legacy import test_old_app_l5c as l5c

_APP = Path(__file__).resolve().parents[2] / "advanced_preprocessing_system10.py"

_NAMES = (
    "load_multiple_files",
    "reset_application_state",
)

_A_ROWS = [
    [1000.0, 10.0, 2.20, -999.25],
    [1000.5, 20.0, 2.30, 0.20],
    [1001.0, 30.0, 2.40, 0.30],
    [1001.5, 40.0, 2.50, 0.35],
]
_B_GR = [80.0, 90.0, 100.0]
_B_GR_UNIT = "API"

_LOST_RUN = pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "set_active_well (5286) never stores the well being left; "
        "the only store is in process_current_well_blocking (5521)"
    ),
)


def _load_fns() -> dict:
    tree = ast.parse(_APP.read_text(encoding="utf-8"))
    found: dict[str, ast.AST] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name not in found:
            found[node.name] = node
    missing = [name for name in _NAMES if name not in found]
    if missing:
        raise AssertionError(f"not found in {_APP.name}: {missing}")
    module = ast.Module(body=[found[name] for name in _NAMES], type_ignores=[])
    ast.fix_missing_locations(module)
    try:
        import tkinter as tk
    except ImportError:
        tk = SimpleNamespace(TclError=Exception)
    namespace = {
        "os": os,
        "plt": l5.plt,
        "tk": tk,
        "filedialog": _FileDialog,
        "messagebox": _Yes,
        "SafeFileHandler": l5c._SafeFileHandler,
        "ErrorSeverity": ErrorSeverity,
    }
    exec(compile(module, str(_APP), "exec"), namespace)
    return namespace


class _FileDialog:
    """Stand-in for the Load Multiple Files dialog. paths is set by the test."""

    paths: tuple[str, ...] = ()

    @staticmethod
    def askopenfilenames(**_kwargs):
        return _FileDialog.paths


class _Yes:
    """The unsaved-data question. The answer is Yes, and the ask is recorded."""

    questions: list[str] = []
    errors: list[str] = []

    @staticmethod
    def askyesno(title, _message="", **_kwargs):
        _Yes.questions.append(str(title))
        return True

    @staticmethod
    def showerror(title, message="", **_kwargs):
        _Yes.errors.append(f"{title}: {message}")

    showwarning = showinfo = showerror


_NS = _load_fns()


def _open_host():
    """L5c load host, with the app's reset in place of the L5c stand-in.

    _load_host calls l5c._equip and then points the data tab at a stub.
    Equipping again would draw that tab into a tree this host does not have,
    and the Load button would stop after the file had already been read.
    """
    _Yes.questions.clear()
    _Yes.errors.clear()
    _FileDialog.paths = ()
    host = l5c._load_host()
    host.reset_application_state = MethodType(_NS["reset_application_state"], host)
    host.load_multiple_files = MethodType(_NS["load_multiple_files"], host)
    host.processing_history.clear_history = lambda: None
    host.root.title = lambda *_args, **_kwargs: None
    host.error_handler = None
    host.handle_ui_error = lambda *_args, **_kwargs: None
    host.handle_graceful_degradation = lambda *_args, **_kwargs: None
    return host


def _write_pair(tmp_path: Path) -> tuple[Path, Path]:
    """Well A has the curves the app renames, and one null. Well B shares GR."""
    file_a = tmp_path / "well_a.las"
    file_b = tmp_path / "well_b.las"
    l5._write_las(
        file_a,
        "WELL_A",
        [
            ("DEPTH", "M", "Depth"),
            ("GR", "GAPI", "Gamma"),
            ("RHOZ", "G/C3", "Density"),
            ("NPOR", "V/V", "Neutron"),
        ],
        _A_ROWS,
    )
    l5._write_las(
        file_b,
        "WELL_B",
        [
            ("DEPTH", "M", "Depth"),
            ("GR", _B_GR_UNIT, "Gamma"),
        ],
        [[5000.0, 80.0], [5001.0, 90.0], [5002.0, 100.0]],
    )
    return file_a, file_b


def _stored_id(host, path: Path, label: str) -> str:
    wanted = os.path.normcase(str(path.resolve()))
    found = []
    for well_id, dataset in host.well_datasets.items():
        stored = dataset.get("file_path", "")
        if not stored:
            continue
        if os.path.normcase(str(Path(str(stored)).resolve())) == wanted:
            found.append(well_id)
    if not found:
        detail = " | ".join(_Yes.errors)
        pytest.fail(f"{label} was not loaded. {detail}".strip())
    if len(found) != 1:
        pytest.fail(f"more than one stored record for {label}")
    return found[0]


def _require_loaded(host, label: str) -> None:
    if host.status_label.text == "Failed to load file":
        tail = " | ".join(str(line) for line in host._log[-12:])
        pytest.fail(f"{label} did not load: {tail}")
    if _Yes.errors:
        pytest.fail(f"{label} load reported: {' | '.join(_Yes.errors)}")


def _require_gap(host) -> None:
    frame = host.current_data
    if not isinstance(frame, pd.DataFrame) or "NPOR" not in frame.columns:
        pytest.fail("well A has no neutron curve to hold a gap")
    if not bool(frame["NPOR"].isna().any()):
        pytest.fail("well A has no gap")


def _require_b_on_screen(host) -> None:
    frame = host.current_data
    if not isinstance(frame, pd.DataFrame) or "GR" not in frame.columns:
        pytest.fail("well B is not on screen")
    got = frame["GR"].to_numpy(dtype=float)
    if len(got) != len(_B_GR) or not np.allclose(got, _B_GR, equal_nan=True):
        pytest.fail("well B is not on screen with its own values")
    unit = str(host.loaded_curve_info.get("GR", {}).get("unit", "")).strip().upper()
    if unit != _B_GR_UNIT:
        pytest.fail(f"well B gamma unit on screen is {unit!r}")


def _run_on_screen(host) -> None:
    """The state the Process button leaves on screen. Process All is not used."""
    try:
        l5._run(host, rename=True, standardize=False, unit="m")
    except AssertionError as error:
        pytest.fail(f"the run did not keep the loaded frame: {error}")
    renamed = {name: host.rename_map.get(name) for name in ("DEPTH", "RHOZ", "NPOR")}
    if renamed != {"DEPTH": "DEPT", "RHOZ": "RHOB", "NPOR": "NPHI"}:
        pytest.fail(f"the run did not rename DEPTH, RHOZ and NPOR: {host.rename_map}")
    if not isinstance(host.processed_data, pd.DataFrame):
        pytest.fail("well A has no processed data after the run")
    if "RHOZ" not in host.current_data.columns or "RHOB" not in host.processed_data.columns:
        pytest.fail("well A is not ready to mark a processed curve")
    l5c._shift_processed(host)
    shifted = host.processed_data["RHOB"].to_numpy(dtype=float)
    loaded = host.current_data["RHOZ"].to_numpy(dtype=float)
    if not np.allclose(shifted, loaded + 5.0, equal_nan=True):
        pytest.fail("well A processed data is not the run on screen")
    marker = host.processing_results.get("RHOB", {}).get("gap_filling", {})
    if marker.get("quality_metrics", {}).get("data_completeness") != 17.5:
        pytest.fail("well A has no marked processing result")


def _screen(host) -> dict:
    return {
        "processed_data": host.processed_data.copy(deep=True),
        "processing_results": copy.deepcopy(host.processing_results),
        "rename_map": copy.deepcopy(host.rename_map),
        "curve_info": copy.deepcopy(host.curve_info),
        "loaded_curve_info": copy.deepcopy(host.loaded_curve_info),
    }


def _numbers(left, right) -> bool:
    return isinstance(left, (float, np.floating)) or isinstance(right, (float, np.floating))


def _assert_equal(live, expected) -> None:
    if isinstance(live, pd.DataFrame) or isinstance(expected, pd.DataFrame):
        assert isinstance(live, pd.DataFrame) and isinstance(expected, pd.DataFrame)
        pd.testing.assert_frame_equal(live, expected)
        return
    if isinstance(live, np.ndarray) or isinstance(expected, np.ndarray):
        assert isinstance(live, np.ndarray) and isinstance(expected, np.ndarray)
        assert live.shape == expected.shape
        assert np.array_equal(live, expected, equal_nan=True)
        return
    if isinstance(live, dict) or isinstance(expected, dict):
        assert isinstance(live, dict) and isinstance(expected, dict)
        assert set(live) == set(expected)
        for key in expected:
            _assert_equal(live[key], expected[key])
        return
    if isinstance(live, (list, tuple)) or isinstance(expected, (list, tuple)):
        assert type(live) is type(expected)
        assert len(live) == len(expected)
        for item, other in zip(live, expected):
            _assert_equal(item, other)
        return
    if _numbers(live, expected):
        assert isinstance(live, (int, float, np.number)) and not isinstance(live, bool)
        assert isinstance(expected, (int, float, np.number)) and not isinstance(expected, bool)
        if np.isnan(float(live)) and np.isnan(float(expected)):
            return
        assert float(live) == float(expected)
        return
    assert live == expected


def _assert_records(host, before: dict, well_a: str, file_a: Path) -> None:
    _assert_equal(host.processing_results, before["processing_results"])
    _assert_equal(host.rename_map, before["rename_map"])
    _assert_equal(host.curve_info, before["curve_info"])
    _assert_equal(host.loaded_curve_info, before["loaded_curve_info"])
    record = host.well_datasets[well_a]
    assert Path(str(record["file_path"])).resolve() == file_a.resolve()


@_LOST_RUN
def test_multiple_files_keeps_the_run_when_the_well_is_picked_again(tmp_path):
    """Load Multiple Files, run the first well, Set Active the second, Set Active the first."""
    file_a, file_b = _write_pair(tmp_path)
    host = _open_host()
    _FileDialog.paths = (str(file_a), str(file_b))
    host.load_multiple_files()
    _require_loaded(host, "well A")
    well_a = _stored_id(host, file_a, "well A")
    well_b = _stored_id(host, file_b, "well B")
    if host.active_well_id != well_a:
        pytest.fail("the first well is not active")
    _require_gap(host)
    _run_on_screen(host)
    before = _screen(host)
    host.set_active_well(well_b)
    _require_b_on_screen(host)
    host.set_active_well(well_a)
    pd.testing.assert_frame_equal(host.processed_data, before["processed_data"])
    _assert_records(host, before, well_a, file_a)


@_LOST_RUN
def test_second_load_keeps_the_run_when_the_well_is_picked_again(tmp_path):
    """Load file A, run it, Load file B answering Yes, then Set Active well A."""
    file_a, file_b = _write_pair(tmp_path)
    host = _open_host()
    host.file_path_var.set(str(file_a))
    host.load_file()
    _require_loaded(host, "well A")
    well_a = _stored_id(host, file_a, "well A")
    if host.active_well_id != well_a:
        pytest.fail("well A is not active after load")
    _require_gap(host)
    _run_on_screen(host)
    before = _screen(host)
    _Yes.questions.clear()
    host.file_path_var.set(str(file_b))
    host.load_file()
    if "Unsaved Processed Data" not in _Yes.questions:
        pytest.fail("the second load did not ask about unsaved processed data")
    _require_loaded(host, "well B")
    _stored_id(host, file_b, "well B")
    if well_a not in host.well_datasets:
        pytest.fail("well A was not loaded")
    _require_b_on_screen(host)
    host.set_active_well(well_a)
    pd.testing.assert_frame_equal(host.processed_data, before["processed_data"])
    _assert_records(host, before, well_a, file_a)
