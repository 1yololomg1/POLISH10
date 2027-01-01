"""Maximum Gap Size is a length, and a longer gap stays blank.

The monolith is not imported. Functions and the classes the run needs are
compiled out of it the way tests/legacy/test_old_app_l8.py compiles its
button path. Synthetic wells only.

Structure:
- _compile loads methods, module functions, and the zone and scale classes.
- _host builds a stand-in with the real fillers and a made-up well.
- Tests 1-9, 11, 13-22 run process_data_thread and read the processed curve.
- Tests 10 and 12 build the Gap Filling tab and read the widgets.
"""

from __future__ import annotations

import ast
import copy
import gc
import warnings
from datetime import datetime
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytest

from core.gap_filling import AdvancedGapFiller, GapFillingParameters
from core.petrophysical_relationship_validation import PetrophysicalRelationshipValidator
from tests.legacy import test_old_app_l5 as l5
from tests.legacy import test_old_app_l5b as l5b
from tests.legacy import test_old_app_l5c as l5c
from ui.constants import EVENT_CONFIGURE, FONT_DEFAULT

_APP = Path(__file__).resolve().parents[2] / "advanced_preprocessing_system10.py"
_TAB = Path(__file__).resolve().parents[2] / "ui" / "processing_tab.py"

_ROWS = 9000
_START_M = 1000.0
_STEP_M = 0.25
_GAP_START = 3000
_FEET = 0.3048

_METHOD_NAMES = (
    "process_data_thread",
    "_initialize_processing_pipeline",
    "_validate_and_standardize_depth",
    "categorize_error",
    "_detect_geological_zones",
    "_uniformize_data",
    "uniformize_curves",
    "_apply_chosen_depth_unit",
    "_chosen_depth_output_unit",
    "_depth_column_name",
    "_current_depth_unit",
    "_depth_spacing_in_depth_unit",
    "_capture_run_gap_measure",
    "resample_to_standard_spacing",
    "get_depth_aware_parameters",
    "evaluate_curve_viability",
    "detect_curve_category",
    "apply_range_validation",
    "_range_validation_skip_decision",
    "_typical_range_unit_compatible",
    "_declared_curve_unit",
    "_record_range_validation_outcome",
    "_emit_range_validation_summary",
    "finalize_uniformization",
    "_get_null_value",
    "create_comprehensive_report",
    "_count_consecutive_missing",
    "_names_for_picked_curve",
    "_curve_record_for",
    "ensure_curve_statistics",
    "_column_statistics",
)

_MODULE_FUNCS = (
    "median_depth_step",
    "readings_have_a_gap",
    "gap_length_between_readings",
    "gap_within_maximum",
    "max_gap_limit_in_depth_unit",
    "format_max_gap_length",
    "bracketed_gaps",
    "straight_line_across_gap",
    "apply_maximum_gap_limit",
    "format_gap_depth_ranges",
    "keep_fills_with_data_on_both_sides",
    "redo_gaps_outside_measured_range",
    "_exact_depth_spacing",
    "_convert_depth_spacing",
    "_depth_length_kind",
)

_CLASS_NAMES = (
    "DepthValidationResult",
    "DepthValidationManager",
    "ReservoirDepthManager",
    "GeologicalZoneManager",
    "ZoneAwareGapFiller",
    "ScaleAwareProcessor",
)

_TAB_CALLBACKS = (
    "update_gap_label",
    "create_processing_tab",
)


def _scipy_flag() -> bool:
    try:
        from scipy import stats as _stats  # noqa: F401
    except ImportError:
        return False
    return True


def _compile_app() -> dict:
    """Compile the run path out of the monolith. The module is not imported."""
    tree = ast.parse(_APP.read_text(encoding="utf-8"))
    functions: dict[str, ast.AST] = {}
    classes: dict[str, ast.AST] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in _MODULE_FUNCS:
            functions[node.name] = node
        if isinstance(node, ast.ClassDef) and node.name in _CLASS_NAMES:
            classes[node.name] = node
        if isinstance(node, ast.ClassDef) and node.name == "AdvancedPreprocessingApplication":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in _METHOD_NAMES:
                    functions[item.name] = item
    missing = [name for name in _METHOD_NAMES + _MODULE_FUNCS if name not in functions]
    missing.extend(name for name in _CLASS_NAMES if name not in classes)
    if missing:
        raise AssertionError(f"not found in {_APP.name}: {missing}")
    body = [classes[name] for name in _CLASS_NAMES]
    body.extend(functions[name] for name in _MODULE_FUNCS)
    body.extend(functions[name] for name in _METHOD_NAMES)
    module = ast.Module(body=body, type_ignores=[])
    ast.fix_missing_locations(module)
    scipy_ok = _scipy_flag()
    namespace = {
        "np": np,
        "pd": pd,
        "copy": copy,
        "gc": gc,
        "warnings": warnings,
        "datetime": datetime,
        "GapFillingParameters": GapFillingParameters,
        "AdvancedGapFiller": AdvancedGapFiller,
        "BETA_SYSTEM_AVAILABLE": False,
        "SCIPY_AVAILABLE": scipy_ok,
        "_FEET_TO_METRES": 0.3048,
        "_GAP_LENGTH_ROUNDING": 0.000001,
        "ERROR_TITLE_DATA": "Data Error",
        "ERROR_TITLE_MEMORY": "Memory Error",
        "ERROR_TITLE_FILE": "File Error",
        "ERROR_TITLE_PROCESSING": "Processing Error",
        "messagebox": l5._Messagebox(),
        "Dict": Dict,
        "Any": Any,
        "List": List,
        "Tuple": Tuple,
        "Optional": Optional,
        "Callable": Callable,
        "dataclass": __import__("dataclasses").dataclass,
        "field": __import__("dataclasses").field,
    }
    if scipy_ok:
        from scipy import stats

        namespace["stats"] = stats
    exec(compile(module, str(_APP), "exec"), namespace)
    return namespace


def _compile_tab() -> dict:
    tree = ast.parse(_TAB.read_text(encoding="utf-8"))
    found: dict[str, ast.AST] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name not in found:
            found[node.name] = node
    missing = [name for name in _TAB_CALLBACKS if name not in found]
    if missing:
        raise AssertionError(f"not found in {_TAB.name}: {missing}")
    module = ast.Module(body=[found[name] for name in _TAB_CALLBACKS], type_ignores=[])
    ast.fix_missing_locations(module)
    import tkinter as tk
    from tkinter import ttk

    namespace = {
        "tk": tk,
        "ttk": ttk,
        "EVENT_CONFIGURE": EVENT_CONFIGURE,
        "FONT_DEFAULT": FONT_DEFAULT,
    }
    exec(compile(module, str(_TAB), "exec"), namespace)
    return namespace


_NS = _compile_app()
_TAB_NS = None


def _tab_ns() -> dict:
    global _TAB_NS
    if _TAB_NS is None:
        _TAB_NS = _compile_tab()
    return _TAB_NS


class _Flag:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class _Label:
    def __init__(self):
        self.text = ""

    def config(self, **kwargs):
        if "text" in kwargs:
            self.text = kwargs["text"]

    configure = config


class _History:
    def save_state(self, *_args, **_kwargs):
        return None

    def clear_history(self):
        return None


def _depths_m(rows: int = _ROWS) -> np.ndarray:
    return _START_M + _STEP_M * np.arange(rows, dtype=float)


def _gr_formula(index: np.ndarray) -> np.ndarray:
    return 60.0 + 20.0 * np.sin(index / 45.0)


def _rhob_formula(index: np.ndarray) -> np.ndarray:
    return 2.4 + 0.1 * np.sin(index / 60.0)


def _well(
    *,
    gap_start: int = _GAP_START,
    gap_len: int = 0,
    drop_rows: bool = False,
    every_other: bool = False,
    rock_change: bool = False,
    rename_rhoz: bool = False,
    feet: bool = False,
    step: float = _STEP_M,
    start: float = _START_M,
    flag: bool = False,
    rows: int = _ROWS,
) -> tuple[pd.DataFrame, dict]:
    index = np.arange(rows, dtype=float)
    depths = start + step * index
    if feet:
        depths = depths  # caller already passes feet start/step
    gr = _gr_formula(index)
    if rock_change:
        gr = np.where(index < 3500, 30.0, 110.0) + 3.0 * np.sin(index / 9.0)
    rhob = _rhob_formula(index)
    if gap_len:
        rhob[gap_start : gap_start + gap_len] = np.nan
    if every_other:
        rhob[1::2] = np.nan
    density_name = "RHOZ" if rename_rhoz else "RHOB"
    frame = {
        "DEPT": depths,
        "GR": gr,
        density_name: rhob,
    }
    if flag:
        values = np.zeros(rows, dtype=float)
        for start_row in range(0, rows, 400):
            values[start_row + 200 : start_row + 400] = 1.0
        if gap_len:
            values[gap_start : gap_start + gap_len] = np.nan
        frame["FLAG"] = values
    data = pd.DataFrame(frame)
    if drop_rows and gap_len:
        keep = np.ones(rows, dtype=bool)
        keep[gap_start : gap_start + gap_len] = False
        data = data.loc[keep].reset_index(drop=True)
    depth_unit = "F" if feet else "M"
    info = {
        "DEPT": l5._entry(depth_unit, "DEPTH_MEASURED", "Depth"),
        "GR": l5._entry("GAPI", "GAMMA_RAY_TOTAL", "Gamma ray"),
        density_name: l5._entry("G/C3", "DENSITY", "Bulk density"),
    }
    if flag:
        info["FLAG"] = l5._entry("", "FLAG", "Flag")
    return data, info


def _bind_run(host) -> None:
    for name in _METHOD_NAMES:
        setattr(host, name, MethodType(_NS[name], host))
    host.depth_validator = _NS["DepthValidationManager"](log_processing=host.log_processing)
    host.depth_validator.app = host
    host.reservoir_depth_manager = _NS["ReservoirDepthManager"]()
    host.geological_zone_manager = _NS["GeologicalZoneManager"]()
    host.scale_aware_processor = _NS["ScaleAwareProcessor"]()
    params = GapFillingParameters()
    host.gap_filler = AdvancedGapFiller(params)
    host.zone_aware_gap_filler = _NS["ZoneAwareGapFiller"](
        GapFillingParameters(), host.geological_zone_manager
    )
    host.petrophysical_validator = PetrophysicalRelationshipValidator()
    host.signal_processor = SimpleNamespace(
        denoise_signal=lambda data, *_a, **_k: {"denoised": np.asarray(data, dtype=float), "method": "none", "quality": None}
    )


def _host(frame: pd.DataFrame, info: dict, **settings):
    host = l5._host(frame, info)
    host.progress_bar = _Label()
    host.status_label = _Label()
    host.show_error_dialog = lambda *_a, **_k: None
    host.normalize_var = _Flag(False)
    host.use_crosswell_priors_var = _Flag(False)
    host.crosswell_prior_manager = None
    host.apply_env_corrections_var = _Flag(False)
    host.physics_informed_var = _Flag(True)
    host.multi_curve_var = _Flag(True)
    host.range_validation_var = _Flag(True)
    host.outlier_detection_var = _Flag(False)
    host.two_pass_refinement_var = _Flag(False)
    host.priors_depth_binning_var = _Flag(False)
    host.denoise_method_var = _Flag("auto")
    host.large_gap_var = _Flag("formation_based")
    host.large_gap_threshold_var = _Flag(1000)
    host.geological_gap_threshold_var = _Flag(200)
    host.gap_method_var = _Flag("auto")
    host.max_gap_ft_var = _Flag(float(settings.get("max_gap_ft", 50.0)))
    host.max_gap_var = _Flag(int(settings.get("max_gap_ft", 50)))
    host.depth_spacing_var = _Flag(float(settings.get("spacing", 0.5)))
    host._depth_spacing_unit = settings.get("spacing_unit", "m")
    host.resample_var = _Flag(bool(settings.get("resample", False)))
    host.rename_curves_var = _Flag(bool(settings.get("rename", False)))
    host.standardize_units_var = _Flag(False)
    host.depth_output_unit_var = _Flag(settings.get("depth_unit", "m"))
    host.null_value_var = _Flag("-999.25")
    host.output_format_var = _Flag("Company Standard")
    host.qc_enabled_var = _Flag(True)
    host.uncertainty_quantification_var = _Flag(True)
    host.processing_history = _History()
    host.monitor_and_cleanup_memory = lambda *_a, **_k: None
    host._sync_depth_spacing_default = lambda *_a, **_k: None
    host.finalize_uniformization = MethodType(_NS["finalize_uniformization"], host)
    host._emit_range_validation_summary = MethodType(_NS["_emit_range_validation_summary"], host)
    host._schedule_visualization_update_safely = lambda: None
    host.file_path_var = _Flag("made-up.las")
    _bind_run(host)
    l5c._equip(host)
    _bind_run(host)
    return host


def _run(host) -> None:
    host.process_data_thread()
    log = "\n".join(host._log)
    if "PROCESSING COMPLETED SUCCESSFULLY" not in log:
        pytest.fail(f"processing did not complete:\n{log[-4000:]}")


def _rhob(host) -> np.ndarray:
    name = "RHOB" if "RHOB" in host.processed_data.columns else "RHOZ"
    return host.processed_data[name].to_numpy(dtype=float)


def _gap_slice(values: np.ndarray, start: int, length: int) -> np.ndarray:
    return values[start : start + length]


def _assert_filled(values: np.ndarray, start: int, length: int) -> None:
    gap = _gap_slice(values, start, length)
    if gap.size != length or not np.all(np.isfinite(gap)):
        missing = int(np.sum(~np.isfinite(gap)))
        pytest.fail(f"gap of {length} at {start} is not completely filled ({missing} blank)")


def _assert_blank(values: np.ndarray, start: int, length: int) -> None:
    gap = _gap_slice(values, start, length)
    if gap.size != length or np.any(np.isfinite(gap)):
        filled = int(np.sum(np.isfinite(gap)))
        pytest.fail(f"gap of {length} at {start} is not completely blank ({filled} filled)")


def _straight_line(before: np.ndarray, start: int, length: int) -> np.ndarray:
    left = float(before[start - 1])
    right = float(before[start + length])
    position = np.arange(1, length + 1, dtype=float)
    return left + (right - left) * (position / (length + 1))


def _report(host) -> str:
    l5c._prepare_report(host)
    host.max_gap_ft_var = getattr(host, "max_gap_ft_var", _Flag(50.0))
    if hasattr(host, "get_depth_aware_parameters") and host.get_depth_aware_parameters is l5b._depth_params:
        host.get_depth_aware_parameters = MethodType(_NS["get_depth_aware_parameters"], host)
    host.create_comprehensive_report = MethodType(_NS["create_comprehensive_report"], host)
    host._count_consecutive_missing = MethodType(_NS["_count_consecutive_missing"], host)
    host._names_for_picked_curve = MethodType(_NS["_names_for_picked_curve"], host)
    return host.create_comprehensive_report()


def _curve_block(report: str, name: str) -> str:
    marker = f"CURVE: {name}"
    if marker not in report:
        pytest.fail(f"report has no block for {name}")
    return report.split(marker, 1)[1].split("\nCURVE:", 1)[0]


def _converted_ft(depths_m: np.ndarray) -> np.ndarray:
    return depths_m / _FEET


def _new_depths_inside_missing(processed_depth: np.ndarray, first_missing: float, last_missing: float) -> np.ndarray:
    depth = np.asarray(processed_depth, dtype=float)
    return depth[(depth >= first_missing - 1e-9) & (depth <= last_missing + 1e-9)]


# --- tests 1 to 6: these must fail on the commit this work starts from ---


@pytest.mark.parametrize("gap_len,filled", [(4, True), (60, True), (61, False), (100, False), (900, False)])
def test_1_default_50_ft_fills_only_gaps_no_longer_than_the_limit(gap_len, filled):
    frame, info = _well(gap_len=gap_len)
    host = _host(frame, info, max_gap_ft=50.0)
    _run(host)
    values = _rhob(host)
    if filled:
        _assert_filled(values, _GAP_START, gap_len)
    else:
        _assert_blank(values, _GAP_START, gap_len)


@pytest.mark.parametrize(
    "limit,gap_len,filled",
    [(10.0, 12, True), (10.0, 13, False), (150.0, 182, True), (150.0, 183, False)],
)
def test_2_limit_in_feet_sets_the_reading_count(limit, gap_len, filled):
    frame, info = _well(gap_len=gap_len)
    before = frame["RHOB"].to_numpy(dtype=float).copy()
    host = _host(frame, info, max_gap_ft=limit)
    _run(host)
    values = _rhob(host)
    if not filled:
        _assert_blank(values, _GAP_START, gap_len)
        return
    _assert_filled(values, _GAP_START, gap_len)
    if gap_len == 182:
        expected = _straight_line(before, _GAP_START, 182)
        got = _gap_slice(values, _GAP_START, 182)
        if not np.allclose(got, expected, rtol=0.0, atol=1e-9):
            pytest.fail(f"182-reading gap is not the straight line: {got[:3]} vs {expected[:3]}")


@pytest.mark.parametrize(
    "gap_start,gap_len,filled",
    [(3440, 900, False), (3000, 560, False), (3480, 2000, False), (3470, 60, True)],
)
def test_3_rock_change_does_not_fill_a_long_gap(gap_start, gap_len, filled):
    frame, info = _well(gap_start=gap_start, gap_len=gap_len, rock_change=True)
    host = _host(frame, info, max_gap_ft=50.0)
    _run(host)
    values = _rhob(host)
    if filled:
        _assert_filled(values, gap_start, gap_len)
    else:
        _assert_blank(values, gap_start, gap_len)


def test_4_resample_to_half_foot_fills_short_gaps_and_leaves_long_ones_blank():
    cases = ((40, 64, True), (900, 1475, False), (2000, 3280, False))
    depths_m = _depths_m()
    depths_ft = _converted_ft(depths_m)
    for gap_len, expected_inside, filled in cases:
        frame, info = _well(gap_len=gap_len)
        host = _host(
            frame,
            info,
            max_gap_ft=50.0,
            resample=True,
            spacing=0.5,
            spacing_unit="ft",
            depth_unit="ft",
        )
        _run(host)
        processed_depth = host.processed_data["DEPT"].to_numpy(dtype=float)
        values = _rhob(host)
        first_missing = float(depths_ft[_GAP_START])
        last_missing = float(depths_ft[_GAP_START + gap_len - 1])
        inside = _new_depths_inside_missing(processed_depth, first_missing, last_missing)
        if len(inside) != expected_inside:
            pytest.fail(
                f"gap of {gap_len}: {len(inside)} new depths inside, expected {expected_inside}"
            )
        mask = (processed_depth >= first_missing - 1e-9) & (processed_depth <= last_missing + 1e-9)
        gap_values = values[mask]
        if filled:
            if not np.all(np.isfinite(gap_values)):
                pytest.fail(f"gap of {gap_len}: a new depth inside the gap is blank")
        else:
            if np.any(np.isfinite(gap_values)):
                pytest.fail(f"gap of {gap_len}: a new depth inside the gap has a value")


@pytest.mark.parametrize("spacing", [1.0, 0.1])
def test_5_resampled_gap_length_uses_the_loaded_step(spacing):
    for gap_len, filled in ((60, True), (61, False)):
        if spacing == 0.1 and gap_len == 60:
            continue
        frame, info = _well(gap_len=gap_len)
        host = _host(
            frame,
            info,
            max_gap_ft=50.0,
            resample=True,
            spacing=spacing,
            spacing_unit="m",
            depth_unit="m",
        )
        _run(host)
        depth = host.processed_data["DEPT"].to_numpy(dtype=float)
        values = _rhob(host)
        above = _START_M + _STEP_M * (_GAP_START - 1)
        below = _START_M + _STEP_M * (_GAP_START + gap_len)
        mask = (depth > above + 1e-12) & (depth < below - 1e-12)
        gap_values = values[mask]
        if filled:
            if gap_values.size == 0 or not np.all(np.isfinite(gap_values)):
                pytest.fail(f"{gap_len} readings at {spacing} m were not joined")
        else:
            if np.any(np.isfinite(gap_values)):
                pytest.fail(f"{gap_len} readings at {spacing} m were filled")


def test_6_missing_rows_resampled_to_half_foot_stay_blank():
    frame, info = _well(gap_len=900, drop_rows=True)
    host = _host(
        frame,
        info,
        max_gap_ft=50.0,
        resample=True,
        spacing=0.5,
        spacing_unit="ft",
        depth_unit="ft",
    )
    _run(host)
    depth = host.processed_data["DEPT"].to_numpy(dtype=float)
    values = _rhob(host)
    depths_ft = _converted_ft(_depths_m())
    above = float(depths_ft[_GAP_START - 1])
    below = float(depths_ft[_GAP_START + 900])
    mask = (depth > above + 1e-9) & (depth < below - 1e-9)
    if mask.sum() == 0:
        pytest.fail("resampled grid has no new depth between the two readings")
    if np.any(np.isfinite(values[mask])):
        pytest.fail("a new depth between the two readings has a value")


def test_7_every_other_row_blank_resamples_with_at_most_two_blanks_at_the_bottom():
    frame, info = _well(every_other=True)
    host = _host(
        frame,
        info,
        max_gap_ft=50.0,
        resample=True,
        spacing=0.5,
        spacing_unit="ft",
        depth_unit="ft",
    )
    _run(host)
    values = _rhob(host)
    blank = np.flatnonzero(~np.isfinite(values))
    if blank.size > 2:
        pytest.fail(f"{blank.size} resampled depths are blank")
    if blank.size and blank.min() < len(values) - 2:
        pytest.fail(f"blank depths are not at the bottom: {blank.tolist()}")


def test_8_feet_well_at_one_tenth_foot_uses_the_length_not_the_spacing_menu():
    start_ft = 1000.0
    step_ft = 0.1
    for gap_len, filled in ((500, True), (501, False)):
        frame, info = _well(
            gap_len=gap_len,
            feet=True,
            step=step_ft,
            start=start_ft,
        )
        host = _host(
            frame,
            info,
            max_gap_ft=50.0,
            spacing=0.5,
            spacing_unit="m",
            depth_unit="ft",
        )
        _run(host)
        values = _rhob(host)
        if filled:
            _assert_filled(values, _GAP_START, gap_len)
        else:
            _assert_blank(values, _GAP_START, gap_len)


def test_9_no_gaps_resampled_to_half_foot_match_the_formula():
    frame, info = _well(gap_len=0)
    host = _host(
        frame,
        info,
        max_gap_ft=50.0,
        resample=True,
        spacing=0.5,
        spacing_unit="ft",
        depth_unit="ft",
    )
    _run(host)
    depth_ft = host.processed_data["DEPT"].to_numpy(dtype=float)
    values = _rhob(host)
    if not np.all(np.isfinite(values)):
        pytest.fail(f"{int(np.sum(~np.isfinite(values)))} resampled depths are blank")
    depth_m = depth_ft * _FEET
    index = (depth_m - _START_M) / _STEP_M
    expected = _rhob_formula(index)
    if not np.all(np.abs(values - expected) <= 0.0001):
        worst = float(np.max(np.abs(values - expected)))
        pytest.fail(f"resampled RHOB differs from the formula by {worst}")


def _tk_root():
    import tkinter as tk

    existing = getattr(tk, "_default_root", None)
    if existing is not None:
        try:
            if existing.winfo_exists():
                return existing
        except tk.TclError:
            pass
    return tk.Tk()


def _build_tab():
    import tkinter as tk
    from tkinter import ttk

    from ui.app import AppUIMixin

    root = _tk_root()
    notebook = ttk.Notebook(root)
    notebook.pack(fill="both", expand=True)

    class _UI:
        def create_button(self, parent, text, command=None, button_type="primary", width=10):
            return ttk.Button(parent, text=text, command=command, width=width)

        def create_card(self, parent, title, help_text=None, **_kwargs):
            card = ttk.Frame(parent)
            content = ttk.Frame(card)
            content.pack(fill="both", expand=True)
            return card, content

        def create_progress_card(self, parent, title):
            frame = ttk.Frame(parent)
            bar = ttk.Progressbar(frame)
            label = ttk.Label(frame, text=title)
            return frame, bar, label

    host = SimpleNamespace(
        notebook=notebook,
        ui=_UI(),
        well_datasets={},
        log_processing=lambda *_a, **_k: None,
        large_gap_threshold_var=tk.IntVar(value=1000),
        geological_gap_threshold_var=tk.IntVar(value=200),
        large_gap_var=tk.StringVar(value="formation_based"),
        gap_method_var=tk.StringVar(value="auto"),
        physics_informed_var=tk.BooleanVar(value=True),
        multi_curve_var=tk.BooleanVar(value=True),
        max_gap_var=tk.IntVar(value=500),
        max_gap_ft_var=tk.DoubleVar(value=50.0),
        unit_standardizer=SimpleNamespace(
            add_unit_standardization_ui=lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("no units UI"))
        ),
        _current_depth_unit=lambda: "m",
        _on_depth_output_unit_chosen=lambda: None,
        _on_spacing_unit_chosen=lambda: None,
        _on_depth_spacing_written=lambda *_a: None,
        convert_columns_percent_to_decimal=lambda: None,
        open_percent_conversion_dialog=lambda: None,
        start_processing=lambda: None,
        process_all_wells=lambda: None,
        show_cross_well_summary=lambda: None,
        export_all_processed=lambda: None,
        quick_view_unprocessed=lambda: None,
        quick_quality_overview=lambda: None,
        quick_compare_all=lambda: None,
        build_crosswell_priors=lambda: None,
        auto_select_cohort_var=tk.BooleanVar(value=False),
        use_crosswell_priors_var=tk.BooleanVar(value=False),
        two_pass_refinement_var=tk.BooleanVar(value=False),
        priors_depth_binning_var=tk.BooleanVar(value=False),
        cohort_listbox=None,
        active_well_id=None,
        status_label=ttk.Label(root),
    )
    ns = _tab_ns()
    host.create_processing_tab = MethodType(ns["create_processing_tab"], host)
    host.create_processing_tab()
    root.update_idletasks()
    return root, host, notebook


def _descendants(widget):
    found = [widget]
    for child in widget.winfo_children():
        found.extend(_descendants(child))
    return found


def test_10_gap_label_shows_feet_and_metres_and_ignores_spacing():
    root, host, _notebook = _build_tab()
    try:
        assert host.gap_size_label.cget("text") == "50 ft (15.2 m)"
        host.max_gap_ft_var.set(37.6)
        root.update_idletasks()
        assert host.gap_size_label.cget("text") == "38 ft (11.6 m)"
        host.depth_spacing_var.set(1.0)
        root.update_idletasks()
        assert host.gap_size_label.cget("text") == "38 ft (11.6 m)"
    finally:
        for child in list(root.winfo_children()):
            child.destroy()


def test_11_discrete_flag_gap_stays_blank_while_rhob_is_filled():
    frame, info = _well(gap_len=150, flag=True)
    host = _host(frame, info, max_gap_ft=150.0)
    _run(host)
    _assert_blank(host.processed_data["FLAG"].to_numpy(dtype=float), _GAP_START, 150)
    _assert_filled(_rhob(host), _GAP_START, 150)


def test_12_unused_settings_are_disabled_and_absent_from_the_report():
    root, tab, notebook = _build_tab()
    try:
        widgets = _descendants(notebook)
        texts = []
        disabled_labels = {
            "Standard Interpolation",
            "Formation-Based Model (Chaveste)",
            "Skip Large Gaps (>1000 points)",
            "Physics-Informed Processing",
        }
        found_disabled = set()
        geo_enabled = False
        multi_enabled = False
        method_disabled = False
        threshold_disabled = False
        notice = False
        geo_help = False
        for widget in widgets:
            cls = widget.winfo_class()
            try:
                text = str(widget.cget("text"))
            except Exception:
                text = ""
            texts.append(text)
            state = ""
            try:
                state = str(widget.cget("state"))
            except Exception:
                state = ""
            if text in disabled_labels:
                if state != "disabled":
                    pytest.fail(f"{text!r} is {state!r}, not disabled")
                found_disabled.add(text)
            if text == "Geological Gap Threshold:" or (
                cls in ("TScale", "Scale") and getattr(widget, "cget", None)
            ):
                pass
            if "This only sorts gaps in the report" in text:
                geo_help = True
            if "Maximum Gap Size decides which gaps are filled" in text:
                notice = True
            if text == "Multi-Curve Correlation":
                if state == "disabled":
                    pytest.fail("Multi-Curve Correlation is disabled")
                multi_enabled = True
            if cls in ("TCombobox", "Combobox") and state == "disabled":
                method_disabled = True
            if cls in ("TEntry", "Entry") and state == "disabled":
                threshold_disabled = True
        if found_disabled != disabled_labels:
            pytest.fail(f"disabled controls found: {found_disabled}")
        if not notice:
            pytest.fail("the not-connected notice is missing")
        if not geo_help:
            pytest.fail("Geological Gap Threshold help is missing the third line")
        if not multi_enabled:
            pytest.fail("Multi-Curve Correlation was not found enabled")
        if not method_disabled:
            pytest.fail("Method Priority is not disabled")
        if not threshold_disabled:
            pytest.fail("Large Gap Threshold is not disabled")
        geo_scale_enabled = False
        for widget in widgets:
            if widget.winfo_class() in ("TScale", "Scale"):
                try:
                    variable = str(widget.cget("variable"))
                except Exception:
                    variable = ""
                state = str(widget.cget("state"))
                if "geological" in variable.lower() or state != "disabled":
                    if state != "disabled":
                        geo_scale_enabled = True
        if not geo_scale_enabled:
            pytest.fail("Geological Gap Threshold slider is not enabled")
    finally:
        for child in list(root.winfo_children()):
            child.destroy()

    frame, info = _well(gap_len=40)
    host = _host(frame, info, max_gap_ft=50.0)
    _run(host)
    report = _report(host)
    for banned in (
        "Large Gap Threshold",
        "Large Gap Treatment",
        "Method Priority",
        "Physics-Informed",
    ):
        if banned in report:
            pytest.fail(f"report still prints {banned}")
    if "Geological Gap Threshold" not in report:
        pytest.fail("report dropped Geological Gap Threshold")
    if "Multi-Curve Correlation" not in report:
        pytest.fail("report dropped Multi-Curve Correlation")


def test_13_geological_threshold_does_not_block_a_gap_within_the_limit():
    frame, info = _well(gap_len=150)
    host = _host(frame, info, max_gap_ft=150.0)
    host.geological_gap_threshold_var = _Flag(50)
    _run(host)
    _assert_filled(_rhob(host), _GAP_START, 150)


def test_14_renamed_rhoz_report_shows_the_processed_curve():
    frame, info = _well(gap_len=40, rename_rhoz=True)
    host = _host(frame, info, max_gap_ft=50.0, rename=True)
    _run(host)
    assert host.rename_map.get("RHOZ") == "RHOB"
    report = _report(host)
    block = _curve_block(report, "RHOZ")
    if "Not processed" in block:
        pytest.fail(f"renamed curve report says Not processed:\n{block}")
    if "Gaps Filled: 1" not in block:
        pytest.fail(f"expected 1 gap filled:\n{block}")
    if "Points Filled: 40" not in block:
        pytest.fail(f"expected 40 points filled:\n{block}")

    frame, info = _well(gap_len=40, rename_rhoz=True)
    host = _host(
        frame,
        info,
        max_gap_ft=50.0,
        rename=True,
        resample=True,
        spacing=0.5,
        spacing_unit="ft",
        depth_unit="ft",
    )
    _run(host)
    report = _report(host)
    block = _curve_block(report, "RHOZ")
    if "Not processed" in block:
        pytest.fail(f"resampled renamed curve says Not processed:\n{block}")
    if "Joined while resampling:" not in block:
        pytest.fail(f"missing joined-while-resampling line:\n{block}")

    frame, info = _well(gap_len=900, rename_rhoz=True)
    host = _host(frame, info, max_gap_ft=50.0, rename=True)
    _run(host)
    report = _report(host)
    block = _curve_block(report, "RHOZ")
    if "Not processed" in block:
        pytest.fail(f"blank long gap says Not processed:\n{block}")
    if "Left blank:" not in block:
        pytest.fail(f"missing Left blank line:\n{block}")


def test_15_blank_900_gap_metrics_are_honest():
    frame, info = _well(gap_start=3440, gap_len=900, rock_change=True)
    host = _host(frame, info, max_gap_ft=50.0)
    _run(host)
    result = host.processing_results["RHOB"]["gap_filling"]
    metrics = result["quality_metrics"]
    if metrics.get("total_gaps_filled") != 0:
        pytest.fail(f"gaps filled is {metrics.get('total_gaps_filled')}")
    if metrics.get("total_points_filled") != 0:
        pytest.fail(f"points filled is {metrics.get('total_points_filled')}")
    completeness = float(metrics.get("data_completeness"))
    if abs(completeness - 90.0) > 0.05:
        pytest.fail(f"completeness is {completeness}, expected 90.0%")
    report = _report(host)
    block = _curve_block(report, "RHOB")
    if "not measured" not in block:
        pytest.fail(f"average confidence is not 'not measured':\n{block}")
    uncertainty = result.get("uncertainty")
    confidence = result.get("confidence")
    gap = slice(3440, 3440 + 900)
    if uncertainty is not None:
        inside = np.asarray(uncertainty, dtype=float)[gap]
        if np.any(np.isfinite(inside)):
            pytest.fail("uncertainty has a value inside the blank gap")
    if confidence is not None:
        inside = np.asarray(confidence, dtype=float)[gap]
        if np.any(np.isfinite(inside)):
            pytest.fail("confidence has a value inside the blank gap")


def test_16_report_keeps_the_length_used_for_the_run():
    frame, info = _well(gap_len=40)
    host = _host(frame, info, max_gap_ft=50.0)
    _run(host)
    host.max_gap_ft_var.set(120.0)
    report = _report(host)
    if "50 ft (15.24 m)" not in report:
        pytest.fail("report does not keep 50 ft (15.24 m) after the slider moved")
    if "120 ft" in report:
        pytest.fail("report followed the slider to 120 ft")


_L10B_ROWS = 3000


def _well_3000(**kwargs) -> tuple[pd.DataFrame, dict]:
    kwargs.setdefault("rows", _L10B_ROWS)
    kwargs.setdefault("gap_len", 0)
    return _well(**kwargs)


def _blank_rows(frame: pd.DataFrame, start: int, end: int) -> pd.DataFrame:
    out = frame.copy()
    out.loc[start:end, "RHOB"] = np.nan
    return out


def _drop_rows(frame: pd.DataFrame, start: int, end: int) -> pd.DataFrame:
    keep = np.ones(len(frame), dtype=bool)
    keep[start : end + 1] = False
    return frame.loc[keep].reset_index(drop=True)


def _log_text(host) -> str:
    return "\n".join(host._log)


def _equip_well_switch(host) -> None:
    host.handle_ui_error = lambda *_a, **_k: None
    host.update_well_list_display = lambda: None
    host.update_curve_options = lambda: None
    host.update_data_display = lambda: None
    host._update_well_info_display = lambda: None
    host.cohort_listbox = None
    host.well_listbox = None


def test_17_resampled_complete_curve_is_not_logged_as_blank_gaps():
    frame, info = _well_3000()
    host = _host(
        frame,
        info,
        max_gap_ft=2.0,
        resample=True,
        spacing=1.0,
        spacing_unit="m",
    )
    _run(host)
    report = _report(host)
    block = _curve_block(report, "RHOB")
    if "Left blank" in block:
        pytest.fail(f"complete resampled curve reports a blank gap:\n{block}")
    if "Left blank" in _log_text(host):
        pytest.fail(f"complete resampled curve logs a blank gap:\n{_log_text(host)[-2000:]}")


def test_18_two_blank_stretches_resampled_to_1m_are_two_left_blank_gaps():
    frame, info = _well_3000()
    frame = _blank_rows(frame, 1000, 1899)
    frame = _blank_rows(frame, 2500, 2502)
    host = _host(
        frame,
        info,
        max_gap_ft=2.0,
        resample=True,
        spacing=1.0,
        spacing_unit="m",
    )
    _run(host)
    report = _report(host)
    block = _curve_block(report, "RHOB")
    wanted = "Left blank: 2 gaps longer than 2 ft (0.61 m)"
    if wanted not in block:
        pytest.fail(f"expected {wanted!r}:\n{block}")


def test_19_spacing_change_without_blanks_is_not_a_left_blank_gap():
    index = np.arange(_L10B_ROWS, dtype=float)
    depths = np.concatenate(
        [
            1000.0 + 0.5 * np.arange(1000, dtype=float),
            1500.0 + 0.1 * np.arange(2000, dtype=float),
        ]
    )
    frame = pd.DataFrame(
        {
            "DEPT": depths,
            "GR": _gr_formula(index),
            "RHOB": _rhob_formula(index),
        }
    )
    info = {
        "DEPT": l5._entry("M", "DEPTH_MEASURED", "Depth"),
        "GR": l5._entry("GAPI", "GAMMA_RAY_TOTAL", "Gamma ray"),
        "RHOB": l5._entry("G/C3", "DENSITY", "Bulk density"),
    }
    host = _host(frame, info, max_gap_ft=1.0, resample=False)
    _run(host)
    report = _report(host)
    block = _curve_block(report, "RHOB")
    if "Left blank" in block:
        pytest.fail(f"spacing change with no blanks reports a blank gap:\n{block}")
    if "Left blank" in _log_text(host):
        pytest.fail(f"spacing change with no blanks logs a blank gap:\n{_log_text(host)[-2000:]}")


def test_20_missing_file_rows_count_only_after_resampling():
    frame, info = _well_3000()
    frame = _drop_rows(frame, 1000, 1099)
    host = _host(frame, info, max_gap_ft=50.0, resample=False)
    _run(host)
    report = _report(host)
    block = _curve_block(report, "RHOB")
    if "Left blank" in block:
        pytest.fail(f"missing rows with no resample report a blank gap:\n{block}")

    host = _host(
        frame,
        info,
        max_gap_ft=50.0,
        resample=True,
        spacing=0.5,
        spacing_unit="m",
    )
    _run(host)
    report = _report(host)
    block = _curve_block(report, "RHOB")
    if "Left blank: 1 gap" not in block:
        pytest.fail(f"resampled missing rows should leave 1 gap blank:\n{block}")


def test_21_each_well_keeps_the_limit_its_run_used():
    frame, info = _well_3000()
    frame = _blank_rows(frame, 1000, 1099)

    first = _host(frame, info, max_gap_ft=50.0)
    _equip_well_switch(first)
    _run(first)
    first.active_well_id = "WELL_A"
    first.well_datasets = {"WELL_A": first._dataset_from_current_state("well_a.las")}

    second = _host(frame, info, max_gap_ft=20.0)
    _equip_well_switch(second)
    _run(second)
    first.well_datasets["WELL_B"] = second._dataset_from_current_state("well_b.las")
    first.max_gap_ft_var.set(20.0)
    first._run_max_gap_ft = 20.0

    first.set_active_well("WELL_A")
    report_a = _report(first)
    block_a = _curve_block(report_a, "RHOB")
    if "Left blank:" not in block_a or "50 ft (15.24 m)" not in block_a:
        pytest.fail(f"first well lost its 50 ft limit:\n{block_a}")
    if report_a.count("Max Gap Size:") < 2:
        pytest.fail(f"first well report is missing a Max Gap Size line:\n{report_a}")
    if report_a.count("50 ft (15.24 m)") < 3:
        pytest.fail(f"first well report does not keep 50 ft (15.24 m):\n{report_a}")
    if "20 ft" in report_a:
        pytest.fail(f"first well report followed the second well to 20 ft:\n{report_a}")

    first.set_active_well("WELL_B")
    report_b = _report(first)
    block_b = _curve_block(report_b, "RHOB")
    if "Left blank:" not in block_b or "20 ft (6.10 m)" not in block_b:
        pytest.fail(f"second well lost its 20 ft limit:\n{block_b}")
    if report_b.count("20 ft (6.10 m)") < 3:
        pytest.fail(f"second well report does not keep 20 ft (6.10 m):\n{report_b}")
    if "50 ft" in report_b:
        pytest.fail(f"second well report followed the first well to 50 ft:\n{report_b}")


def test_22_straight_line_follows_depth_when_rows_are_missing():
    index = np.arange(_L10B_ROWS, dtype=float)
    frame, info = _well_3000()
    frame["RHOB"] = 2.0 + 0.0005 * index
    frame = _blank_rows(frame, 1000, 1059)
    frame = _drop_rows(frame, 1010, 1039)
    host = _host(frame, info, max_gap_ft=50.0, resample=False)
    _run(host)
    depths = host.processed_data["DEPT"].to_numpy(dtype=float)
    values = _rhob(host)
    original_index = np.rint((depths - _START_M) / _STEP_M).astype(int)
    filled_mask = ((original_index >= 1000) & (original_index <= 1009)) | (
        (original_index >= 1040) & (original_index <= 1059)
    )
    filled = values[filled_mask]
    if filled.size != 30:
        pytest.fail(f"expected 30 filled readings, found {filled.size}")
    expected = 2.0 + 0.0005 * original_index[filled_mask]
    if not np.all(np.isfinite(filled)):
        pytest.fail("a remaining gap reading is still blank")
    worst = float(np.max(np.abs(filled - expected)))
    if worst > 0.0001:
        pytest.fail(f"straight line differs from the depth formula by {worst}")
