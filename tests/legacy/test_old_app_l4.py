"""Outlier default, gap rules, denoising, and converted-depth grid of the old app.

The monolith is not imported. The helpers are compiled out of it with ast,
the same way tests/legacy/test_old_app_l3.py loads the depth helpers.
Synthetic wells only.
"""

from __future__ import annotations

import ast
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP
from pathlib import Path
from types import SimpleNamespace

import lasio
import numpy as np

from tests.legacy.test_old_app_l3 import _export, _read, _source, _without_stamp

_APP = Path(__file__).resolve().parents[2] / "advanced_preprocessing_system10.py"
_TAB = Path(__file__).resolve().parents[2] / "ui" / "processing_tab.py"

_GAP_NAMES = (
    "keep_fills_with_data_on_both_sides",
    "redo_gaps_outside_measured_range",
)
_DENOISE_NAMES = (
    "_log_space_denoise",
    "_edge_preserving_denoise",
)
_CALLBACK_NAMES = (
    "update_gap_label",
    "update_large_gap_physical",
    "update_geo_gap_label",
)


def _load(path: Path, names: tuple[str, ...]) -> dict:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: dict[str, ast.AST] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name not in found:
            found[node.name] = node
    missing = [name for name in names if name not in found]
    if missing:
        raise AssertionError(f"not found in {path.name}: {missing}")
    module = ast.Module(body=[found[name] for name in names], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {"np": np}
    exec(compile(module, str(path), "exec"), namespace)
    return namespace


def _outlier_defaults(path: Path) -> list:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Attribute) or target.attr != "outlier_detection_var":
            continue
        call = node.value
        assert isinstance(call, ast.Call)
        value = None
        for keyword in call.keywords:
            if keyword.arg == "value":
                value = keyword.value
        assert isinstance(value, ast.Constant)
        found.append(value.value)
    return found


def _metre_well(directory: Path):
    """91.0 m to 100.0 m at 0.25 m, the well the grid tests share."""
    count = int((Decimal("100") - Decimal("91")) / Decimal("0.25")) + 1
    depths = [float(Decimal("91") + Decimal("0.25") * i) for i in range(count)]
    frame = {
        "DEPT": depths,
        "GR": [float(i) for i in range(count)],
    }
    import pandas as pd

    info = {
        "DEPT": {"unit": "M", "description": "Depth"},
        "GR": {"unit": "GAPI", "description": "Gamma Ray"},
    }
    source = _source(directory, "GRID", "M", "0.25", depths)
    return pd.DataFrame(frame), info, source


def _data_rows(text: str) -> list[str]:
    """Data rows after the ~Ascii section. The section title is ~Ascii, not ~A."""
    lines = text.splitlines()
    start = None
    for index, line in enumerate(lines):
        if line.strip().lower().startswith("~a"):
            start = index + 1
            break
    if start is None:
        raise AssertionError("exported LAS has no ASCII section")
    return [
        line.strip()
        for line in lines[start:]
        if line.strip() and not line.lstrip().startswith("#")
    ]


def test_outlier_detection_defaults_to_off():
    assert _outlier_defaults(_APP) == [False]
    assert _outlier_defaults(_TAB) == [False]


def test_gap_rules_are_module_level():
    tree = ast.parse(_APP.read_text(encoding="utf-8"))
    found = {
        node.name
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in _GAP_NAMES
    }
    assert found == set(_GAP_NAMES)


def test_interior_gap_is_kept_and_the_ends_stay_null():
    ns = _load(_APP, _GAP_NAMES)
    before = np.array([np.nan, np.nan, 1.0, np.nan, np.nan, np.nan, 4.0, np.nan, np.nan])
    filled = np.array([1.0, 1.0, 1.0, 1.75, 2.5, 3.25, 4.0, 4.0, 4.0])
    result, unbracketed, cleared = ns["keep_fills_with_data_on_both_sides"](before, filled)
    assert np.isnan(result[:2]).all()
    assert np.isnan(result[-2:]).all()
    assert np.array_equal(result[2:7], filled[2:7])
    assert unbracketed == 4
    assert cleared == 4


def test_gap_with_a_value_on_one_side_only_stays_null():
    ns = _load(_APP, _GAP_NAMES)
    keep = ns["keep_fills_with_data_on_both_sides"]
    trailing, _count, cleared = keep(
        np.array([1.0, np.nan, np.nan]),
        np.array([1.0, 1.0, 1.0]),
    )
    assert trailing[0] == 1.0
    assert np.isnan(trailing[1:]).all()
    assert cleared == 2
    leading, _count, cleared = keep(
        np.array([np.nan, np.nan, 5.0]),
        np.array([5.0, 5.0, 5.0]),
    )
    assert np.isnan(leading[:2]).all()
    assert leading[2] == 5.0
    assert cleared == 2


def test_fill_above_the_measured_maximum_is_a_straight_line():
    ns = _load(_APP, _GAP_NAMES)
    before = np.array([2.0, np.nan, np.nan, np.nan, 8.0])
    filled = np.array([2.0, 4.0, 15.0, 6.0, 8.0])
    result, redone, message = ns["redo_gaps_outside_measured_range"](
        before, filled, 0.0, 10.0, "DT"
    )
    assert redone == 1
    assert np.array_equal(result, np.array([2.0, 3.5, 5.0, 6.5, 8.0]))
    assert message == (
        "DT: 1 gaps redone as straight lines; "
        "their fills left the measured range 0\u201310."
    )
    source = _APP.read_text(encoding="utf-8")
    assert "self.log_processing(range_log)" in source


def test_fill_inside_the_measured_range_is_kept():
    ns = _load(_APP, _GAP_NAMES)
    before = np.array([2.0, np.nan, np.nan, np.nan, 8.0])
    filled = np.array([2.0, 4.0, 5.0, 6.0, 8.0])
    result, redone, message = ns["redo_gaps_outside_measured_range"](
        before, filled, 0.0, 10.0, "DT"
    )
    assert redone == 0
    assert message is None
    assert np.array_equal(result, filled)


def test_log_space_denoise_stays_inside_the_samples_it_smooths():
    """A log-space polynomial fit overshoots a step. The run keeps its own range."""
    ns = _load(_APP, ("_log_space_denoise",))
    values = np.array([2, 2, 2, 2, 2, 40, 40, 40, 40, 40], dtype=float)
    result = ns["_log_space_denoise"](None, values)
    assert np.isfinite(result).all()
    assert np.all(result >= 2.0)
    assert np.all(result <= 40.0)


def test_denoisers_leave_nulls_null_and_a_short_run_unchanged():
    ns = _load(_APP, _DENOISE_NAMES)
    block = np.concatenate([
        np.full(10, np.nan),
        np.linspace(0.2, 0.8, 30),
        np.full(10, np.nan),
    ])
    short = np.array([np.nan, 0.2, 0.4, 0.6, np.nan])
    for name in _DENOISE_NAMES:
        result = ns[name](None, block)
        assert np.isnan(result[:10]).all()
        assert np.isnan(result[-10:]).all()
        assert np.isfinite(result[10:40]).all()
        again = ns[name](None, short)
        assert np.array_equal(again, short, equal_nan=True)


def _half_foot_grid(tmp_path: Path, spacing: float, spacing_unit: str):
    frame, info, source = _metre_well(tmp_path)
    return _export(frame, info, source, "ft", spacing, spacing_unit, True)


def test_converted_half_foot_grid_is_whole_multiples(tmp_path: Path):
    assert lasio.__version__ == "0.31"
    text, _host, _logs = _half_foot_grid(tmp_path, 0.5, "ft")
    loaded = _read(text, tmp_path, "half_foot.las")
    exported = np.asarray(loaded["DEPT"], dtype=float)
    assert exported[0] == 299.0
    assert exported[-1] == 328.0
    assert np.all(np.diff(exported) == 0.5)
    assert float(loaded.well.STRT.value) == float(exported[0])
    assert float(loaded.well.STOP.value) == float(exported[-1])
    assert float(loaded.well.STEP.value) == 0.5
    assert loaded.well.STRT.unit == "F"
    assert loaded.well.STOP.unit == "F"
    assert loaded.well.STEP.unit == "F"
    rows = _data_rows(text)
    assert rows[0].split()[0] == "299"
    assert rows[1].split()[0] == "299.5"
    assert rows[-1].split()[0] == "328"


def test_six_inches_matches_the_half_foot_grid_apart_from_the_timestamp(tmp_path: Path):
    half_foot, _host, _logs = _half_foot_grid(tmp_path, 0.5, "ft")
    six_inch, _host, _logs = _half_foot_grid(tmp_path, 6, "in")
    assert _without_stamp(half_foot) == _without_stamp(six_inch)


def test_two_inches_on_a_converted_well_rounds_each_multiple(tmp_path: Path):
    text, _host, logs = _half_foot_grid(tmp_path, 2, "in")
    assert any("6 decimal" in line for line in logs)
    step = Decimal("2") * Decimal("0.0254") / Decimal("0.3048")
    start = Decimal("91") / Decimal("0.3048")
    stop = Decimal("100") / Decimal("0.3048")
    first = (start / step).to_integral_value(rounding=ROUND_CEILING)
    last = (stop / step).to_integral_value(rounding=ROUND_FLOOR)
    quantum = Decimal("0.000001")
    expected = []
    index = first
    while index <= last:
        expected.append((index * step).quantize(quantum, rounding=ROUND_HALF_UP))
        index += 1
    written = [Decimal(row.split()[0]) for row in _data_rows(text)]
    assert written == expected


def test_own_unit_resampling_still_starts_at_the_first_depth(tmp_path: Path):
    import pandas as pd

    depths = [float(Decimal("91.1") + Decimal("0.1") * i) for i in range(90)]
    frame = pd.DataFrame({"DEPT": depths, "GR": [float(i) for i in range(len(depths))]})
    info = {
        "DEPT": {"unit": "M", "description": "Depth"},
        "GR": {"unit": "GAPI", "description": "Gamma Ray"},
    }
    source = _source(tmp_path, "OWNGRID", "M", "0.1", depths)
    text, _host, _logs = _export(frame, info, source, "m", 0.5, "m", True)
    loaded = _read(text, tmp_path, "own_grid.las")
    exported = np.asarray(loaded["DEPT"], dtype=float)
    dmin = 91.1
    dmax = depths[-1]
    spacing = 0.5
    count = len(np.arange(dmin, dmax + spacing / 2.0, spacing))
    expected = np.round(dmin + np.arange(count) * spacing, 1)
    assert np.array_equal(exported, expected)
    assert exported[0] == 91.1


def test_feet_without_resample_writes_the_converted_step(tmp_path: Path):
    frame, info, source = _metre_well(tmp_path)
    text, host, _logs = _export(frame, info, source, "ft", 0.5, "ft", False)
    step_lines = [line for line in text.splitlines() if line.startswith("STEP.")]
    assert len(step_lines) == 1
    assert step_lines[0].split()[1] == "0.820210"
    rows = _data_rows(text)
    quantum = Decimal("0.000001")
    expected = [
        (Decimal(str(depth)) / Decimal("0.3048")).quantize(quantum, rounding=ROUND_HALF_UP)
        for depth in frame["DEPT"]
    ]
    written = [Decimal(row.split()[0]) for row in rows]
    assert written == expected
    for token in (row.split()[0] for row in rows):
        fraction = token.split(".", 1)[1] if "." in token else ""
        assert len(fraction) <= 6
    assert host.curve_info["DEPT"]["unit"] == "F"


def test_spacing_callbacks_show_a_dash_until_the_entry_is_numeric():
    import tkinter as tk

    ns = _load(_TAB, _CALLBACK_NAMES)

    class _Boom:
        def get(self):
            raise tk.TclError('expected floating-point number but got ""')

    class _Label:
        def __init__(self):
            self.text = "unchanged"

        def config(self, **kwargs):
            self.text = kwargs["text"]

    labels = {name: _Label() for name in ("gap", "large", "geo")}
    host = SimpleNamespace(
        max_gap_ft_var=_Boom(),
        large_gap_threshold_var=_Boom(),
        geological_gap_threshold_var=_Boom(),
        depth_spacing_var=_Boom(),
        gap_size_label=labels["gap"],
        large_gap_physical_label=labels["large"],
        geo_gap_label=labels["geo"],
        _current_depth_unit=lambda: "m",
    )
    ns["tk"] = tk
    ns["self"] = host
    ns["update_gap_label"]()
    ns["update_large_gap_physical"]()
    ns["update_geo_gap_label"]()
    assert labels["gap"].text == "\u2014"
    assert labels["large"].text == "\u2014"
    assert labels["geo"].text == "\u2014"

    class _Value:
        def __init__(self, value):
            self._value = value

        def get(self):
            return self._value

    host.max_gap_ft_var = _Value(10)
    host.large_gap_threshold_var = _Value(20)
    host.geological_gap_threshold_var = _Value(30)
    host.depth_spacing_var = _Value(0.5)
    ns["update_gap_label"]()
    ns["update_large_gap_physical"]()
    ns["update_geo_gap_label"]()
    assert labels["gap"].text == "10 ft (3.0 m)"
    assert labels["large"].text == "points (10.0 m)"
    assert labels["geo"].text == "30 pts (15.0 m)"

    class _BadNumber:
        def get(self):
            raise ValueError("not a number")

    host.depth_spacing_var = _BadNumber()
    host.max_gap_ft_var = _BadNumber()
    ns["update_gap_label"]()
    ns["update_large_gap_physical"]()
    ns["update_geo_gap_label"]()
    assert labels["gap"].text == "\u2014"
    assert labels["large"].text == "\u2014"
    assert labels["geo"].text == "\u2014"
