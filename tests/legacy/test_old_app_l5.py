"""Loaded curve record, restored at the start of every run, and one depth unit on the plots.

The monolith is not imported. The helpers are compiled out of it with ast,
the same way tests/legacy/test_old_app_l3.py loads the depth helpers.
Synthetic wells only. A run is the app's own start: initialize, then
uniformize, then the depth-unit choice. Curve names come from the real
CurveIdentificationEngine. Unit conversion comes from the real
IndustryUnitStandardizer.
"""

from __future__ import annotations

import ast
import copy
import os
import sys
import warnings
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import pandas as pd

if "matplotlib" not in sys.modules:
    import matplotlib

    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from core.curve_identification import CurveIdentificationEngine
from core.gap_filling import GeologicalContext
from core.unit_standardization import IndustryUnitStandardizer
from core.well_loaders import WellLoadingMixin
from petrophysics.constants import PHYSICAL_CONSTANTS

_APP = Path(__file__).resolve().parents[2] / "advanced_preprocessing_system10.py"

_NAMES = (
    "_loaded_column_unit",
    "_unit_of_curve_on",
    "_keep_loaded_curve_record",
    "_note_loaded_curve_unit",
    "_snapshot_single_state",
    "_apply_dataset_to_single_state",
    "_dataset_from_current_state",
    "_save_active_well_to_dataset",
    "_gen_well_id_from_info",
    "load_data",
    "_clear_per_file_state",
    "_column_statistics",
    "ensure_curve_statistics",
    "_is_porosity_curve",
    "_is_saturation_curve",
    "_is_volume_curve",
    "_is_probability_curve",
    "_is_fractional_family_name",
    "_initialize_processing_pipeline",
    "_chosen_depth_output_unit",
    "_depth_column_name",
    "_apply_chosen_depth_unit",
    "uniformize_curves",
    "_current_depth_unit",
    "_file_depth_step",
    "_sync_depth_output_unit_default",
    "_depth_length_kind",
    "_parse_las_header_line",
    "_read_source_las_header",
    "_generate_las_text_from_dataframe",
    "_get_null_value",
    "_convert_nulls_to_nan",
    "_get_depth_limits",
    "apply_depth_axis",
    "apply_depth_axis_shared",
    "_curve_record_for",
    "_names_for_picked_curve",
    "_run_has_curve_result",
    "_conversion_for_unit_pair",
    "_apply_drawing_conversion",
    "_loaded_name_for",
    "_depth_kind_of",
    "_depth_axis_label",
    "_depth_axis_label_for_frame",
    "_depth_values_in_kind",
    "_trace_depth",
    "_get_depth_for_frame",
    "_get_depth_array",
    "plot_multi_curve",
    "_plot_depth_based_curves",
    "_setup_log_display_figure",
    "plot_standardization_comparison",
    "_plot_unprocessed_single_curve",
    "_plot_unprocessed_depth_based_curves",
    "plot_comparison",
    "_connect_comparison_legend_toggle",
    "_comparison_legend_key",
    "_legend_artist_hit",
    "_comparison_legend_hit",
    "_put_comparison_line_in_front",
    "_connect_comparison_bring_to_front",
    "_curve_value_readout",
    "_plot_single_curve_popup",
    "_plot_single_curve_comparison_popup",
    "_plot_comparison_popup",
    "_plot_multi_curve_popup",
    "_plot_unprocessed_curves_popup",
    "_plot_scatter_plot_popup",
    "_plot_uncertainty_popup",
)

_FEET = Decimal("0.3048")
_SIX = Decimal("0.000001")


class _Flag:
    """Stand-in for a Tk variable. get and set are the only calls the compiled code makes."""

    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class _Root:
    def after(self, *_args, **_kwargs):
        return None


class _History:
    def save_state(self, *_args, **_kwargs):
        return None


class _Listbox:
    def __init__(self, names):
        self._names = list(names)

    def curselection(self):
        return tuple(range(len(self._names)))

    def get(self, index):
        return self._names[index]


class _Messagebox:
    def showwarning(self, *_args, **_kwargs):
        return None

    def askyesno(self, *_args, **_kwargs):
        # A load-time memory or size question. Yes lets the load the test
        # asked for continue. The L8b tests use their own box.
        return True

    showinfo = showerror = showwarning


class _Reporter:
    def __init__(self):
        self.curve_renames = {}
        self.unit_conversions = []
        self.fractional_standardizations = []
        self.curve_identifications = []

    def record_curve_rename(self, original_name, standardized_name, reason, confidence):
        self.curve_renames[original_name] = {
            "standardized_name": standardized_name,
            "confidence": confidence,
            "reason": reason,
        }

    def record_unit_conversion(self, **kwargs):
        self.unit_conversions.append(kwargs)

    def record_curve_identification(self, **kwargs):
        self.curve_identifications.append(kwargs)

    def record_fractional_standardization(self, **kwargs):
        self.fractional_standardizations.append(kwargs)


class _SafeFileHandler:
    @staticmethod
    def validate_file_path(path):
        return path


def _load() -> dict:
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
    namespace = {
        "np": np,
        "pd": pd,
        "copy": copy,
        "os": os,
        "plt": plt,
        "warnings": warnings,
        "Figure": Figure,
        "PHYSICAL_CONSTANTS": PHYSICAL_CONSTANTS,
        "LABEL_ORIGINAL_DATA": "Original Data",
        "LABEL_MISSING_DATA": "Missing Data",
        "LABEL_SIGNIFICANT_CHANGES": "Significant Changes",
        "LABEL_OFFSET_POINTS": "offset points",
        "LABEL_UPPER_RIGHT": "upper right",
        "LABEL_UPPER_LEFT": "upper left",
        "messagebox": _Messagebox(),
        "SafeFileHandler": _SafeFileHandler,
        "GeologicalContext": GeologicalContext,
        "Dict": dict,
        "Any": object,
        "List": list,
        "Tuple": tuple,
        "Optional": object,
    }
    try:
        import tkinter as tk
    except ImportError:
        tk = SimpleNamespace(TclError=Exception)
    namespace["tk"] = tk
    exec(compile(module, str(_APP), "exec"), namespace)
    return namespace


_NS = _load()


def _bind(host, *names: str) -> None:
    for name in names:
        setattr(host, name, MethodType(_NS[name], host))


def _entry(unit: str, curve_type: str, description: str) -> dict:
    return {
        "unit": unit,
        "description": description,
        "curve_type": curve_type,
        "type_confidence": 0.95,
    }


def _fact4_frame() -> pd.DataFrame:
    """The well from the rename check: DEPTH, GR, LFP_DT, RHOZ, NPOR."""
    return pd.DataFrame(
        {
            "DEPTH": [1000.0, 2000.0, 3048.0],
            "GR": [45.0, 60.0, 75.0],
            "LFP_DT": [80.0, 90.0, 100.0],
            "RHOZ": [2.2, 2.4, 2.6],
            "NPOR": [0.20, 0.25, 0.30],
        }
    )


def _fact4_info() -> dict:
    return {
        "DEPTH": _entry("M", "DEPTH_MEASURED", "Measured depth"),
        "GR": _entry("GAPI", "GAMMA_RAY_TOTAL", "Gamma ray"),
        "LFP_DT": _entry("US/FT", "SONIC_COMPRESSIONAL", "Sonic"),
        "RHOZ": _entry("G/C3", "DENSITY", "Density"),
        "NPOR": _entry("V/V", "NEUTRON", "Neutron"),
    }


def _to_feet(metres) -> list[float]:
    out = []
    for value in metres:
        number = (Decimal(str(value)) / _FEET).quantize(_SIX, rounding=ROUND_HALF_UP)
        out.append(float(number))
    return out


def _to_metres(feet) -> list[float]:
    return [float(Decimal(str(value)) * _FEET) for value in feet]


def _signature(host) -> tuple:
    frame = host.processed_data
    info = host.curve_info
    columns = list(frame.columns)
    values = {name: [float(value) for value in frame[name].tolist()] for name in columns}
    units = {name: info[name].get("unit") for name in columns}
    types = {name: info[name].get("curve_type") for name in columns}
    return columns, values, units, types


def _host(frame: pd.DataFrame, info: dict, *, keep: bool = True):
    host = SimpleNamespace(
        current_data=frame.copy(),
        processed_data=None,
        curve_info=copy.deepcopy(info),
        loaded_curve_info={},
        rename_map={},
        processing_results={},
        range_validation_outcomes=[],
        original_las_header=None,
        well_info={},
        well_datasets={},
        active_well_id=None,
        file_path_var=_Flag(""),
        root=_Root(),
        processing_history=_History(),
        rename_curves_var=_Flag(True),
        standardize_units_var=_Flag(False),
        depth_output_unit_var=_Flag("m"),
        resample_var=_Flag(False),
        max_gap_ft_var=_Flag(50.0),
        null_value_var=_Flag("-999.25"),
        _depth_output_unit_user_chosen=False,
        _depth_output_setting_default=False,
        curve_identifier=CurveIdentificationEngine(),
        fig=None,
        geological_context=None,
        _log=[],
    )
    host.log_processing = lambda message: host._log.append(str(message))
    host.monitor_and_cleanup_memory = lambda *_a, **_k: None
    host.handle_processing_error = lambda *_a, **_k: host._log.append("validation")
    host.cleanup_visualization = lambda: None
    host.ensure_figure_exists = lambda: setattr(
        host, "fig", host.fig if host.fig is not None else Figure(figsize=(12, 8))
    )
    host._create_visualization_canvas = lambda *_a, **_k: None
    host._get_industry_color = lambda *_a, **_k: "#000000"
    host._reconcile_null_value_convention = lambda *_a, **_k: None
    host._sync_depth_spacing_default = lambda *_a, **_k: None
    host.standardization_reporter = _Reporter()
    host.unit_standardizer = IndustryUnitStandardizer()
    host.unit_standardizer.standardize_units_var = host.standardize_units_var
    host.unit_standardizer.set_application_reference(host)
    _bind(host, *[name for name in _NAMES if name in _NS and name not in (
        "_depth_length_kind",
        "_parse_las_header_line",
        "_read_source_las_header",
    )])
    if keep:
        host._keep_loaded_curve_record()
    return host


def _run(host, *, rename: bool, standardize: bool, unit: str):
    """One run, in the app's order, without touching the loaded frame."""
    before = host.current_data.copy()
    loaded_before = copy.deepcopy(host.loaded_curve_info)
    host.rename_curves_var.set(rename)
    host.standardize_units_var.set(standardize)
    host.depth_output_unit_var.set(unit)
    host.unit_standardizer.standardize_units_var = host.standardize_units_var
    host._initialize_processing_pipeline()
    host.uniformize_curves()
    host._apply_chosen_depth_unit()
    pd.testing.assert_frame_equal(host.current_data, before)
    assert host.loaded_curve_info == loaded_before
    return _signature(host)


def _fresh(frame, info, **settings):
    return _run(_host(frame, info), **settings)


def _assert_renamed_defaults(signature) -> None:
    _columns, values, units, types = signature
    assert units["DEPT"] == "M"
    assert types["DEPT"] == "DEPTH_MEASURED"
    assert units["RHOB"] == "G/C3"
    assert types["RHOB"] == "DENSITY"
    assert units["NPHI"] == "V/V"
    assert types["NPHI"] == "NEUTRON"
    assert units["GR"] == "GAPI"
    assert units["LFP_DT"] == "US/FT"
    assert values["DEPT"] == [1000.0, 2000.0, 3048.0]
    assert "DEPTH" not in units
    assert "RHOZ" not in units
    assert "NPOR" not in units


def _depth_name(signature) -> str:
    columns, _values, _units, types = signature
    for name in columns:
        if "DEPTH" in str(types[name]).upper() or name.upper() in ("DEPT", "DEPTH", "MD"):
            return name
    raise AssertionError(f"no depth column in {columns}")


def _ylabels(figure: Figure) -> list[str]:
    """Y labels on the data axes. A colour bar is not a depth axis."""
    labels = []
    for axis in figure.axes:
        if axis.get_label() == "<colorbar>":
            continue
        text = axis.get_ylabel()
        if text:
            labels.append(text)
    return labels


def _line_yrange(line) -> tuple[float, float]:
    ydata = np.asarray(line.get_ydata(), dtype=float)
    finite = ydata[np.isfinite(ydata)]
    return float(np.min(finite)), float(np.max(finite))


def _assert_one_depth_unit(figure: Figure, processed_depth: np.ndarray) -> None:
    """Original and processed y ranges agree, and the axis is that unit.

    A correct feet axis is about 3.28 times the loaded metre depths. The
    failure is an axis that also holds the unconverted metres, or a second
    conversion of the feet. The span is checked against the processed depths.
    """
    finite = processed_depth[np.isfinite(processed_depth)]
    deepest = float(np.max(finite))
    gaps = np.diff(finite)
    positive = gaps[gaps > 0]
    spacing = float(np.max(positive)) if len(positive) else 0.0
    assert figure.axes, "plot produced no axes"
    lines = [line for axis in figure.axes for line in axis.get_lines()]
    assert len(lines) >= 2
    ranges = [_line_yrange(line) for line in lines]
    for low, high in ranges[1:]:
        assert abs(low - ranges[0][0]) <= spacing + 1e-6
        assert abs(high - ranges[0][1]) <= spacing + 1e-6
    for axis in figure.axes:
        label = axis.get_ylabel()
        if label:
            assert label == "Depth (ft)", label
        high = max(axis.get_ylim())
        assert high <= deepest + spacing + 1e-6
        assert high >= deepest - spacing - 1e-6
        assert high < deepest * 2


def test_default_settings_twice_keep_units_and_types():
    host = _host(_fact4_frame(), _fact4_info())
    loaded = copy.deepcopy(host.loaded_curve_info)
    first = _run(host, rename=True, standardize=False, unit="m")
    second = _run(host, rename=True, standardize=False, unit="m")
    _assert_renamed_defaults(first)
    _assert_renamed_defaults(second)
    assert first == second
    assert host.loaded_curve_info == loaded
    assert host.loaded_curve_info["DEPTH"]["unit"] == "M"
    assert host.loaded_curve_info["DEPTH"]["curve_type"] == "DEPTH_MEASURED"
    assert host.loaded_curve_info["RHOZ"]["unit"] == "G/C3"
    assert host.loaded_curve_info["RHOZ"]["curve_type"] == "DENSITY"
    assert host.loaded_curve_info["NPOR"]["unit"] == "V/V"
    assert host.loaded_curve_info["NPOR"]["curve_type"] == "NEUTRON"


def test_feet_twice_rename_off():
    frame = pd.DataFrame({"DEPT": [1000.0, 2000.0, 3048.0], "DT": [80.0, 90.0, 100.0]})
    info = {
        "DEPT": _entry("M", "DEPTH_MEASURED", "Depth"),
        "DT": _entry("US/FT", "SONIC_COMPRESSIONAL", "Sonic"),
    }
    expected = _to_feet([1000.0, 2000.0, 3048.0])
    assert expected == [3280.839895, 6561.67979, 10000.0]
    host = _host(frame, info)
    first = _run(host, rename=False, standardize=False, unit="ft")
    second = _run(host, rename=False, standardize=False, unit="ft")
    assert first[1]["DEPT"] == expected
    assert second[1]["DEPT"] == expected
    assert first[2]["DEPT"] == "F"
    assert second[2]["DEPT"] == "F"
    assert host.loaded_curve_info["DEPT"]["unit"] == "M"
    assert host.current_data["DEPT"].tolist() == [1000.0, 2000.0, 3048.0]


def test_feet_then_metres_restores_the_loaded_metres():
    frame = pd.DataFrame({"DEPT": [1000.0, 2000.0, 3048.0]})
    info = {"DEPT": _entry("M", "DEPTH_MEASURED", "Depth")}
    host = _host(frame, info)
    _run(host, rename=False, standardize=False, unit="ft")
    second = _run(host, rename=False, standardize=False, unit="m")
    assert second[1]["DEPT"] == [1000.0, 2000.0, 3048.0]
    assert second[2]["DEPT"] == "M"


def test_feet_well_chosen_as_metres_twice():
    loaded = [1000.0, 2000.0, 3048.0]
    frame = pd.DataFrame({"DEPT": loaded, "GR": [1.0, 2.0, 3.0]})
    info = {
        "DEPT": _entry("F", "DEPTH_MEASURED", "Depth"),
        "GR": _entry("GAPI", "GAMMA_RAY_TOTAL", "Gamma"),
    }
    expected = _to_metres(loaded)
    host = _host(frame, info)
    first = _run(host, rename=False, standardize=False, unit="m")
    second = _run(host, rename=False, standardize=False, unit="m")
    assert first[1]["DEPT"] == expected
    assert second[1]["DEPT"] == expected
    assert first[2]["DEPT"] == "M"
    assert second[2]["DEPT"] == "M"
    assert first == second
    assert host.current_data["DEPT"].tolist() == loaded


def test_standardize_on_twice_rename_off():
    frame = pd.DataFrame({"DEPT": [1000.0, 2000.0, 3048.0], "DT": [80.0, 90.0, 100.0]})
    info = {
        "DEPT": _entry("M", "DEPTH_MEASURED", "Depth"),
        "DT": _entry("US/FT", "SONIC_COMPRESSIONAL", "Sonic"),
    }
    host = _host(frame, info)
    first = _run(host, rename=False, standardize=True, unit="ft")
    second = _run(host, rename=False, standardize=True, unit="ft")
    assert first == second
    assert first[1]["DEPT"] == _to_feet([1000.0, 2000.0, 3048.0])
    assert first[2]["DEPT"] == "F"
    rounded = [round(value, 4) for value in first[1]["DT"]]
    assert rounded == [262.4672, 295.2756, 328.084]
    assert first[2]["DT"] == "US/M"
    assert host.loaded_curve_info["DT"]["unit"] == "US/FT"
    assert host.current_data["DT"].tolist() == [80.0, 90.0, 100.0]


def test_rename_standardize_and_feet_twice():
    host = _host(_fact4_frame(), _fact4_info())
    first = _run(host, rename=True, standardize=True, unit="ft")
    second = _run(host, rename=True, standardize=True, unit="ft")
    assert first == second
    assert first[2]["DEPT"] == "F"
    assert first[3]["DEPT"] == "DEPTH_MEASURED"
    assert first[2]["RHOB"] == "KG/M3"
    assert first[3]["RHOB"] == "DENSITY"
    assert first[2]["NPHI"] == "V/V"
    assert first[3]["NPHI"] == "NEUTRON"
    assert first[1]["DEPT"] == _to_feet([1000.0, 2000.0, 3048.0])
    assert [round(value, 4) for value in first[1]["LFP_DT"]] == [262.4672, 295.2756, 328.084]
    assert first[2]["LFP_DT"] == "US/M"
    assert "DEPTH" in host.loaded_curve_info
    assert host.loaded_curve_info["LFP_DT"]["unit"] == "US/FT"


def _curve_section(text: str) -> dict[str, str]:
    lines = text.splitlines()
    start = None
    for index, line in enumerate(lines):
        if line.strip().lower().startswith("~c"):
            start = index + 1
            break
    assert start is not None, text[:500]
    found = {}
    for line in lines[start:]:
        if not line.strip() or line.lstrip().startswith("~"):
            break
        mnemonic, _rest = line.split(".", 1)
        unit = _rest.split(":", 1)[0].strip()
        found[mnemonic.strip()] = unit
    return found


def test_export_after_a_second_run_writes_the_first_run():
    host = _host(_fact4_frame(), _fact4_info())
    first = _run(host, rename=True, standardize=True, unit="ft")
    second = _run(host, rename=True, standardize=True, unit="ft")
    assert first == second
    text = host._generate_las_text_from_dataframe(
        host.processed_data,
        host.curve_info,
        "-999.25",
    )
    assert text.startswith("~Version"), text[:200]
    written = _curve_section(text)
    _columns, _values, units, _types = second
    for name, unit in units.items():
        assert written[name] == unit
    assert written["DEPT"] == "F"
    assert "STRT.F" in text or "STRT.F " in text.replace(" ", "")
    depth_line = [line for line in text.splitlines() if line.strip().startswith("STRT.")][0]
    assert ".F" in depth_line.split(":", 1)[0]
    numbers = [float(row.split()[0]) for row in text.split("~Ascii", 1)[-1].splitlines() if row.strip()]
    assert numbers == second[1]["DEPT"]


def _plot_host():
    """Metres well, feet chosen, rename on. Three samples a metre apart.

    One sample in feet is about 3.28. An original left in metres misses the
    processed trace by hundreds of samples, which one sample spacing rejects.
    """
    frame = pd.DataFrame(
        {
            "DEPTH": [1000.0, 1001.0, 1002.0],
            "GR": [45.0, 60.0, 75.0],
            "LFP_DT": [80.0, 90.0, 100.0],
            "RHOZ": [2.2, 2.4, 2.6],
            "NPOR": [0.20, 0.25, 0.30],
        }
    )
    host = _host(frame, _fact4_info())
    _run(host, rename=True, standardize=False, unit="ft")
    assert host.processed_data["DEPT"].tolist() == _to_feet([1000.0, 1001.0, 1002.0])
    assert host.current_data["DEPTH"].tolist() == [1000.0, 1001.0, 1002.0]
    assert host.rename_map["RHOZ"] == "RHOB"
    return host


def test_four_plots_share_the_processed_depth_unit():
    host = _plot_host()
    processed_depth = host.processed_data["DEPT"].to_numpy(dtype=float)
    host.processing_results = {
        "RHOB": {
            "final_data": host.processed_data["RHOB"].to_numpy(dtype=float),
            "uncertainty": np.array([0.01, 0.01, 0.01]),
            "quality_score": 1.0,
            "methods_used": [],
        }
    }
    uncertainty = Figure()
    host._plot_uncertainty_popup(uncertainty, "RHOB")
    labels = [line.get_label() for line in uncertainty.axes[0].get_lines()]
    assert any("original" in label for label in labels)
    _assert_one_depth_unit(uncertainty, processed_depth)

    host.processing_results = {}
    single = Figure()
    host._plot_single_curve_popup(single, "RHOB")
    labels = [line.get_label() for line in single.axes[0].get_lines()]
    assert "Original" in labels
    assert "Processed" in labels
    _assert_one_depth_unit(single, processed_depth)

    host.viz_curve_var = _Flag("RHOB")
    host.viz_curve2_var = _Flag("GR")
    comparison = Figure()
    host._plot_single_curve_comparison_popup(comparison)
    _assert_one_depth_unit(comparison, processed_depth)
    assert len(comparison.axes[0].get_lines()) == 1

    depth_figure = Figure()
    depth_axis = depth_figure.add_subplot(111)
    host.fig = depth_figure
    host._plot_depth_based_curves(depth_axis, ["DEPT", "GR", "RHOZ"], PHYSICAL_CONSTANTS.LOG_COLORS)
    _assert_one_depth_unit(depth_figure, processed_depth)
    drawn = [line.get_label() for line in depth_axis.get_lines()]
    assert any("RHOZ" in label for label in drawn)

    plt.close(uncertainty)
    plt.close(single)
    plt.close(comparison)
    plt.close(depth_figure)


def _feet_display_well(*, choose: str):
    frame = pd.DataFrame(
        {
            "DEPTH": [1000.0, 2000.0, 3000.0],
            "GR": [10.0, 20.0, 30.0],
            "RHOZ": [2.1, 2.2, 2.3],
        }
    )
    info = {
        "DEPTH": _entry("FT", "DEPTH_MEASURED", "Depth"),
        "GR": _entry("GAPI", "GAMMA_RAY_TOTAL", "Gamma"),
        "RHOZ": _entry("G/C3", "DENSITY", "Density"),
    }
    host = _host(frame, info)
    _run(host, rename=True, standardize=False, unit=choose)
    host.curve_listbox = _Listbox(["DEPTH", "GR", "RHOZ"])
    host.standardization_reporter.curve_renames["DEPTH"] = {
        "standardized_name": "DEPT",
        "confidence": 0.9,
    }
    return host


def _current_view_labels(host) -> list[str]:
    """Every fact-10 and fact-11 depth label while drawing this well."""
    labels = []

    host.processing_results = {
        "DEPT": {
            "final_data": host.processed_data["DEPT"].to_numpy(dtype=float),
            "original_data": host.processed_data["DEPT"].to_numpy(dtype=float),
            "uncertainty": np.full(len(host.processed_data), 0.01),
            "quality_score": 1.0,
            "methods_used": [],
        }
    }
    figure = Figure()
    host._plot_uncertainty_popup(figure, "DEPT")
    labels.extend(_ylabels(figure))
    plt.close(figure)

    figure = Figure()
    host._plot_single_curve_popup(figure, "DEPT")
    labels.extend(_ylabels(figure))
    plt.close(figure)

    host.viz_curve_var = _Flag("GR")
    host.viz_curve2_var = _Flag("DEPT")
    figure = Figure()
    host._plot_single_curve_comparison_popup(figure)
    labels.extend(_ylabels(figure))
    plt.close(figure)

    host.fig = Figure()
    host.plot_multi_curve()
    labels.extend(_ylabels(host.fig))
    plt.close(host.fig)
    host.fig = None

    figure = Figure()
    host._plot_comparison_popup(figure, "DEPT")
    labels.extend(_ylabels(figure))
    plt.close(figure)

    host.processing_results = {}
    figure = Figure()
    host._plot_comparison_popup(figure, "DEPTH")
    labels.extend(_ylabels(figure))
    plt.close(figure)

    figure = Figure()
    host._plot_multi_curve_popup(figure)
    labels.extend(_ylabels(figure))
    plt.close(figure)

    figure = Figure()
    host._plot_unprocessed_curves_popup(figure)
    labels.extend(_ylabels(figure))
    plt.close(figure)

    host.fig = Figure()
    host._plot_unprocessed_single_curve("GR")
    labels.extend(_ylabels(host.fig))
    plt.close(host.fig)

    host.fig = Figure()
    axis = host.fig.add_subplot(111)
    host._plot_unprocessed_depth_based_curves(
        axis, ["DEPTH", "GR", "RHOZ"], PHYSICAL_CONSTANTS.LOG_COLORS
    )
    labels.extend(_ylabels(host.fig))
    plt.close(host.fig)

    host.fig = Figure()
    _axes, _depth, depth_unit, curve_by_type, _null = host._setup_log_display_figure(host.current_data)
    labels.append(host._depth_axis_label(depth_unit))
    assert curve_by_type["DEPTH_MEASURED"] == ["DEPTH"]
    assert "RHOZ" in curve_by_type["DENSITY"]
    assert "UNKNOWN" not in curve_by_type
    plt.close(host.fig)

    host.fig = Figure()
    host.plot_standardization_comparison("DEPTH")
    labels.extend(_ylabels(host.fig))
    plt.close(host.fig)

    host.fig = Figure()
    host.plot_comparison("DEPTH")
    labels.extend(_ylabels(host.fig))
    plt.close(host.fig)

    figure = Figure()
    host._plot_scatter_plot_popup(figure, "DEPT")
    labels.extend(_ylabels(figure))
    plt.close(figure)

    assert labels, "no depth labels were drawn"
    return labels


def test_feet_well_with_no_conversion_labels_every_depth_axis_ft():
    assert "LABEL_DEPTH_M" not in _APP.read_text(encoding="utf-8")
    host = _feet_display_well(choose="ft")
    labels = _current_view_labels(host)
    assert labels
    assert set(labels) == {"Depth (ft)"}


def test_current_data_views_keep_the_loaded_record_after_a_run():
    host = _feet_display_well(choose="m")
    assert host.curve_info["DEPT"]["unit"] == "M"
    assert host.loaded_curve_info["DEPTH"]["unit"] == "FT"
    assert host._current_depth_unit() == "m"
    step, unit, _source = host._file_depth_step()
    assert unit == "ft"
    assert step is not None
    host.depth_output_unit_var.set("m")
    host._depth_output_unit_user_chosen = False
    host._sync_depth_output_unit_default()
    assert host.depth_output_unit_var.get() == "ft"

    host.curve_listbox = _Listbox(["DEPTH", "GR", "RHOZ"])
    figure = Figure()
    host._plot_multi_curve_popup(figure)
    assert _ylabels(figure) == ["Depth (ft)"]
    plt.close(figure)

    figure = Figure()
    host.processing_results = {}
    host._plot_comparison_popup(figure, "DEPTH")
    assert _ylabels(figure) == ["Depth (ft)"]
    plt.close(figure)

    host.fig = Figure()
    host._plot_unprocessed_single_curve("RHOZ")
    assert host.fig.axes[0].get_ylabel() == "Depth (ft)"
    assert "(G/C3)" in host.fig.axes[0].get_xlabel()
    plt.close(host.fig)

    host.fig = Figure()
    _axes, _depth, depth_unit, curve_by_type, _null = host._setup_log_display_figure(host.current_data)
    assert depth_unit == "ft"
    assert curve_by_type["DEPTH_MEASURED"] == ["DEPTH"]
    assert curve_by_type["DENSITY"] == ["RHOZ"]
    plt.close(host.fig)

    figure = Figure()
    host._plot_scatter_plot_popup(figure, "DEPT")
    assert "Depth (m)" in _ylabels(figure)
    plt.close(figure)


def test_percent_to_fraction_between_runs_updates_the_loaded_record():
    count = 12
    npor = [20.0, 30.0, 40.0] * 4
    depth = [1000.0 + index for index in range(count)]
    frame = pd.DataFrame(
        {
            "DEPTH": depth,
            "GR": [50.0] * count,
            "LFP_DT": [80.0] * count,
            "RHOZ": [2.3] * count,
            "NPOR": npor,
        }
    )
    info = _fact4_info()
    info["NPOR"] = _entry("%", "NEUTRON", "Neutron porosity")
    host = _host(frame, info)
    _run(host, rename=True, standardize=False, unit="m")
    assert "NPOR" not in host.curve_info
    assert host._is_fractional_family_name("NPOR")
    series = pd.to_numeric(host.current_data["NPOR"], errors="coerce")
    unit = host.curve_info.get("NPOR", {}).get("unit", "")
    assert unit == ""
    median = float(series.dropna().median())
    assert len(series.dropna()) > 10
    assert 1.0 < median <= 100.0
    host.current_data["NPOR"] = series / 100.0
    host._note_loaded_curve_unit("NPOR", "v/v", "%")
    host.ensure_curve_statistics()
    host._keep_loaded_curve_record()
    assert host.loaded_curve_info["NPOR"]["unit"] == "v/v"
    assert host.loaded_curve_info["NPOR"]["original_unit"] == "%"
    second = _run(host, rename=True, standardize=False, unit="m")
    assert second[2]["NPHI"] == "v/v"
    assert second[3]["NPHI"] == "NEUTRON"
    assert second[1]["NPHI"] == [value / 100.0 for value in npor]


def test_switching_wells_restores_each_loaded_record_and_rename_map():
    first = _host(_fact4_frame(), _fact4_info())
    _run(first, rename=True, standardize=False, unit="m")
    snapshot_a = first._snapshot_single_state()
    dataset_a = first._dataset_from_current_state("a.las")
    map_a = copy.deepcopy(first.rename_map)
    loaded_a = copy.deepcopy(first.loaded_curve_info)
    assert map_a["DEPTH"] == "DEPT"
    assert map_a["RHOZ"] == "RHOB"

    other = pd.DataFrame({"MD": [1000.0, 2000.0, 3000.0], "NPOR": [0.1, 0.2, 0.3]})
    other_info = {
        "MD": _entry("FT", "DEPTH_MEASURED", "Measured depth"),
        "NPOR": _entry("V/V", "NEUTRON", "Neutron"),
    }
    second = _host(other, other_info)
    _run(second, rename=True, standardize=False, unit="ft")
    snapshot_b = second._snapshot_single_state()
    dataset_b = second._dataset_from_current_state("b.las")
    map_b = copy.deepcopy(second.rename_map)
    assert map_b["MD"] == "DEPT"
    assert map_b != map_a

    second._apply_dataset_to_single_state(snapshot_a)
    assert second.loaded_curve_info == loaded_a
    assert second.rename_map == map_a
    assert second.loaded_curve_info["DEPTH"]["unit"] == "M"

    second._apply_dataset_to_single_state(dataset_b)
    assert second.loaded_curve_info["MD"]["unit"] == "FT"
    assert second.rename_map == map_b
    assert "DEPTH" not in second.loaded_curve_info

    second._apply_dataset_to_single_state(dataset_a)
    assert second.rename_map == map_a
    assert second.loaded_curve_info["RHOZ"]["unit"] == "G/C3"

    second._apply_dataset_to_single_state(snapshot_b)
    assert second.rename_map == map_b
    assert list(second.loaded_curve_info) == ["MD", "NPOR"]


def test_any_run_matches_a_first_run_without_reloading():
    frame = _fact4_frame()
    info = _fact4_info()
    host = _host(frame, info)
    sequence = (
        {"rename": True, "standardize": False, "unit": "m"},
        {"rename": True, "standardize": False, "unit": "ft"},
        {"rename": True, "standardize": True, "unit": "ft"},
        {"rename": False, "standardize": False, "unit": "m"},
        {"rename": True, "standardize": False, "unit": "m"},
    )
    for settings in sequence:
        produced = _run(host, **settings)
        expected = _fresh(frame, info, **settings)
        assert produced == expected
    assert host.loaded_curve_info["DEPTH"]["unit"] == "M"
    assert host.loaded_curve_info["LFP_DT"]["unit"] == "US/FT"
    pd.testing.assert_frame_equal(host.current_data, frame)


def _write_las(path: Path, well: str, curves: list[tuple[str, str, str]], rows: list[list[float]]) -> None:
    lines = [
        "~Version Information",
        "VERS. 2.0 : CWLS log ASCII Standard - VERSION 2.0",
        "WRAP. NO : One line per depth step",
        "~Well Information Block",
        f"WELL. {well} : WELL",
        "NULL. -999.25 : NULL VALUE",
        "~Curve Information Block",
    ]
    for name, unit, description in curves:
        lines.append(f"{name}.{unit} : {description}")
    lines.append("~A")
    for row in rows:
        lines.append(" ".join(str(value) for value in row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_batch_load_data_starts_the_second_file_from_its_own_curves(tmp_path):
    file_a = tmp_path / "alpha.las"
    file_b = tmp_path / "beta.las"
    _write_las(
        file_a,
        "ALPHA",
        [("DEPTH", "M", "Depth"), ("GR", "GAPI", "Gamma")],
        [[1000.0, 10.0], [2000.0, 20.0], [3000.0, 30.0]],
    )
    _write_las(
        file_b,
        "BETA",
        [("MD", "F", "Depth"), ("SP", "MV", "Spontaneous potential")],
        [[100.0, 1.0], [200.0, 2.0], [300.0, 3.0]],
    )
    host = _host(pd.DataFrame({"PLACE": [1.0]}), {"PLACE": _entry("M", "UNKNOWN", "")}, keep=False)
    host.curve_info = {}
    host.loaded_curve_info = {}
    for name, attr in WellLoadingMixin.__dict__.items():
        func = attr.__func__ if isinstance(attr, staticmethod) else attr
        if isinstance(func, type(host._keep_loaded_curve_record.__func__)):
            if not hasattr(host, name):
                setattr(host, name, MethodType(func, host))
    host._update_window_title_with_well_info = lambda: None
    host._update_well_info_display = lambda: None
    host._extract_geological_context_from_las = lambda *_a, **_k: None

    host.load_data(str(file_a))
    assert "GR" in host.loaded_curve_info
    assert host.loaded_curve_info["GR"]["unit"].upper() == "GAPI"
    _run(host, rename=True, standardize=False, unit="m")
    assert "DEPT" in host.curve_info
    assert "GR" in host.curve_info

    host.load_data(str(file_b))
    assert set(host.loaded_curve_info) <= set(host.current_data.columns)
    assert "GR" not in host.loaded_curve_info
    assert "DEPTH" not in host.loaded_curve_info
    assert "DEPT" not in host.loaded_curve_info
    loaded_units = {name: entry.get("unit", "").upper() for name, entry in host.loaded_curve_info.items()}
    host._initialize_processing_pipeline()
    assert set(host.curve_info) == set(host.loaded_curve_info)
    assert "GR" not in host.curve_info
    assert "DEPT" not in host.curve_info
    assert "DEPTH" not in host.curve_info
    for name, unit in loaded_units.items():
        assert host.curve_info[name]["unit"].upper() == unit
    depth_names = [name for name in host.curve_info if name.upper() in ("MD", "DEPT", "DEPTH")]
    assert depth_names
    assert host.curve_info[depth_names[0]]["unit"].upper() in ("F", "FT")
    sp = host.curve_info["SP"]["unit"].upper()
    assert sp == "MV"
