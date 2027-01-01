"""Per-file state starts empty, loaded views read the loaded record, and a run keeps every curve result.

The monolith is not imported. Extra functions are compiled out of it the same
way tests/legacy/test_old_app_l5.py loads the L5 helpers. The percent dialogs
are Tk windows, so the test calls _loaded_column_unit, which is the unit read
both dialogs use. Synthetic wells only.
"""

from __future__ import annotations

import ast
import copy
from pathlib import Path
from types import MethodType

import numpy as np
import pandas as pd

from core.well_loaders import WellLoadingMixin
from petrophysics.constants import PHYSICAL_CONSTANTS, PetrophysicalConstants
from tests.legacy import test_old_app_l5 as l5

_APP = Path(__file__).resolve().parents[2] / "advanced_preprocessing_system10.py"

_EXTRA = (
    "_loaded_column_unit",
    "_unit_of_curve_on",
    "update_data_display",
    "format_max_gap_length",
    "create_comprehensive_report",
    "plot_single_curve",
    "plot_single_curve_comparison",
    "plot_unprocessed_curves",
    "_plot_unprocessed_curves_on_axis",
    "plot_uncertainty",
    "plot_scatter",
    "plot_histogram",
    "monitor_and_cleanup_memory",
    "_perform_comprehensive_memory_cleanup",
    "_dataframe_with_uncertainty_bands",
)


def _load_extra() -> dict:
    tree = ast.parse(_APP.read_text(encoding="utf-8"))
    found: dict[str, ast.AST] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name not in found:
            found[node.name] = node
    missing = [name for name in _EXTRA if name not in found]
    if missing:
        raise AssertionError(f"not found in {_APP.name}: {missing}")
    module = ast.Module(body=[found[name] for name in _EXTRA], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "np": np,
        "pd": pd,
        "copy": copy,
        "plt": l5.plt,
        "warnings": l5.warnings,
        "gc": __import__("gc"),
        "sys": __import__("sys"),
        "datetime": __import__("datetime").datetime,
        "messagebox": l5._Messagebox(),
        "PetrophysicalConstants": PetrophysicalConstants,
        "PHYSICAL_CONSTANTS": PHYSICAL_CONSTANTS,
        "_FEET_TO_METRES": 0.3048,
        "LABEL_PROCESSED_DATA": "Processed Data",
        "LABEL_ORIGINAL_DATA": "Original Data",
        "LABEL_UPPER_LEFT": "upper left",
        "LABEL_OFFSET_POINTS": "offset points",
        "ERROR_TITLE_VISUALIZATION": "Visualization Error",
    }
    exec(compile(module, str(_APP), "exec"), namespace)
    return namespace


_EXTRA_NS = _load_extra()


def _equip(host) -> None:
    for name in _EXTRA:
        setattr(host, name, MethodType(_EXTRA_NS[name], host))


class _Tree:
    """Stand-in for the Data tab tree. insert records the row."""

    def __init__(self):
        self.rows = []
        self._children = []

    def get_children(self):
        return list(self._children)

    def delete(self, item):
        if item in self._children:
            self._children.remove(item)

    def insert(self, _parent, _index, values):
        self.rows.append(tuple(values))
        token = len(self.rows)
        self._children.append(token)
        return token


def _depth_params():
    return {
        "depth_spacing": 0.5,
        "spacing_ratio": 1.0,
        "geological_gap_threshold": 200,
        "large_gap_threshold": 500,
        "max_gap_size": 500,
        "geological_gap_meters": 100.0,
        "large_gap_meters": 250.0,
        "max_gap_meters": 250.0,
        "savgol_window": 11,
        "median_window": 5,
        "bilateral_window": 10,
        "depth_unit": "m",
    }


def _bind_loaders(host) -> None:
    for name, attr in WellLoadingMixin.__dict__.items():
        func = attr.__func__ if isinstance(attr, staticmethod) else attr
        if isinstance(func, type(host._keep_loaded_curve_record.__func__)):
            if not hasattr(host, name):
                setattr(host, name, MethodType(func, host))
    host._update_window_title_with_well_info = lambda: None
    host._update_well_info_display = lambda: None
    host._extract_geological_context_from_las = lambda *_a, **_k: None


def _describe(entry) -> tuple[str, str]:
    unit = "" if entry.get("unit") is None else str(entry.get("unit"))
    description = "" if entry.get("description") is None else str(entry.get("description")).strip()
    return unit, description


def _lines(figure):
    """Lines on the data axes. A colour bar is not one of them."""
    return [
        line
        for axis in figure.axes
        if axis.get_label() != "<colorbar>"
        for line in axis.get_lines()
    ]


def _spacing(depth) -> float:
    finite = np.asarray(depth, dtype=float)
    finite = finite[np.isfinite(finite)]
    gaps = np.diff(np.sort(finite))
    positive = gaps[gaps > 0]
    return float(np.max(positive)) if len(positive) else 0.0


def _matches(lines, reference) -> bool:
    finite = np.asarray(reference, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0 or not lines:
        return False
    low = float(np.min(finite))
    high = float(np.max(finite))
    room = _spacing(finite) + 1e-4
    for line in lines:
        y0, y1 = l5._line_yrange(line)
        if abs(y0 - low) > room or abs(y1 - high) > room:
            return False
    return True


def _assert_depth_for_copy(figure, loaded_depth, processed_depth) -> None:
    """The axis names the unit of the depth that was drawn, and the traces share it.

    Colour-bar axes are skipped. A confidence bar is not a depth axis.
    """
    lines = _lines(figure)
    assert lines, "plot drew no trace"
    labels = l5._ylabels(figure)
    assert labels, "plot has no depth label"
    loaded = _matches(lines, loaded_depth)
    processed = _matches(lines, processed_depth)
    assert loaded or processed, (labels, [l5._line_yrange(line) for line in lines])
    if processed and not loaded:
        assert set(labels) == {"Depth (ft)"}, labels
    elif loaded and not processed:
        assert set(labels) == {"Depth (m)"}, labels
    else:
        assert set(labels) <= {"Depth (ft)", "Depth (m)"}, labels


def _xlabels(figure) -> list[str]:
    return [axis.get_xlabel() for axis in figure.axes if axis.get_xlabel()]


def _memory(host) -> None:
    host.memory_monitor = {
        "initial_usage": {"rss_mb": 100.0},
        "peak_usage": 0,
        "operation_count": 0,
    }
    host.memory_limit_var = l5._Flag(2048)
    host._get_current_memory_usage = lambda: {"rss_mb": 10.0, "vms_mb": 10.0, "percent": 1.0}
    host.monitor_and_cleanup_memory = MethodType(_EXTRA_NS["monitor_and_cleanup_memory"], host)
    host._perform_comprehensive_memory_cleanup = MethodType(
        _EXTRA_NS["_perform_comprehensive_memory_cleanup"], host
    )


def test_batch_with_shared_names_starts_from_the_new_file(tmp_path):
    file_a = tmp_path / "alpha.las"
    file_b = tmp_path / "beta.las"
    l5._write_las(
        file_a,
        "ALPHA",
        [("DEPTH", "M", "Depth A"), ("GR", "GAPI", "Gamma A")],
        [[1000.0, 10.0], [2000.0, 20.0], [3000.0, 30.0]],
    )
    l5._write_las(
        file_b,
        "BETA",
        [("DEPTH", "F", "Depth B"), ("GR", "API", "Gamma B")],
        [[1000.0, 40.0], [2000.0, 50.0], [3000.0, 60.0]],
    )
    host = l5._host(pd.DataFrame({"PLACE": [1.0]}), {"PLACE": l5._entry("M", "UNKNOWN", "")}, keep=False)
    host.curve_info = {}
    host.loaded_curve_info = {}
    _bind_loaders(host)

    host.load_data(str(file_a))
    l5._run(host, rename=False, standardize=False, unit="ft")
    # A full run would still be holding A's curve results here. The next file
    # must not store them.
    host.processing_results = {"GR": {"final_data": [10.0, 20.0, 30.0]}}
    host.load_data(str(file_b))

    stored = host.well_datasets[host.active_well_id]
    assert stored.get("processing_results") == {}
    assert "GR" not in stored.get("processing_results", {})
    for record in (host.loaded_curve_info, host.curve_info):
        assert set(record) == {"DEPTH", "GR"}
        depth_unit, _depth_text = _describe(record["DEPTH"])
        gr_unit, gr_text = _describe(record["GR"])
        assert depth_unit.upper() == "F"
        depth_file = record["DEPTH"].get("lasio_metadata", {}).get("description", "")
        assert str(depth_file).strip() == "Depth B"
        assert gr_unit.upper() == "API"
        # The identifier replaces a confident GR description with the library
        # text. The file's own words stay in lasio_metadata. Either way the
        # text is B's, never A's.
        assert gr_text != "Gamma A"
        assert "Gamma A" not in gr_text
        file_text = record["GR"].get("lasio_metadata", {}).get("description", "")
        assert str(file_text).strip() == "Gamma B"
        assert gr_unit.upper() != "GAPI"

    signature = l5._run(host, rename=False, standardize=False, unit="m")
    assert signature[1]["DEPTH"][0] == 304.8
    assert signature[1]["DEPTH"] == l5._to_metres([1000.0, 2000.0, 3000.0])
    assert signature[2]["DEPTH"] == "M"


def test_refresh_between_runs_keeps_loaded_units():
    frame = pd.DataFrame({"DEPT": [1000.0, 2000.0, 3048.0], "DT": [80.0, 90.0, 100.0]})
    info = {
        "DEPT": l5._entry("M", "DEPTH_MEASURED", "Depth"),
        "DT": l5._entry("US/FT", "SONIC_COMPRESSIONAL", "Sonic"),
    }
    host = l5._host(frame, info)
    l5._run(host, rename=False, standardize=True, unit="m")
    assert host.loaded_curve_info["DT"]["unit"] == "US/FT"
    assert host.curve_info["DT"]["unit"] == "US/M"
    processed_before = copy.deepcopy(host.curve_info)
    host.ensure_curve_statistics()
    assert host.curve_info == processed_before
    assert host.loaded_curve_info["DT"]["unit"] == "US/FT"
    assert host.loaded_curve_info["DEPT"]["unit"] == "M"
    stats = host.loaded_curve_info["DT"]["statistics"]
    assert stats["count"] == len(host.current_data)
    assert "DT" in host.curve_info
    assert list(host.curve_info) == list(processed_before)


def test_data_tab_after_a_default_run_lists_the_loaded_record():
    host = l5._host(l5._fact4_frame(), l5._fact4_info())
    l5._run(host, rename=True, standardize=False, unit="m")
    assert "DEPTH" not in host.curve_info
    assert "RHOZ" not in host.curve_info
    assert "NPOR" not in host.curve_info
    _equip(host)
    host.get_depth_aware_parameters = _depth_params
    host._count_consecutive_missing = lambda _series: []
    host.data_tree = _Tree()
    host.update_data_display()
    listed = [row[0] for row in host.data_tree.rows]
    assert listed == list(host.current_data.columns)
    for column, curve_type, unit, _range, _quality, _missing in host.data_tree.rows:
        entry = host.loaded_curve_info[column]
        assert curve_type == entry["curve_type"]
        assert unit == entry["unit"]
    assert host.data_tree.rows[0][2] == "M"
    assert "DEPTH" not in host.curve_info


def test_report_after_a_default_run_uses_the_loaded_record():
    host = l5._host(l5._fact4_frame(), l5._fact4_info())
    l5._run(host, rename=True, standardize=False, unit="m")
    host.ensure_curve_statistics()
    _equip(host)
    host.get_depth_aware_parameters = _depth_params
    host._count_consecutive_missing = lambda _series: []
    for name in (
        "depth_spacing_var",
        "geological_gap_threshold_var",
        "large_gap_var",
        "gap_method_var",
        "physics_informed_var",
        "multi_curve_var",
        "denoise_method_var",
        "output_format_var",
        "qc_enabled_var",
        "outlier_detection_var",
        "range_validation_var",
        "uncertainty_quantification_var",
        "large_gap_threshold_var",
        "max_gap_ft_var",
    ):
        if not hasattr(host, name):
            setattr(host, name, l5._Flag("off"))
    host.unit_standardizer.get_unit_analysis_for_report = lambda: {
        "conversions_planned": [],
        "conversions_applied": [],
        "no_conversion_needed": [],
        "unknown_units": [],
        "conversion_errors": [],
        "depth_validation_updated": False,
    }
    report = host.create_comprehensive_report()
    for column in host.current_data.columns:
        block = report.split(f"CURVE: {column}", 1)[1].split("\nCURVE:", 1)[0]
        entry = host.loaded_curve_info[column]
        assert f"Type: {entry['curve_type']}" in block
        assert f"Unit: {entry['unit']}" in block
        assert "Valid Points:" in block
        assert str(int(entry["statistics"]["count"])) in block
    assert "Unit: M" in report.split("CURVE: DEPTH", 1)[1].split("\nCURVE:", 1)[0]
    assert "Unit: G/C3" in report.split("CURVE: RHOZ", 1)[1].split("\nCURVE:", 1)[0]


def test_dialog_unit_read_after_a_rename_returns_the_loaded_percent():
    """The dialogs themselves are Tk. This is the unit read both of them call."""
    count = 12
    frame = pd.DataFrame(
        {
            "DEPTH": [1000.0 + index for index in range(count)],
            "GR": [50.0] * count,
            "LFP_DT": [80.0] * count,
            "RHOZ": [2.3] * count,
            "NPOR": [20.0, 30.0, 40.0] * 4,
        }
    )
    info = l5._fact4_info()
    info["NPOR"] = l5._entry("%", "NEUTRON", "Neutron porosity")
    host = l5._host(frame, info)
    l5._run(host, rename=True, standardize=False, unit="m")
    _equip(host)
    assert "NPOR" not in host.curve_info
    assert host._loaded_column_unit("NPOR") == "%"


def test_embedded_plots_after_feet_on_a_metres_well():
    host = l5._plot_host()
    _equip(host)
    loaded_depth = host.current_data["DEPTH"].to_numpy(dtype=float)
    processed_depth = host.processed_data["DEPT"].to_numpy(dtype=float)
    host.processing_results = {
        "RHOB": {
            "final_data": host.processed_data["RHOB"].to_numpy(dtype=float),
            "uncertainty": np.array([0.01, 0.01, 0.01]),
        }
    }

    host.plot_single_curve("RHOB")
    single_labels = [line.get_label() for line in _lines(host.fig)]
    assert "Processed" in single_labels
    assert "Original" in single_labels
    _assert_depth_for_copy(host.fig, loaded_depth, processed_depth)
    l5.plt.close(host.fig)

    host.viz_curve_var = l5._Flag("RHOB")
    host.viz_curve2_var = l5._Flag("GR")
    host.plot_single_curve_comparison()
    _assert_depth_for_copy(host.fig, loaded_depth, processed_depth)
    l5.plt.close(host.fig)

    host.plot_unprocessed_curves()
    _assert_depth_for_copy(host.fig, loaded_depth, processed_depth)
    l5.plt.close(host.fig)

    host.plot_uncertainty("RHOB")
    _assert_depth_for_copy(host.fig, loaded_depth, processed_depth)
    l5.plt.close(host.fig)


def test_scatter_and_histogram_label_the_copy_the_values_came_from():
    frame = pd.DataFrame(
        {
            "DEPT": [1000.0, 2000.0, 3048.0],
            "DT": [80.0, 90.0, 100.0],
            "GR": [45.0, 60.0, 75.0],
        }
    )
    info = {
        "DEPT": l5._entry("M", "DEPTH_MEASURED", "Depth"),
        "DT": l5._entry("US/FT", "SONIC_COMPRESSIONAL", "Sonic"),
        "GR": l5._entry("GAPI", "GAMMA_RAY_TOTAL", "Gamma"),
    }
    host = l5._host(frame, info)
    l5._run(host, rename=False, standardize=True, unit="m")
    _equip(host)
    assert host.loaded_curve_info["DT"]["unit"] == "US/FT"
    assert host.curve_info["DT"]["unit"] == "US/M"
    host.viz_curve2_var = l5._Flag("GR")
    processed_dt = host.processed_data["DT"].to_numpy(dtype=float)

    host.processing_results = {}
    host.plot_scatter("DT")
    labels = " ".join(_xlabels(host.fig))
    assert "US/FT" in labels
    assert "US/M" not in labels
    l5.plt.close(host.fig)

    host.plot_histogram("DT")
    labels = " ".join(_xlabels(host.fig))
    assert "US/FT" in labels
    assert "US/M" not in labels
    l5.plt.close(host.fig)

    host.processing_results = {"DT": {"final_data": processed_dt}}
    host.plot_scatter("DT")
    labels = " ".join(_xlabels(host.fig))
    assert "US/M" in labels
    assert "US/FT" not in labels
    l5.plt.close(host.fig)

    host.plot_histogram("DT")
    labels = " ".join(_xlabels(host.fig))
    assert "US/M" in labels
    assert "US/FT" not in labels
    l5.plt.close(host.fig)


def test_empty_loaded_record_is_taken_before_the_run_starts():
    frame = l5._fact4_frame()
    info = l5._fact4_info()
    host = l5._host(frame, info, keep=False)
    assert host.loaded_curve_info == {}
    assert list(host.current_data.columns) == list(frame.columns)
    host._initialize_processing_pipeline()
    for column in frame.columns:
        assert host.curve_info[column]["unit"] == info[column]["unit"]
        assert host.loaded_curve_info[column]["unit"] == info[column]["unit"]


def test_cleanup_keeps_every_curve_result_and_the_spacing():
    host = l5._host(l5._fact4_frame(), l5._fact4_info())
    _memory(host)
    host.processing_results = {
        f"C{index:02d}": {"final_data": np.array([1.0, 2.0, 3.0])} for index in range(30)
    }
    host.processing_results["resampled_spacing"] = 0.1524
    host.fig = None
    host.canvas = None
    host._perform_comprehensive_memory_cleanup("wide well")
    kept = [key for key in host.processing_results if key != "resampled_spacing"]
    assert len(kept) == 30
    assert host.processing_results["C00"]["final_data"][0] == 1.0
    assert host.processing_results["C29"]["final_data"][0] == 1.0
    assert host.processing_results["resampled_spacing"] == 0.1524


def test_wide_well_keeps_every_result_through_the_run_cleanup():
    """The run is initialize, uniformize and the depth choice, then one result
    per curve. monitor_and_cleanup_memory is the real one, called on the same
    schedule as process_data_thread. The gap filler itself is not what drops
    the results, so it is not run here.
    """
    columns = ["DEPTH"] + [f"C{index:02d}" for index in range(1, 30)]
    rows = {name: [float(index + 1)] * 8 for index, name in enumerate(columns)}
    rows["DEPTH"] = [1000.0 + index for index in range(8)]
    frame = pd.DataFrame(rows)
    info = {"DEPTH": l5._entry("M", "DEPTH_MEASURED", "Depth")}
    for name in columns[1:]:
        info[name] = l5._entry("GAPI", "UNKNOWN", name)
    host = l5._host(frame, info)
    _equip(host)
    _memory(host)
    l5._run(host, rename=False, standardize=False, unit="m")

    total = len(host.processed_data.columns)
    n = len(host.processed_data)
    gap_name = columns[1]
    host.monitor_and_cleanup_memory("Processing Start")
    host.monitor_and_cleanup_memory("After Zone Detection")
    for index, column in enumerate(list(host.processed_data.columns)):
        if index % 5 == 0:
            host.monitor_and_cleanup_memory(f"Processing Curve {index}/{total}")
        uncertainty = np.zeros(n)
        if column == gap_name:
            uncertainty[1] = 0.4
        values = np.asarray(host.processed_data[column], dtype=float)
        host.processing_results[column] = {
            "original_data": values.copy(),
            "final_data": values.copy(),
            "gap_filling": {"uncertainty": uncertainty, "confidence": np.ones(n)},
            "denoising": {},
        }
        if total > 20 and index % 3 == 0:
            host.monitor_and_cleanup_memory(f"After Curve {index}/{total}")
    host.monitor_and_cleanup_memory("After All Curves Processed")

    assert set(host.processed_data.columns) <= set(host.processing_results)
    assert len([key for key in host.processing_results if key != "resampled_spacing"]) == total

    first = list(host.processed_data.columns)[0]
    host.plot_uncertainty(first)
    drawn = _lines(host.fig)
    assert drawn, "uncertainty plot drew no data"
    finite = np.concatenate([np.asarray(line.get_ydata(), dtype=float) for line in drawn])
    assert np.isfinite(finite).any()
    l5.plt.close(host.fig)

    export_df = host._dataframe_with_uncertainty_bands(host.processed_data)
    text = host._generate_las_text_from_dataframe(export_df, host.curve_info, "-999.25")
    assert f"{gap_name}_UNC" in text
