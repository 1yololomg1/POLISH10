"""A picked file name finds the processed curve, and no view shows a number that was not measured.

The monolith is not imported. Functions are compiled out of it the same way
tests/legacy/test_old_app_l5b.py loads its helpers. Popup windows are Tk, so
each test calls the function the window would call. Colour-bar axes are not
depth axes: the y-label helpers in the L5 and L5b modules skip them.
Synthetic wells only, except the LAS files this module writes itself.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from tests.legacy import test_old_app_l5 as l5
from tests.legacy import test_old_app_l5b as l5b
from ui.status import SecureStatusManager

_APP = Path(__file__).resolve().parents[2] / "advanced_preprocessing_system10.py"

_EXTRA = (
    "plot_quality_metrics",
    "_plot_quality_metrics_popup",
    "_plot_histogram_popup",
    "plot_3d_visualization",
    "_render_log_3d",
    "draw_log_3d",
    "_depth_length_kind",
    "load_file",
    "check_system_memory",
    "warn_if_memory_high",
    "check_well_count_limit",
    "check_file_size_warning",
    "_well_id_for_loaded_file",
    "analyze_curves",
    "_should_standardize_curve_family",
    "standardize_fractional_curves_on_upload",
    "set_active_well",
    "median_depth_step",
    "readings_have_a_gap",
    "gap_length_between_readings",
    "gap_within_maximum",
    "resample_to_standard_spacing",
    "process_data_thread",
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
    import tkinter as tk

    namespace = {
        "np": np,
        "pd": pd,
        "os": os,
        "plt": l5.plt,
        "tk": tk,
        "copy": l5.copy,
        "warnings": l5.warnings,
        "messagebox": l5._Messagebox(),
        "SafeFileHandler": _SafeFileHandler,
        "ERROR_TITLE_SECURITY": "Security",
        # The compiled load checks must not ask about this machine's memory.
        "PSUTIL_AVAILABLE": False,
        "BETA_SYSTEM_AVAILABLE": False,
        "_GAP_LENGTH_ROUNDING": 0.000001,
        "format_max_gap_length": (
            lambda max_gap_ft, metre_decimals=2: (
                f"{int(round(float(max_gap_ft)))} ft ({float(max_gap_ft) * 0.3048:.1f} m)"
                if metre_decimals == 1
                else f"{int(round(float(max_gap_ft)))} ft ({float(max_gap_ft) * 0.3048:.2f} m)"
            )
        ),
        "LABEL_PROCESSED_DATA": "Processed Data",
        "LABEL_ORIGINAL_DATA": "Original Data",
        "LABEL_MISSING_DATA": "Missing Data",
        "LABEL_UPPER_LEFT": "upper left",
        "ERROR_TITLE_VISUALIZATION": "Visualization Error",
        "Dict": dict,
        "Any": object,
        "Tuple": tuple,
    }
    exec(compile(module, str(_APP), "exec"), namespace)
    return namespace


class _SafeFileHandler:
    MAX_FILE_SIZE_MB = 100

    @staticmethod
    def validate_file_path(path):
        return path

    @staticmethod
    def validate_file_size(_path):
        return True

    @staticmethod
    def validate_file_extension(_path, mode="read"):
        return True

    @staticmethod
    def sanitize_path_for_display(path):
        return str(path)


class _Label:
    def __init__(self):
        self.text = ""

    def config(self, **kwargs):
        self.text = kwargs.get("text", self.text)


_EXTRA_NS = _load_extra()


def _equip(host) -> None:
    l5b._equip(host)
    # The load checks read these off the instance. The class defaults live
    # on AdvancedPreprocessingApplication; this host is a SimpleNamespace.
    host.MAX_ACTIVE_WELLS = 20
    host.LARGE_FILE_WARNING_MB = 100
    host.MEMORY_WARNING_THRESHOLD = 85
    for name in _EXTRA:
        setattr(host, name, MethodType(_EXTRA_NS[name], host))


def _fresh_figure(host):
    if host.fig is not None:
        l5.plt.close(host.fig)
    host.fig = None
    host.ensure_figure_exists()
    return host.fig


def _texts(figure) -> list[str]:
    found = []
    suptitle = getattr(figure, "_suptitle", None)
    if suptitle is not None:
        found.append(suptitle.get_text())
    for axis in figure.axes:
        if axis.get_label() == "<colorbar>":
            continue
        found.append(axis.get_title())
        found.append(axis.get_xlabel())
        found.append(axis.get_ylabel())
        found.extend(text.get_text() for text in axis.texts)
        legend = axis.get_legend()
        if legend is not None:
            found.extend(text.get_text() for text in legend.get_texts())
    return found


def _line_x(figure) -> list[np.ndarray]:
    values = []
    for axis in figure.axes:
        if axis.get_label() == "<colorbar>":
            continue
        for line in axis.get_lines():
            values.append(np.asarray(line.get_xdata(), dtype=float))
    return values


def _draws(samples, expected) -> bool:
    wanted = np.asarray(expected, dtype=float)
    for sample in samples:
        if len(sample) == len(wanted) and np.allclose(sample, wanted, equal_nan=True):
            return True
    return False


def _scatter_xy(figure) -> list[np.ndarray]:
    points = []
    for axis in figure.axes:
        if axis.get_label() == "<colorbar>":
            continue
        for collection in axis.collections:
            offsets = np.asarray(collection.get_offsets(), dtype=float)
            if offsets.ndim == 2 and len(offsets):
                points.append(offsets)
    return points


def _offsets3d(figure):
    for axis in figure.axes:
        for collection in axis.collections:
            offsets = getattr(collection, "_offsets3d", None)
            if offsets is not None:
                return tuple(np.asarray(part, dtype=float) for part in offsets)
    raise AssertionError("3D plot drew no points")


def _bands(figure) -> list:
    from matplotlib.collections import PolyCollection

    found = []
    for axis in figure.axes:
        if axis.get_label() == "<colorbar>":
            continue
        found.extend(item for item in axis.collections if isinstance(item, PolyCollection))
    return found


def _colorbar_axes(figure) -> list:
    return [axis for axis in figure.axes if axis.get_label() == "<colorbar>"]


def _mean_label(figure) -> str:
    for text in _texts(figure):
        if text.startswith("Mean:"):
            return text
    raise AssertionError(f"no mean label in {_texts(figure)}")


def _prepare_report(host) -> None:
    host.get_depth_aware_parameters = l5b._depth_params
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


def _renamed_host():
    host = l5._host(l5._fact4_frame(), l5._fact4_info())
    l5._run(host, rename=True, standardize=False, unit="m")
    _equip(host)
    host.viz_curve_var = l5._Flag("RHOZ")
    host.viz_curve2_var = l5._Flag("GR")
    host.viz_curve3_var = l5._Flag("")
    assert host.rename_map["RHOZ"] == "RHOB"
    assert "RHOZ" in host.current_data.columns
    assert "RHOB" in host.processed_data.columns
    return host


def _shift_processed(host):
    """Make the processed density unmistakable from the loaded column."""
    loaded = host.current_data["RHOZ"].to_numpy(dtype=float)
    processed = loaded + 5.0
    host.processed_data["RHOB"] = processed
    host.processing_results["RHOB"] = {
        "final_data": processed.copy(),
        "original_data": loaded.copy(),
        "gap_filling": {
            "uncertainty": np.zeros(len(processed)),
            "confidence": np.ones(len(processed)),
            "quality_metrics": {"data_completeness": 17.5},
        },
        "denoising": {},
    }
    return loaded, processed


def test_picked_file_name_draws_the_processed_curve_after_a_rename():
    """Each fact-4 view is called with the file name RHOZ.

    plot_3d_visualization and plot_quality_metrics are the embedded functions.
    The popup twins are the functions a Toplevel would call.
    """
    host = l5._host(l5._fact4_frame(), l5._fact4_info())
    _equip(host)
    host.viz_curve2_var = l5._Flag("GR")
    host.viz_curve3_var = l5._Flag("")
    loaded = host.current_data["RHOZ"].to_numpy(dtype=float)

    figure = _fresh_figure(host)
    host._plot_uncertainty_popup(figure, "RHOZ")
    assert _draws(_line_x(figure), loaded)
    assert "(not processed)" in figure.axes[0].get_title()

    figure = _fresh_figure(host)
    host._plot_single_curve_popup(figure, "RHOZ")
    assert _draws(_line_x(figure), loaded)

    figure = l5.Figure()
    host._plot_histogram_popup(figure, "RHOZ")
    assert _mean_label(figure) == f"Mean: {float(np.mean(loaded)):.3f}"
    l5.plt.close(figure)

    _fresh_figure(host)
    host.plot_histogram("RHOZ")
    assert _mean_label(host.fig) == f"Mean: {float(np.mean(loaded)):.3f}"

    figure = l5.Figure()
    host._plot_comparison_popup(figure, "RHOZ")
    assert _draws(_line_x(figure), loaded)
    l5.plt.close(figure)

    _fresh_figure(host)
    host.plot_comparison("RHOZ")
    assert _draws(_line_x(host.fig), loaded)

    _fresh_figure(host)
    host.plot_quality_metrics("RHOZ")
    assert "Not Yet Processed" in " ".join(_texts(host.fig))
    assert f"{100.0:.1f}%" in " ".join(_texts(host.fig))

    _fresh_figure(host)
    host.plot_scatter("RHOZ")
    assert any(np.allclose(points[:, 0], loaded) for points in _scatter_xy(host.fig))
    assert "Loaded copy" in " ".join(_texts(host.fig))

    figure = l5.Figure()
    host._plot_scatter_plot_popup(figure, "RHOZ")
    assert any(np.allclose(points[:, 0], loaded) for points in _scatter_xy(figure))
    l5.plt.close(figure)

    _fresh_figure(host)
    host.plot_3d_visualization("RHOZ")
    assert np.allclose(_offsets3d(host.fig)[0], loaded)

    host = _renamed_host()
    loaded, processed = _shift_processed(host)

    figure = _fresh_figure(host)
    host._plot_uncertainty_popup(figure, "RHOZ")
    assert _draws(_line_x(figure), processed)
    assert _draws(_line_x(figure), loaded)

    figure = _fresh_figure(host)
    host._plot_single_curve_popup(figure, "RHOZ")
    assert _draws(_line_x(figure), processed)
    assert _draws(_line_x(figure), loaded)

    figure = l5.Figure()
    host._plot_histogram_popup(figure, "RHOZ")
    assert _mean_label(figure) == f"Mean: {float(np.mean(processed)):.3f}"
    assert "Original Data" in _texts(figure)
    l5.plt.close(figure)

    _fresh_figure(host)
    host.plot_histogram("RHOZ")
    assert _mean_label(host.fig) == f"Mean: {float(np.mean(processed)):.3f}"
    assert "Original Data" in _texts(host.fig)

    figure = l5.Figure()
    host._plot_comparison_popup(figure, "RHOZ")
    assert _draws(_line_x(figure), processed)
    assert _draws(_line_x(figure), loaded)
    l5.plt.close(figure)

    _fresh_figure(host)
    host.plot_comparison("RHOZ")
    assert _draws(_line_x(host.fig), processed)
    assert _draws(_line_x(host.fig), loaded)

    _fresh_figure(host)
    host.plot_quality_metrics("RHOZ")
    joined = " ".join(_texts(host.fig))
    assert "RHOZ" in joined
    assert "(Processed)" in joined
    assert "17.5%" in joined

    _fresh_figure(host)
    host.plot_scatter("RHOZ")
    assert any(np.allclose(points[:, 0], processed) for points in _scatter_xy(host.fig))
    assert "Processed copy" in " ".join(_texts(host.fig))

    figure = l5.Figure()
    host._plot_scatter_plot_popup(figure, "RHOZ")
    assert any(np.allclose(points[:, 0], processed) for points in _scatter_xy(figure))
    l5.plt.close(figure)

    _fresh_figure(host)
    host.plot_3d_visualization("RHOZ")
    assert np.allclose(_offsets3d(host.fig)[0], processed)
    l5.plt.close("all")


def test_uncertainty_band_comes_from_gap_filling_and_is_absent_without_a_result():
    host = _renamed_host()
    values = host.processed_data["RHOB"].to_numpy(dtype=float)
    host.processing_results["RHOB"] = {
        "final_data": values.copy(),
        "gap_filling": {
            "uncertainty": np.array([0.0, 0.25, 0.0]),
            "confidence": np.array([0.9, 0.8, 0.7]),
        },
    }
    for draw in (host.plot_uncertainty, host._plot_uncertainty_popup):
        figure = _fresh_figure(host)
        if draw is host.plot_uncertainty:
            draw("RHOZ")
        else:
            draw(figure, "RHOZ")
        title = figure.axes[0].get_title()
        assert "(processed)" in title
        assert "(not processed)" not in title
        assert _bands(figure)
        assert _colorbar_axes(figure)
        l5.plt.close(figure)

    host.processing_results = {}
    for _draw in (host.plot_uncertainty, host._plot_uncertainty_popup):
        figure = _fresh_figure(host)
        if _draw is host.plot_uncertainty:
            _draw("RHOZ")
        else:
            _draw(figure, "RHOZ")
        title = figure.axes[0].get_title()
        assert "(not processed)" in title
        assert _bands(figure) == []
        assert _colorbar_axes(figure) == []
        l5.plt.close(figure)


def test_comparison_panels_name_their_status_and_the_values_drawn():
    host = _renamed_host()
    processed = np.array([7.2, 7.4, 7.6])
    host.processed_data["RHOB"] = processed
    host.processing_results["RHOB"] = {"final_data": processed.copy()}
    host.viz_curve_var = l5._Flag("RHOZ")
    host.viz_curve2_var = l5._Flag("GR")
    figure = l5.Figure()
    host._plot_single_curve_comparison_popup(figure)
    assert len(figure.axes[0].get_lines()) == 1
    assert len(figure.axes[1].get_lines()) == 1
    titles = [axis.get_title() for axis in figure.axes]
    assert titles[0] == "RHOZ (Processed)"
    assert titles[1] == "GR (Original)"
    assert figure.axes[0].get_lines()[0].get_label() == "Processed"
    assert figure.axes[1].get_lines()[0].get_label() == "Original"
    processed_box = figure.axes[0].texts[0].get_text()
    original_box = figure.axes[1].texts[0].get_text()
    assert "Min: 7.200" in processed_box
    assert "Max: 7.600" in processed_box
    assert "Mean: 7.400" in processed_box
    assert "Missing %: 0.0" in processed_box
    assert "Min: 45.000" in original_box
    assert "Max: 75.000" in original_box
    assert "Mean: 60.000" in original_box
    assert "Missing %: 0.0" in original_box
    l5.plt.close(figure)


def test_single_curve_value_axis_uses_the_processed_unit():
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
    loaded = host.current_data["DT"].to_numpy(dtype=float).copy()
    assert host.loaded_curve_info["DT"]["unit"] == "US/FT"
    assert host.curve_info["DT"]["unit"] == "US/M"
    figure = l5.Figure()
    host._plot_single_curve_popup(figure, "DT")
    assert "US/M" in figure.axes[0].get_xlabel()
    converted = [line for line in figure.axes[0].get_lines() if "converted from" in line.get_label()]
    assert converted
    assert np.allclose(converted[0].get_xdata(), loaded * 3.28084)
    assert "Original (converted from US/FT)" in converted[0].get_label()
    pd.testing.assert_series_equal(host.current_data["DT"], pd.Series(loaded, name="DT"))
    l5.plt.close(figure)

    host.loaded_curve_info["DT"]["unit"] = "BANANA"
    figure = l5.Figure()
    host._plot_single_curve_popup(figure, "DT")
    labels = [axis.get_xlabel() for axis in figure.axes]
    assert any("US/M" in label for label in labels)
    assert any("BANANA" in label for label in labels)
    assert len(figure.axes) >= 2
    pd.testing.assert_series_equal(host.current_data["DT"], pd.Series(loaded, name="DT"))
    l5.plt.close(figure)


def test_no_number_is_shown_that_was_not_measured():
    source = _APP.read_text(encoding="utf-8")
    tree = ast.parse(source)
    seen = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        pairs = {}
        for key, value in zip(node.keys, node.values):
            if isinstance(key, ast.Constant):
                pairs[key.value] = value
        if "quality" not in pairs:
            continue
        method = pairs.get("method")
        quality = pairs["quality"]
        if isinstance(method, ast.Constant) and method.value in ("scale_aware", "none"):
            assert isinstance(quality, ast.Constant) and quality.value is None
            seen.add(method.value)
    assert seen == {"scale_aware", "none"}

    host = _renamed_host()
    _prepare_report(host)
    figure = l5.Figure()
    host._plot_single_curve_popup(figure, "RHOZ")
    assert not any("Quality Score" in text for text in _texts(figure))
    assert not any(text.startswith("Methods") for text in _texts(figure))
    l5.plt.close(figure)

    host.processing_results = {
        "RHOB": {"final_data": host.processed_data["RHOB"].to_numpy(dtype=float)},
        "GR": {"final_data": host.processed_data["GR"].to_numpy(dtype=float)},
    }
    figure = l5.Figure()
    host._plot_quality_metrics_popup(figure)
    assert any(text == "No quality score is calculated for these curves" for text in _texts(figure))
    assert list(figure.axes[0].patches) == []
    l5.plt.close(figure)

    gr = host.processed_data["GR"].to_numpy(dtype=float)
    sonic = host.processed_data["LFP_DT"].to_numpy(dtype=float)
    host.processing_results = {
        "GR": {"denoising": {"method": "scale_aware", "quality": None}, "final_data": gr},
        "LFP_DT": {"denoising": {"method": "wavelet", "quality": 0.4}, "final_data": sonic},
    }
    report = host.create_comprehensive_report()
    gr_block = report.split("CURVE: GR", 1)[1].split("\nCURVE:", 1)[0]
    assert "Quality Score: not measured" in gr_block
    assert "Quality Score: 0.400" in report.split("CURVE: LFP_DT", 1)[1].split("\nCURVE:", 1)[0]
    assert "Average Denoising Quality: 40.0%" in report
    assert "80.0%" not in report
    assert "50.0%" not in report

    host.processing_results = {
        "GR": {"denoising": {"method": "scale_aware", "quality": None}, "final_data": gr},
    }
    report = host.create_comprehensive_report()
    assert "Average Denoising Quality: not measured" in report
    assert "Avg Denoise Quality: not measured" in report
    _fresh_figure(host)
    host.plot_quality_metrics("GR")
    assert "not measured" in _texts(host.fig)

    messages = []
    status = SimpleNamespace(update_status=messages.append)
    SecureStatusManager.log_denoising_results(status, "GR", {"method": "scale_aware", "quality": None})
    SecureStatusManager.log_denoising_results(status, "DT", {"method": "wavelet", "quality": 0.0})
    assert messages[2] == "  - Quality score: not measured"
    assert messages[5] == "  - Quality score: 0.000"

    host.processing_results = {}
    _fresh_figure(host)
    host.plot_quality_metrics("GR")
    panel_text = _texts(host.fig)
    assert "not available" in panel_text
    assert any("100.0%" in text or "Valid Data" in text for text in panel_text)
    for axis in list(host.fig.axes)[1:]:
        assert list(axis.patches) == []
        assert "0.5" not in " ".join(text.get_text() for text in axis.texts)
    l5.plt.close("all")


def test_scatter_after_resampling_uses_the_processed_copy_for_both_curves():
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
    l5._run(host, rename=False, standardize=False, unit="m")
    _equip(host)
    host.resample_to_standard_spacing("DEPT", 500)
    assert len(host.processed_data) != len(host.current_data)
    host.processing_results["GR"] = {
        "final_data": host.processed_data["GR"].to_numpy(dtype=float),
    }
    assert host.processing_results["resampled_spacing"] == 500
    host.viz_curve2_var = l5._Flag("DT")
    _fresh_figure(host)
    host.plot_scatter("GR")
    points = _scatter_xy(host.fig)
    assert points
    assert len(points[0]) == len(host.processed_data)
    assert len(points[0]) != len(host.current_data)
    assert "Processed copy" in " ".join(_texts(host.fig))
    l5.plt.close(host.fig)


def test_report_high_missing_list_uses_the_loaded_record_after_a_rename():
    frame = l5._fact4_frame()
    frame.loc[0, "NPOR"] = np.nan
    frame.loc[1, "NPOR"] = np.nan
    host = l5._host(frame, l5._fact4_info())
    l5._run(host, rename=True, standardize=False, unit="m")
    _equip(host)
    _prepare_report(host)
    host.ensure_curve_statistics()
    assert host.loaded_curve_info["NPOR"]["statistics"]["missing_percent"] > 30
    assert "NPOR" not in host.curve_info
    report = host.create_comprehensive_report()
    assert "NPOR: 66.7% missing" in report


def _keep_lower_missing(info):
    picks = {}
    for curve_type in info.get("resolution_needed", []):
        candidates = info["duplicates_found"][curve_type]
        picks[curve_type] = min(candidates, key=lambda item: item["missing_pct"])["name"]
    return picks


def _load_host():
    host = l5._host(pd.DataFrame({"PLACE": [1.0]}), {"PLACE": l5._entry("M", "UNKNOWN", "")}, keep=False)
    host.curve_info = {}
    host.loaded_curve_info = {}
    l5b._bind_loaders(host)
    _equip(host)
    host.reset_application_state = lambda prompt_if_unsaved=True: host._clear_per_file_state() or True
    host.show_duplicate_resolution_dialog = _keep_lower_missing
    host.status_label = _Label()
    host.progress_bar = {}
    host.update_data_display = lambda: None
    host.update_curve_options = lambda: None
    host.preview_original_las = lambda: None
    host.update_well_list_display = lambda: None
    host.standardize_on_upload_var = l5._Flag(False)
    host.standardize_porosity_var = l5._Flag(False)
    host.standardize_saturation_var = l5._Flag(False)
    host.standardize_volume_var = l5._Flag(False)
    host.standardize_probability_var = l5._Flag(False)
    host.standardization_reporter.record_operation = lambda **_kwargs: None
    return host


def _assert_stored_matches_live(host) -> None:
    stored = host.well_datasets[host.active_well_id]
    assert list(stored["current_data"].columns) == list(host.current_data.columns)
    assert list(stored["curve_info"]) == list(host.curve_info)
    assert list(stored["loaded_curve_info"]) == list(host.loaded_curve_info)
    if isinstance(host.processed_data, pd.DataFrame):
        assert list(stored["processed_data"].columns) == list(host.processed_data.columns)


def test_load_stores_the_well_after_duplicate_removal_and_percent_conversion(tmp_path):
    duplicate = tmp_path / "duplicate.las"
    l5._write_las(
        duplicate,
        "DUP",
        [("DEPTH", "M", "Depth"), ("GR", "GAPI", "Gamma"), ("SGR", "GAPI", "Spectral gamma")],
        [
            [1000.0, 40.0, 10.0],
            [1100.0, 50.0, -999.25],
            [1200.0, 60.0, -999.25],
            [1300.0, 70.0, -999.25],
        ],
    )
    host = _load_host()
    host.file_path_var = l5._Flag(str(duplicate))
    host.load_file()
    assert host.status_label.text != "Failed to load file", host._log
    assert "SGR" not in host.current_data.columns
    assert "GR" in host.current_data.columns
    _assert_stored_matches_live(host)
    first_id = host.active_well_id
    other = l5._host(l5._fact4_frame(), l5._fact4_info())
    host.well_datasets["OTHER"] = other._dataset_from_current_state("other.las")
    host.set_active_well("OTHER")
    assert "RHOZ" in host.current_data.columns
    host.set_active_well(first_id)
    assert "SGR" not in host.current_data.columns
    assert "GR" in host.current_data.columns

    batch = _load_host()
    batch.load_data(str(duplicate))
    assert "SGR" not in batch.current_data.columns
    _assert_stored_matches_live(batch)
    batch_id = batch.active_well_id
    batch.well_datasets["OTHER"] = other._dataset_from_current_state("other.las")
    batch.set_active_well("OTHER")
    batch.set_active_well(batch_id)
    assert "SGR" not in batch.current_data.columns
    assert list(batch.current_data.columns) == list(batch.well_datasets[batch_id]["current_data"].columns)

    porosity = tmp_path / "porosity.las"
    l5._write_las(
        porosity,
        "POR",
        [("DEPTH", "M", "Depth"), ("NPOR", "%", "Neutron porosity")],
        [[1000.0, 20.0], [1100.0, 30.0], [1200.0, 40.0]],
    )
    percent = _load_host()
    percent.standardize_on_upload_var = l5._Flag(True)
    percent.standardize_porosity_var = l5._Flag(True)
    percent._show_conversion_confirmation_dialog = lambda candidates: [item["name"] for item in candidates]
    percent.file_path_var = l5._Flag(str(porosity))
    percent.load_file()
    assert percent.status_label.text != "Failed to load file", percent._log
    assert np.allclose(percent.current_data["NPOR"].to_numpy(dtype=float), [0.2, 0.3, 0.4])
    stored = percent.well_datasets[percent.active_well_id]
    assert np.allclose(stored["current_data"]["NPOR"].to_numpy(dtype=float), [0.2, 0.3, 0.4])
    assert stored["loaded_curve_info"]["NPOR"]["unit"] == "v/v"
    assert stored["curve_info"]["NPOR"]["unit"] == "v/v"


def test_failed_read_restores_the_previous_well(tmp_path):
    good = tmp_path / "good.las"
    l5._write_las(
        good,
        "GOOD",
        [("DEPTH", "M", "Depth"), ("GR", "GAPI", "Gamma")],
        [[1000.0, 10.0], [2000.0, 20.0], [3000.0, 30.0]],
    )
    host = _load_host()
    host.load_data(str(good))
    kept_id = host.active_well_id
    kept_columns = list(host.current_data.columns)
    kept_frame = host.current_data
    with pytest.raises(Exception):
        host.load_data(str(tmp_path / "missing.las"))
    assert host.active_well_id == kept_id
    assert list(host.current_data.columns) == kept_columns
    assert host.current_data is kept_frame
    assert "GR" in host.current_data.columns


def test_empty_loaded_record_after_a_run_stops_instead_of_converting_again():
    host = l5._host(l5._fact4_frame(), l5._fact4_info())
    l5._run(host, rename=False, standardize=False, unit="ft")
    _equip(host)
    depth_name = "DEPTH"
    feet = host.processed_data[depth_name].to_numpy(dtype=float).copy()
    metres = host.current_data[depth_name].to_numpy(dtype=float)
    assert not np.allclose(feet, metres)
    host.loaded_curve_info = {}
    assert host.curve_info_describes_loaded is False
    host.active_well_id = "WELL"
    host.well_datasets = {"WELL": host._dataset_from_current_state("well.las")}
    host.well_datasets["WELL"]["curve_info_describes_loaded"] = False
    before_info = l5.copy.deepcopy(host.curve_info)
    host.process_data_thread()
    assert any("Processing stopped" in line for line in host._log)
    assert np.allclose(host.processed_data[depth_name].to_numpy(dtype=float), feet)
    assert host.curve_info["DEPTH"]["unit"] == before_info["DEPTH"]["unit"]
    other = l5._host(l5._fact4_frame(), l5._fact4_info())
    host.well_datasets["OTHER"] = other._dataset_from_current_state("other.las")
    host.status_label = _Label()
    host.update_well_list_display = lambda: None
    host.set_active_well("OTHER")
    assert host.curve_info_describes_loaded is True
    host.set_active_well("WELL")
    assert host.curve_info_describes_loaded is False


def test_export_keeps_the_file_curve_description(tmp_path):
    path = tmp_path / "gamma.las"
    l5._write_las(
        path,
        "GAMMA",
        [("DEPTH", "M", "Depth"), ("GR", "API", "Gamma B")],
        [[1000.0, 40.0], [1100.0, 50.0], [1200.0, 60.0]],
    )
    host = _load_host()
    host.load_data(str(path))
    text = host._generate_las_text_from_dataframe(host.current_data, host.curve_info, "-999.25")
    assert "GR.API  : Gamma B" in text


def test_three_d_depth_label_says_feet_after_a_feet_run():
    host = l5._plot_host()
    _equip(host)
    figure = l5.Figure()
    axes = host._render_log_3d(figure, "RHOZ", "GR", "")
    assert axes.get_zlabel() == "Depth (ft)"
    colorbar = [axis for axis in figure.axes if axis.get_label() == "<colorbar>"]
    assert colorbar
    assert colorbar[0].get_ylabel() == "Depth (ft)"
    l5.plt.close(figure)
