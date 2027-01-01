"""Legend toggle, 3D colour bar, and depth-unit spacing of the old app.

The monolith is not imported. The helpers are compiled out of it with ast,
the same way tests/legacy/test_old_app_export.py loads the writer.
Synthetic wells only.
"""

from __future__ import annotations

import ast
import os
from decimal import Decimal
from pathlib import Path
from types import MethodType, SimpleNamespace

import lasio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backend_bases import MouseEvent
from matplotlib.figure import Figure

_APP = Path(__file__).resolve().parents[2] / "advanced_preprocessing_system10.py"

_NAMES = (
    "_comparison_legend_key",
    "_legend_artist_hit",
    "_comparison_legend_hit",
    "_toggle_comparison_legend_entry",
    "_connect_comparison_legend_toggle",
    "draw_log_3d",
    "_depth_spacing_presets",
    "_spacing_preset_text",
    "_spacing_unit_caption",
    "_exact_depth_spacing",
    "_convert_depth_spacing",
    "_depth_length_kind",
    "_parse_las_header_line",
    "_read_source_las_header",
    "_current_depth_unit",
    "_depth_column_name",
    "_chosen_depth_output_unit",
    "_apply_chosen_depth_unit",
    "_depth_spacing_in_depth_unit",
    "_apply_depth_spacing_unit_labels",
    "median_depth_step",
    "readings_have_a_gap",
    "gap_length_between_readings",
    "gap_within_maximum",
    "resample_to_standard_spacing",
    "_generate_las_text_from_dataframe",
)


def _namespace() -> dict:
    tree = ast.parse(_APP.read_text(encoding="utf-8"))
    found: dict[str, ast.AST] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name not in found:
            found[node.name] = node
    missing = [name for name in _NAMES if name not in found]
    if missing:
        raise AssertionError(f"not found in the old app: {missing}")
    module = ast.Module(body=[found[name] for name in _NAMES], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "np": np,
        "pd": pd,
        "os": os,
        "lasio": lasio,
        "_GAP_LENGTH_ROUNDING": 0.000001,
    }
    exec(compile(module, str(_APP), "exec"), namespace)
    return namespace


_NS = _namespace()


class _Get:
    def __init__(self, value):
        self._value = value

    def get(self):
        return self._value

    def set(self, value):
        self._value = value


class _Button:
    def __init__(self):
        self.configured = {}

    def configure(self, **kwargs):
        self.configured.update(kwargs)


class _Caption:
    def __init__(self):
        self.text = ""

    def configure(self, **kwargs):
        self.text = kwargs.get("text", self.text)


def _bind(host: SimpleNamespace, *names: str) -> None:
    for name in names:
        setattr(host, name, MethodType(_NS[name], host))


def _press(fig, x, y):
    event = MouseEvent("button_press_event", fig.canvas, x, y)
    fig.canvas.callbacks.process("button_press_event", event)


def _handlers(fig) -> dict:
    registry = fig.canvas.callbacks.callbacks
    return dict(registry.get("button_press_event", {}))


def _comparison_figure():
    fig, ax = plt.subplots()
    original, = ax.plot([0, 1, 2], [1, 2, 3], label="Original")
    processed, = ax.plot([0, 1, 2], [3, 2, 1], label="Processed")
    changes = ax.scatter([1], [2], label="Significant Changes")
    fig._comparison_plot_objects = {
        "original": original,
        "processed": processed,
        "changes": changes,
    }
    fig._comparison_legend = ax.legend(loc="upper right")
    fig._comparison_ax = ax
    return fig


def _entry_point(fig, label: str):
    fig.canvas.draw()
    for text in fig._comparison_legend.get_texts():
        if text.get_text() == label:
            extent = text.get_window_extent(fig.canvas.get_renderer())
            return (extent.x0 + extent.x1) / 2, (extent.y0 + extent.y1) / 2
    raise AssertionError(f"{label} is not in the legend")


def test_legend_click_toggles_only_the_hit_entry():
    fig = _comparison_figure()
    _NS["_connect_comparison_legend_toggle"](fig)
    fig.canvas.draw()
    objects = fig._comparison_plot_objects
    x, y = _entry_point(fig, "Processed")
    _press(fig, x, y)
    assert objects["processed"].get_visible() is False
    assert objects["original"].get_visible() is True
    assert objects["changes"].get_visible() is True
    _press(fig, x, y)
    assert objects["processed"].get_visible() is True
    assert objects["original"].get_visible() is True
    _press(fig, 1, 1)
    assert objects["processed"].get_visible() is True
    assert objects["original"].get_visible() is True
    assert objects["changes"].get_visible() is True
    plt.close(fig)


def test_legend_is_connected_once_after_two_drawings():
    fig = _comparison_figure()
    before = set(_handlers(fig))
    _NS["_connect_comparison_legend_toggle"](fig)
    first = fig._comparison_legend_cid
    _NS["_connect_comparison_legend_toggle"](fig)
    second = fig._comparison_legend_cid
    after = set(_handlers(fig))
    assert first not in after
    assert after - before == {second}
    plt.close(fig)


def test_3d_uses_primary_secondary_depth_and_a_labelled_colour_bar():
    depth = np.array([10.0, 20.0, 30.0])
    primary = np.array([1.0, 2.0, 3.0])
    secondary = np.array([4.0, 5.0, 6.0])
    third = np.array([70.0, 80.0, 90.0])

    with_third = Figure()
    axes = _NS["draw_log_3d"](
        with_third, primary, secondary, depth,
        "DT", "US/F", "DTSM", "US/F", "F",
        color=third, color_name="GR", color_unit="GAPI",
    )
    assert axes.get_xlabel() == "DT (US/F)"
    assert axes.get_ylabel() == "DTSM (US/F)"
    assert axes.get_zlabel() == "Depth (F)"
    assert axes.zaxis_inverted()
    painted = np.asarray(axes.collections[0].get_array(), dtype=float)
    assert np.allclose(painted, third)
    assert with_third.axes[-1].get_ylabel() == "GR (GAPI)"

    depth_only = Figure()
    axes = _NS["draw_log_3d"](
        depth_only, primary, secondary, depth,
        "DT", "US/F", "DTSM", "US/F", "M",
    )
    painted = np.asarray(axes.collections[0].get_array(), dtype=float)
    assert np.allclose(painted, depth)
    assert depth_only.axes[-1].get_ylabel() == "Depth (M)"
    assert axes.zaxis_inverted()


def test_inch_presets_and_caption():
    assert _NS["_depth_spacing_presets"]("in") == (1.2, 3.0, 6.0, 12.0)
    assert _NS["_depth_spacing_presets"]("m") == (0.1, 0.25, 0.5, 1.0)
    assert _NS["_depth_spacing_presets"]("ft") == (0.1, 0.25, 0.5, 1.0)
    assert [_NS["_spacing_preset_text"](value, "in") for value in (1.2, 3.0, 6.0, 12.0)] == [
        "1.2 in", "3 in", "6 in", "12 in",
    ]
    host = SimpleNamespace(
        _depth_spacing_preset_buttons=[(_Button(), 0.1), (_Button(), 0.25), (_Button(), 0.5), (_Button(), 1.0)],
        _depth_spacing_unit_caption=_Caption(),
        spacing_unit_var=_Get("m"),
        _spacing_unit_setting_default=False,
    )
    _bind(host, "_apply_depth_spacing_unit_labels")
    host._apply_depth_spacing_unit_labels("in")
    texts = [pair[0].configured["text"] for pair in host._depth_spacing_preset_buttons]
    values = [pair[0].configured["value"] for pair in host._depth_spacing_preset_buttons]
    assert texts == ["1.2 in", "3 in", "6 in", "12 in"]
    assert values == [1.2, 3.0, 6.0, 12.0]
    assert host._depth_spacing_unit_caption.text.startswith("inches ")
    host._apply_depth_spacing_unit_labels("ft")
    assert host._depth_spacing_unit_caption.text.startswith("feet ")
    assert [pair[0].configured["text"] for pair in host._depth_spacing_preset_buttons] == [
        "0.1 ft", "0.25 ft", "0.5 ft", "1.0 ft",
    ]


def _source(directory: Path, name: str, unit: str, step: str, depths: list[float]) -> Path:
    rows = "\n".join(f"{depth} 1.0" for depth in depths)
    text = (
        "~Version\n"
        "VERS. 2.0 : CWLS\n"
        "WRAP. NO : one line\n"
        "~Well\n"
        f"STRT.{unit} {depths[0]} : START\n"
        f"STOP.{unit} {depths[-1]} : STOP\n"
        f"STEP.{unit} {step} : STEP\n"
        "NULL. -999.25 : NULL\n"
        "COMP. ACME : COMPANY\n"
        f"WELL. {name} : WELL\n"
        "~Curve\n"
        f"DEPT.{unit} : Depth\n"
        "GR.GAPI : Gamma Ray\n"
        "~A\n"
        f"{rows}\n"
    )
    path = directory / f"{name}.las"
    path.write_text(text, encoding="utf-8", newline="\n")
    return path


def _export(frame, info, source: Path, depth_choice: str, spacing: float, spacing_unit: str, resample: bool):
    logs: list[str] = []
    host = SimpleNamespace(
        processed_data=frame.copy(),
        current_data=frame.copy(),
        curve_info={key: dict(value) for key, value in info.items()},
        depth_output_unit_var=_Get(depth_choice),
        depth_spacing_var=_Get(spacing),
        _depth_spacing_unit=spacing_unit,
        processing_results={},
        log_processing=logs.append,
        file_path_var=_Get(str(source)),
    )
    _bind(
        host,
        "_current_depth_unit",
        "_depth_column_name",
        "_chosen_depth_output_unit",
        "_apply_chosen_depth_unit",
        "_depth_spacing_in_depth_unit",
        "resample_to_standard_spacing",
    )
    before = source.read_bytes()
    host._apply_chosen_depth_unit()
    if resample:
        converted, _spacing_unit, _depth_unit = host._depth_spacing_in_depth_unit()
        host.resample_to_standard_spacing("DEPT", converted)
    writer = _NS["_generate_las_text_from_dataframe"]
    text = writer(
        host,
        host.processed_data,
        host.curve_info,
        "-999.25",
        source_path=str(source),
        resampled_spacing=host.processing_results.get("resampled_spacing"),
    )
    assert source.read_bytes() == before
    return text, host, logs


def _read(text: str, directory: Path, name: str):
    path = directory / name
    path.write_text(text, encoding="utf-8", newline="\n")
    return lasio.read(str(path))


def _without_stamp(text: str) -> str:
    return "\n".join(
        line for line in text.splitlines() if "Exported by POLISH" not in line
    )


def test_metres_well_resampled_to_half_foot(tmp_path: Path):
    depths = [0.0, 0.3048, 0.6096]
    frame = pd.DataFrame({"DEPT": depths, "GR": [0.0, 10.0, 20.0]})
    info = {
        "DEPT": {"unit": "M", "description": "Depth"},
        "GR": {"unit": "GAPI", "description": "Gamma Ray"},
    }
    source = _source(tmp_path, "METRE", "M", "0.3048", depths)
    text, host, _logs = _export(frame, info, source, "ft", 0.5, "ft", True)
    loaded = _read(text, tmp_path, "out_ft.las")
    exported = np.asarray(loaded["DEPT"], dtype=float)
    assert np.allclose(exported, [0.0, 0.5, 1.0, 1.5, 2.0])
    assert np.allclose(np.asarray(loaded["GR"], dtype=float), [0.0, 5.0, 10.0, 15.0, 20.0])
    assert loaded.curves["DEPT"].unit == "F"
    assert loaded.well.STRT.unit == "F"
    assert loaded.well.STOP.unit == "F"
    assert loaded.well.STEP.unit == "F"
    assert float(loaded.well.STEP.value) == 0.5
    assert float(loaded.well.STRT.value) == float(exported[0])
    assert float(loaded.well.STOP.value) == float(exported[-1])
    assert host.curve_info["DEPT"]["unit"] == "F"


def test_feet_well_resampled_to_metres(tmp_path: Path):
    depths = [0.0, 1.0, 2.0]
    frame = pd.DataFrame({"DEPT": depths, "GR": [0.0, 10.0, 20.0]})
    info = {
        "DEPT": {"unit": "F", "description": "Depth"},
        "GR": {"unit": "GAPI", "description": "Gamma Ray"},
    }
    source = _source(tmp_path, "FEET", "F", "1", depths)
    text, _host, _logs = _export(frame, info, source, "m", 0.1524, "m", True)
    loaded = _read(text, tmp_path, "out_m.las")
    exported = np.asarray(loaded["DEPT"], dtype=float)
    assert np.allclose(exported, [0.0, 0.1524, 0.3048, 0.4572, 0.6096])
    assert np.allclose(np.asarray(loaded["GR"], dtype=float), [0.0, 5.0, 10.0, 15.0, 20.0])
    assert loaded.curves["DEPT"].unit == "M"
    assert loaded.well.STEP.unit == "M"
    assert float(loaded.well.STEP.value) == 0.1524
    assert float(loaded.well.STRT.value) == float(exported[0])
    assert float(loaded.well.STOP.value) == float(exported[-1])


def test_own_unit_leaves_the_export_unchanged(tmp_path: Path):
    depths = [10.0, 10.5, 11.0]
    frame = pd.DataFrame({"DEPT": depths, "GR": [1.0, 2.0, 3.0]})
    info = {
        "DEPT": {"unit": "M", "description": "Depth"},
        "GR": {"unit": "GAPI", "description": "Gamma Ray"},
    }
    source = _source(tmp_path, "OWN", "M", "0.5", depths)
    text, host, _logs = _export(frame, info, source, "m", 0.5, "m", False)
    direct = _NS["_generate_las_text_from_dataframe"](
        host, frame, info, "-999.25", source_path=str(source),
    )
    assert _without_stamp(text) == _without_stamp(direct)
    assert np.allclose(host.processed_data["DEPT"], depths)
    assert host.curve_info["DEPT"]["unit"] == "M"


def test_six_inches_matches_half_a_foot_and_metres_stay_exact(tmp_path: Path):
    feet = [0.0, 1.0, 2.0]
    feet_frame = pd.DataFrame({"DEPT": feet, "GR": [0.0, 10.0, 20.0]})
    info_ft = {
        "DEPT": {"unit": "F", "description": "Depth"},
        "GR": {"unit": "GAPI", "description": "Gamma Ray"},
    }
    source_ft = _source(tmp_path, "INCHFT", "F", "1", feet)
    half_foot, _host, _logs = _export(feet_frame, info_ft, source_ft, "ft", 0.5, "ft", True)
    six_inch, _host, _logs = _export(feet_frame, info_ft, source_ft, "ft", 6, "in", True)
    assert _without_stamp(half_foot) == _without_stamp(six_inch)
    loaded = _read(six_inch, tmp_path, "six_inch.las")
    assert loaded.well.STEP.unit == "F"
    assert float(loaded.well.STEP.value) == 0.5

    metres = [0.0, 0.3048, 0.6096]
    metre_frame = pd.DataFrame({"DEPT": metres, "GR": [0.0, 10.0, 20.0]})
    info_m = {
        "DEPT": {"unit": "M", "description": "Depth"},
        "GR": {"unit": "GAPI", "description": "Gamma Ray"},
    }
    source_m = _source(tmp_path, "INCHM", "M", "0.3048", metres)
    text, _host, _logs = _export(metre_frame, info_m, source_m, "m", 6, "in", True)
    loaded = _read(text, tmp_path, "six_inch_m.las")
    assert loaded.well.STEP.unit == "M"
    assert float(loaded.well.STEP.value) == 0.1524
    assert loaded.curves["DEPT"].unit == "M"


def test_two_inches_on_a_feet_well_rounds_the_step_to_six_decimals(tmp_path: Path):
    depths = [0.0, 1.0, 2.0]
    frame = pd.DataFrame({"DEPT": depths, "GR": [0.0, 10.0, 20.0]})
    info = {
        "DEPT": {"unit": "F", "description": "Depth"},
        "GR": {"unit": "GAPI", "description": "Gamma Ray"},
    }
    source = _source(tmp_path, "TWOIN", "F", "1", depths)
    text, _host, logs = _export(frame, info, source, "ft", 2, "in", True)
    assert any("6 decimal" in line for line in logs)
    loaded = _read(text, tmp_path, "two_inch.las")
    assert loaded.well.STEP.unit == "F"
    step = float(loaded.well.STEP.value)
    assert step == 0.166667
    exported = np.asarray(loaded["DEPT"], dtype=float)
    gaps = np.diff(exported)
    assert np.allclose(gaps, step, atol=1e-6)
    assert float(loaded.well.STRT.value) == float(exported[0])
    assert float(loaded.well.STOP.value) == float(exported[-1])
    assert Decimal("2") * Decimal("0.0254") / Decimal("0.3048") == _NS["_exact_depth_spacing"](2, "in", "ft")
