"""The unprocessed-curves view and the quality overview report two numbers the data did not measure.

The monolith is not imported. plot_curve_quality_overview is compiled out of it
the same way tests/legacy/test_old_app_l5c.py compiles its views.
plot_unprocessed_curves is already on the L5c host. The LAS writer, the run
and the load host come from the L5 modules. Synthetic wells only.

Structure:
- _load_overview compiles plot_curve_quality_overview and binds it.
- _open_host is the L5c load host with that view bound.
- _missing_from_column is the percent calculated from the loaded column.
- _shown_missing reads the percent a view drew: the '% missing' text, a bar
  height on the missing-data axis, or that axis's point position.
- _quality_numbers_shown reads a per-curve quality number a view drew.
- The tests are the gap, the unmeasured quality score, and the missing-data
  row names.
"""

from __future__ import annotations

import ast
import math
import re
from pathlib import Path
from types import MethodType

import numpy as np
import pytest
from matplotlib.patches import Rectangle

from tests.legacy import test_old_app_l5 as l5
from tests.legacy import test_old_app_l5c as l5c

_APP = Path(__file__).resolve().parents[2] / "advanced_preprocessing_system10.py"

_OVERVIEW = ("plot_curve_quality_overview",)

# Six nulls in ten samples. The unprocessed view annotates only above 50%.
_GAP_CURVE = "GR"
_GAP_ROWS = 10
_GAP_NULLS = 6

_MISSING_TEXT = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*%\s*missing")


def _load_overview() -> dict:
    """Compile plot_curve_quality_overview the same way the L5 modules compile a view."""
    tree = ast.parse(_APP.read_text(encoding="utf-8"))
    found: dict[str, ast.AST] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name not in found:
            found[node.name] = node
    missing = [name for name in _OVERVIEW if name not in found]
    if missing:
        raise AssertionError(f"not found in {_APP.name}: {missing}")
    module = ast.Module(body=[found[name] for name in _OVERVIEW], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "np": np,
        "messagebox": l5._Messagebox(),
        "LABEL_NUMBER_OF_CURVES": "Number of Curves",
    }
    exec(compile(module, str(_APP), "exec"), namespace)
    return namespace


_OVERVIEW_NS = _load_overview()


def _open_host():
    """The L5c load host, plus the quality overview compiled above."""
    host = l5c._load_host()
    for name in _OVERVIEW:
        setattr(host, name, MethodType(_OVERVIEW_NS[name], host))
    return host


def _require_loaded(host, path: Path) -> None:
    """The file is on screen. A miss here is a broken setup, not the view bug."""
    if getattr(host.status_label, "text", "") == "Failed to load file":
        tail = " | ".join(str(line) for line in host._log[-8:])
        pytest.fail(f"{path.name} did not load: {tail}")
    frame = host.current_data
    if not isinstance(frame, l5.pd.DataFrame) or frame.empty:
        pytest.fail(f"{path.name} did not load a table")


def _gap_rows() -> list[list[float]]:
    rows = []
    for index in range(_GAP_ROWS):
        gamma = -999.25 if index < _GAP_NULLS else 40.0 + index
        rows.append([1000.0 + index, gamma])
    return rows


def _write_gap(path: Path) -> None:
    l5._write_las(
        path,
        "GAP",
        [("DEPTH", "M", "Depth"), (_GAP_CURVE, "GAPI", "Gamma")],
        _gap_rows(),
    )


def _write_complete(path: Path) -> None:
    l5._write_las(
        path,
        "FULL",
        [("DEPTH", "M", "Depth"), ("GR", "GAPI", "Gamma")],
        [[1000.0, 40.0], [1001.0, 50.0], [1002.0, 60.0], [1003.0, 70.0]],
    )


def _missing_from_column(column) -> float:
    """Same percent analyze_curves and ensure_curve_statistics calculate."""
    n_rows = len(column)
    missing = column.isna().sum()
    return (missing / n_rows) * 100 if n_rows else 0.0


def _require_gap(host) -> float:
    """The loaded column has the gap this file wrote. Returns that percent."""
    frame = host.current_data
    if not isinstance(frame, l5.pd.DataFrame) or _GAP_CURVE not in frame.columns:
        pytest.fail(f"{_GAP_CURVE} is not in the loaded well")
    column = frame[_GAP_CURVE]
    missing = int(column.isna().sum())
    if missing != _GAP_NULLS or len(column) != _GAP_ROWS:
        pytest.fail(f"gap in {_GAP_CURVE} is {missing} nulls in {len(column)} rows, not {_GAP_NULLS} in {_GAP_ROWS}")
    return float(_missing_from_column(column))


def _loader_quality(host) -> list[tuple[str, float]]:
    """Quality values the loader wrote. The views read this same record."""
    record = host._curve_record_for(host.current_data)
    if not isinstance(record, dict) or not record:
        pytest.fail("the loaded curve record is empty")
    found = []
    for name, entry in record.items():
        if not isinstance(entry, dict):
            continue
        quality = entry.get("quality")
        if isinstance(quality, bool) or not isinstance(quality, (int, float)):
            continue
        number = float(quality)
        if math.isclose(number, 0.8) or math.isclose(number, 0.5):
            found.append((str(name), number))
    if not found:
        pytest.fail("the loader did not write a quality value into the curve record")
    return found


def _draw(host, view: str, title_part: str):
    """Call one view. A view that does not draw is a harness failure."""
    l5c._fresh_figure(host)
    getattr(host, view)()
    figure = host.fig
    texts = " ".join(l5c._texts(figure)) if figure is not None else ""
    if title_part not in texts:
        tail = " | ".join(str(line) for line in host._log[-6:])
        raise RuntimeError(f"{view} did not draw {title_part!r}. texts={texts!r} log={tail}")
    return figure


def _shown_missing(figure, curve_index: int) -> float:
    """Missing percent one view drew for one curve.

    The unprocessed view writes it as text ('60.0% missing') when the percent
    is over 50. The overview puts it on the axis labelled 'Missing Data (%)':
    a bar's height, or the point's x position when that axis has no bars.
    Neither means the view used 0, the default at the two reads.
    """
    written = []
    for text in l5c._texts(figure):
        match = _MISSING_TEXT.search(text)
        if match:
            written.append(float(match.group(1)))
    if len(written) == 1:
        return written[0]
    if curve_index < len(written):
        return written[curve_index]

    for axis in figure.axes:
        if "missing" not in axis.get_xlabel().lower():
            continue
        bars = [patch for patch in axis.patches if isinstance(patch, Rectangle)]
        if bars:
            bar = min(
                bars,
                key=lambda patch: abs((patch.get_x() + patch.get_width() / 2.0) - curve_index),
            )
            return float(bar.get_height())
        for collection in axis.collections:
            offsets = np.asarray(collection.get_offsets(), dtype=float)
            if offsets.ndim != 2 or len(offsets) == 0:
                continue
            row = min(range(len(offsets)), key=lambda index: abs(float(offsets[index, 1]) - curve_index))
            return float(offsets[row, 0])
    return 0.0


def _bare_number(text: str) -> float | None:
    token = text.strip()
    if not token or "%" in token or any(character.isalpha() for character in token):
        return None
    try:
        return float(token)
    except ValueError:
        return None


def _quality_numbers_shown(figure, qualities: list[float]) -> list[str]:
    """Texts and quality-axis bar labels that repeat a curve's numeric quality."""
    shown = []
    for text in l5c._texts(figure):
        number = _bare_number(text)
        if number is None:
            continue
        if any(math.isclose(number, quality, abs_tol=1e-6) for quality in qualities):
            shown.append(text.strip())
    for axis in figure.axes:
        label = f"{axis.get_title()} {axis.get_ylabel()}".lower()
        if "quality" not in label:
            continue
        for patch in axis.patches:
            if not isinstance(patch, Rectangle):
                continue
            height = float(patch.get_height())
            if any(math.isclose(height, quality, abs_tol=1e-6) for quality in qualities):
                shown.append(f"{height}")
    return shown


def _close(host) -> None:
    if getattr(host, "fig", None) is not None:
        l5.plt.close(host.fig)
    l5.plt.close("all")


def test_views_show_the_loaded_columns_missing_percent(tmp_path):
    """A gap of known size is on the loaded column. Both views must show that percent, not 0."""
    path = tmp_path / "gap.las"
    _write_gap(path)
    host = _open_host()
    try:
        host.file_path_var.set(str(path))
        host.load_file()
        _require_loaded(host, path)
        expected = _require_gap(host)
        curve_index = list(host.current_data.columns).index(_GAP_CURVE)
        unprocessed = _draw(host, "plot_unprocessed_curves", "Unprocessed Curves")
        unprocessed_shown = _shown_missing(unprocessed, curve_index)
        overview = _draw(host, "plot_curve_quality_overview", "Missing Data")
        overview_shown = _shown_missing(overview, curve_index)
        mismatches = []
        if not math.isclose(unprocessed_shown, expected, abs_tol=0.05):
            mismatches.append(f"plot_unprocessed_curves showed {unprocessed_shown}")
        if not math.isclose(overview_shown, expected, abs_tol=0.05):
            mismatches.append(f"plot_curve_quality_overview showed {overview_shown}")
        assert not mismatches, f"{_GAP_CURVE} is {expected}% missing in the loaded column; " + "; ".join(mismatches)
    finally:
        _close(host)


def test_views_show_no_unmeasured_quality_score(tmp_path):
    """The loader's quality value is in the record. Neither view may show it, before a run or after one."""
    path = tmp_path / "complete.las"
    _write_complete(path)
    host = _open_host()
    try:
        host.file_path_var.set(str(path))
        host.load_file()
        _require_loaded(host, path)
        loaded = _loader_quality(host)
        qualities = [value for _name, value in loaded]

        def shown(when: str) -> list[str]:
            found = []
            unprocessed = _draw(host, "plot_unprocessed_curves", "Unprocessed Curves")
            unprocessed_shown = _quality_numbers_shown(unprocessed, qualities)
            if unprocessed_shown:
                found.append(f"plot_unprocessed_curves {when}: {unprocessed_shown}")
            overview = _draw(host, "plot_curve_quality_overview", "Data Quality")
            overview_shown = _quality_numbers_shown(overview, qualities)
            if overview_shown:
                found.append(f"plot_curve_quality_overview {when}: {overview_shown}")
            return found

        problems = shown("before a run")
        l5._run(host, rename=False, standardize=False, unit="m")
        curve_results = [
            key for key, value in host.processing_results.items() if isinstance(value, dict)
        ]
        if curve_results:
            pytest.fail(f"l5._run wrote processing_results for {curve_results}")
        problems.extend(shown("after a run"))
        assert not problems, "a per-curve quality number was shown; " + "; ".join(problems)
    finally:
        _close(host)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Missing Data by Curve labels its rows 0, 1, 2 with the y label Curve Index (13973–13978)",
)
def test_missing_data_panel_names_each_plotted_curve(tmp_path):
    """Each point on Missing Data by Curve sits on a row labelled with that curve.

    The panel is the axis whose x label is Missing Data (%). Its scatter's y
    offsets are the row positions. The y tick at each of those rows must be
    the curve at that position in the loaded columns. The points stay on
    those rows, which the missing-percent test reads.
    """
    path = tmp_path / "named.las"
    _write_gap(path)
    host = _open_host()
    try:
        host.file_path_var.set(str(path))
        host.load_file()
        _require_loaded(host, path)
        figure = _draw(host, "plot_curve_quality_overview", "Missing Data")
        panel = next((axis for axis in figure.axes if axis.get_xlabel() == "Missing Data (%)"), None)
        if panel is None:
            pytest.fail('no axis whose x label is "Missing Data (%)"')
        offsets = None
        for collection in panel.collections:
            raw = np.asarray(collection.get_offsets(), dtype=float)
            if raw.ndim == 2 and len(raw):
                offsets = raw
                break
        if offsets is None:
            pytest.fail('the "Missing Data (%)" axis has no scatter')
        tick_labels = {
            float(tick): text.get_text()
            for tick, text in zip(panel.get_yticks(), panel.get_yticklabels())
        }
        columns = list(host.current_data.columns)
        for point in offsets:
            row = float(point[1])
            position = int(round(row))
            assert 0 <= position < len(columns)
            assert tick_labels.get(row) == columns[position]
    finally:
        _close(host)
