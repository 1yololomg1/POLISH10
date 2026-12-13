"""Embedded quality metrics drops its figure, and a renamed curve is drawn as unprocessed.

The Update Visualization button calls update_visualization_enhanced. With the
popup flag off, quality_metrics and uncertainty go to update_visualization.
The monolith is not imported. Those two, plus the prerequisite check, the
unprocessed dispatch, cleanup, and the two plot functions, are compiled into
one namespace the way tests/legacy/test_old_app_l7_views.py compiles the
overview. Synthetic wells only.

Structure:
- _load compiles the seven functions and the embedding stand-ins.
- _bind puts them on an L5 host, with a viz_content and a figure factory
  that returns the figure update_visualization checks.
- _title is the figure suptitle, or the first data-axis title.
- The two tests are the button path for quality metrics and for a renamed curve.
"""

from __future__ import annotations

import ast
import gc
import time
import warnings
from pathlib import Path
from types import MethodType

import pytest

from tests.legacy import test_old_app_l5 as l5
from tests.legacy import test_old_app_l5c as l5c

_APP = Path(__file__).resolve().parents[2] / "advanced_preprocessing_system10.py"

_DISPATCH = (
    "update_visualization_enhanced",
    "update_visualization",
    "_validate_visualization_prerequisites",
    "_visualize_unprocessed_data",
    "cleanup_visualization",
    "plot_uncertainty",
    "plot_quality_metrics",
)

# update_visualization builds this map before it calls one entry.
_PLOT_MAP = (
    "plot_single_curve",
    "plot_single_curve_comparison",
    "plot_comparison",
    "plot_uncertainty",
    "plot_quality_metrics",
    "plot_correlation_matrix",
    "plot_scatter",
    "plot_3d_visualization",
    "plot_multi_curve",
    "plot_log_display",
    "plot_unprocessed_curves",
    "plot_curve_quality_overview",
    "plot_histogram",
)

_DRAWN = ("plot_uncertainty", "plot_quality_metrics")


class _Messagebox:
    """Records every showerror and showwarning. The L5 stand-in records nothing."""

    def __init__(self):
        self.errors: list = []
        self.warnings: list = []

    def showerror(self, *args, **kwargs):
        self.errors.append((args, kwargs))

    def showwarning(self, *args, **kwargs):
        self.warnings.append((args, kwargs))

    def showinfo(self, *_args, **_kwargs):
        return None


class _Widget:
    """Tk widget stand-in. The embedding step packs it; cleanup may destroy it."""

    def destroy(self):
        return None

    def winfo_exists(self):
        return True

    def pack(self, **_kwargs):
        return None


class _Canvas:
    """FigureCanvasTkAgg stand-in. Records the figure it was given."""

    def __init__(self, figure, master=None):
        self.figure = figure
        self.master = master
        self._widget = _Widget()
        _CANVAS_FIGURES.append(figure)

    def draw(self):
        return None

    def mpl_connect(self, *_args, **_kwargs):
        return None

    def get_tk_widget(self):
        return self._widget


class _Toolbar:
    """NavigationToolbar2Tk stand-in. Records the figure on the canvas it was given."""

    def __init__(self, canvas, master=None):
        self.canvas = canvas
        self.master = master
        self.figure = getattr(canvas, "figure", None)

    def update(self):
        return None

    def pack(self, **_kwargs):
        return None


class _VizContent:
    """Embedded plot parent. Truthy, and winfo_children is the call cleanup makes."""

    def __init__(self):
        self._children: list = []

    def winfo_children(self):
        return list(self._children)

    def __bool__(self):
        return True


_BOX = _Messagebox()
_CANVAS_FIGURES: list = []


def _load() -> dict:
    """Compile the button path into one namespace, with the embedding stand-ins."""
    tree = ast.parse(_APP.read_text(encoding="utf-8"))
    found: dict[str, ast.AST] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name not in found:
            found[node.name] = node
    missing = [name for name in _DISPATCH if name not in found]
    if missing:
        raise AssertionError(f"not found in {_APP.name}: {missing}")
    module = ast.Module(body=[found[name] for name in _DISPATCH], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "np": l5.np,
        "plt": l5.plt,
        "time": time,
        "warnings": warnings,
        "gc": gc,
        "messagebox": _BOX,
        "FigureCanvasTkAgg": _Canvas,
        "NavigationToolbar2Tk": _Toolbar,
        "BETA_SYSTEM_AVAILABLE": False,
        "ERROR_TITLE_VISUALIZATION": "Visualization Error",
        "LABEL_MISSING_DATA": "Missing Data",
    }
    exec(compile(module, str(_APP), "exec"), namespace)
    return namespace


_NS = _load()


def _refuse(name: str):
    """A plot-map entry this test does not draw. Calling it fails the test."""

    def _called(*_args, **_kwargs):
        raise AssertionError(f"{name} was called")

    return _called


def _returning_figure(host):
    """Return the figure. update_visualization checks the return; the L5 stand-in does not."""

    def _ensure():
        if host.fig is None:
            host.fig = l5.Figure(figsize=(12, 8))
        return host.fig

    return _ensure


def _bind(host) -> None:
    """The compiled button path, a viz_content, and a failing stand-in for every other plot."""
    l5c._equip(host)
    for name in _DISPATCH:
        setattr(host, name, MethodType(_NS[name], host))
    for name in _PLOT_MAP:
        if name not in _DRAWN:
            setattr(host, name, _refuse(name))
    host.viz_content = _VizContent()
    host._get_memory_usage = lambda: 0.0
    host.ensure_figure_exists = _returning_figure(host)
    host.canvas = None
    host.plot_in_new_window_var = l5._Flag(False)


def _choose(host, viz_type: str, curve: str) -> None:
    """Embedded mode, one view, one picked name. Recorders start empty."""
    host.viz_type_var = l5._Flag(viz_type)
    host.viz_curve_var = l5._Flag(curve)
    _BOX.errors.clear()
    _BOX.warnings.clear()
    _CANVAS_FIGURES.clear()


def _title(figure) -> str:
    """Figure suptitle, otherwise the first data-axis title."""
    if figure is None:
        return ""
    suptitle = getattr(figure, "_suptitle", None)
    if suptitle is not None and suptitle.get_text():
        return suptitle.get_text()
    for axis in figure.axes:
        if axis.get_label() == "<colorbar>":
            continue
        if axis.get_title():
            return axis.get_title()
    return ""


def _close(host) -> None:
    if getattr(host, "fig", None) is not None:
        l5.plt.close(host.fig)
    l5.plt.close("all")


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "plot_quality_metrics (13429-13440) calls cleanup_visualization (3688-3694), "
        "so host.fig is None when update_visualization embeds (6510-6521)"
    ),
)
def test_embedded_quality_metrics_keeps_the_figure_it_drew():
    """Quality metrics for GR, embedded, through the button.

    GR is in processed_data. The figure stays, its title starts
    'Quality Metrics: GR', and that figure is the one the canvas received.
    """
    host = l5._host(l5._fact4_frame(), l5._fact4_info())
    l5._run(host, rename=False, standardize=False, unit="m")
    _bind(host)
    _choose(host, "quality_metrics", "GR")
    processed = host.processed_data
    if not isinstance(processed, l5.pd.DataFrame) or "GR" not in processed.columns:
        pytest.fail("GR is not in processed_data")
    try:
        host.update_visualization_enhanced()
        assert host.fig is not None, "host.fig is None"
        assert _title(host.fig).startswith("Quality Metrics: GR")
        assert _CANVAS_FIGURES[-1] is host.fig
        assert _BOX.errors == []
    finally:
        _close(host)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "_validate_visualization_prerequisites (6623-6628) sends RHOZ to "
        "_visualize_unprocessed_data (6449-6452), titled Unprocessed Data: RHOZ (7926)"
    ),
)
def test_renamed_curve_draws_the_processed_uncertainty_view():
    """Uncertainty for the file name RHOZ, embedded, through the button.

    The run renamed RHOZ to RHOB. The figure's title matches the title
    plot_uncertainty draws for RHOZ on a fresh figure in this same state.
    """
    host = l5._host(l5._fact4_frame(), l5._fact4_info())
    l5._run(host, rename=True, standardize=False, unit="m")
    _bind(host)
    _choose(host, "uncertainty", "RHOZ")
    if "RHOZ" not in host.rename_map or host.rename_map["RHOZ"] != "RHOB":
        pytest.fail(f"rename_map does not map RHOZ to RHOB: {host.rename_map!r}")
    processed = host.processed_data
    if (
        not isinstance(processed, l5.pd.DataFrame)
        or "RHOB" not in processed.columns
        or "RHOZ" in processed.columns
    ):
        pytest.fail("RHOB is not in processed_data, or RHOZ still is")
    current = host.current_data
    if not isinstance(current, l5.pd.DataFrame) or "RHOZ" not in current.columns:
        pytest.fail("RHOZ is not in current_data")
    try:
        host.update_visualization_enhanced()
        drawn = _title(host.fig)
        l5c._fresh_figure(host)
        host.plot_uncertainty("RHOZ")
        assert drawn == _title(host.fig)
        assert _BOX.errors == []
    finally:
        _close(host)
