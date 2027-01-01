"""The comparison plot: a legend click brings a line to the front, and the
toolbar shows the curve's own value instead of the mouse position.

Made-up wells only. The drawing functions are the app's own, compiled by
test_old_app_l5.py. Clicks and pointer moves go through matplotlib's events.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from matplotlib.backend_bases import MouseEvent, NavigationToolbar2
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from tests.legacy import test_old_app_l5 as l5

_DEPTH = np.array([2169.5, 2170.0, 2170.5, 2171.0, 2171.5])
_LOADED = np.array([2.31, 3.38, np.nan, 2.35, 2.36])
_PROCESSED = np.array([2.31, np.nan, 2.34, 2.35, 2.36])


def _host(*, processed: bool = True):
    frame = pd.DataFrame({"DEPTH": _DEPTH, "RHOB": _LOADED})
    info = {
        "DEPTH": l5._entry("FT", "DEPTH_MEASURED", "Depth"),
        "RHOB": l5._entry("G/C3", "DENSITY", "Density"),
    }
    host = l5._host(frame, info)
    l5._run(host, rename=False, standardize=False, unit="ft")
    host.processing_results = {}
    if processed:
        host.processed_data["RHOB"] = _PROCESSED
        host.processing_results = {
            "RHOB": {"final_data": _PROCESSED.copy(), "original_data": _LOADED.copy()}
        }
    return host


def _popup(host) -> Figure:
    figure = Figure(figsize=(12, 9))
    host._plot_comparison_popup(figure, "RHOB")
    # The app makes the window's canvas after the plot is drawn.
    FigureCanvasAgg(figure).draw()
    return figure


def _lines(figure) -> dict:
    return {line.get_label(): line for line in figure.axes[0].get_lines()}


def _legend_text(figure, label: str):
    for text in figure.axes[0].get_legend().get_texts():
        if text.get_text() == label:
            return text
    raise AssertionError(f"{label} is not in the legend")


def _click(figure, x: float, y: float, button: int = 1) -> None:
    event = MouseEvent("button_press_event", figure.canvas, x, y, button)
    figure.canvas.callbacks.process("button_press_event", event)
    figure.canvas.draw()


def _click_name(figure, label: str) -> None:
    extent = _legend_text(figure, label).get_window_extent(figure.canvas.get_renderer())
    _click(figure, (extent.x0 + extent.x1) / 2, (extent.y0 + extent.y1) / 2)


def _toolbar_text(figure, axes, x: float, y: float) -> str:
    """What the plot toolbar writes when the pointer is at this value and depth."""
    px, py = axes.transData.transform((x, y))
    event = MouseEvent("motion_notify_event", figure.canvas, px, py)
    assert event.inaxes is axes
    return NavigationToolbar2._mouse_event_to_message(event)


def _in_front(figure) -> str:
    lines = _lines(figure)
    assert lines["Original"].get_zorder() != lines["Processed"].get_zorder()
    return max(lines, key=lambda name: lines[name].get_zorder())


def test_processed_starts_in_front():
    assert _in_front(_popup(_host())) == "Processed"


def test_clicking_original_brings_it_in_front_of_processed():
    figure = _popup(_host())
    _click_name(figure, "Original")
    assert _in_front(figure) == "Original"
    assert all(line.get_visible() for line in _lines(figure).values())


def test_clicking_processed_brings_it_back():
    figure = _popup(_host())
    _click_name(figure, "Original")
    _click_name(figure, "Processed")
    assert _in_front(figure) == "Processed"


def test_clicking_the_front_line_again_keeps_it_in_front():
    figure = _popup(_host())
    _click_name(figure, "Original")
    _click_name(figure, "Original")
    assert _in_front(figure) == "Original"


def test_the_drawn_picture_changes_colour_where_the_lines_overlap():
    figure = _popup(_host())
    lines = _lines(figure)
    px, py = lines["Processed"].get_transform().transform((2.355, 2171.25))

    def colour():
        picture = np.asarray(figure.canvas.buffer_rgba())
        return picture[picture.shape[0] - 1 - int(round(py)), int(round(px)), :3].astype(int)

    before = colour()
    assert before[2] > before[0], f"expected blue, got {before}"
    _click_name(figure, "Original")
    after = colour()
    assert after[0] > after[2], f"expected red, got {after}"


def test_the_front_name_is_bold_in_the_legend():
    figure = _popup(_host())
    _click_name(figure, "Original")
    assert _legend_text(figure, "Original").get_fontweight() == "bold"
    assert _legend_text(figure, "Processed").get_fontweight() == "normal"


def test_the_legend_says_what_a_click_does():
    figure = _popup(_host())
    assert figure.axes[0].get_legend().get_title().get_text() == "Click a name to bring it to the front"


def test_a_click_outside_the_names_changes_nothing():
    figure = _popup(_host())
    _click_name(figure, "Original")
    _click(figure, 5, 5)
    assert _in_front(figure) == "Original"


def test_a_right_click_changes_nothing():
    figure = _popup(_host())
    extent = _legend_text(figure, "Original").get_window_extent(figure.canvas.get_renderer())
    _click(figure, (extent.x0 + extent.x1) / 2, (extent.y0 + extent.y1) / 2, button=3)
    assert _in_front(figure) == "Processed"


def test_an_unprocessed_curve_has_no_click_text():
    figure = _popup(_host(processed=False))
    assert list(_lines(figure)) == ["Original"]
    assert figure.axes[0].get_legend().get_title().get_text() == ""


def test_the_popup_toolbar_shows_the_curve_value_not_the_pointer():
    figure = _popup(_host())
    text = _toolbar_text(figure, figure.axes[0], 2.9, 2171.0)
    assert text == "Depth (ft): 2171.00   Original: 2.35   Processed: 2.35"


@pytest.mark.parametrize(
    ("depth", "expected"),
    [
        (2170.0, "Depth (ft): 2170.00   Original: 3.38   Processed: blank"),
        (2170.5, "Depth (ft): 2170.50   Original: blank   Processed: 2.34"),
    ],
)
def test_a_missing_reading_is_called_blank(depth, expected):
    figure = _popup(_host())
    assert _toolbar_text(figure, figure.axes[0], 2.9, depth) == expected


def test_between_two_readings_the_nearer_one_is_shown_with_its_own_depth():
    figure = _popup(_host())
    text = _toolbar_text(figure, figure.axes[0], 2.9, 2171.1)
    assert text.startswith("Depth (ft): 2171.00 ")


def test_outside_the_log_no_reading_is_shown():
    figure = _popup(_host())
    axes = figure.axes[0]
    axes.set_ylim(2200.0, 2100.0)
    figure.canvas.draw()
    assert _toolbar_text(figure, axes, 2.9, 2150.0) == "Depth (ft): 2150.00   no readings here"


def test_an_unprocessed_curve_shows_its_one_value():
    figure = _popup(_host(processed=False))
    text = _toolbar_text(figure, figure.axes[0], 2.9, 2171.0)
    assert text == "Depth (ft): 2171.00   Original: 2.35"


def test_a_missing_depth_in_the_file_is_skipped():
    host = _host()
    host.processed_data.loc[0, host._depth_column_name()] = np.nan
    figure = _popup(host)
    text = _toolbar_text(figure, figure.axes[0], 2.9, 2171.0)
    assert text == "Depth (ft): 2171.00   Original: 2.35   Processed: 2.35"


@pytest.mark.parametrize("processed", [True, False])
def test_the_main_window_comparison_shows_the_curve_value(processed):
    host = _host(processed=processed)
    host.fig = Figure(figsize=(12, 10))
    host.plot_comparison("RHOB")
    FigureCanvasAgg(host.fig).draw()
    axes = next(a for a in host.fig.axes if a.get_ylabel() == "Depth (ft)")
    text = _toolbar_text(host.fig, axes, 2.9, 2171.0)
    expected = "Depth (ft): 2171.00   Original: 2.35"
    assert text == expected + ("   Processed: 2.35" if processed else "")


def test_a_whole_number_curve_still_draws_in_the_main_window():
    frame = pd.DataFrame({"DEPTH": _DEPTH, "RHOB": [1, 2, 3, 4, 5]})
    info = {
        "DEPTH": l5._entry("FT", "DEPTH_MEASURED", "Depth"),
        "RHOB": l5._entry("G/C3", "DENSITY", "Density"),
    }
    host = l5._host(frame, info)
    l5._run(host, rename=False, standardize=False, unit="ft")
    host.processing_results = {}
    host.fig = Figure(figsize=(12, 10))
    host.plot_comparison("RHOB")
    FigureCanvasAgg(host.fig).draw()
    text = _toolbar_text(host.fig, host.fig.axes[0], 2.9, 2171.0)
    assert text == "Depth (ft): 2171.00   Original: 4"
