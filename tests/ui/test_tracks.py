"""Log tracks, choosing them, invalid marks, and the record pane. D105, D72, D84, D88, C7, UXC5.

Qt runs on the offscreen platform. Loads are synchronous. App-data and local
tables are temporary directories.
"""

from __future__ import annotations

import ast
import math
import os
import shutil
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

if os.environ.get("POLISH_REQUIRE_UI"):
    import PySide6.QtWidgets  # noqa: F401
    import pyqtgraph  # noqa: F401
else:
    pytest.importorskip("PySide6.QtWidgets")
    pytest.importorskip("pyqtgraph")

from PySide6 import QtCore, QtGui, QtWidgets

from polish.model.states import USER_MAPPED_LABEL, UserAction
from polish.tables.loader import LOCAL_DECISIONS_FILE
from polish_ui import wording
from polish_ui.theme import EMPTY_SLOT_OUTLINE, TRACK_MIN_WIDTH
from polish_ui.window import MainWindow, ValueAxis
from tests.ui.conftest import dispose
from tests.ui.test_batch_review import _press
from tests.ui.test_shell import _choose, _finding, _las, _write

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
_FIVE = (
    "34_10-19.las",
    "30_3-5 S.las",
    "159-19A_LFP.las",
    "WLC_PETRO_COMPUTED_INPUT_1_15_9-F-1B.las",
    "new_file_null_minus_999.las",
)


@pytest.fixture
def window(qapp, tmp_path: Path):
    shell = MainWindow(app_data=tmp_path / "app", local_tables_directory=tmp_path / "tables", synchronous=True)
    yield shell
    dispose(shell)


def _nine_curves() -> str:
    """DT, CALI, GR, RHOB, ZDEN, NPHI, in an order whose density tracks are RHOB then ZDEN."""

    curves = (
        "DEPT.M : DEPTH\nDT.US/FT : SONIC\nCALI.IN : CALIPER\nGR.GAPI : GAMMA\n"
        "RHOB.G/CM3 : DENSITY\nZDEN.G/CM3 : DENSITY\nNPHI.V/V : NEUTRON\n"
    )
    data = (
        "100.0 80.0 8.5 50.0 2.30 2.40 0.25\n"
        "100.5 81.0 8.6 51.0 2.31 2.41 0.26\n"
        "101.0 82.0 8.7 52.0 2.32 2.42 0.27\n"
    )
    return _las(curves=curves, data=data, stop="101.0")


def _checked(window: MainWindow) -> dict[str, bool]:
    flags: dict[str, bool] = {}
    for row in range(window.table.rowCount()):
        box = window.table.item(row, 0)
        name = window.table.item(row, 2).text()
        if box is None or not (box.flags() & QtCore.Qt.ItemFlag.ItemIsUserCheckable):
            flags[name] = False
            continue
        flags[name] = box.checkState() == QtCore.Qt.CheckState.Checked
    return flags


def _column_of(window: MainWindow, mnemonic: str) -> int:
    for row in range(window.table.rowCount()):
        if window.table.item(row, 2).text() == mnemonic:
            return int(window.table.item(row, 1).text())
    raise AssertionError(mnemonic)


def _row_of(window: MainWindow, mnemonic: str) -> int:
    for row in range(window.table.rowCount()):
        if window.table.item(row, 2).text() == mnemonic:
            return row
    raise AssertionError(mnemonic)


def _plot_for(window: MainWindow, column: int):
    for plot, plotted in window._plots:
        if plotted == column:
            return plot
    raise AssertionError(column)


def _show(window: MainWindow, app: QtWidgets.QApplication) -> None:
    window.resize(1500, 900)
    window.show()
    app.processEvents()
    window.resize(1500, 900)
    app.processEvents()


def _spans(window: MainWindow) -> list[tuple[int, int]]:
    return [
        (int(round(plot.geometry().x())), int(round(plot.geometry().width())))
        for plot in window._row_plots
    ]


def _plotting_widths(window: MainWindow) -> list[float]:
    """ViewBox width of every track in the row, including empty and hidden tracks."""

    return [float(plot.vb.sceneBoundingRect().width()) for plot in window._row_plots]


def _view_area(window: MainWindow, plot) -> tuple[int, int, int]:
    """Plotting-area width, top, and height in the window's coordinates."""

    rect = plot.vb.sceneBoundingRect()
    view = plot.scene().views()[0]
    point = view.mapFromScene(rect.topLeft())
    top_left = view.mapTo(window, QtCore.QPoint(int(round(point.x())), int(round(point.y()))))
    return int(round(rect.width())), int(top_left.y()), int(round(rect.height()))


def _axis_specs(axis):
    image = QtGui.QImage(8, 8, QtGui.QImage.Format.Format_ARGB32)
    painter = QtGui.QPainter(image)
    try:
        return axis.generateDrawSpecs(painter)
    finally:
        painter.end()


def _selection_lines(window: MainWindow) -> list[tuple[object, object]]:
    import pyqtgraph

    found = []
    for plot in window._row_plots:
        for item in plot.items:
            if isinstance(item, pyqtgraph.InfiniteLine):
                found.append((plot, item))
    return found


def test_default_tracks_mirror_the_slots_and_tick_only_the_real_curves(window, tmp_path: Path):
    window.open_path(_write(tmp_path, _nine_curves()))
    assert window.track_headers() == ["DT", "DTS", "RHOB", "ZDEN", "NPHI", "Sw", "GR", "ILD", "CALI"]
    assert _checked(window) == {
        "DEPT": False,
        "DT": True,
        "CALI": True,
        "GR": True,
        "RHOB": True,
        "ZDEN": True,
        "NPHI": True,
    }
    assert [column for _plot, column in window._plots] == [
        _column_of(window, name) for name in ("DT", "RHOB", "ZDEN", "NPHI", "GR", "CALI")
    ]


def test_track_headers_match_the_strip_slot_columns_on_every_fixture(window, tmp_path: Path):
    for name in _FIVE:
        dest = tmp_path / name
        shutil.copy(_FIXTURES / name, dest)
        window.open_path(dest)
        headers = window.coverage.headers()
        assert headers[-1].startswith("Other")
        assert window.track_headers() == list(headers[:-1])


def test_show_and_hide_stay_in_step_and_a_hidden_slot_does_not_move_the_others(window, qapp, tmp_path: Path):
    curves = (
        "DEPT.M : DEPTH\nDT.US/FT : SONIC\nGR.GAPI : GAMMA\nZZQ.M : UNKNOWN\n"
        "RHOB.G/CM3 : DENSITY\n"
    )
    data = "100.0 80.0 50.0 1.0 2.30\n100.5 81.0 51.0 2.0 2.31\n101.0 82.0 52.0 3.0 2.32\n"
    window.open_path(_write(tmp_path, _las(curves=curves, data=data, stop="101.0")))
    _show(window, qapp)
    headers = window.coverage.headers()
    empty = headers.index("DTS")
    other = len(headers) - 1
    for index in (empty, other):
        texts = [action.text() for action in window.coverage.menu_for(index).actions()]
        assert "Show as track" not in texts
        assert "Hide track" not in texts
    show_curves = next(action for action in window.coverage.menu_for(other).actions() if action.text() == "Show curves")
    member = show_curves.menu().actions()[0].menu()
    member_texts = [action.text() for action in member.actions()]
    assert "Pull out" in member_texts
    assert "Show as track" in member_texts

    zzq = _column_of(window, "ZZQ")
    row = _row_of(window, "ZZQ")
    assert zzq not in [column for _plot, column in window._plots]
    window.table.item(row, 0).setCheckState(QtCore.Qt.CheckState.Checked)
    assert _column_of(window, "ZZQ") in [column for _plot, column in window._plots]
    assert window.table.item(row, 0).checkState() == QtCore.Qt.CheckState.Checked
    window.table.item(row, 0).setCheckState(QtCore.Qt.CheckState.Unchecked)
    assert zzq not in [column for _plot, column in window._plots]

    show = next(action for action in member.actions() if action.text() == "Show as track")
    show.trigger()
    qapp.processEvents()
    assert zzq in [column for _plot, column in window._plots]
    assert window.table.item(row, 0).checkState() == QtCore.Qt.CheckState.Checked
    window.table.item(row, 0).setCheckState(QtCore.Qt.CheckState.Unchecked)
    qapp.processEvents()

    dt = headers.index("DT")
    dt_column = _column_of(window, "DT")
    hide = next(action for action in window.coverage.menu_for(dt).actions() if action.text() == "Hide track")
    before = _spans(window)
    hide.trigger()
    qapp.processEvents()
    assert dt_column not in [column for _plot, column in window._plots]
    assert window.track_headers() == ["DTP", "DTS", "RHOB", "Porosity", "Sw", "GR", "ILD", "Caliper"]
    assert window._row_plots[dt].titleLabel.toolTip() == wording.CURVE_HIDDEN
    assert _spans(window) == before
    assert window.table.item(_row_of(window, "DT"), 0).checkState() == QtCore.Qt.CheckState.Unchecked
    show_dt = next(action for action in window.coverage.menu_for(dt).actions() if action.text() == "Show as track")
    show_dt.trigger()
    assert dt_column in [column for _plot, column in window._plots]
    assert window.table.item(_row_of(window, "DT"), 0).checkState() == QtCore.Qt.CheckState.Checked


def test_tracks_are_at_least_60_px_and_extra_tracks_scroll_inside_the_track_area(window, qapp, tmp_path: Path):
    extras = "".join(f"Q{index:02d}.M : EXTRA\n" for index in range(12))
    values = " ".join("1.0" for _ in range(12))
    curves = (
        "DEPT.M : DEPTH\nDT.US/FT : SONIC\nCALI.IN : CALIPER\nGR.GAPI : GAMMA\n"
        "RHOB.G/CM3 : DENSITY\nZDEN.G/CM3 : DENSITY\nNPHI.V/V : NEUTRON\n" + extras
    )
    data = (
        f"100.0 80.0 8.5 50.0 2.30 2.40 0.25 {values}\n"
        f"100.5 81.0 8.6 51.0 2.31 2.41 0.26 {values}\n"
        f"101.0 82.0 8.7 52.0 2.32 2.42 0.27 {values}\n"
    )
    window.open_path(_write(tmp_path, _las(curves=curves, data=data, stop="101.0")))
    _show(window, qapp)
    assert len(window.track_headers()) == 9
    widths = _plotting_widths(window)
    assert len(widths) == 9
    assert max(widths) - min(widths) <= 2
    assert all(width >= TRACK_MIN_WIDTH for width in widths)
    coverage = window.coverage.geometry()
    readout = window.readout.geometry()
    for row in range(window.table.rowCount()):
        box = window.table.item(row, 0)
        name = window.table.item(row, 2).text()
        if name.startswith("Q") and box is not None:
            box.setCheckState(QtCore.Qt.CheckState.Checked)
    qapp.processEvents()
    bar = window.track_scroll.horizontalScrollBar()
    assert bar.maximum() > bar.minimum()
    scrolling = _plotting_widths(window)
    assert max(scrolling) - min(scrolling) <= 2
    assert all(width >= TRACK_MIN_WIDTH for width in scrolling)
    depth_column = window.depth_column.geometry()
    depth_texts = [text for _rect, _flags, text in _axis_specs(window.depth_column.plot.getAxis("left"))[2]]
    assert any(text.strip() for text in depth_texts)
    bar.setValue(bar.maximum())
    qapp.processEvents()
    assert window.depth_column.geometry() == depth_column
    scrolled_texts = [text for _rect, _flags, text in _axis_specs(window.depth_column.plot.getAxis("left"))[2]]
    assert any(text.strip() for text in scrolled_texts)
    assert window.coverage.geometry() == coverage
    assert window.readout.geometry() == readout
    assert not (tmp_path / "app" / LOCAL_DECISIONS_FILE).exists()


def _nine_track_las() -> str:
    """The nine shown tracks from the scrolling test, extras included but not shown."""

    extras = "".join(f"Q{index:02d}.M : EXTRA\n" for index in range(12))
    values = " ".join("1.0" for _ in range(12))
    curves = (
        "DEPT.M : DEPTH\nDT.US/FT : SONIC\nCALI.IN : CALIPER\nGR.GAPI : GAMMA\n"
        "RHOB.G/CM3 : DENSITY\nZDEN.G/CM3 : DENSITY\nNPHI.V/V : NEUTRON\n" + extras
    )
    data = (
        f"100.0 80.0 8.5 50.0 2.30 2.40 0.25 {values}\n"
        f"100.5 81.0 8.6 51.0 2.31 2.41 0.26 {values}\n"
        f"101.0 82.0 8.7 52.0 2.32 2.42 0.27 {values}\n"
    )
    return _las(curves=curves, data=data, stop="101.0")


def _assert_value_numbers_stay_inside(window: MainWindow) -> None:
    """Every bottom-axis number lies in the axis width, and none overlap."""

    saw_number = False
    for plot in window._row_plots:
        axis = plot.getAxis("bottom")
        specs = _axis_specs(axis)
        assert specs is not None
        _axis_spec, _ticks, text_specs = specs
        width = float(axis.geometry().width())
        rects = []
        for rect, _flags, _text in text_specs:
            assert rect.left() >= 0
            assert rect.right() <= width
            rects.append(rect)
            saw_number = True
        for index, left in enumerate(rects):
            for right in rects[index + 1 :]:
                assert not left.intersects(right)
    assert saw_number


def _sentence_lines(text: str, font: QtGui.QFont, width: float) -> tuple[QtGui.QTextLayout, list[str]]:
    layout = QtGui.QTextLayout(text, font)
    option = QtGui.QTextOption()
    option.setWrapMode(QtGui.QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere)
    layout.setTextOption(option)
    layout.beginLayout()
    lines: list[str] = []
    y = 0.0
    while True:
        line = layout.createLine()
        if not line.isValid():
            break
        line.setLineWidth(max(width, 1.0))
        line.setPosition(QtCore.QPointF(0.0, y))
        y += line.height()
        lines.append(text[line.textStart() : line.textStart() + line.textLength()])
    layout.endLayout()
    return layout, lines


def _assert_sentences_stay_inside(window: MainWindow) -> None:
    """Each empty or hidden sentence is inside its ViewBox and is fully wrapped."""

    assert window._placeholder_notes
    for label in window._placeholder_notes:
        viewbox = label._track.vb
        view_scene = viewbox.parentItem().mapRectToScene(viewbox.geometry())
        label_scene = window.tracks.mapToScene(label.geometry()).boundingRect()
        assert view_scene.contains(label_scene)
        layout, lines = _sentence_lines(label.text(), label.font(), float(label.width()))
        assert layout.boundingRect().height() <= label.height()
        assert layout.boundingRect().width() <= label.width()
        words = label.text().split()
        metrics = QtGui.QFontMetrics(label.font())
        if words and all(metrics.horizontalAdvance(word) <= label.width() for word in words):
            for line in lines:
                for piece in line.split():
                    assert piece in words


def test_track_text_stays_inside_its_track(window, qapp, tmp_path: Path):
    dest = tmp_path / "34_10-19.las"
    shutil.copy(_FIXTURES / "34_10-19.las", dest)
    window.open_path(dest)
    window.table.item(_row_of(window, "DTC"), 0).setCheckState(QtCore.Qt.CheckState.Unchecked)
    _show(window, qapp)
    _assert_value_numbers_stay_inside(window)
    _assert_sentences_stay_inside(window)

    window.open_path(_write(tmp_path, _nine_track_las()))
    window.table.item(_row_of(window, "DT"), 0).setCheckState(QtCore.Qt.CheckState.Unchecked)
    _show(window, qapp)
    assert len(window.track_headers()) == 9
    _assert_value_numbers_stay_inside(window)
    _assert_sentences_stay_inside(window)


def test_an_invalid_sample_is_an_x_and_the_line_breaks_there(window, tmp_path: Path):
    curves = "DEPT.M : DEPTH\nDT.US/FT : SONIC\nGR.GAPI : GAMMA\n"
    data = "100.0 80.0 50.0\n100.5 10.0 400.0\n101.0 82.0 52.0\n"
    window.open_path(_write(tmp_path, _las(curves=curves, data=data, stop="101.0")))
    dt = _plot_for(window, _column_of(window, "DT"))
    line, *rest = dt.listDataItems()
    values, _depths = line.getData()
    assert math.isnan(float(values[1]))
    assert math.isfinite(float(values[0])) and math.isfinite(float(values[2]))
    marks = [item for item in rest if item.opts.get("symbol") == "x"]
    assert len(marks) == 1
    marked, mark_depths = marks[0].getData()
    assert list(marked) == [10.0]
    assert float(mark_depths[0]) == 100.5
    gr = _plot_for(window, _column_of(window, "GR"))
    gr_values, _gr_depths = gr.listDataItems()[0].getData()
    assert float(gr_values[1]) == 400.0
    assert all(item.opts.get("symbol") != "x" for item in gr.listDataItems())


def test_a_resistivity_track_uses_a_log_axis_and_leaves_off_non_positive_values(window, tmp_path: Path):
    curves = "DEPT.M : DEPTH\nILD.OHMM : RESISTIVITY\nGR.GAPI : GAMMA\n"
    data = "100.0 10.0 50.0\n100.5 0.0 51.0\n101.0 20.0 52.0\n"
    window.open_path(_write(tmp_path, _las(curves=curves, data=data, stop="101.0")))
    ild = _plot_for(window, _column_of(window, "ILD"))
    assert ild.vb.state["logMode"] == [True, False]
    gr = _plot_for(window, _column_of(window, "GR"))
    assert gr.vb.state["logMode"] == [False, False]
    values, _depths = ild.listDataItems()[0].getData()
    finite = [float(value) for value in values if math.isfinite(float(value))]
    assert 0.0 not in finite
    assert wording.values_left_off_log(1) in ild.titleLabel.toolTip()
    declared = window._result.run.units.curves[_column_of(window, "ILD")].declared_unit
    assert declared
    assert ild.getAxis("bottom").label.toPlainText().strip() == declared


def test_the_record_pane_names_a_mapped_curve_and_a_curve_with_no_decision(window, tmp_path: Path):
    window.open_path(_write(tmp_path, _las()))
    window.select_sample(_column_of(window, "GR"), 100.5)
    assert wording.NO_DECISION_FOR_CURVE in window.detail_record.visible_text()
    body = _las(curves="DEPT.M : DEPTH\nAPPLE.GAPI : FRUIT\nDT.US/FT : SONIC\n")
    path = _write(tmp_path, body, name="mapped.las")
    window.open_path(path)
    _choose(window, "mnemonic_unrecognised", UserAction.MAP_EXPLICITLY)
    window.queue.family_box.setCurrentText("GAMMA_RAY_TOTAL")
    window.queue.reason_edit.setText("behaves as gamma ray")
    window.queue.record_button.click()
    window.rerun()
    window.select_sample(_column_of(window, "APPLE"), 100.5)
    visible = window.detail_record.visible_text()
    tips = window.detail_record.tooltip_text()
    assert "Total gamma ray" in visible
    assert USER_MAPPED_LABEL in visible
    assert "applied" in visible
    assert "Map explicitly (reason required)" in visible
    for code in ("MEASURED", "USER_DEFINED", "MAP_EXPLICITLY", "THIS_ITEM"):
        assert code not in visible
        assert code in tips


def test_a_curve_left_out_of_a_prefix_strip_says_so(window, qapp, tmp_path: Path):
    curves = "DEPT.M : DEPTH\nLFP_GR.GAPI : GAMMA\nLFP_DT.US/FT : SONIC\n"
    data = "100.0 50.0 80.0\n100.5 51.0 81.0\n101.0 52.0 82.0\n"
    path = _write(tmp_path, _las(curves=curves, data=data, stop="101.0"))
    window.open_path(path)
    window.resize(1500, 900)
    window.show()
    qapp.processEvents()
    assert window.queue.select_finding(_finding(window, "prefix_group").id)
    window.queue.tree.setFocus()
    _press(window.queue.tree, "B")
    review = window.queue.review
    for _member_id, box in review.member_checks():
        if box.text().startswith("LFP_DT"):
            box.setChecked(False)
    review.reason_edit.setText("vendor prefix")
    review.apply_button.click()
    window.rerun()
    row = _row_of(window, "LFP_DT")
    window.table.item(row, 0).setCheckState(QtCore.Qt.CheckState.Checked)
    window.select_sample(_column_of(window, "LFP_DT"), 100.5)
    assert wording.LEFT_OUT_OF_DECISION in window.detail_record.visible_text()
    window.select_sample(_column_of(window, "LFP_GR"), 100.5)
    kept = window.detail_record.visible_text()
    assert wording.LEFT_OUT_OF_DECISION not in kept
    assert wording.NO_DECISION_FOR_CURVE not in kept


def test_an_empty_strip_slot_is_outlined_and_its_header_is_grey(window, qapp, tmp_path: Path):
    window.open_path(_write(tmp_path, _las()))
    _show(window, qapp)
    headers = list(window.coverage.headers())
    empty = headers.index("DTS")
    curve = headers.index("DT")
    spans = window.coverage.column_spans()
    drawing = window.coverage.drawing.grab().toImage()
    ratio = drawing.devicePixelRatio() or 1.0
    gutter = 3

    def pixel(image: QtGui.QImage, x: int, y: int) -> QtGui.QColor:
        return QtGui.QColor(image.pixel(int(x * ratio), int(y * ratio)))

    empty_x, empty_w = spans[empty]
    body = empty_x + gutter
    outline = pixel(drawing, body, drawing.height() / ratio / 2)
    assert (outline.red(), outline.green(), outline.blue()) == _rgb(EMPTY_SLOT_OUTLINE)
    interior = pixel(drawing, body + 2, 2)
    assert interior.red() > 250 and interior.green() > 250 and interior.blue() > 250
    curve_x, _curve_w = spans[curve]
    curve_edge = pixel(drawing, curve_x + gutter, drawing.height() / ratio / 2)
    assert (curve_edge.red(), curve_edge.green(), curve_edge.blue()) != _rgb(EMPTY_SLOT_OUTLINE)

    header = window.coverage._header.grab().toImage()
    assert _darkest(header, spans[empty], ratio) > 100
    assert _darkest(header, spans[curve], ratio) < 20
    assert wording.EMPTY_SLOT_IS_NOT_OUTSIDE in window.coverage._legend.toolTip()
    assert len(window.coverage._legend.lines()) == 4


def _rgb(text: str) -> tuple[int, int, int]:
    colour = QtGui.QColor(text)
    return colour.red(), colour.green(), colour.blue()


def _darkest(image: QtGui.QImage, span: tuple[int, int], ratio: float) -> int:
    x, width = span
    left = int(x * ratio)
    right = max(int((x + width) * ratio), left + 1)
    darkest = 255
    for column in range(left, min(right, image.width())):
        for row in range(image.height()):
            darkest = min(darkest, QtGui.qGray(image.pixel(column, row)))
    return darkest


def test_the_first_track_carries_depth_and_depth_increases_downward(window, tmp_path: Path):
    window.open_path(_write(tmp_path, _las(curves="DEPT.M : DEPTH\nGR.GAPI : GAMMA\n", data="100.0 50.0\n100.5 51.0\n101.0 52.0\n", stop="101.0")))
    depth = window.depth_column.plot
    assert depth.getAxis("left").style["showValues"] is True
    assert "Depth" in depth.getAxis("left").label.toPlainText()
    for plot in window._row_plots:
        assert plot.getAxis("left").style["showValues"] is False
        assert plot.getAxis("left").label.toPlainText().strip() == ""
    assert window._plots[0][1] == _column_of(window, "GR")
    low, high = depth.vb.viewRange()[1]
    assert low < high
    assert depth.vb.yInverted() is True
    track_low, track_high = window._row_plots[0].vb.viewRange()[1]
    assert track_low < track_high
    assert window._row_plots[0].vb.yInverted() is True


def test_plotting_areas_line_up_with_the_depth_column(window, qapp, tmp_path: Path):
    dest = tmp_path / "34_10-19.las"
    shutil.copy(_FIXTURES / "34_10-19.las", dest)
    window.open_path(dest)
    row = _row_of(window, "DTC")
    window.table.item(row, 0).setCheckState(QtCore.Qt.CheckState.Unchecked)
    _show(window, qapp)
    assert window._row_plots
    assert any(plot.titleLabel.toolTip() == wording.CURVE_HIDDEN for plot in window._row_plots)
    assert any(plot.titleLabel.toolTip() == wording.NO_CURVE_OF_THAT_KIND for plot in window._row_plots)
    areas = [_view_area(window, plot) for plot in window._row_plots]
    depth = _view_area(window, window.depth_column.plot)
    tops = [top for _width, top, _height in areas] + [depth[1]]
    heights = [height for _width, _top, height in areas] + [depth[2]]
    widths = [width for width, _top, _height in areas]
    assert max(tops) - min(tops) <= 1
    assert max(heights) - min(heights) <= 1
    assert max(widths) - min(widths) <= 2
    assert min(widths) >= TRACK_MIN_WIDTH


def test_empty_and_hidden_tracks_draw_no_value_ticks(window, qapp, tmp_path: Path):
    window.open_path(_write(tmp_path, _las()))
    row = _row_of(window, "DT")
    window.table.item(row, 0).setCheckState(QtCore.Qt.CheckState.Unchecked)
    _show(window, qapp)
    curves = {plot for plot, _column in window._plots}
    bare = [plot for plot in window._row_plots if plot not in curves]
    assert bare
    assert any(plot.titleLabel.toolTip() == wording.CURVE_HIDDEN for plot in bare)
    curve_height = window._plots[0][0].getAxis("bottom").minimumHeight()
    for plot in bare:
        specs = _axis_specs(plot.getAxis("bottom"))
        assert specs is not None
        _axis, ticks, texts = specs
        assert texts == []
        assert ticks == []
        assert plot.getAxis("bottom").minimumHeight() == curve_height
    curve_specs = _axis_specs(window._plots[0][0].getAxis("bottom"))
    assert curve_specs is not None
    assert curve_specs[2]


def test_the_selected_sample_is_a_line_on_that_track_only(window, qapp, tmp_path: Path):
    curves = "DEPT.M : DEPTH\nGR.GAPI : GAMMA\nDT.US/FT : SONIC\nZZQ.M : UNKNOWN\n"
    data = "100.0 50.0 80.0 1.0\n100.5 51.0 81.0 2.0\n101.0 52.0 82.0 3.0\n"
    window.open_path(_write(tmp_path, _las(curves=curves, data=data, stop="101.0")))
    _show(window, qapp)
    dt = _column_of(window, "DT")
    gr = _column_of(window, "GR")
    window.select_sample(dt, 100.5)
    lines = _selection_lines(window)
    assert len(lines) == 1
    plot, mark = lines[0]
    assert plot is _plot_for(window, dt)
    assert mark.value() == pytest.approx(100.5)
    assert mark.pen.color().name() == "#000000"
    assert mark.pen.width() == 1
    window.table.item(_row_of(window, "ZZQ"), 0).setCheckState(QtCore.Qt.CheckState.Checked)
    qapp.processEvents()
    lines = _selection_lines(window)
    assert len(lines) == 1
    assert lines[0][0] is _plot_for(window, dt)
    assert lines[0][1].value() == pytest.approx(100.5)
    assert _plot_for(window, gr) is not lines[0][0]
    window.table.item(_row_of(window, "DT"), 0).setCheckState(QtCore.Qt.CheckState.Unchecked)
    qapp.processEvents()
    assert _selection_lines(window) == []
    window.table.item(_row_of(window, "DT"), 0).setCheckState(QtCore.Qt.CheckState.Checked)
    window.select_sample(dt, 101.0)
    assert len(_selection_lines(window)) == 1
    window.open_path(_write(tmp_path, _las(curves="DEPT.M : DEPTH\nGR.GAPI : GAMMA\n", data="100.0 50.0\n100.5 51.0\n101.0 52.0\n", stop="101.0"), name="next.las"))
    assert _selection_lines(window) == []


def test_a_value_axis_reserves_one_row_per_tick(qapp):
    del qapp
    axis = ValueAxis()
    axis.reserve_for_separate_labels()
    font = axis.style["tickFont"]
    metrics = QtGui.QFontMetrics(font if font is not None else QtGui.QFont())
    line = metrics.height()
    tick = max(0, int(axis.style["tickLength"]))
    offset = int(axis.style["tickTextOffset"][1])
    probe = QtWidgets.QGraphicsTextItem()
    probe.setFont(axis.label.font())
    probe.setHtml("<span>m</span>")
    label = int(probe.boundingRect().height())
    assert axis.minimumHeight() == tick + offset + ValueAxis._MAX_TICKS * line + label + 4
    bare = ValueAxis(bare=True)
    bare.reserve_for_separate_labels()
    labelled = ValueAxis()
    labelled.setLabel(text="us/ft")
    labelled.reserve_for_separate_labels()
    assert bare.minimumHeight() == labelled.minimumHeight() == axis.minimumHeight()


def test_every_trace_table_and_rule_in_stage_2_has_words():
    source = Path(__file__).resolve().parents[2] / "polish" / "stages" / "s02_identify.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    tables: set[str] = set()
    rules: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not isinstance(func, ast.Name) or func.id != "TraceStep":
            continue
        if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            tables.add(node.args[0].value)
        if len(node.args) > 2 and isinstance(node.args[2], ast.Constant) and isinstance(node.args[2].value, str):
            rules.add(node.args[2].value)
    required_tables = {
        "shipped_mnemonics",
        "local_mnemonics",
        "unchanged_mnemonics",
        "qualifier_tokens",
        "session_mapping",
        "vendor_prefixes",
        "stage_1",
    }
    required_rules = {
        "exact",
        "qualifier_split",
        "local_shipped_clash",
        "unchanged",
        "similarity",
        "no_match",
        "map_explicitly",
        "prefix_strip_proposal",
        "prefix_stripped",
        "index",
    }
    assert tables <= set(wording.TRACE_TABLE_WORDS)
    assert rules <= set(wording.TRACE_RULE_WORDS)
    assert required_tables <= set(wording.TRACE_TABLE_WORDS)
    assert required_rules <= set(wording.TRACE_RULE_WORDS)
    for code, text in {**wording.TRACE_TABLE_WORDS, **wording.TRACE_RULE_WORDS}.items():
        assert text.strip()
        assert code not in text


def test_the_dtc_trace_line_is_in_words_and_the_codes_are_on_the_tooltip(window, tmp_path: Path):
    dest = tmp_path / "34_10-19.las"
    shutil.copy(_FIXTURES / "34_10-19.las", dest)
    window.open_path(dest)
    column = _column_of(window, "DTC")
    depths = window._result.run.ingest.dataset.grid.values
    window.select_sample(column, float(depths[len(depths) // 2]))
    codes = set(wording.TRACE_TABLE_WORDS) | set(wording.TRACE_RULE_WORDS)
    trace_lines = []
    for label in window.detail_record._labels:
        parts = [part.strip() for part in label.toolTip().split(",")]
        if parts and parts[0] in wording.TRACE_TABLE_WORDS:
            trace_lines.append(label)
    assert trace_lines
    dtc = next(label for label in trace_lines if "DTC" in label.toolTip())
    assert "shipped_mnemonics" in dtc.toolTip()
    assert "exact" in dtc.toolTip()
    for label in trace_lines:
        for code in codes:
            assert code not in label.text()
        parts = [part.strip() for part in label.toolTip().split(",")]
        assert parts[0] in wording.TRACE_TABLE_WORDS
        assert parts[2] in wording.TRACE_RULE_WORDS
