"""QC image of the coverage strip, the depth column and the tracks. D109, D17, D100, D104, D105.

The image is drawn off screen at a fixed pixel size and device pixel ratio 1.
The live window widgets are not used as the drawing target. polish/ holds the
ReviewImage record and never imports this module.

Structure
---------
QcImageFailed
    Raised when the image cannot be drawn or encoded.
QcAssembly
    The off-screen widgets, kept until render or close.
assemble_qc_image
    Build those widgets for one window state and interval.
render_qc_image
    Draw, encode, and return a ReviewImage.
"""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

import pyqtgraph

from polish.provenance.review import ReviewImage
from polish.tables.loader import load_shipped_tables
from polish_ui.coverage import _legend_entries, _swatch_image
from polish_ui.theme import (
    AXIS_COLOUR,
    COVERAGE_HEADER,
    DEPTH_AXIS_WIDTH,
    QC_CURVE_WIDTH,
    QC_DEPTH_PANEL_HEIGHT,
    QC_HEADER_HEIGHT,
    QC_LEGEND_HEIGHT,
    QC_TRACK_WIDTH,
)
from polish_ui import wording


class QcImageFailed(Exception):
    """The QC image could not be drawn or encoded. D109."""


class QcAssembly:
    """Off-screen widgets for one QC image. D109.

    ``close`` deletes every widget this assembly created.
    """

    def __init__(self) -> None:
        self.container: QtWidgets.QWidget | None = None
        self.tracks: pyqtgraph.GraphicsLayoutWidget | None = None
        self.depth_column: object | None = None
        self.row_plots: list[object] = []
        self.notes: list[object] = []
        self.strip_header: QtWidgets.QLabel | None = None
        self.strip_body: QtWidgets.QLabel | None = None
        self.plot_top = 0
        self.plot_bottom = 0
        self.width = 0
        self.height = 0
        self.tracks_facts: tuple[tuple[str, int | None], ...] = ()
        self.interval_top = 0.0
        self.interval_bottom = 0.0
        self.depth_unit = ""
        self.full_well = True

    def close(self) -> None:
        """Close and delete the off-screen widgets. D109."""

        widgets = [self.container]
        for widget in widgets:
            if widget is None:
                continue
            widget.close()
            widget.deleteLater()
        self.container = None
        self.tracks = None
        self.depth_column = None
        self.row_plots = []
        self.notes = []
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def assemble_qc_image(
    window: object,
    interval: tuple[float, float],
    *,
    written_at: object,
    version: str,
) -> QcAssembly:
    """Build the off-screen QC widgets for ``window`` and ``interval``. D109, D104, D105.

    The live strip's cached rows, the live tracks and the live placeholder
    notes are not changed. The caller closes the assembly.
    Raises QcImageFailed when the interval does not overlap the well.
    """

    run = None if window._result is None else window._result.run
    if run is None or run.ingest.dataset is None or run.depth is None:
        raise QcImageFailed("The QC image could not be drawn. Nothing was written.")
    dataset = run.ingest.dataset
    depths = dataset.grid.values
    well_top = float(min(depths))
    well_bottom = float(max(depths))
    top = max(min(interval), well_top)
    bottom = min(max(interval), well_bottom)
    if top > bottom:
        raise QcImageFailed("The QC image could not be drawn. Nothing was written.")
    full_well = top <= well_top and bottom >= well_bottom
    unit = dataset.grid.unit if dataset.grid.unit else "no unit"
    source = run.ingest.source_file
    header_lines = wording.qc_header_lines(
        file_name=source.path.name,
        sha256=source.file_hash.hex_digest,
        version=version,
        written_at=written_at,
        top=well_top if full_well else top,
        bottom=well_bottom if full_well else bottom,
        unit=unit,
        full_well=full_well,
        well_top=well_top,
        well_bottom=well_bottom,
    )
    plan = window._track_plan(run)
    assembly = QcAssembly()
    assembly.interval_top = well_top if full_well else top
    assembly.interval_bottom = well_bottom if full_well else bottom
    assembly.depth_unit = unit
    assembly.full_well = full_well
    assembly.tracks_facts = tuple((spec.header, spec.column) for spec in plan)
    built = False
    try:
        _build_assembly(assembly, window, run, dataset, plan, header_lines, top, bottom, full_well)
        built = True
        return assembly
    finally:
        if not built:
            assembly.close()


def render_qc_image(
    window: object,
    interval: tuple[float, float],
    *,
    written_at: object,
    version: str,
) -> ReviewImage:
    """Draw the QC image and return its PNG bytes and facts. D109, D17, D100, D104, D105.

    The same window state, interval and ``written_at`` give the same pixels
    whatever the window's size. Off-screen widgets are closed before return,
    including when drawing fails.
    """

    assembly = assemble_qc_image(window, interval, written_at=written_at, version=version)
    try:
        image = _render_assembly(assembly)
        png = _encode_png(image)
        return ReviewImage(
            png=png,
            width=image.width(),
            height=image.height(),
            top=assembly.interval_top,
            bottom=assembly.interval_bottom,
            depth_unit=assembly.depth_unit,
            full_well=assembly.full_well,
            tracks=assembly.tracks_facts,
        )
    finally:
        assembly.close()


def _build_assembly(
    assembly: QcAssembly,
    window: object,
    run: object,
    dataset: object,
    plan: list,
    header_lines: tuple[str, ...],
    top: float,
    bottom: float,
    full_well: bool,
) -> None:
    """Create and lay out the off-screen widgets. D109."""

    from polish_ui.window import ValueAxis, _DepthColumn, _TrackSentence

    header_probe = window.coverage.draw_header_band(1)
    strip_width = max(header_probe.width(), 1)
    track_count = max(len(plan), 1)
    width = strip_width + DEPTH_AXIS_WIDTH + track_count * QC_TRACK_WIDTH
    height = QC_HEADER_HEIGHT + QC_DEPTH_PANEL_HEIGHT + QC_LEGEND_HEIGHT
    assembly.width = width
    assembly.height = height

    container = QtWidgets.QWidget()
    container.setAttribute(QtCore.Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    container.setFixedSize(width, height)
    assembly.container = container

    header = QtWidgets.QLabel("\n".join(header_lines), container)
    header.setGeometry(0, 0, width, QC_HEADER_HEIGHT)
    header.setAlignment(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignVCenter)
    header.setWordWrap(True)
    header.setStyleSheet(f"color: {AXIS_COLOUR}; background: white; padding: 8px;")

    panel = QtWidgets.QWidget(container)
    panel.setGeometry(0, QC_HEADER_HEIGHT, width, QC_DEPTH_PANEL_HEIGHT)
    panel.setStyleSheet("background: white;")

    tracks = pyqtgraph.GraphicsLayoutWidget(panel)
    tracks.setBackground("w")
    tracks.setGeometry(strip_width + DEPTH_AXIS_WIDTH, 0, track_count * QC_TRACK_WIDTH, QC_DEPTH_PANEL_HEIGHT)
    assembly.tracks = tracks

    depth_column = _DepthColumn()
    depth_column.setParent(panel)
    depth_column.setGeometry(strip_width, 0, DEPTH_AXIS_WIDTH, QC_DEPTH_PANEL_HEIGHT)
    assembly.depth_column = depth_column

    plots: list[tuple[object, int]] = []
    row_plots: list[object] = []
    notes: list[_TrackSentence] = []
    tables = load_shipped_tables()
    depths = dataset.grid.values
    for position, spec in enumerate(plan):
        value_axis = ValueAxis(bare=spec.column is None)
        plot = tracks.addPlot(row=0, col=position, axisItems={"bottom": value_axis})
        window._style_plot(plot)
        if spec.column is None:
            window._draw_placeholder(plot, spec, parent=tracks, notes=notes)
        else:
            window._draw_curve(
                plot,
                run,
                dataset,
                spec,
                depths,
                tables,
                line_width=QC_CURVE_WIDTH,
            )
            plots.append((plot, spec.column))
            plot.enableAutoRange(x=True, y=False)
            plot.vb.autoRange(padding=0.02)
        plot.invertY(True)
        plot.showGrid(x=True, y=True, alpha=0.2)
        plot.enableAutoRange(y=False)
        row_plots.append(plot)
    assembly.row_plots = row_plots
    assembly.notes = notes

    window._link_depth(
        dataset,
        top,
        bottom,
        plots=plots,
        row_plots=row_plots,
        depth_column=depth_column,
    )
    if row_plots and top != bottom:
        master = plots[0][0] if plots else row_plots[0]
        master.setYRange(top, bottom, padding=0)
        master.enableAutoRange(y=False)

    layout = tracks.ci.layout
    layout.setSpacing(0)
    layout.setContentsMargins(0, 0, 0, 0)
    for index, plot in enumerate(row_plots):
        window._set_one_track_width(plot, QC_TRACK_WIDTH, layout=layout, index=index)
    tracks.setFixedSize(track_count * QC_TRACK_WIDTH, QC_DEPTH_PANEL_HEIGHT)

    container.show()
    panel.layout()
    tracks.updateGeometry()
    depth_column.updateGeometry()
    if row_plots:
        first = window._plotting_rect(row_plots[0], tracks=tracks)
        plot_top = first.top()
        plot_bottom = first.bottom()
    else:
        plot_top = 0
        plot_bottom = QC_DEPTH_PANEL_HEIGHT - 1
    extra = COVERAGE_HEADER - plot_top
    if extra < 0:
        extra = 0
    tracks.ci.layout.setContentsMargins(0, extra, 0, 0)
    depth_column.view.ci.layout.setContentsMargins(0, extra, 0, 0)
    tracks.ci.layout.activate()
    depth_column.view.ci.layout.activate()
    if row_plots:
        first = window._plotting_rect(row_plots[0], tracks=tracks)
        plot_top = first.top()
        plot_bottom = first.bottom()
    else:
        plot_top = 0
        plot_bottom = QC_DEPTH_PANEL_HEIGHT - 1
    assembly.plot_top = plot_top
    assembly.plot_bottom = plot_bottom
    body_height = max(plot_bottom - plot_top + 1, 1)
    header_height = max(plot_top, 1)

    strip_header = QtWidgets.QLabel(panel)
    header_image = window.coverage.draw_header_band(header_height)
    strip_header.setPixmap(QtGui.QPixmap.fromImage(header_image))
    strip_header.setGeometry(0, 0, strip_width, header_height)
    assembly.strip_header = strip_header

    strip_body = QtWidgets.QLabel(panel)
    frame_low = None if full_well else top
    frame_high = None if full_well else bottom
    body_image = window.coverage.draw_body(body_height, frame_low, frame_high)
    strip_body.setPixmap(QtGui.QPixmap.fromImage(body_image))
    strip_body.setGeometry(0, plot_top, strip_width, body_height)
    assembly.strip_body = strip_body

    window._place_placeholder_notes(notes=notes, tracks=tracks)

    legend = _QcLegend(container)
    legend.setGeometry(0, QC_HEADER_HEIGHT + QC_DEPTH_PANEL_HEIGHT, width, QC_LEGEND_HEIGHT)
    header.show()
    panel.show()
    strip_header.show()
    strip_body.show()
    depth_column.show()
    tracks.show()
    legend.show()
    container.show()


def _render_assembly(assembly: QcAssembly) -> QtGui.QImage:
    """Render the containing widget into a QImage at device pixel ratio 1. D109."""

    container = assembly.container
    if container is None:
        raise QcImageFailed("The QC image could not be drawn. Nothing was written.")
    image = QtGui.QImage(assembly.width, assembly.height, QtGui.QImage.Format.Format_ARGB32)
    if image.isNull():
        raise QcImageFailed("The QC image could not be drawn. Nothing was written.")
    image.setDevicePixelRatio(1.0)
    image.fill(QtGui.QColor("white"))
    painter = QtGui.QPainter(image)
    if not painter.isActive():
        raise QcImageFailed("The QC image could not be drawn. Nothing was written.")
    container.render(painter, QtCore.QPoint())
    painter.end()
    if image.isNull():
        raise QcImageFailed("The QC image could not be drawn. Nothing was written.")
    return image


def _encode_png(image: QtGui.QImage) -> bytes:
    """PNG bytes of ``image``. D109."""

    buffer = QtCore.QBuffer()
    buffer.open(QtCore.QIODevice.OpenModeFlag.WriteOnly)
    if not image.save(buffer, "PNG"):
        raise QcImageFailed("The QC image could not be drawn. Nothing was written.")
    payload = bytes(buffer.data())
    if not payload:
        raise QcImageFailed("The QC image could not be drawn. Nothing was written.")
    return payload


class _QcLegend(QtWidgets.QWidget):
    """Coverage legend, the x-mark sentence, and the empty-slot sentence, side by side. D109, D104, D100."""

    def __init__(self, parent: QtWidgets.QWidget) -> None:
        super().__init__(parent)
        self.setAutoFillBackground(True)
        palette = self.palette()
        palette.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor("white"))
        self.setPalette(palette)

    def paintEvent(self, _event: QtGui.QPaintEvent) -> None:
        painter = QtGui.QPainter(self)
        painter.fillRect(self.rect(), QtGui.QColor("white"))
        entries = list(_legend_entries())
        extras = (
            ("x", wording.INVALID_VALUE_MARK),
            ("empty", wording.EMPTY_SLOT_IS_NOT_OUTSIDE),
        )
        items: list[tuple[str, str, QtGui.QImage | None]] = [
            (kind, text, _swatch_image(kind)) for kind, text in entries
        ]
        items.append(("x", extras[0][1], None))
        items.append(("empty", extras[1][1], None))
        metrics = QtGui.QFontMetrics(self.font())
        x = 8
        y = 8
        row_h = 28
        for kind, text, swatch in items:
            if swatch is not None:
                painter.drawImage(x, y + 6, swatch)
                painter.setPen(QtGui.QColor(AXIS_COLOUR))
                if kind != "gutter":
                    painter.drawRect(x, y + 6, swatch.width() - 1, swatch.height() - 1)
                text_x = x + swatch.width() + 6
            elif kind == "x":
                painter.setPen(QtGui.QPen(QtGui.QColor(AXIS_COLOUR), 2))
                painter.drawLine(x + 2, y + 8, x + 14, y + 20)
                painter.drawLine(x + 14, y + 8, x + 2, y + 20)
                text_x = x + 22
            else:
                painter.setPen(QtGui.QPen(QtGui.QColor("#D0D0D0")))
                painter.drawRect(x, y + 6, 16, 12)
                text_x = x + 22
            painter.setPen(QtGui.QColor(AXIS_COLOUR))
            text_w = metrics.horizontalAdvance(text) + 8
            painter.drawText(text_x, y, text_w, row_h, int(QtCore.Qt.AlignmentFlag.AlignVCenter), text)
            x = text_x + text_w + 12
            if x > self.width() - 40:
                x = 8
                y += row_h
        painter.end()
