"""Plain style constants for the shell. P18.7, UXC5, D104.

Colour encodes curve identity only, and only through curve_colours.py (D72).
A stack has no single curve colour; that grey is STACK_COLOUR (D72, D104).
The coverage strip is COVERAGE_WIDTH wide and sits in one row with the log
tracks, so the tracks gain the height the old coverage band used.
TABLE_HEIGHT stays 138. COVERAGE_HEADER is the strip's header band. The
legend and the horizontal scrollbar keep their own heights, and the scrollbar
is reserved so the drawing area does not change height when the columns scroll.
"""

from __future__ import annotations

# Track title and axis. A long mnemonic is shortened in the title only.
# Tracks share the track area equally and are at least TRACK_MIN_WIDTH. D105.
# Depth values are not in a track. They sit in a column of this width, to the
# left of the scrolling tracks, wide enough for a depth near 12000 and the
# "Depth (unit)" label. D105.
TITLE_CHARS = 18
TRACK_MIN_WIDTH = 60
DEPTH_AXIS_WIDTH = 88
CURVE_WIDTH = 1.5
AXIS_COLOUR = "#000000"

# An empty slot is grey italics with a light grey outline, so it is not read
# as outside the logged interval. These are not curve colours. D105, D72.
EMPTY_SLOT_INK = "#808080"
EMPTY_SLOT_OUTLINE = "#D0D0D0"

# Fixed regions. Widths keep the depth view from moving when the queue is hidden.
RAIL_WIDTH = 210
QUEUE_WIDTH = 440

# The curve table stays at this height. The coverage strip is beside the
# tracks, not above the table, so this number does not depend on the strip.
TABLE_HEIGHT = 138
EXPORT_HEIGHT = 72
DETAIL_HEIGHT = 200

# Going to an item widens a short interval to this many depth steps. UXC5.
# It is a view length, not a petrophysical threshold.
GO_TO_MIN_SAMPLES = 200

# Coverage strip. It shares the tracks' row and does not take table height.
COVERAGE_WIDTH = 200
COVERAGE_HEADER = 64
COVERAGE_GUTTER = 3
COVERAGE_MIN_COLUMN = 12

# QC image. Fixed pixel sizes, device pixel ratio 1. D109.
QC_HEADER_HEIGHT = 200
QC_DEPTH_PANEL_HEIGHT = 2400
QC_LEGEND_HEIGHT = 160
QC_TRACK_WIDTH = 180
QC_CURVE_WIDTH = 2
