"""POLISH interface shell. It imports polish/; polish/ never imports it. D14, D71, D81.

The shell runs Stages 0-4. Decisions go through polish.decisions. The coverage
strip, the log tracks, batch review, staleness, and the refusals tab are built.
Export review is the reserved strip and a third tab of the queue region. Keys come from polish_ui.keymap.
"""

import os

# pyqtgraph picks the first Qt binding it finds and tries PyQt6 before
# PySide6. This package is written against PySide6, so name it before
# pyqtgraph is imported anywhere.
os.environ["PYQTGRAPH_QT_LIB"] = "PySide6"
