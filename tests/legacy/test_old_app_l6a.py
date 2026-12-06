"""Every legacy view, in both display modes, on the trap well.

The monolith is not imported. tests/legacy/old_app_host.py compiles the load,
run, and draw methods. Each cell is one view, one mode, one state, and one
picked curve. A cell that fails is marked strict xfail on that cell alone.

States are built once. Each cell restores its state before drawing, so a
failure cannot change the next cell.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning

from tests.legacy import old_app_host as hostmod
from tests.legacy import test_old_app_l5c as l5c

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

_FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
_TRAP = _FIXTURES / "l6_trap_well.las"
_PARTNER = _FIXTURES / "l6_trap_well_partner.las"

# The thirteen types in ui/visualization_tab.py.
VIEWS = (
    "single_curve",
    "single_curve_comparison",
    "comparison",
    "uncertainty",
    "quality_metrics",
    "correlation_matrix",
    "scatter_plot",
    "3d_visualization",
    "multi_curve",
    "log_display",
    "unprocessed_curves",
    "quality_overview",
    "histogram",
)
MODES = ("popup", "embedded")
STATES = ("loaded", "default", "rename_off", "metres", "standardize", "switched")

_NUMBER = re.compile(r"(?<![A-Za-z0-9_])[-+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?")
_DEPTH_NAMES = ("DEPT", "DEPTH", "MD", "TVD", "TVDSS")

# Filled after the matrix is run. One reason per failing cell.
_XFAILS: dict[tuple[str, str, str, str], str] = {
    ('single_curve', 'popup', 'switched', 'renamed_gaps'): "single_curve popup switched pick RHOZ: processed column for RHOZ is absent after the run",
    ('single_curve', 'popup', 'switched', 'unrenamed'): "single_curve popup switched pick GR: processed column for GR is absent after the run",
    ('single_curve', 'popup', 'switched', 'percent'): "single_curve popup switched pick NPOR: processed column for NPOR is absent after the run",
    ('single_curve', 'embedded', 'switched', 'renamed_gaps'): "single_curve embedded switched pick RHOZ: processed column for RHOZ is absent after the run",
    ('single_curve', 'embedded', 'switched', 'unrenamed'): "single_curve embedded switched pick GR: processed column for GR is absent after the run",
    ('single_curve', 'embedded', 'switched', 'percent'): "single_curve embedded switched pick NPOR: processed column for NPOR is absent after the run",
    ('single_curve_comparison', 'popup', 'switched', 'renamed_gaps'): "single_curve_comparison popup switched pick RHOZ: processed column for RHOZ is absent after the run",
    ('single_curve_comparison', 'popup', 'switched', 'unrenamed'): "single_curve_comparison popup switched pick GR: processed column for GR is absent after the run",
    ('single_curve_comparison', 'popup', 'switched', 'percent'): "single_curve_comparison popup switched pick NPOR: processed column for NPOR is absent after the run",
    ('single_curve_comparison', 'embedded', 'switched', 'renamed_gaps'): "single_curve_comparison embedded switched pick RHOZ: processed column for RHOZ is absent after the run",
    ('single_curve_comparison', 'embedded', 'switched', 'unrenamed'): "single_curve_comparison embedded switched pick GR: processed column for GR is absent after the run",
    ('single_curve_comparison', 'embedded', 'switched', 'percent'): "single_curve_comparison embedded switched pick NPOR: processed column for NPOR is absent after the run",
    ('comparison', 'popup', 'switched', 'renamed_gaps'): "comparison popup switched pick RHOZ: processed column for RHOZ is absent after the run",
    ('comparison', 'popup', 'switched', 'unrenamed'): "comparison popup switched pick GR: processed column for GR is absent after the run",
    ('comparison', 'popup', 'switched', 'percent'): "comparison popup switched pick NPOR: processed column for NPOR is absent after the run",
    ('comparison', 'embedded', 'default', 'renamed_gaps'): "comparison embedded default pick RHOZ: processed trace of RHOZ was not drawn (Unprocessed Data: RHOZ)",
    ('comparison', 'embedded', 'default', 'unrenamed'): "comparison embedded default pick GR: numbers the run did not calculate: 14.303 in 'Original Statistics: Min: 35.001 Max: 74.999 Mean: 54.884 Std: 14.303 Missing: 3.0%'; 14.106 in 'Processed Statistics: Min: 35.001 Max: 74.999 Mean: 54.998 Std: 14.106 Missing: 0.0%'",
    ('comparison', 'embedded', 'default', 'percent'): "comparison embedded default pick NPOR: processed trace of NPOR was not drawn (Unprocessed Data: NPOR)",
    ('comparison', 'embedded', 'rename_off', 'renamed_gaps'): "comparison embedded rename_off pick RHOZ: numbers the run did not calculate: 0.087 in 'Original Statistics: Min: 2.330 Max: 2.570 Mean: 2.440 Std: 0.087 Missing: 65.0%'; 0.087 in 'Processed Statistics: Min: 2.330 Max: 2.570 Mean: 2.436 Std: 0.087 Missing: 63.0%'",
    ('comparison', 'embedded', 'rename_off', 'unrenamed'): "comparison embedded rename_off pick GR: numbers the run did not calculate: 14.303 in 'Original Statistics: Min: 35.001 Max: 74.999 Mean: 54.884 Std: 14.303 Missing: 3.0%'; 14.106 in 'Processed Statistics: Min: 35.001 Max: 74.999 Mean: 54.998 Std: 14.106 Missing: 0.0%'",
    ('comparison', 'embedded', 'rename_off', 'percent'): "comparison embedded rename_off pick NPOR: numbers the run did not calculate: 0.042 in 'Original Statistics: Min: 0.160 Max: 0.280 Mean: 0.225 Std: 0.042 Missing: 12.5%'; 0.043 in 'Processed Statistics: Min: 0.160 Max: 0.280 Mean: 0.220 Std: 0.043 Missing: 5.0%'",
    ('comparison', 'embedded', 'metres', 'renamed_gaps'): "comparison embedded metres pick RHOZ: processed trace of RHOZ was not drawn (Unprocessed Data: RHOZ)",
    ('comparison', 'embedded', 'metres', 'unrenamed'): "comparison embedded metres pick GR: numbers the run did not calculate: 14.303 in 'Original Statistics: Min: 35.001 Max: 74.999 Mean: 54.884 Std: 14.303 Missing: 3.0%'; 14.106 in 'Processed Statistics: Min: 35.001 Max: 74.999 Mean: 54.998 Std: 14.106 Missing: 0.0%'",
    ('comparison', 'embedded', 'metres', 'percent'): "comparison embedded metres pick NPOR: processed trace of NPOR was not drawn (Unprocessed Data: NPOR)",
    ('comparison', 'embedded', 'standardize', 'renamed_gaps'): "comparison embedded standardize pick RHOZ: processed trace of RHOZ was not drawn (Unprocessed Data: RHOZ)",
    ('comparison', 'embedded', 'standardize', 'unrenamed'): "comparison embedded standardize pick GR: numbers the run did not calculate: 14.303 in 'Original Statistics: Min: 35.001 Max: 74.999 Mean: 54.884 Std: 14.303 Missing: 3.0%'; 14.106 in 'Processed Statistics: Min: 35.001 Max: 74.999 Mean: 54.998 Std: 14.106 Missing: 0.0%'",
    ('comparison', 'embedded', 'standardize', 'percent'): "comparison embedded standardize pick NPOR: processed trace of NPOR was not drawn (Unprocessed Data: NPOR)",
    ('comparison', 'embedded', 'switched', 'renamed_gaps'): "comparison embedded switched pick RHOZ: processed column for RHOZ is absent after the run",
    ('comparison', 'embedded', 'switched', 'unrenamed'): "comparison embedded switched pick GR: processed column for GR is absent after the run",
    ('comparison', 'embedded', 'switched', 'percent'): "comparison embedded switched pick NPOR: processed column for NPOR is absent after the run",
    ('uncertainty', 'popup', 'switched', 'renamed_gaps'): "uncertainty popup switched pick RHOZ: processed column for RHOZ is absent after the run",
    ('uncertainty', 'popup', 'switched', 'unrenamed'): "uncertainty popup switched pick GR: processed column for GR is absent after the run",
    ('uncertainty', 'popup', 'switched', 'percent'): "uncertainty popup switched pick NPOR: processed column for NPOR is absent after the run",
    ('uncertainty', 'embedded', 'default', 'renamed_gaps'): "uncertainty embedded default pick RHOZ: processed trace of RHOZ was not drawn (Unprocessed Data: RHOZ)",
    ('uncertainty', 'embedded', 'default', 'percent'): "uncertainty embedded default pick NPOR: processed trace of NPOR was not drawn (Unprocessed Data: NPOR)",
    ('uncertainty', 'embedded', 'metres', 'renamed_gaps'): "uncertainty embedded metres pick RHOZ: processed trace of RHOZ was not drawn (Unprocessed Data: RHOZ)",
    ('uncertainty', 'embedded', 'metres', 'percent'): "uncertainty embedded metres pick NPOR: processed trace of NPOR was not drawn (Unprocessed Data: NPOR)",
    ('uncertainty', 'embedded', 'standardize', 'renamed_gaps'): "uncertainty embedded standardize pick RHOZ: processed trace of RHOZ was not drawn (Unprocessed Data: RHOZ)",
    ('uncertainty', 'embedded', 'standardize', 'percent'): "uncertainty embedded standardize pick NPOR: processed trace of NPOR was not drawn (Unprocessed Data: NPOR)",
    ('uncertainty', 'embedded', 'switched', 'renamed_gaps'): "uncertainty embedded switched pick RHOZ: processed column for RHOZ is absent after the run",
    ('uncertainty', 'embedded', 'switched', 'unrenamed'): "uncertainty embedded switched pick GR: processed column for GR is absent after the run",
    ('uncertainty', 'embedded', 'switched', 'percent'): "uncertainty embedded switched pick NPOR: processed column for NPOR is absent after the run",
    ('quality_metrics', 'popup', 'default', 'renamed_gaps'): "quality_metrics popup default pick RHOZ: processed trace of RHOZ was not drawn (Quality Metrics Dashboard); numbers the run did not calculate: 100.0 in '100.0%'; 37.0 in '37.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; and 12 more",
    ('quality_metrics', 'popup', 'default', 'unrenamed'): "quality_metrics popup default pick GR: processed trace of GR was not drawn (Quality Metrics Dashboard); numbers the run did not calculate: 100.0 in '100.0%'; 37.0 in '37.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; and 12 more",
    ('quality_metrics', 'popup', 'default', 'percent'): "quality_metrics popup default pick NPOR: processed trace of NPOR was not drawn (Quality Metrics Dashboard); numbers the run did not calculate: 100.0 in '100.0%'; 37.0 in '37.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; and 12 more",
    ('quality_metrics', 'popup', 'rename_off', 'renamed_gaps'): "quality_metrics popup rename_off pick RHOZ: processed trace of RHOZ was not drawn (Quality Metrics Dashboard); numbers the run did not calculate: 100.0 in '100.0%'; 37.0 in '37.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; and 12 more",
    ('quality_metrics', 'popup', 'rename_off', 'unrenamed'): "quality_metrics popup rename_off pick GR: processed trace of GR was not drawn (Quality Metrics Dashboard); numbers the run did not calculate: 100.0 in '100.0%'; 37.0 in '37.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; and 12 more",
    ('quality_metrics', 'popup', 'rename_off', 'percent'): "quality_metrics popup rename_off pick NPOR: processed trace of NPOR was not drawn (Quality Metrics Dashboard); numbers the run did not calculate: 100.0 in '100.0%'; 37.0 in '37.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; and 12 more",
    ('quality_metrics', 'popup', 'metres', 'renamed_gaps'): "quality_metrics popup metres pick RHOZ: processed trace of RHOZ was not drawn (Quality Metrics Dashboard); numbers the run did not calculate: 100.0 in '100.0%'; 37.0 in '37.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; and 12 more",
    ('quality_metrics', 'popup', 'metres', 'unrenamed'): "quality_metrics popup metres pick GR: processed trace of GR was not drawn (Quality Metrics Dashboard); numbers the run did not calculate: 100.0 in '100.0%'; 37.0 in '37.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; and 12 more",
    ('quality_metrics', 'popup', 'metres', 'percent'): "quality_metrics popup metres pick NPOR: processed trace of NPOR was not drawn (Quality Metrics Dashboard); numbers the run did not calculate: 100.0 in '100.0%'; 37.0 in '37.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; and 12 more",
    ('quality_metrics', 'popup', 'standardize', 'renamed_gaps'): "quality_metrics popup standardize pick RHOZ: processed trace of RHOZ was not drawn (Quality Metrics Dashboard); numbers the run did not calculate: 100.0 in '100.0%'; 37.0 in '37.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; and 12 more",
    ('quality_metrics', 'popup', 'standardize', 'unrenamed'): "quality_metrics popup standardize pick GR: processed trace of GR was not drawn (Quality Metrics Dashboard); numbers the run did not calculate: 100.0 in '100.0%'; 37.0 in '37.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; and 12 more",
    ('quality_metrics', 'popup', 'standardize', 'percent'): "quality_metrics popup standardize pick NPOR: processed trace of NPOR was not drawn (Quality Metrics Dashboard); numbers the run did not calculate: 100.0 in '100.0%'; 37.0 in '37.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; 100.0 in '100.0%'; and 12 more",
    ('quality_metrics', 'popup', 'switched', 'renamed_gaps'): "quality_metrics popup switched pick RHOZ: processed column for RHOZ is absent after the run",
    ('quality_metrics', 'popup', 'switched', 'unrenamed'): "quality_metrics popup switched pick GR: processed column for GR is absent after the run",
    ('quality_metrics', 'popup', 'switched', 'percent'): "quality_metrics popup switched pick NPOR: processed column for NPOR is absent after the run",
    ('quality_metrics', 'embedded', 'default', 'renamed_gaps'): "quality_metrics embedded default pick RHOZ: processed trace of RHOZ was not drawn (Unprocessed Data: RHOZ)",
    ('quality_metrics', 'embedded', 'default', 'unrenamed'): "quality_metrics embedded default pick GR: no figure was drawn",
    ('quality_metrics', 'embedded', 'default', 'percent'): "quality_metrics embedded default pick NPOR: processed trace of NPOR was not drawn (Unprocessed Data: NPOR)",
    ('quality_metrics', 'embedded', 'rename_off', 'renamed_gaps'): "quality_metrics embedded rename_off pick RHOZ: no figure was drawn",
    ('quality_metrics', 'embedded', 'rename_off', 'unrenamed'): "quality_metrics embedded rename_off pick GR: no figure was drawn",
    ('quality_metrics', 'embedded', 'rename_off', 'percent'): "quality_metrics embedded rename_off pick NPOR: no figure was drawn",
    ('quality_metrics', 'embedded', 'metres', 'renamed_gaps'): "quality_metrics embedded metres pick RHOZ: processed trace of RHOZ was not drawn (Unprocessed Data: RHOZ)",
    ('quality_metrics', 'embedded', 'metres', 'unrenamed'): "quality_metrics embedded metres pick GR: no figure was drawn",
    ('quality_metrics', 'embedded', 'metres', 'percent'): "quality_metrics embedded metres pick NPOR: processed trace of NPOR was not drawn (Unprocessed Data: NPOR)",
    ('quality_metrics', 'embedded', 'standardize', 'renamed_gaps'): "quality_metrics embedded standardize pick RHOZ: processed trace of RHOZ was not drawn (Unprocessed Data: RHOZ)",
    ('quality_metrics', 'embedded', 'standardize', 'unrenamed'): "quality_metrics embedded standardize pick GR: no figure was drawn",
    ('quality_metrics', 'embedded', 'standardize', 'percent'): "quality_metrics embedded standardize pick NPOR: processed trace of NPOR was not drawn (Unprocessed Data: NPOR)",
    ('quality_metrics', 'embedded', 'switched', 'renamed_gaps'): "quality_metrics embedded switched pick RHOZ: processed column for RHOZ is absent after the run",
    ('quality_metrics', 'embedded', 'switched', 'unrenamed'): "quality_metrics embedded switched pick GR: processed column for GR is absent after the run",
    ('quality_metrics', 'embedded', 'switched', 'percent'): "quality_metrics embedded switched pick NPOR: processed column for NPOR is absent after the run",
    ('correlation_matrix', 'popup', 'default', 'renamed_gaps'): "correlation_matrix popup default pick RHOZ: processed trace of RHOZ was not drawn (Curve Correlation Matrix)",
    ('correlation_matrix', 'popup', 'default', 'unrenamed'): "correlation_matrix popup default pick GR: processed trace of GR was not drawn (Curve Correlation Matrix)",
    ('correlation_matrix', 'popup', 'default', 'percent'): "correlation_matrix popup default pick NPOR: processed trace of NPOR was not drawn (Curve Correlation Matrix)",
    ('correlation_matrix', 'popup', 'rename_off', 'renamed_gaps'): "correlation_matrix popup rename_off pick RHOZ: processed trace of RHOZ was not drawn (Curve Correlation Matrix)",
    ('correlation_matrix', 'popup', 'rename_off', 'unrenamed'): "correlation_matrix popup rename_off pick GR: processed trace of GR was not drawn (Curve Correlation Matrix)",
    ('correlation_matrix', 'popup', 'rename_off', 'percent'): "correlation_matrix popup rename_off pick NPOR: processed trace of NPOR was not drawn (Curve Correlation Matrix)",
    ('correlation_matrix', 'popup', 'metres', 'renamed_gaps'): "correlation_matrix popup metres pick RHOZ: processed trace of RHOZ was not drawn (Curve Correlation Matrix)",
    ('correlation_matrix', 'popup', 'metres', 'unrenamed'): "correlation_matrix popup metres pick GR: processed trace of GR was not drawn (Curve Correlation Matrix)",
    ('correlation_matrix', 'popup', 'metres', 'percent'): "correlation_matrix popup metres pick NPOR: processed trace of NPOR was not drawn (Curve Correlation Matrix)",
    ('correlation_matrix', 'popup', 'standardize', 'renamed_gaps'): "correlation_matrix popup standardize pick RHOZ: processed trace of RHOZ was not drawn (Curve Correlation Matrix)",
    ('correlation_matrix', 'popup', 'standardize', 'unrenamed'): "correlation_matrix popup standardize pick GR: processed trace of GR was not drawn (Curve Correlation Matrix)",
    ('correlation_matrix', 'popup', 'standardize', 'percent'): "correlation_matrix popup standardize pick NPOR: processed trace of NPOR was not drawn (Curve Correlation Matrix)",
    ('correlation_matrix', 'popup', 'switched', 'renamed_gaps'): "correlation_matrix popup switched pick RHOZ: processed column for RHOZ is absent after the run",
    ('correlation_matrix', 'popup', 'switched', 'unrenamed'): "correlation_matrix popup switched pick GR: processed column for GR is absent after the run",
    ('correlation_matrix', 'popup', 'switched', 'percent'): "correlation_matrix popup switched pick NPOR: processed column for NPOR is absent after the run",
    ('correlation_matrix', 'embedded', 'default', 'renamed_gaps'): "correlation_matrix embedded default pick RHOZ: processed trace of RHOZ was not drawn (Unprocessed Data: RHOZ)",
    ('correlation_matrix', 'embedded', 'default', 'unrenamed'): "correlation_matrix embedded default pick GR: processed trace of GR was not drawn (Curve Correlation Matrix)",
    ('correlation_matrix', 'embedded', 'default', 'percent'): "correlation_matrix embedded default pick NPOR: processed trace of NPOR was not drawn (Unprocessed Data: NPOR)",
    ('correlation_matrix', 'embedded', 'rename_off', 'renamed_gaps'): "correlation_matrix embedded rename_off pick RHOZ: processed trace of RHOZ was not drawn (Curve Correlation Matrix)",
    ('correlation_matrix', 'embedded', 'rename_off', 'unrenamed'): "correlation_matrix embedded rename_off pick GR: processed trace of GR was not drawn (Curve Correlation Matrix)",
    ('correlation_matrix', 'embedded', 'rename_off', 'percent'): "correlation_matrix embedded rename_off pick NPOR: processed trace of NPOR was not drawn (Curve Correlation Matrix)",
    ('correlation_matrix', 'embedded', 'metres', 'renamed_gaps'): "correlation_matrix embedded metres pick RHOZ: processed trace of RHOZ was not drawn (Unprocessed Data: RHOZ)",
    ('correlation_matrix', 'embedded', 'metres', 'unrenamed'): "correlation_matrix embedded metres pick GR: processed trace of GR was not drawn (Curve Correlation Matrix)",
    ('correlation_matrix', 'embedded', 'metres', 'percent'): "correlation_matrix embedded metres pick NPOR: processed trace of NPOR was not drawn (Unprocessed Data: NPOR)",
    ('correlation_matrix', 'embedded', 'standardize', 'renamed_gaps'): "correlation_matrix embedded standardize pick RHOZ: processed trace of RHOZ was not drawn (Unprocessed Data: RHOZ)",
    ('correlation_matrix', 'embedded', 'standardize', 'unrenamed'): "correlation_matrix embedded standardize pick GR: processed trace of GR was not drawn (Curve Correlation Matrix)",
    ('correlation_matrix', 'embedded', 'standardize', 'percent'): "correlation_matrix embedded standardize pick NPOR: processed trace of NPOR was not drawn (Unprocessed Data: NPOR)",
    ('correlation_matrix', 'embedded', 'switched', 'renamed_gaps'): "correlation_matrix embedded switched pick RHOZ: processed column for RHOZ is absent after the run",
    ('correlation_matrix', 'embedded', 'switched', 'unrenamed'): "correlation_matrix embedded switched pick GR: processed column for GR is absent after the run",
    ('correlation_matrix', 'embedded', 'switched', 'percent'): "correlation_matrix embedded switched pick NPOR: processed column for NPOR is absent after the run",
    ('scatter_plot', 'popup', 'switched', 'renamed_gaps'): "scatter_plot popup switched pick RHOZ: processed column for RHOZ is absent after the run",
    ('scatter_plot', 'popup', 'switched', 'unrenamed'): "scatter_plot popup switched pick GR: processed column for GR is absent after the run",
    ('scatter_plot', 'popup', 'switched', 'percent'): "scatter_plot popup switched pick NPOR: processed column for NPOR is absent after the run",
    ('scatter_plot', 'embedded', 'default', 'renamed_gaps'): "scatter_plot embedded default pick RHOZ: processed trace of RHOZ was not drawn (Unprocessed Data: RHOZ)",
    ('scatter_plot', 'embedded', 'default', 'unrenamed'): "scatter_plot embedded default pick GR: processed trace of GR was not drawn (GR (GAPI))",
    ('scatter_plot', 'embedded', 'default', 'percent'): "scatter_plot embedded default pick NPOR: processed trace of NPOR was not drawn (Unprocessed Data: NPOR)",
    ('scatter_plot', 'embedded', 'rename_off', 'unrenamed'): "scatter_plot embedded rename_off pick GR: processed trace of GR was not drawn (GR (GAPI))",
    ('scatter_plot', 'embedded', 'rename_off', 'percent'): "scatter_plot embedded rename_off pick NPOR: processed trace of NPOR was not drawn (NPOR (v/v))",
    ('scatter_plot', 'embedded', 'metres', 'renamed_gaps'): "scatter_plot embedded metres pick RHOZ: processed trace of RHOZ was not drawn (Unprocessed Data: RHOZ)",
    ('scatter_plot', 'embedded', 'metres', 'unrenamed'): "scatter_plot embedded metres pick GR: processed trace of GR was not drawn (GR (GAPI))",
    ('scatter_plot', 'embedded', 'metres', 'percent'): "scatter_plot embedded metres pick NPOR: processed trace of NPOR was not drawn (Unprocessed Data: NPOR)",
    ('scatter_plot', 'embedded', 'standardize', 'renamed_gaps'): "scatter_plot embedded standardize pick RHOZ: processed trace of RHOZ was not drawn (Unprocessed Data: RHOZ)",
    ('scatter_plot', 'embedded', 'standardize', 'unrenamed'): "scatter_plot embedded standardize pick GR: processed trace of GR was not drawn (GR (GAPI))",
    ('scatter_plot', 'embedded', 'standardize', 'percent'): "scatter_plot embedded standardize pick NPOR: processed trace of NPOR was not drawn (Unprocessed Data: NPOR)",
    ('scatter_plot', 'embedded', 'switched', 'renamed_gaps'): "scatter_plot embedded switched pick RHOZ: processed column for RHOZ is absent after the run",
    ('scatter_plot', 'embedded', 'switched', 'unrenamed'): "scatter_plot embedded switched pick GR: processed column for GR is absent after the run",
    ('scatter_plot', 'embedded', 'switched', 'percent'): "scatter_plot embedded switched pick NPOR: processed column for NPOR is absent after the run",
    ('3d_visualization', 'popup', 'default', 'unrenamed'): "3d_visualization popup default pick GR: processed trace of GR was not drawn (3D Plot: GR vs RHOZ vs Depth)",
    ('3d_visualization', 'popup', 'default', 'percent'): "3d_visualization popup default pick NPOR: processed trace of NPOR was not drawn (3D Plot: NPOR vs RHOZ vs Depth)",
    ('3d_visualization', 'popup', 'rename_off', 'unrenamed'): "3d_visualization popup rename_off pick GR: processed trace of GR was not drawn (3D Plot: GR vs RHOZ vs Depth)",
    ('3d_visualization', 'popup', 'rename_off', 'percent'): "3d_visualization popup rename_off pick NPOR: processed trace of NPOR was not drawn (3D Plot: NPOR vs RHOZ vs Depth)",
    ('3d_visualization', 'popup', 'metres', 'unrenamed'): "3d_visualization popup metres pick GR: processed trace of GR was not drawn (3D Plot: GR vs RHOZ vs Depth)",
    ('3d_visualization', 'popup', 'metres', 'percent'): "3d_visualization popup metres pick NPOR: processed trace of NPOR was not drawn (3D Plot: NPOR vs RHOZ vs Depth)",
    ('3d_visualization', 'popup', 'standardize', 'unrenamed'): "3d_visualization popup standardize pick GR: processed trace of GR was not drawn (3D Plot: GR vs RHOZ vs Depth)",
    ('3d_visualization', 'popup', 'standardize', 'percent'): "3d_visualization popup standardize pick NPOR: processed trace of NPOR was not drawn (3D Plot: NPOR vs RHOZ vs Depth)",
    ('3d_visualization', 'popup', 'switched', 'renamed_gaps'): "3d_visualization popup switched pick RHOZ: processed column for RHOZ is absent after the run",
    ('3d_visualization', 'popup', 'switched', 'unrenamed'): "3d_visualization popup switched pick GR: processed column for GR is absent after the run",
    ('3d_visualization', 'popup', 'switched', 'percent'): "3d_visualization popup switched pick NPOR: processed column for NPOR is absent after the run",
    ('3d_visualization', 'embedded', 'default', 'renamed_gaps'): "3d_visualization embedded default pick RHOZ: processed trace of RHOZ was not drawn (Unprocessed Data: RHOZ)",
    ('3d_visualization', 'embedded', 'default', 'unrenamed'): "3d_visualization embedded default pick GR: processed trace of GR was not drawn (3D Plot: GR vs RHOZ vs Depth)",
    ('3d_visualization', 'embedded', 'default', 'percent'): "3d_visualization embedded default pick NPOR: processed trace of NPOR was not drawn (Unprocessed Data: NPOR)",
    ('3d_visualization', 'embedded', 'rename_off', 'unrenamed'): "3d_visualization embedded rename_off pick GR: processed trace of GR was not drawn (3D Plot: GR vs RHOZ vs Depth)",
    ('3d_visualization', 'embedded', 'rename_off', 'percent'): "3d_visualization embedded rename_off pick NPOR: processed trace of NPOR was not drawn (3D Plot: NPOR vs RHOZ vs Depth)",
    ('3d_visualization', 'embedded', 'metres', 'renamed_gaps'): "3d_visualization embedded metres pick RHOZ: processed trace of RHOZ was not drawn (Unprocessed Data: RHOZ)",
    ('3d_visualization', 'embedded', 'metres', 'unrenamed'): "3d_visualization embedded metres pick GR: processed trace of GR was not drawn (3D Plot: GR vs RHOZ vs Depth)",
    ('3d_visualization', 'embedded', 'metres', 'percent'): "3d_visualization embedded metres pick NPOR: processed trace of NPOR was not drawn (Unprocessed Data: NPOR)",
    ('3d_visualization', 'embedded', 'standardize', 'renamed_gaps'): "3d_visualization embedded standardize pick RHOZ: processed trace of RHOZ was not drawn (Unprocessed Data: RHOZ)",
    ('3d_visualization', 'embedded', 'standardize', 'unrenamed'): "3d_visualization embedded standardize pick GR: processed trace of GR was not drawn (3D Plot: GR vs RHOZ vs Depth)",
    ('3d_visualization', 'embedded', 'standardize', 'percent'): "3d_visualization embedded standardize pick NPOR: processed trace of NPOR was not drawn (Unprocessed Data: NPOR)",
    ('3d_visualization', 'embedded', 'switched', 'renamed_gaps'): "3d_visualization embedded switched pick RHOZ: processed column for RHOZ is absent after the run",
    ('3d_visualization', 'embedded', 'switched', 'unrenamed'): "3d_visualization embedded switched pick GR: processed column for GR is absent after the run",
    ('3d_visualization', 'embedded', 'switched', 'percent'): "3d_visualization embedded switched pick NPOR: processed column for NPOR is absent after the run",
    ('multi_curve', 'popup', 'default', 'renamed_gaps'): "multi_curve popup default pick RHOZ: processed trace of RHOZ was not drawn (Multi-Curve Display)",
    ('multi_curve', 'popup', 'default', 'unrenamed'): "multi_curve popup default pick GR: processed trace of GR was not drawn (Multi-Curve Display)",
    ('multi_curve', 'popup', 'default', 'percent'): "multi_curve popup default pick NPOR: processed trace of NPOR was not drawn (Multi-Curve Display)",
    ('multi_curve', 'popup', 'rename_off', 'renamed_gaps'): "multi_curve popup rename_off pick RHOZ: processed trace of RHOZ was not drawn (Multi-Curve Display)",
    ('multi_curve', 'popup', 'rename_off', 'unrenamed'): "multi_curve popup rename_off pick GR: processed trace of GR was not drawn (Multi-Curve Display)",
    ('multi_curve', 'popup', 'rename_off', 'percent'): "multi_curve popup rename_off pick NPOR: processed trace of NPOR was not drawn (Multi-Curve Display)",
    ('multi_curve', 'popup', 'metres', 'renamed_gaps'): "multi_curve popup metres pick RHOZ: processed trace of RHOZ was not drawn (Multi-Curve Display)",
    ('multi_curve', 'popup', 'metres', 'unrenamed'): "multi_curve popup metres pick GR: processed trace of GR was not drawn (Multi-Curve Display)",
    ('multi_curve', 'popup', 'metres', 'percent'): "multi_curve popup metres pick NPOR: processed trace of NPOR was not drawn (Multi-Curve Display)",
    ('multi_curve', 'popup', 'standardize', 'renamed_gaps'): "multi_curve popup standardize pick RHOZ: processed trace of RHOZ was not drawn (Multi-Curve Display)",
    ('multi_curve', 'popup', 'standardize', 'unrenamed'): "multi_curve popup standardize pick GR: processed trace of GR was not drawn (Multi-Curve Display)",
    ('multi_curve', 'popup', 'standardize', 'percent'): "multi_curve popup standardize pick NPOR: processed trace of NPOR was not drawn (Multi-Curve Display)",
    ('multi_curve', 'popup', 'switched', 'renamed_gaps'): "multi_curve popup switched pick RHOZ: processed column for RHOZ is absent after the run",
    ('multi_curve', 'popup', 'switched', 'unrenamed'): "multi_curve popup switched pick GR: processed column for GR is absent after the run",
    ('multi_curve', 'popup', 'switched', 'percent'): "multi_curve popup switched pick NPOR: processed column for NPOR is absent after the run",
    ('multi_curve', 'embedded', 'loaded', 'renamed_gaps'): "multi_curve embedded loaded pick RHOZ: depth axis 'Depth (index)' does not match a depth column that was drawn",
    ('multi_curve', 'embedded', 'loaded', 'unrenamed'): "multi_curve embedded loaded pick GR: depth axis 'Depth (index)' does not match a depth column that was drawn",
    ('multi_curve', 'embedded', 'loaded', 'percent'): "multi_curve embedded loaded pick NPOR: depth axis 'Depth (index)' does not match a depth column that was drawn",
    ('multi_curve', 'embedded', 'default', 'renamed_gaps'): "multi_curve embedded default pick RHOZ: depth axis 'Depth (index)' does not match a depth column that was drawn; processed trace of RHOZ was not drawn (NPOR (v/v))",
    ('multi_curve', 'embedded', 'default', 'unrenamed'): "multi_curve embedded default pick GR: depth axis 'Depth (index)' does not match a depth column that was drawn",
    ('multi_curve', 'embedded', 'default', 'percent'): "multi_curve embedded default pick NPOR: depth axis 'Depth (index)' does not match a depth column that was drawn; processed trace of NPOR was not drawn (NPOR (v/v))",
    ('multi_curve', 'embedded', 'rename_off', 'renamed_gaps'): "multi_curve embedded rename_off pick RHOZ: depth axis 'Depth (index)' does not match a depth column that was drawn",
    ('multi_curve', 'embedded', 'rename_off', 'unrenamed'): "multi_curve embedded rename_off pick GR: depth axis 'Depth (index)' does not match a depth column that was drawn",
    ('multi_curve', 'embedded', 'rename_off', 'percent'): "multi_curve embedded rename_off pick NPOR: depth axis 'Depth (index)' does not match a depth column that was drawn",
    ('multi_curve', 'embedded', 'metres', 'renamed_gaps'): "multi_curve embedded metres pick RHOZ: depth axis 'Depth (index)' does not match a depth column that was drawn; processed trace of RHOZ was not drawn (NPOR (v/v))",
    ('multi_curve', 'embedded', 'metres', 'unrenamed'): "multi_curve embedded metres pick GR: depth axis 'Depth (index)' does not match a depth column that was drawn",
    ('multi_curve', 'embedded', 'metres', 'percent'): "multi_curve embedded metres pick NPOR: depth axis 'Depth (index)' does not match a depth column that was drawn; processed trace of NPOR was not drawn (NPOR (v/v))",
    ('multi_curve', 'embedded', 'standardize', 'renamed_gaps'): "multi_curve embedded standardize pick RHOZ: depth axis 'Depth (index)' does not match a depth column that was drawn; processed trace of RHOZ was not drawn (NPOR (v/v))",
    ('multi_curve', 'embedded', 'standardize', 'unrenamed'): "multi_curve embedded standardize pick GR: depth axis 'Depth (index)' does not match a depth column that was drawn",
    ('multi_curve', 'embedded', 'standardize', 'percent'): "multi_curve embedded standardize pick NPOR: depth axis 'Depth (index)' does not match a depth column that was drawn; processed trace of NPOR was not drawn (NPOR (v/v))",
    ('multi_curve', 'embedded', 'switched', 'renamed_gaps'): "multi_curve embedded switched pick RHOZ: depth axis 'Depth (index)' does not match a depth column that was drawn; processed column for RHOZ is absent after the run",
    ('multi_curve', 'embedded', 'switched', 'unrenamed'): "multi_curve embedded switched pick GR: depth axis 'Depth (index)' does not match a depth column that was drawn; processed column for GR is absent after the run",
    ('multi_curve', 'embedded', 'switched', 'percent'): "multi_curve embedded switched pick NPOR: depth axis 'Depth (index)' does not match a depth column that was drawn; processed column for NPOR is absent after the run",
    ('log_display', 'popup', 'default', 'renamed_gaps'): "log_display popup default pick RHOZ: processed trace of RHOZ was not drawn (Log display in popup - use embedded mode for full features)",
    ('log_display', 'popup', 'default', 'unrenamed'): "log_display popup default pick GR: processed trace of GR was not drawn (Log display in popup - use embedded mode for full features)",
    ('log_display', 'popup', 'default', 'percent'): "log_display popup default pick NPOR: processed trace of NPOR was not drawn (Log display in popup - use embedded mode for full features)",
    ('log_display', 'popup', 'rename_off', 'renamed_gaps'): "log_display popup rename_off pick RHOZ: processed trace of RHOZ was not drawn (Log display in popup - use embedded mode for full features)",
    ('log_display', 'popup', 'rename_off', 'unrenamed'): "log_display popup rename_off pick GR: processed trace of GR was not drawn (Log display in popup - use embedded mode for full features)",
    ('log_display', 'popup', 'rename_off', 'percent'): "log_display popup rename_off pick NPOR: processed trace of NPOR was not drawn (Log display in popup - use embedded mode for full features)",
    ('log_display', 'popup', 'metres', 'renamed_gaps'): "log_display popup metres pick RHOZ: processed trace of RHOZ was not drawn (Log display in popup - use embedded mode for full features)",
    ('log_display', 'popup', 'metres', 'unrenamed'): "log_display popup metres pick GR: processed trace of GR was not drawn (Log display in popup - use embedded mode for full features)",
    ('log_display', 'popup', 'metres', 'percent'): "log_display popup metres pick NPOR: processed trace of NPOR was not drawn (Log display in popup - use embedded mode for full features)",
    ('log_display', 'popup', 'standardize', 'renamed_gaps'): "log_display popup standardize pick RHOZ: processed trace of RHOZ was not drawn (Log display in popup - use embedded mode for full features)",
    ('log_display', 'popup', 'standardize', 'unrenamed'): "log_display popup standardize pick GR: processed trace of GR was not drawn (Log display in popup - use embedded mode for full features)",
    ('log_display', 'popup', 'standardize', 'percent'): "log_display popup standardize pick NPOR: processed trace of NPOR was not drawn (Log display in popup - use embedded mode for full features)",
    ('log_display', 'popup', 'switched', 'renamed_gaps'): "log_display popup switched pick RHOZ: processed column for RHOZ is absent after the run",
    ('log_display', 'popup', 'switched', 'unrenamed'): "log_display popup switched pick GR: processed column for GR is absent after the run",
    ('log_display', 'popup', 'switched', 'percent'): "log_display popup switched pick NPOR: processed column for NPOR is absent after the run",
    ('log_display', 'embedded', 'default', 'renamed_gaps'): "log_display embedded default pick RHOZ: processed trace of RHOZ was not drawn (Unprocessed Data: RHOZ)",
    ('log_display', 'embedded', 'default', 'unrenamed'): "log_display embedded default pick GR: depth axis 'Depth (index)' does not match a depth column that was drawn; value axis 'GR (API)' names API, not ['GAPI']; processed trace of GR was not drawn (Industry Standard Log Display)",
    ('log_display', 'embedded', 'default', 'percent'): "log_display embedded default pick NPOR: processed trace of NPOR was not drawn (Unprocessed Data: NPOR)",
    ('log_display', 'embedded', 'rename_off', 'renamed_gaps'): "log_display embedded rename_off pick RHOZ: depth axis 'Depth (index)' does not match a depth column that was drawn; processed trace of RHOZ was not drawn (Industry Standard Log Display)",
    ('log_display', 'embedded', 'rename_off', 'unrenamed'): "log_display embedded rename_off pick GR: depth axis 'Depth (index)' does not match a depth column that was drawn; value axis 'GR (API)' names API, not ['GAPI']; processed trace of GR was not drawn (Industry Standard Log Display)",
    ('log_display', 'embedded', 'rename_off', 'percent'): "log_display embedded rename_off pick NPOR: depth axis 'Depth (index)' does not match a depth column that was drawn; processed trace of NPOR was not drawn (Industry Standard Log Display)",
    ('log_display', 'embedded', 'metres', 'renamed_gaps'): "log_display embedded metres pick RHOZ: processed trace of RHOZ was not drawn (Unprocessed Data: RHOZ)",
    ('log_display', 'embedded', 'metres', 'unrenamed'): "log_display embedded metres pick GR: depth axis 'Depth (index)' does not match a depth column that was drawn; value axis 'GR (API)' names API, not ['GAPI']; processed trace of GR was not drawn (Industry Standard Log Display)",
    ('log_display', 'embedded', 'metres', 'percent'): "log_display embedded metres pick NPOR: processed trace of NPOR was not drawn (Unprocessed Data: NPOR)",
    ('log_display', 'embedded', 'standardize', 'renamed_gaps'): "log_display embedded standardize pick RHOZ: processed trace of RHOZ was not drawn (Unprocessed Data: RHOZ)",
    ('log_display', 'embedded', 'standardize', 'unrenamed'): "log_display embedded standardize pick GR: depth axis 'Depth (index)' does not match a depth column that was drawn; value axis 'GR (API)' names API, not ['GAPI']; processed trace of GR was not drawn (Industry Standard Log Display)",
    ('log_display', 'embedded', 'standardize', 'percent'): "log_display embedded standardize pick NPOR: processed trace of NPOR was not drawn (Unprocessed Data: NPOR)",
    ('log_display', 'embedded', 'switched', 'renamed_gaps'): "log_display embedded switched pick RHOZ: processed column for RHOZ is absent after the run",
    ('log_display', 'embedded', 'switched', 'unrenamed'): "log_display embedded switched pick GR: processed column for GR is absent after the run",
    ('log_display', 'embedded', 'switched', 'percent'): "log_display embedded switched pick NPOR: processed column for NPOR is absent after the run",
    ('unprocessed_curves', 'popup', 'loaded', 'renamed_gaps'): "unprocessed_curves popup loaded pick RHOZ: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'popup', 'loaded', 'unrenamed'): "unprocessed_curves popup loaded pick GR: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'popup', 'loaded', 'percent'): "unprocessed_curves popup loaded pick NPOR: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'popup', 'default', 'renamed_gaps'): "unprocessed_curves popup default pick RHOZ: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'popup', 'default', 'unrenamed'): "unprocessed_curves popup default pick GR: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'popup', 'default', 'percent'): "unprocessed_curves popup default pick NPOR: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'popup', 'rename_off', 'renamed_gaps'): "unprocessed_curves popup rename_off pick RHOZ: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'popup', 'rename_off', 'unrenamed'): "unprocessed_curves popup rename_off pick GR: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'popup', 'rename_off', 'percent'): "unprocessed_curves popup rename_off pick NPOR: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'popup', 'metres', 'renamed_gaps'): "unprocessed_curves popup metres pick RHOZ: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'popup', 'metres', 'unrenamed'): "unprocessed_curves popup metres pick GR: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'popup', 'metres', 'percent'): "unprocessed_curves popup metres pick NPOR: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'popup', 'standardize', 'renamed_gaps'): "unprocessed_curves popup standardize pick RHOZ: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'popup', 'standardize', 'unrenamed'): "unprocessed_curves popup standardize pick GR: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'popup', 'standardize', 'percent'): "unprocessed_curves popup standardize pick NPOR: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'popup', 'switched', 'renamed_gaps'): "unprocessed_curves popup switched pick RHOZ: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'popup', 'switched', 'unrenamed'): "unprocessed_curves popup switched pick GR: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'popup', 'switched', 'percent'): "unprocessed_curves popup switched pick NPOR: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'embedded', 'loaded', 'renamed_gaps'): "unprocessed_curves embedded loaded pick RHOZ: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'embedded', 'loaded', 'unrenamed'): "unprocessed_curves embedded loaded pick GR: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'embedded', 'loaded', 'percent'): "unprocessed_curves embedded loaded pick NPOR: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'embedded', 'default', 'renamed_gaps'): "unprocessed_curves embedded default pick RHOZ: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'embedded', 'default', 'unrenamed'): "unprocessed_curves embedded default pick GR: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'embedded', 'default', 'percent'): "unprocessed_curves embedded default pick NPOR: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'embedded', 'rename_off', 'renamed_gaps'): "unprocessed_curves embedded rename_off pick RHOZ: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'embedded', 'rename_off', 'unrenamed'): "unprocessed_curves embedded rename_off pick GR: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'embedded', 'rename_off', 'percent'): "unprocessed_curves embedded rename_off pick NPOR: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'embedded', 'metres', 'renamed_gaps'): "unprocessed_curves embedded metres pick RHOZ: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'embedded', 'metres', 'unrenamed'): "unprocessed_curves embedded metres pick GR: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'embedded', 'metres', 'percent'): "unprocessed_curves embedded metres pick NPOR: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'embedded', 'standardize', 'renamed_gaps'): "unprocessed_curves embedded standardize pick RHOZ: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'embedded', 'standardize', 'unrenamed'): "unprocessed_curves embedded standardize pick GR: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'embedded', 'standardize', 'percent'): "unprocessed_curves embedded standardize pick NPOR: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'embedded', 'switched', 'renamed_gaps'): "unprocessed_curves embedded switched pick RHOZ: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'embedded', 'switched', 'unrenamed'): "unprocessed_curves embedded switched pick GR: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('unprocessed_curves', 'embedded', 'switched', 'percent'): "unprocessed_curves embedded switched pick NPOR: unprocessed view did not show 65.0% missing for RHOZ; the annotation reads the top-level missing percent, which is 0",
    ('quality_overview', 'popup', 'default', 'renamed_gaps'): "quality_overview popup default pick RHOZ: processed trace of RHOZ was not drawn (Quality overview - use embedded mode for full dashboard)",
    ('quality_overview', 'popup', 'default', 'unrenamed'): "quality_overview popup default pick GR: processed trace of GR was not drawn (Quality overview - use embedded mode for full dashboard)",
    ('quality_overview', 'popup', 'default', 'percent'): "quality_overview popup default pick NPOR: processed trace of NPOR was not drawn (Quality overview - use embedded mode for full dashboard)",
    ('quality_overview', 'popup', 'rename_off', 'renamed_gaps'): "quality_overview popup rename_off pick RHOZ: processed trace of RHOZ was not drawn (Quality overview - use embedded mode for full dashboard)",
    ('quality_overview', 'popup', 'rename_off', 'unrenamed'): "quality_overview popup rename_off pick GR: processed trace of GR was not drawn (Quality overview - use embedded mode for full dashboard)",
    ('quality_overview', 'popup', 'rename_off', 'percent'): "quality_overview popup rename_off pick NPOR: processed trace of NPOR was not drawn (Quality overview - use embedded mode for full dashboard)",
    ('quality_overview', 'popup', 'metres', 'renamed_gaps'): "quality_overview popup metres pick RHOZ: processed trace of RHOZ was not drawn (Quality overview - use embedded mode for full dashboard)",
    ('quality_overview', 'popup', 'metres', 'unrenamed'): "quality_overview popup metres pick GR: processed trace of GR was not drawn (Quality overview - use embedded mode for full dashboard)",
    ('quality_overview', 'popup', 'metres', 'percent'): "quality_overview popup metres pick NPOR: processed trace of NPOR was not drawn (Quality overview - use embedded mode for full dashboard)",
    ('quality_overview', 'popup', 'standardize', 'renamed_gaps'): "quality_overview popup standardize pick RHOZ: processed trace of RHOZ was not drawn (Quality overview - use embedded mode for full dashboard)",
    ('quality_overview', 'popup', 'standardize', 'unrenamed'): "quality_overview popup standardize pick GR: processed trace of GR was not drawn (Quality overview - use embedded mode for full dashboard)",
    ('quality_overview', 'popup', 'standardize', 'percent'): "quality_overview popup standardize pick NPOR: processed trace of NPOR was not drawn (Quality overview - use embedded mode for full dashboard)",
    ('quality_overview', 'popup', 'switched', 'renamed_gaps'): "quality_overview popup switched pick RHOZ: processed column for RHOZ is absent after the run",
    ('quality_overview', 'popup', 'switched', 'unrenamed'): "quality_overview popup switched pick GR: processed column for GR is absent after the run",
    ('quality_overview', 'popup', 'switched', 'percent'): "quality_overview popup switched pick NPOR: processed column for NPOR is absent after the run",
    ('quality_overview', 'embedded', 'loaded', 'renamed_gaps'): "quality_overview embedded loaded pick RHOZ: quality overview Missing Data axis is 0 for every curve; RHOZ is 65.0% missing; quality overview pie labels a quality 0.8 that no quality_score measured; numbers the run did not calculate: 0.8 in '0.8'; 100.0 in '100.0%'; 0.8 in '0.8'",
    ('quality_overview', 'embedded', 'loaded', 'unrenamed'): "quality_overview embedded loaded pick GR: quality overview Missing Data axis is 0 for every curve; RHOZ is 65.0% missing; quality overview pie labels a quality 0.8 that no quality_score measured; numbers the run did not calculate: 0.8 in '0.8'; 100.0 in '100.0%'; 0.8 in '0.8'",
    ('quality_overview', 'embedded', 'loaded', 'percent'): "quality_overview embedded loaded pick NPOR: quality overview Missing Data axis is 0 for every curve; RHOZ is 65.0% missing; quality overview pie labels a quality 0.8 that no quality_score measured; numbers the run did not calculate: 0.8 in '0.8'; 100.0 in '100.0%'; 0.8 in '0.8'",
    ('quality_overview', 'embedded', 'default', 'renamed_gaps'): "quality_overview embedded default pick RHOZ: processed trace of RHOZ was not drawn (Data Quality Distribution); quality overview Missing Data axis is 0 for every curve; RHOZ is 65.0% missing; quality overview pie labels a quality 0.8 that no quality_score measured; numbers the run did not calculate: 0.8 in '0.8'; 100.0 in '100.0%'; 0.8 in '0.8'; 7 in '7'",
    ('quality_overview', 'embedded', 'default', 'unrenamed'): "quality_overview embedded default pick GR: processed trace of GR was not drawn (Data Quality Distribution); quality overview Missing Data axis is 0 for every curve; RHOZ is 65.0% missing; quality overview pie labels a quality 0.8 that no quality_score measured; numbers the run did not calculate: 0.8 in '0.8'; 100.0 in '100.0%'; 0.8 in '0.8'; 7 in '7'",
    ('quality_overview', 'embedded', 'default', 'percent'): "quality_overview embedded default pick NPOR: processed trace of NPOR was not drawn (Data Quality Distribution); quality overview Missing Data axis is 0 for every curve; RHOZ is 65.0% missing; quality overview pie labels a quality 0.8 that no quality_score measured; numbers the run did not calculate: 0.8 in '0.8'; 100.0 in '100.0%'; 0.8 in '0.8'; 7 in '7'",
    ('quality_overview', 'embedded', 'rename_off', 'renamed_gaps'): "quality_overview embedded rename_off pick RHOZ: processed trace of RHOZ was not drawn (Data Quality Distribution); quality overview Missing Data axis is 0 for every curve; RHOZ is 65.0% missing; quality overview pie labels a quality 0.8 that no quality_score measured; numbers the run did not calculate: 0.8 in '0.8'; 100.0 in '100.0%'; 0.8 in '0.8'; 21 in '21'",
    ('quality_overview', 'embedded', 'rename_off', 'unrenamed'): "quality_overview embedded rename_off pick GR: processed trace of GR was not drawn (Data Quality Distribution); quality overview Missing Data axis is 0 for every curve; RHOZ is 65.0% missing; quality overview pie labels a quality 0.8 that no quality_score measured; numbers the run did not calculate: 0.8 in '0.8'; 100.0 in '100.0%'; 0.8 in '0.8'; 21 in '21'",
    ('quality_overview', 'embedded', 'rename_off', 'percent'): "quality_overview embedded rename_off pick NPOR: processed trace of NPOR was not drawn (Data Quality Distribution); quality overview Missing Data axis is 0 for every curve; RHOZ is 65.0% missing; quality overview pie labels a quality 0.8 that no quality_score measured; numbers the run did not calculate: 0.8 in '0.8'; 100.0 in '100.0%'; 0.8 in '0.8'; 21 in '21'",
    ('quality_overview', 'embedded', 'metres', 'renamed_gaps'): "quality_overview embedded metres pick RHOZ: processed trace of RHOZ was not drawn (Data Quality Distribution); quality overview Missing Data axis is 0 for every curve; RHOZ is 65.0% missing; quality overview pie labels a quality 0.8 that no quality_score measured; numbers the run did not calculate: 0.8 in '0.8'; 100.0 in '100.0%'; 0.8 in '0.8'; 7 in '7'",
    ('quality_overview', 'embedded', 'metres', 'unrenamed'): "quality_overview embedded metres pick GR: processed trace of GR was not drawn (Data Quality Distribution); quality overview Missing Data axis is 0 for every curve; RHOZ is 65.0% missing; quality overview pie labels a quality 0.8 that no quality_score measured; numbers the run did not calculate: 0.8 in '0.8'; 100.0 in '100.0%'; 0.8 in '0.8'; 7 in '7'",
    ('quality_overview', 'embedded', 'metres', 'percent'): "quality_overview embedded metres pick NPOR: processed trace of NPOR was not drawn (Data Quality Distribution); quality overview Missing Data axis is 0 for every curve; RHOZ is 65.0% missing; quality overview pie labels a quality 0.8 that no quality_score measured; numbers the run did not calculate: 0.8 in '0.8'; 100.0 in '100.0%'; 0.8 in '0.8'; 7 in '7'",
    ('quality_overview', 'embedded', 'standardize', 'renamed_gaps'): "quality_overview embedded standardize pick RHOZ: processed trace of RHOZ was not drawn (Data Quality Distribution); quality overview Missing Data axis is 0 for every curve; RHOZ is 65.0% missing; quality overview pie labels a quality 0.8 that no quality_score measured; numbers the run did not calculate: 0.8 in '0.8'; 100.0 in '100.0%'; 0.8 in '0.8'; 7 in '7'",
    ('quality_overview', 'embedded', 'standardize', 'unrenamed'): "quality_overview embedded standardize pick GR: processed trace of GR was not drawn (Data Quality Distribution); quality overview Missing Data axis is 0 for every curve; RHOZ is 65.0% missing; quality overview pie labels a quality 0.8 that no quality_score measured; numbers the run did not calculate: 0.8 in '0.8'; 100.0 in '100.0%'; 0.8 in '0.8'; 7 in '7'",
    ('quality_overview', 'embedded', 'standardize', 'percent'): "quality_overview embedded standardize pick NPOR: processed trace of NPOR was not drawn (Data Quality Distribution); quality overview Missing Data axis is 0 for every curve; RHOZ is 65.0% missing; quality overview pie labels a quality 0.8 that no quality_score measured; numbers the run did not calculate: 0.8 in '0.8'; 100.0 in '100.0%'; 0.8 in '0.8'; 7 in '7'",
    ('quality_overview', 'embedded', 'switched', 'renamed_gaps'): "quality_overview embedded switched pick RHOZ: processed column for RHOZ is absent after the run; quality overview Missing Data axis is 0 for every curve; RHOZ is 65.0% missing; quality overview pie labels a quality 0.8 that no quality_score measured; numbers the run did not calculate: 0.8 in '0.8'; 100.0 in '100.0%'; 0.8 in '0.8'",
    ('quality_overview', 'embedded', 'switched', 'unrenamed'): "quality_overview embedded switched pick GR: processed column for GR is absent after the run; quality overview Missing Data axis is 0 for every curve; RHOZ is 65.0% missing; quality overview pie labels a quality 0.8 that no quality_score measured; numbers the run did not calculate: 0.8 in '0.8'; 100.0 in '100.0%'; 0.8 in '0.8'",
    ('quality_overview', 'embedded', 'switched', 'percent'): "quality_overview embedded switched pick NPOR: processed column for NPOR is absent after the run; quality overview Missing Data axis is 0 for every curve; RHOZ is 65.0% missing; quality overview pie labels a quality 0.8 that no quality_score measured; numbers the run did not calculate: 0.8 in '0.8'; 100.0 in '100.0%'; 0.8 in '0.8'",
    ('histogram', 'popup', 'loaded', 'renamed_gaps'): "histogram popup loaded pick RHOZ: numbers the run did not calculate: 2.433 in 'Statistics: Mean: 2.440 Median: 2.433 Std Dev: 0.087 Min: 2.330 Max: 2.570 Count: 70'; 0.087 in 'Statistics: Mean: 2.440 Median: 2.433 Std Dev: 0.087 Min: 2.330 Max: 2.570 Count: 70'; 2.433 in 'Median: 2.433'",
    ('histogram', 'popup', 'loaded', 'unrenamed'): "histogram popup loaded pick GR: numbers the run did not calculate: 54.211 in 'Statistics: Mean: 54.884 Median: 54.211 Std Dev: 14.303 Min: 35.001 Max: 74.999 Count: 194'; 14.303 in 'Statistics: Mean: 54.884 Median: 54.211 Std Dev: 14.303 Min: 35.001 Max: 74.999 Count: 194'; 54.211 in 'Median: 54.211'",
    ('histogram', 'popup', 'loaded', 'percent'): "histogram popup loaded pick NPOR: numbers the run did not calculate: 0.229 in 'Statistics: Mean: 0.225 Median: 0.229 Std Dev: 0.042 Min: 0.160 Max: 0.280 Count: 175'; 0.042 in 'Statistics: Mean: 0.225 Median: 0.229 Std Dev: 0.042 Min: 0.160 Max: 0.280 Count: 175'; 0.229 in 'Median: 0.229'",
    ('histogram', 'popup', 'default', 'renamed_gaps'): "histogram popup default pick RHOZ: numbers the run did not calculate: 2.422 in 'Statistics: Mean: 2.436 Median: 2.422 Std Dev: 0.087 Min: 2.330 Max: 2.570 Count: 74'; 0.087 in 'Statistics: Mean: 2.436 Median: 2.422 Std Dev: 0.087 Min: 2.330 Max: 2.570 Count: 74'; 2.422 in 'Median: 2.422'",
    ('histogram', 'popup', 'default', 'unrenamed'): "histogram popup default pick GR: numbers the run did not calculate: 55.000 in 'Statistics: Mean: 54.998 Median: 55.000 Std Dev: 14.106 Min: 35.001 Max: 74.999 Count: 200'; 14.106 in 'Statistics: Mean: 54.998 Median: 55.000 Std Dev: 14.106 Min: 35.001 Max: 74.999 Count: 200'; 55.000 in 'Median: 55.000'",
    ('histogram', 'popup', 'default', 'percent'): "histogram popup default pick NPOR: numbers the run did not calculate: 0.043 in 'Statistics: Mean: 0.220 Median: 0.220 Std Dev: 0.043 Min: 0.160 Max: 0.280 Count: 190'",
    ('histogram', 'popup', 'rename_off', 'renamed_gaps'): "histogram popup rename_off pick RHOZ: numbers the run did not calculate: 2.422 in 'Statistics: Mean: 2.436 Median: 2.422 Std Dev: 0.087 Min: 2.330 Max: 2.570 Count: 74'; 0.087 in 'Statistics: Mean: 2.436 Median: 2.422 Std Dev: 0.087 Min: 2.330 Max: 2.570 Count: 74'; 2.422 in 'Median: 2.422'",
    ('histogram', 'popup', 'rename_off', 'unrenamed'): "histogram popup rename_off pick GR: numbers the run did not calculate: 55.000 in 'Statistics: Mean: 54.998 Median: 55.000 Std Dev: 14.106 Min: 35.001 Max: 74.999 Count: 200'; 14.106 in 'Statistics: Mean: 54.998 Median: 55.000 Std Dev: 14.106 Min: 35.001 Max: 74.999 Count: 200'; 55.000 in 'Median: 55.000'",
    ('histogram', 'popup', 'rename_off', 'percent'): "histogram popup rename_off pick NPOR: numbers the run did not calculate: 0.043 in 'Statistics: Mean: 0.220 Median: 0.220 Std Dev: 0.043 Min: 0.160 Max: 0.280 Count: 190'",
    ('histogram', 'popup', 'metres', 'renamed_gaps'): "histogram popup metres pick RHOZ: numbers the run did not calculate: 2.422 in 'Statistics: Mean: 2.436 Median: 2.422 Std Dev: 0.087 Min: 2.330 Max: 2.570 Count: 74'; 0.087 in 'Statistics: Mean: 2.436 Median: 2.422 Std Dev: 0.087 Min: 2.330 Max: 2.570 Count: 74'; 2.422 in 'Median: 2.422'",
    ('histogram', 'popup', 'metres', 'unrenamed'): "histogram popup metres pick GR: numbers the run did not calculate: 55.000 in 'Statistics: Mean: 54.998 Median: 55.000 Std Dev: 14.106 Min: 35.001 Max: 74.999 Count: 200'; 14.106 in 'Statistics: Mean: 54.998 Median: 55.000 Std Dev: 14.106 Min: 35.001 Max: 74.999 Count: 200'; 55.000 in 'Median: 55.000'",
    ('histogram', 'popup', 'metres', 'percent'): "histogram popup metres pick NPOR: numbers the run did not calculate: 0.043 in 'Statistics: Mean: 0.220 Median: 0.220 Std Dev: 0.043 Min: 0.160 Max: 0.280 Count: 190'",
    ('histogram', 'popup', 'standardize', 'renamed_gaps'): "histogram popup standardize pick RHOZ: numbers the run did not calculate: 2.422 in 'Statistics: Mean: 2.436 Median: 2.422 Std Dev: 0.087 Min: 2.330 Max: 2.570 Count: 74'; 0.087 in 'Statistics: Mean: 2.436 Median: 2.422 Std Dev: 0.087 Min: 2.330 Max: 2.570 Count: 74'; 2.422 in 'Median: 2.422'",
    ('histogram', 'popup', 'standardize', 'unrenamed'): "histogram popup standardize pick GR: numbers the run did not calculate: 55.000 in 'Statistics: Mean: 54.998 Median: 55.000 Std Dev: 14.106 Min: 35.001 Max: 74.999 Count: 200'; 14.106 in 'Statistics: Mean: 54.998 Median: 55.000 Std Dev: 14.106 Min: 35.001 Max: 74.999 Count: 200'; 55.000 in 'Median: 55.000'",
    ('histogram', 'popup', 'standardize', 'percent'): "histogram popup standardize pick NPOR: numbers the run did not calculate: 0.043 in 'Statistics: Mean: 0.220 Median: 0.220 Std Dev: 0.043 Min: 0.160 Max: 0.280 Count: 190'",
    ('histogram', 'popup', 'switched', 'renamed_gaps'): "histogram popup switched pick RHOZ: processed column for RHOZ is absent after the run; numbers the run did not calculate: 2.433 in 'Statistics: Mean: 2.440 Median: 2.433 Std Dev: 0.087 Min: 2.330 Max: 2.570 Count: 70'; 0.087 in 'Statistics: Mean: 2.440 Median: 2.433 Std Dev: 0.087 Min: 2.330 Max: 2.570 Count: 70'; 2.433 in 'Median: 2.433'",
    ('histogram', 'popup', 'switched', 'unrenamed'): "histogram popup switched pick GR: processed column for GR is absent after the run; numbers the run did not calculate: 54.211 in 'Statistics: Mean: 54.884 Median: 54.211 Std Dev: 14.303 Min: 35.001 Max: 74.999 Count: 194'; 14.303 in 'Statistics: Mean: 54.884 Median: 54.211 Std Dev: 14.303 Min: 35.001 Max: 74.999 Count: 194'; 54.211 in 'Median: 54.211'",
    ('histogram', 'popup', 'switched', 'percent'): "histogram popup switched pick NPOR: processed column for NPOR is absent after the run; numbers the run did not calculate: 0.229 in 'Statistics: Mean: 0.225 Median: 0.229 Std Dev: 0.042 Min: 0.160 Max: 0.280 Count: 175'; 0.042 in 'Statistics: Mean: 0.225 Median: 0.229 Std Dev: 0.042 Min: 0.160 Max: 0.280 Count: 175'; 0.229 in 'Median: 0.229'",
    ('histogram', 'embedded', 'loaded', 'renamed_gaps'): "histogram embedded loaded pick RHOZ: numbers the run did not calculate: 2.433 in 'Statistics: Mean: 2.440 Median: 2.433 Std Dev: 0.087 Min: 2.330 Max: 2.570 Count: 70'; 0.087 in 'Statistics: Mean: 2.440 Median: 2.433 Std Dev: 0.087 Min: 2.330 Max: 2.570 Count: 70'; 2.433 in 'Median: 2.433'",
    ('histogram', 'embedded', 'loaded', 'unrenamed'): "histogram embedded loaded pick GR: numbers the run did not calculate: 54.211 in 'Statistics: Mean: 54.884 Median: 54.211 Std Dev: 14.303 Min: 35.001 Max: 74.999 Count: 194'; 14.303 in 'Statistics: Mean: 54.884 Median: 54.211 Std Dev: 14.303 Min: 35.001 Max: 74.999 Count: 194'; 54.211 in 'Median: 54.211'",
    ('histogram', 'embedded', 'loaded', 'percent'): "histogram embedded loaded pick NPOR: numbers the run did not calculate: 0.229 in 'Statistics: Mean: 0.225 Median: 0.229 Std Dev: 0.042 Min: 0.160 Max: 0.280 Count: 175'; 0.042 in 'Statistics: Mean: 0.225 Median: 0.229 Std Dev: 0.042 Min: 0.160 Max: 0.280 Count: 175'; 0.229 in 'Median: 0.229'",
    ('histogram', 'embedded', 'default', 'renamed_gaps'): "histogram embedded default pick RHOZ: numbers the run did not calculate: 2.422 in 'Statistics: Mean: 2.436 Median: 2.422 Std Dev: 0.087 Min: 2.330 Max: 2.570 Count: 74'; 0.087 in 'Statistics: Mean: 2.436 Median: 2.422 Std Dev: 0.087 Min: 2.330 Max: 2.570 Count: 74'; 2.422 in 'Median: 2.422'",
    ('histogram', 'embedded', 'default', 'unrenamed'): "histogram embedded default pick GR: numbers the run did not calculate: 55.000 in 'Statistics: Mean: 54.998 Median: 55.000 Std Dev: 14.106 Min: 35.001 Max: 74.999 Count: 200'; 14.106 in 'Statistics: Mean: 54.998 Median: 55.000 Std Dev: 14.106 Min: 35.001 Max: 74.999 Count: 200'; 55.000 in 'Median: 55.000'",
    ('histogram', 'embedded', 'default', 'percent'): "histogram embedded default pick NPOR: numbers the run did not calculate: 0.043 in 'Statistics: Mean: 0.220 Median: 0.220 Std Dev: 0.043 Min: 0.160 Max: 0.280 Count: 190'",
    ('histogram', 'embedded', 'rename_off', 'renamed_gaps'): "histogram embedded rename_off pick RHOZ: numbers the run did not calculate: 2.422 in 'Statistics: Mean: 2.436 Median: 2.422 Std Dev: 0.087 Min: 2.330 Max: 2.570 Count: 74'; 0.087 in 'Statistics: Mean: 2.436 Median: 2.422 Std Dev: 0.087 Min: 2.330 Max: 2.570 Count: 74'; 2.422 in 'Median: 2.422'",
    ('histogram', 'embedded', 'rename_off', 'unrenamed'): "histogram embedded rename_off pick GR: numbers the run did not calculate: 55.000 in 'Statistics: Mean: 54.998 Median: 55.000 Std Dev: 14.106 Min: 35.001 Max: 74.999 Count: 200'; 14.106 in 'Statistics: Mean: 54.998 Median: 55.000 Std Dev: 14.106 Min: 35.001 Max: 74.999 Count: 200'; 55.000 in 'Median: 55.000'",
    ('histogram', 'embedded', 'rename_off', 'percent'): "histogram embedded rename_off pick NPOR: numbers the run did not calculate: 0.043 in 'Statistics: Mean: 0.220 Median: 0.220 Std Dev: 0.043 Min: 0.160 Max: 0.280 Count: 190'",
    ('histogram', 'embedded', 'metres', 'renamed_gaps'): "histogram embedded metres pick RHOZ: numbers the run did not calculate: 2.422 in 'Statistics: Mean: 2.436 Median: 2.422 Std Dev: 0.087 Min: 2.330 Max: 2.570 Count: 74'; 0.087 in 'Statistics: Mean: 2.436 Median: 2.422 Std Dev: 0.087 Min: 2.330 Max: 2.570 Count: 74'; 2.422 in 'Median: 2.422'",
    ('histogram', 'embedded', 'metres', 'unrenamed'): "histogram embedded metres pick GR: numbers the run did not calculate: 55.000 in 'Statistics: Mean: 54.998 Median: 55.000 Std Dev: 14.106 Min: 35.001 Max: 74.999 Count: 200'; 14.106 in 'Statistics: Mean: 54.998 Median: 55.000 Std Dev: 14.106 Min: 35.001 Max: 74.999 Count: 200'; 55.000 in 'Median: 55.000'",
    ('histogram', 'embedded', 'metres', 'percent'): "histogram embedded metres pick NPOR: numbers the run did not calculate: 0.043 in 'Statistics: Mean: 0.220 Median: 0.220 Std Dev: 0.043 Min: 0.160 Max: 0.280 Count: 190'",
    ('histogram', 'embedded', 'standardize', 'renamed_gaps'): "histogram embedded standardize pick RHOZ: numbers the run did not calculate: 2.422 in 'Statistics: Mean: 2.436 Median: 2.422 Std Dev: 0.087 Min: 2.330 Max: 2.570 Count: 74'; 0.087 in 'Statistics: Mean: 2.436 Median: 2.422 Std Dev: 0.087 Min: 2.330 Max: 2.570 Count: 74'; 2.422 in 'Median: 2.422'",
    ('histogram', 'embedded', 'standardize', 'unrenamed'): "histogram embedded standardize pick GR: numbers the run did not calculate: 55.000 in 'Statistics: Mean: 54.998 Median: 55.000 Std Dev: 14.106 Min: 35.001 Max: 74.999 Count: 200'; 14.106 in 'Statistics: Mean: 54.998 Median: 55.000 Std Dev: 14.106 Min: 35.001 Max: 74.999 Count: 200'; 55.000 in 'Median: 55.000'",
    ('histogram', 'embedded', 'standardize', 'percent'): "histogram embedded standardize pick NPOR: numbers the run did not calculate: 0.043 in 'Statistics: Mean: 0.220 Median: 0.220 Std Dev: 0.043 Min: 0.160 Max: 0.280 Count: 190'",
    ('histogram', 'embedded', 'switched', 'renamed_gaps'): "histogram embedded switched pick RHOZ: processed column for RHOZ is absent after the run; numbers the run did not calculate: 2.433 in 'Statistics: Mean: 2.440 Median: 2.433 Std Dev: 0.087 Min: 2.330 Max: 2.570 Count: 70'; 0.087 in 'Statistics: Mean: 2.440 Median: 2.433 Std Dev: 0.087 Min: 2.330 Max: 2.570 Count: 70'; 2.433 in 'Median: 2.433'",
    ('histogram', 'embedded', 'switched', 'unrenamed'): "histogram embedded switched pick GR: processed column for GR is absent after the run; numbers the run did not calculate: 54.211 in 'Statistics: Mean: 54.884 Median: 54.211 Std Dev: 14.303 Min: 35.001 Max: 74.999 Count: 194'; 14.303 in 'Statistics: Mean: 54.884 Median: 54.211 Std Dev: 14.303 Min: 35.001 Max: 74.999 Count: 194'; 54.211 in 'Median: 54.211'",
    ('histogram', 'embedded', 'switched', 'percent'): "histogram embedded switched pick NPOR: processed column for NPOR is absent after the run; numbers the run did not calculate: 0.229 in 'Statistics: Mean: 0.225 Median: 0.229 Std Dev: 0.042 Min: 0.160 Max: 0.280 Count: 175'; 0.042 in 'Statistics: Mean: 0.225 Median: 0.229 Std Dev: 0.042 Min: 0.160 Max: 0.280 Count: 175'; 0.229 in 'Median: 0.229'",
    ('data_tab', 'n/a', 'loaded', 'n/a'): "data_tab n/a loaded pick n/a: data tab NPOR shows 16.00 in '16.00 - 28.00'",
    ('report', 'n/a', 'loaded', 'n/a'): "report n/a loaded pick n/a: exception KeyError: 'factor'",
    ('data_tab', 'n/a', 'default', 'n/a'): "data_tab n/a default pick n/a: data tab NPOR shows 16.00 in '16.00 - 28.00'",
    ('report', 'n/a', 'default', 'n/a'): "report n/a default pick n/a: exception KeyError: 'factor'",
    ('data_tab', 'n/a', 'rename_off', 'n/a'): "data_tab n/a rename_off pick n/a: data tab NPOR shows 16.00 in '16.00 - 28.00'",
    ('report', 'n/a', 'rename_off', 'n/a'): "report n/a rename_off pick n/a: exception KeyError: 'factor'",
    ('data_tab', 'n/a', 'metres', 'n/a'): "data_tab n/a metres pick n/a: data tab NPOR shows 16.00 in '16.00 - 28.00'",
    ('report', 'n/a', 'metres', 'n/a'): "report n/a metres pick n/a: exception KeyError: 'factor'",
    ('data_tab', 'n/a', 'standardize', 'n/a'): "data_tab n/a standardize pick n/a: data tab NPOR shows 16.00 in '16.00 - 28.00'",
    ('report', 'n/a', 'standardize', 'n/a'): "report n/a standardize pick n/a: exception KeyError: 'factor'",
    ('data_tab', 'n/a', 'switched', 'n/a'): "data_tab n/a switched pick n/a: data tab NPOR shows 16.00 in '16.00 - 28.00'",
    ('report', 'n/a', 'switched', 'n/a'): "report n/a switched pick n/a: exception KeyError: 'factor'",
}


def _cell(view: str, mode: str, state: str, pick: str):
    reason = _XFAILS.get((view, mode, state, pick))
    marks = []
    if reason:
        marks.append(pytest.mark.xfail(strict=True, reason=reason))
    return pytest.param(view, mode, state, pick, marks=marks, id=f"{view}-{mode}-{state}-{pick}")


def _kind(unit) -> str | None:
    """Feet or metres, using the same spellings as _depth_length_kind."""
    if unit is None:
        return None
    text = str(unit).strip().upper()
    if text in ("F", "FT", "FEET", "FOOT"):
        return "ft"
    if text in ("M", "METER", "METERS", "METRE", "METRES"):
        return "m"
    if text == "":
        return "m"
    return None


def _finite(values) -> np.ndarray:
    array = np.asarray(values, dtype=float).reshape(-1)
    return array[np.isfinite(array)]


def _same_series(drawn, expected) -> bool:
    drawn = np.asarray(drawn, dtype=float).reshape(-1)
    expected = np.asarray(expected, dtype=float).reshape(-1)
    if drawn.size == 0 or expected.size == 0:
        return False
    if drawn.shape == expected.shape and np.allclose(drawn, expected, equal_nan=True, rtol=1e-5, atol=1e-6):
        return True
    left = _finite(drawn)
    right = _finite(expected)
    return left.size >= 5 and left.shape == right.shape and np.allclose(left, right, rtol=1e-5, atol=1e-6)


def _series_in(figure, expected) -> bool:
    if figure is None:
        return False
    found = []
    for axis in figure.axes:
        if axis.get_label() == "<colorbar>":
            continue
        for line in axis.get_lines():
            found.append(line.get_xdata())
            found.append(line.get_ydata())
        for collection in axis.collections:
            offsets = np.asarray(collection.get_offsets(), dtype=float)
            if offsets.ndim == 2 and offsets.shape[1] == 2 and len(offsets):
                found.append(offsets[:, 0])
                found.append(offsets[:, 1])
            offsets3d = getattr(collection, "_offsets3d", None)
            if offsets3d is not None:
                found.extend(offsets3d)
    return any(_same_series(sample, expected) for sample in found)


def _depth_columns(frame: pd.DataFrame) -> list[str]:
    names = []
    for column in frame.columns:
        if str(column).upper() in _DEPTH_NAMES:
            names.append(column)
    return names


def _range_matches(drawn, reference) -> bool:
    """True when the drawn values are depths from that column, including a subset.

    A scatter or a 3D view drops rows where the curve is missing, so the drawn
    depths are not the whole column. Every drawn value still has to be one of
    that column's depths.
    """
    left = _finite(drawn)
    right = np.sort(_finite(reference))
    if left.size < 2 or right.size < 2:
        return False
    step = float(np.median(np.diff(right)))
    room = max(abs(step) * 0.51, 1e-3)
    index = np.clip(np.searchsorted(right, left), 0, right.size - 1)
    previous = np.clip(index - 1, 0, right.size - 1)
    distance = np.minimum(np.abs(left - right[index]), np.abs(left - right[previous]))
    return bool(np.all(distance <= room))


def _axis_labels(figure) -> list[str]:
    """X, Y, and Z labels only. Titles and legends are not axis units."""
    labels = []
    for axis in figure.axes:
        for getter in (axis.get_xlabel, axis.get_ylabel):
            text = getter()
            if text:
                labels.append(str(text))
        zlabel = getattr(axis, "get_zlabel", None)
        if zlabel is not None and zlabel():
            labels.append(str(zlabel()))
    return labels


def _depth_bindings(figure) -> list[tuple[str, list]]:
    """Each depth-axis label with the values plotted on that same dimension."""
    bindings = []
    for axis in figure.axes:
        if axis.get_label() == "<colorbar>":
            continue
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        zs: list[np.ndarray] = []
        for line in axis.get_lines():
            xs.append(np.asarray(line.get_xdata(), dtype=float))
            ys.append(np.asarray(line.get_ydata(), dtype=float))
            data_3d = getattr(line, "get_data_3d", None)
            if data_3d is not None:
                xdata, ydata, zdata = data_3d()
                xs.append(np.asarray(xdata, dtype=float))
                ys.append(np.asarray(ydata, dtype=float))
                zs.append(np.asarray(zdata, dtype=float))
        for collection in axis.collections:
            offsets = np.asarray(collection.get_offsets(), dtype=float)
            if offsets.ndim == 2 and offsets.shape[1] == 2 and len(offsets):
                xs.append(offsets[:, 0])
                ys.append(offsets[:, 1])
            offsets3d = getattr(collection, "_offsets3d", None)
            if offsets3d is not None and len(offsets3d) == 3:
                xs.append(np.asarray(offsets3d[0], dtype=float))
                ys.append(np.asarray(offsets3d[1], dtype=float))
                zs.append(np.asarray(offsets3d[2], dtype=float))
        xlabel = axis.get_xlabel() or ""
        ylabel = axis.get_ylabel() or ""
        zlabel = ""
        zgetter = getattr(axis, "get_zlabel", None)
        if zgetter is not None:
            zlabel = zgetter() or ""
        if xlabel.lower().startswith("depth"):
            bindings.append((xlabel, xs))
        if ylabel.lower().startswith("depth"):
            bindings.append((ylabel, ys))
        if str(zlabel).lower().startswith("depth"):
            bindings.append((str(zlabel), zs))
    return bindings


def _unit_of(info: dict, name: str) -> str:
    entry = info.get(name, {})
    if isinstance(entry, dict):
        unit = entry.get("unit", "")
        return "" if unit is None else str(unit)
    return ""


def _missing_percent(series) -> float:
    values = pd.to_numeric(pd.Series(np.asarray(series).reshape(-1)), errors="coerce")
    if len(values) == 0:
        return 0.0
    return float(values.isna().sum()) / float(len(values)) * 100.0


def _stats_from(frame: pd.DataFrame) -> list[float]:
    """min, max, mean, count, missing percent, and correlation of one frame."""
    numbers = [float(len(frame)), float(len(frame.columns))]
    numeric = frame.select_dtypes(include=[np.number])
    for column in numeric.columns:
        values = pd.to_numeric(numeric[column], errors="coerce").to_numpy(dtype=float)
        finite = values[np.isfinite(values)]
        numbers.append(float(len(finite)))
        numbers.append(float(np.isnan(values).sum()))
        numbers.append(_missing_percent(values))
        if finite.size:
            numbers.append(float(np.min(finite)))
            numbers.append(float(np.max(finite)))
            numbers.append(float(np.mean(finite)))
    if numeric.shape[1] >= 2 and len(numeric) >= 2:
        correlations = numeric.corr().to_numpy(dtype=float)
        for value in correlations.reshape(-1):
            if np.isfinite(value):
                numbers.append(float(value))
    return numbers


def _result_numbers(host, pick: str) -> list[float]:
    """Scalars the run stored for this curve. Sample arrays are not included."""
    names = [pick, host.rename_map.get(pick, pick)]
    found: list[float] = []

    def walk(value) -> None:
        if isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                walk(item)
        elif isinstance(value, np.ndarray):
            return
        elif isinstance(value, (bool, np.bool_)):
            return
        elif isinstance(value, (int, float, np.floating, np.integer)):
            number = float(value)
            if np.isfinite(number):
                found.append(number)

    results = host.processing_results if isinstance(host.processing_results, dict) else {}
    for name in names:
        if name in results:
            walk(results[name])
    return found


def _setting_numbers(host) -> list[float]:
    numbers = []
    for name in dir(host):
        if not name.endswith("_var"):
            continue
        flag = getattr(host, name)
        if not hasattr(flag, "get"):
            continue
        value = flag.get()
        if isinstance(value, bool):
            continue
        try:
            numbers.append(float(value))
        except (TypeError, ValueError):
            continue
    return numbers


def _shown_matches(token: str, candidate: float) -> bool:
    if not np.isfinite(candidate):
        return False
    if "." in token and "e" not in token.lower():
        decimals = len(token.split(".")[1])
        return f"{candidate:.{decimals}f}" == token
    return f"{candidate:.0f}" == token


def _texts(figure) -> list[str]:
    found = list(l5c._texts(figure))
    for axis in figure.axes:
        zlabel = getattr(axis, "get_zlabel", None)
        if zlabel is not None:
            text = zlabel()
            if text:
                found.append(str(text))
    return found


def _unjustified_numbers(figure, allowed: list[float]) -> list[str]:
    bad = []
    for text in _texts(figure):
        if not text:
            continue
        for match in _NUMBER.finditer(text):
            token = match.group(0)
            if any(_shown_matches(token, candidate) for candidate in allowed):
                continue
            where = " ".join(text.split())
            if len(where) > 140:
                where = where[:137] + "..."
            bad.append(f"{token} in {where!r}")
    return bad


def _processed_column(host, pick: str) -> str | None:
    if not isinstance(host.processed_data, pd.DataFrame):
        return None
    renamed = host.rename_map.get(pick, pick)
    if renamed in host.processed_data.columns:
        return renamed
    if pick in host.processed_data.columns:
        return pick
    return None


def _histogram_matches(figure, values) -> bool:
    finite = _finite(values)
    if finite.size == 0:
        return False
    blob = "\n".join(_texts(figure))
    return (
        f"Mean: {float(np.mean(finite)):.3f}" in blob
        and f"Min: {float(np.min(finite)):.3f}" in blob
        and f"Max: {float(np.max(finite)):.3f}" in blob
    )


def _quality_labels(figure) -> list[str]:
    labels = []
    for axis in figure.axes:
        if axis.get_title() != "Data Quality Distribution":
            continue
        labels.extend(text.get_text() for text in axis.texts)
    return labels


def _missing_axis_values(figure) -> list[float]:
    values = []
    for axis in figure.axes:
        if axis.get_xlabel() != "Missing Data (%)":
            continue
        for collection in axis.collections:
            offsets = np.asarray(collection.get_offsets(), dtype=float)
            if offsets.ndim == 2 and offsets.shape[1] == 2 and len(offsets):
                values.extend(float(item) for item in offsets[:, 0])
    return values


def _annotation_percents(figure) -> list[float]:
    found = []
    for text in _texts(figure):
        match = re.search(r"([-+]?\d+(?:\.\d+)?)%\s*missing", text)
        if match:
            found.append(float(match.group(1)))
    return found


def cell_problems(host, figure, view: str, mode: str, state: str, pick: str) -> list[str]:
    """What this cell got wrong. Empty means the cell passes."""
    problems = []
    errors = host._box.errors()
    if errors:
        title, message = errors[0][1], errors[0][2]
        text = " ".join(str(message or "").split())
        if len(text) > 240:
            text = text[:237] + "..."
        problems.append(f"showerror {title}: {text}")
    if figure is None:
        problems.append("no figure was drawn")
        return problems

    loaded = host.current_data
    processed_name = _processed_column(host, pick)
    loaded_values = loaded[pick].to_numpy(dtype=float) if pick in loaded.columns else None
    processed_values = None
    if processed_name is not None:
        processed_values = host.processed_data[processed_name].to_numpy(dtype=float)

    # A depth axis has to name the unit of the depths on that same dimension.
    frames = [loaded]
    if isinstance(host.processed_data, pd.DataFrame):
        frames.append(host.processed_data)
    for label, samples in _depth_bindings(figure):
        matched_kinds = set()
        for frame in frames:
            info = host.loaded_curve_info if frame is loaded else host.curve_info
            for column in _depth_columns(frame):
                reference = frame[column].to_numpy(dtype=float)
                if any(_range_matches(sample, reference) for sample in samples):
                    matched_kinds.add(_kind(_unit_of(info, column)) or "m")
        if not matched_kinds:
            problems.append(f"depth axis {label!r} does not match a depth column that was drawn")
            continue
        label_kind = "ft" if "(ft)" in label.lower() else "m" if "(m)" in label.lower() else None
        if label_kind not in matched_kinds:
            problems.append(
                f"depth axis {label!r} is not the unit of the depths drawn ({sorted(matched_kinds)})"
            )

    drawn_processed = processed_values is not None and (
        _series_in(figure, processed_values) or _histogram_matches(figure, processed_values)
    )
    drawn_loaded = loaded_values is not None and _series_in(figure, loaded_values)
    # Value-axis unit belongs to the copy whose values were drawn.
    expected_units = set()
    if drawn_processed and processed_name is not None:
        expected_units.add(_unit_of(host.curve_info, processed_name))
    if drawn_loaded or (state == "loaded" and loaded_values is not None and _series_in(figure, loaded_values)):
        expected_units.add(_unit_of(host.loaded_curve_info, pick))
    if drawn_loaded and not drawn_processed:
        expected_units.add(_unit_of(host.loaded_curve_info, pick))
    named = {pick}
    if processed_name:
        named.add(processed_name)
    for text in _axis_labels(figure):
        if not text or "(" not in text or ")" not in text:
            continue
        if not any(name in text for name in named):
            continue
        inside = text.split("(")[-1].split(")")[0].strip()
        if not inside or " " in inside or inside.lower() in ("processed", "original", "unprocessed", "log"):
            continue
        if expected_units and inside.lower() not in {unit.lower() for unit in expected_units if unit}:
            problems.append(f"value axis {text!r} names {inside}, not {sorted(expected_units)}")

    after_run = state != "loaded"
    if after_run and view != "unprocessed_curves":
        if processed_values is None:
            problems.append(f"processed column for {pick} is absent after the run")
        elif not drawn_processed:
            title = next((text for text in _texts(figure) if text), "")
            problems.append(f"processed trace of {pick} was not drawn ({title[:80]})")

    # % missing is read from the top of the curve entry. Statistics live one level down.
    if view == "unprocessed_curves" and isinstance(loaded, pd.DataFrame):
        for column in loaded.columns:
            percent = _missing_percent(loaded[column])
            if percent > 50 and not any(abs(shown - percent) < 0.05 for shown in _annotation_percents(figure)):
                problems.append(
                    f"unprocessed view did not show {percent:.1f}% missing for {column}; "
                    "the annotation reads the top-level missing percent, which is 0"
                )
                break
    if view == "quality_overview":
        missing_values = _missing_axis_values(figure)
        if missing_values and all(abs(value) < 1e-9 for value in missing_values):
            worst = max((_missing_percent(loaded[column]), column) for column in loaded.columns)
            problems.append(
                f"quality overview Missing Data axis is 0 for every curve; {worst[1]} is {worst[0]:.1f}% missing"
            )
        labels = _quality_labels(figure)
        numeric_labels = []
        for label in labels:
            try:
                numeric_labels.append(float(label))
            except ValueError:
                continue
        scores = []
        if isinstance(host.processing_results, dict):
            for result in host.processing_results.values():
                if isinstance(result, dict) and result.get("quality_score") is not None:
                    scores.append(float(result["quality_score"]))
        for label in numeric_labels:
            if not any(_shown_matches(f"{label:g}", score) for score in scores):
                problems.append(
                    f"quality overview pie labels a quality {label:g} that no quality_score measured"
                )
                break

    allowed = []
    if isinstance(loaded, pd.DataFrame):
        allowed.extend(_stats_from(loaded))
    if isinstance(host.processed_data, pd.DataFrame):
        allowed.extend(_stats_from(host.processed_data))
    allowed.extend(_result_numbers(host, pick))
    allowed.extend(_setting_numbers(host))
    unjustified = _unjustified_numbers(figure, allowed)
    if unjustified:
        shown = "; ".join(unjustified[:8])
        extra = len(unjustified) - 8
        if extra > 0:
            shown += f"; and {extra} more"
        problems.append(f"numbers the run did not calculate: {shown}")
    return problems


def _reason(view: str, mode: str, state: str, pick: str, problems: list[str]) -> str:
    detail = "; ".join(problems)
    if len(detail) > 500:
        detail = detail[:497] + "..."
    return f"{view} {mode} {state} pick {pick}: {detail}"


def _build_world():
    """Load the trap well and run each state once."""
    host = hostmod.build_host()
    host.file_path_var.set(str(_TRAP))
    host.load_file()
    if host._box.errors():
        raise AssertionError(f"load_file showed an error: {host._box.errors()[0]}")
    if not isinstance(host.current_data, pd.DataFrame) or len(host.current_data.columns) <= 20:
        raise AssertionError(f"trap well has {None if host.current_data is None else len(host.current_data.columns)} curves")
    loaded = hostmod.capture_state(host)
    run_notes = {}

    def _run(name, **settings):
        hostmod.restore_state(host, loaded)
        hostmod.run_processing(host, **settings)
        run_notes[name] = [call[1] for call in host._box.errors()]
        return hostmod.capture_state(host)

    default = _run("default", rename=True, standardize=False, depth_unit="ft", depth_chosen=False)
    hostmod.restore_state(host, default)
    trap_id = host.active_well_id
    host.load_data(str(_PARTNER))
    partner_id = host.active_well_id
    host.set_active_well(trap_id)
    run_notes["switched"] = [call[1] for call in host._box.errors()]
    switched = hostmod.capture_state(host)
    states = {
        "loaded": loaded,
        "default": default,
        "rename_off": _run("rename_off", rename=False, standardize=False, depth_unit="ft", depth_chosen=False),
        "metres": _run("metres", rename=True, standardize=False, depth_unit="m", depth_chosen=True),
        "standardize": _run("standardize", rename=True, standardize=True, depth_unit="ft", depth_chosen=False),
        "switched": switched,
    }
    picks = _choose_picks(states["default"], loaded)
    meta = {
        "rename_map": dict(states["default"]["rename_map"]),
        "run_errors": run_notes,
        "trap_id": trap_id,
        "partner_id": partner_id,
        "picks": picks,
        "loaded_units": {
            name: _unit_of(loaded["loaded_curve_info"], name) for name in loaded["current_data"].columns
        },
        "depth_unit_after_default": _unit_of(default["curve_info"], "DEPTH")
        or _unit_of(default["curve_info"], "DEPT"),
        "upload_note": loaded["upload_note"],
    }
    return host, states, meta


def _choose_picks(default: dict, loaded: dict) -> dict[str, str]:
    """Loaded names: a renamed curve with gaps, an unrenamed non-LFP curve, the percent curve."""
    frame = loaded["current_data"]
    rename = default["rename_map"]
    renamed = [column for column in frame.columns if column in rename]
    if not renamed:
        raise AssertionError("default run renamed nothing")
    renamed_gaps = max(renamed, key=lambda column: _missing_percent(frame[column]))
    unrenamed = [
        column
        for column in frame.columns
        if column not in rename and not str(column).startswith("LFP_") and str(column).upper() not in _DEPTH_NAMES
    ]
    if "GR" not in unrenamed:
        raise AssertionError(f"GR was not an unrenamed non-depth curve: {unrenamed}")
    if "NPOR" not in frame.columns:
        raise AssertionError("percent curve NPOR is not in the loaded well")
    return {"renamed_gaps": renamed_gaps, "unrenamed": "GR", "percent": "NPOR"}


@pytest.fixture(scope="module")
def world():
    return _build_world()


def _pick_name(meta, pick: str) -> str:
    return meta["picks"][pick]


def _draw_cell(world, view, mode, state, pick):
    host, states, meta = world
    hostmod.restore_state(host, states[state])
    name = _pick_name(meta, pick)
    others = [item for item in meta["picks"].values() if item != name]
    secondary, third = others[0], others[1]
    try:
        figure = hostmod.draw(host, view, mode, name, secondary, third)
        problems = cell_problems(host, figure, view, mode, state, name)
    except Exception as exc:
        problems = [f"exception {type(exc).__name__}: {exc}"]
        figure = None
    if figure is not None:
        import matplotlib.pyplot as plt

        plt.close(figure)
    return problems


@pytest.mark.parametrize(
    ("view", "mode", "state", "pick"),
    [_cell(view, mode, state, pick) for view in VIEWS for mode in MODES for state in STATES for pick in ("renamed_gaps", "unrenamed", "percent")],
)
def test_view_matrix(world, view, mode, state, pick):
    problems = _draw_cell(world, view, mode, state, pick)
    assert not problems, _reason(view, mode, state, world[2]["picks"][pick], problems)


def _table_problems(host, state: str) -> list[str]:
    problems = []
    if host._box.errors():
        problems.append(f"showerror {host._box.errors()[0][1]}: {host._box.errors()[0][2]}")
    loaded = host.current_data
    for row in host.data_tree.rows:
        if len(row) < 6:
            problems.append(f"data tab row {row} is short")
            continue
        column, _kind_name, _unit, range_text, _quality, missing = row[:6]
        if column not in loaded.columns:
            problems.append(f"data tab lists {column}, which is not a loaded column")
            continue
        calculated = _missing_percent(loaded[column])
        if missing != f"{calculated:.1f}%":
            problems.append(
                f"data tab {state} {column} missing {missing}, calculated {calculated:.1f}%"
            )
        series = pd.to_numeric(loaded[column], errors="coerce").to_numpy(dtype=float)
        finite = series[np.isfinite(series)]
        allowed = [calculated, float(len(series)), float(np.isnan(series).sum())]
        if finite.size:
            allowed.extend([float(np.min(finite)), float(np.max(finite)), float(np.mean(finite))])
        allowed.extend(_setting_numbers(host))
        allowed.extend(_result_numbers(host, column))
        for field in (range_text, _quality):
            for token in _NUMBER.findall(str(field)):
                if any(_shown_matches(token, candidate) for candidate in allowed):
                    continue
                problems.append(f"data tab {column} shows {token} in {field!r}")
                break
        if len(problems) > 8:
            break
    return problems


def _state_param(kind: str, state: str):
    reason = _XFAILS.get((kind, "n/a", state, "n/a"))
    marks = []
    if reason:
        marks.append(pytest.mark.xfail(strict=True, reason=reason))
    return pytest.param(state, marks=marks, id=f"{kind}-{state}")


@pytest.mark.parametrize("state", [_state_param("data_tab", state) for state in STATES])
def test_data_tab_for_each_state(world, state):
    host, states, _meta = world
    hostmod.restore_state(host, states[state])
    host._box.calls.clear()
    host.data_tree.rows.clear()
    host.data_tree._children.clear()
    host.update_data_display()
    problems = _table_problems(host, state)
    assert not problems, f"data tab {state}: {'; '.join(problems)}"


def _report_problems(host, state: str) -> list[str]:
    if host._box.errors():
        return [f"showerror {host._box.errors()[0][1]}: {host._box.errors()[0][2]}"]
    try:
        report = host.create_comprehensive_report()
    except Exception as exc:
        return [f"exception {type(exc).__name__}: {exc}"]
    allowed = []
    if isinstance(host.current_data, pd.DataFrame):
        allowed.extend(_stats_from(host.current_data))
    if isinstance(host.processed_data, pd.DataFrame):
        allowed.extend(_stats_from(host.processed_data))
    allowed.extend(_setting_numbers(host))
    results = host.processing_results if isinstance(host.processing_results, dict) else {}
    for result in results.values():
        if isinstance(result, dict):
            for key, value in result.items():
                if isinstance(value, (int, float, np.floating)) and np.isfinite(value):
                    allowed.append(float(value))
                elif isinstance(value, dict):
                    for inner in value.values():
                        if isinstance(inner, (int, float, np.floating)) and not isinstance(inner, bool):
                            if np.isfinite(float(inner)):
                                allowed.append(float(inner))
    bad = []
    for line in report.splitlines():
        for token in _NUMBER.findall(line):
            if any(_shown_matches(token, candidate) for candidate in allowed):
                continue
            bad.append(f"{token} in {line.strip()[:120]!r}")
    if bad:
        return [f"report numbers the run did not calculate: {'; '.join(bad[:8])}"]
    return []


@pytest.mark.parametrize("state", [_state_param("report", state) for state in STATES])
def test_report_for_each_state(world, state):
    host, states, _meta = world
    hostmod.restore_state(host, states[state])
    host._box.calls.clear()
    problems = _report_problems(host, state)
    assert not problems, f"report {state}: {'; '.join(problems)}"
