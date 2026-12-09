"""A porosity curve converted from percent to v/v on upload keeps its percent statistics.

The monolith is not imported. The load host, the LAS writer and the report
preparation come from the L5 modules. update_data_display on that host is a
stub; the real one is put back from the L5b compile. Synthetic wells only.

Structure:
- _load_converted_porosity writes NPOR as 20, 30, 40 percent and accepts the conversion.
- _require_converted fails the setup unless the column is 0.2, 0.3, 0.4 and the unit is v/v.
- The two tests are the Data tab range and the report range and mean.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.legacy import test_old_app_l5 as l5
from tests.legacy import test_old_app_l5b as l5b
from tests.legacy import test_old_app_l5c as l5c

_CURVE = "NPOR"
_PERCENT_ROWS = [[1000.0, 20.0], [1100.0, 30.0], [1200.0, 40.0]]
_CONVERTED = [0.2, 0.3, 0.4]

_DATA_TAB_XFAIL = pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "analyze_curves (9755-9770) stores min, max, mean and std before the upload "
        "conversion divides the column by 100 and sets the unit to v/v (2946-2947); "
        "ensure_curve_statistics (2987) only fills statistics that are missing (9969), "
        "and _keep_loaded_curve_record (2988) copies those statistics into the loaded "
        "record (5140-5142); the unclear-unit path does the same (3021-3027); the Data "
        "tab prints that min and max (10056-10063)"
    ),
)

_REPORT_XFAIL = pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "analyze_curves (9755-9770) stores min, max, mean and std before the upload "
        "conversion divides the column by 100 and sets the unit to v/v (2946-2947); "
        "ensure_curve_statistics (2987) only fills statistics that are missing (9969), "
        "and _keep_loaded_curve_record (2988) copies those statistics into the loaded "
        "record (5140-5142); the unclear-unit path does the same (3021-3027); the "
        "report prints them as Range and Mean, Std (11510-11511)"
    ),
)


def _load_converted_porosity(tmp_path: Path):
    """The percent well from the L5c conversion check, with the conversion accepted."""
    path = tmp_path / "porosity.las"
    l5._write_las(
        path,
        "POR",
        [("DEPTH", "M", "Depth"), (_CURVE, "%", "Neutron porosity")],
        _PERCENT_ROWS,
    )
    host = l5c._load_host()
    host.standardize_on_upload_var = l5._Flag(True)
    host.standardize_porosity_var = l5._Flag(True)
    host._show_conversion_confirmation_dialog = lambda candidates: [item["name"] for item in candidates]
    host.file_path_var = l5._Flag(str(path))
    host.load_file()
    return host, path


def _require_converted(host, path: Path) -> None:
    """The file loaded, the column is v/v, and the values are 0.2, 0.3 and 0.4."""
    if getattr(host.status_label, "text", "") == "Failed to load file":
        tail = " | ".join(str(line) for line in host._log[-8:])
        pytest.fail(f"{path.name} did not load: {tail}")
    frame = host.current_data
    if not isinstance(frame, l5.pd.DataFrame) or _CURVE not in frame.columns:
        pytest.fail(f"{path.name} did not load an {_CURVE} column")
    values = frame[_CURVE].to_numpy(dtype=float)
    if values.shape != (len(_CONVERTED),) or not np.allclose(values, _CONVERTED):
        pytest.fail(f"{_CURVE} column is {values.tolist()}, not 0.2, 0.3, 0.4")
    record = host.loaded_curve_info
    entry = record.get(_CURVE) if isinstance(record, dict) else None
    unit = entry.get("unit") if isinstance(entry, dict) else None
    if unit != "v/v":
        pytest.fail(f"loaded record unit for {_CURVE} is {unit!r}, not v/v")


def _npor_block(report: str) -> str:
    if f"CURVE: {_CURVE}" not in report:
        pytest.fail(f"the report has no {_CURVE} section")
    return report.split(f"CURVE: {_CURVE}", 1)[1].split("\nCURVE:", 1)[0]


@_DATA_TAB_XFAIL
def test_data_tab_shows_the_converted_porosity_range(tmp_path):
    """NPOR is 0.2, 0.3, 0.4 v/v. The Data tab must show that range."""
    host, path = _load_converted_porosity(tmp_path)
    _require_converted(host, path)
    l5b._equip(host)
    host.get_depth_aware_parameters = l5b._depth_params
    host._count_consecutive_missing = lambda _series: []
    host.data_tree = l5b._Tree()
    host.update_data_display()
    rows = [row for row in host.data_tree.rows if row[0] == _CURVE]
    if len(rows) != 1:
        shown = [row[0] for row in host.data_tree.rows]
        pytest.fail(f"Data tab did not list one {_CURVE} row: {shown}")
    assert rows[0][3] == "0.20 - 0.40"


@_REPORT_XFAIL
def test_report_shows_the_converted_porosity_range_and_mean(tmp_path):
    """NPOR is 0.2, 0.3, 0.4 v/v. The report must show that range and mean."""
    host, path = _load_converted_porosity(tmp_path)
    _require_converted(host, path)
    l5c._prepare_report(host)
    block = _npor_block(host.create_comprehensive_report())
    missing = []
    if "Range: 0.200 to 0.400" not in block:
        missing.append("Range: 0.200 to 0.400")
    if "Mean: 0.300" not in block:
        missing.append("Mean: 0.300")
    shown = [line.strip() for line in block.splitlines() if "Range:" in line or "Mean:" in line]
    assert not missing, f"{_CURVE} section shows {shown}; missing {missing}"
