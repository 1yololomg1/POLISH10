"""US/F and G/C3 must convert like the table's spellings, and keep the declared text.

Two synthetic wells in each test, identical values, different unit spelling.
The run is l5._run with rename off, standardize on, and depth unit m. The
curve types are the ones the L5c sonic test and the L6 density test use.
The popup is drawn the way the L5c test draws it. Nothing here changes the app.

Structure:
- _run_well builds one host and runs it once.
- _converted is the conversions_applied entry for one curve, or None.
- _converted_popup is the original line the single-curve popup labelled as converted.
- The two tests are sonic US/F against US/FT, and density G/C3 against G/CC.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.legacy import test_old_app_l5 as l5
from tests.legacy import test_old_app_l5c as l5c


def _run_well(frame: pd.DataFrame, info: dict):
    """One well, one run. The frame handed to the host is a copy."""
    host = l5._host(frame.copy(), info)
    signature = l5._run(host, rename=False, standardize=True, unit="m")
    return host, signature


def _converted(host, curve: str):
    """The conversions_applied entry for curve, when there is exactly one."""
    applied = host.unit_standardizer.unit_analysis_results.get("conversions_applied", [])
    entries = [entry for entry in applied if entry.get("curve") == curve]
    if len(entries) != 1:
        return None
    return entries[0]


def _require_converted(host, signature, curve: str, spelling: str) -> None:
    """The table spelling did convert. A miss here is a broken setup."""
    entry = _converted(host, curve)
    _columns, _values, units, _types = signature
    if entry is None or entry.get("from_unit") == entry.get("to_unit"):
        pytest.fail(f"{spelling} well did not convert {curve}")
    if units.get(curve) != entry.get("to_unit"):
        pytest.fail(f"{spelling} well left {curve} in {units.get(curve)!r}, not {entry.get('to_unit')!r}")


def _converted_popup(host, curve: str):
    """Label and x data of the popup line whose label says converted from.

    Drawn the way test_single_curve_value_axis_uses_the_processed_unit draws
    the DT popup. None when that line is absent.
    """
    l5c._equip(host)
    figure = l5.Figure()
    try:
        host._plot_single_curve_popup(figure, curve)
        if not figure.axes:
            return None
        lines = [line for line in figure.axes[0].get_lines() if "converted from" in line.get_label()]
        if not lines:
            return None
        xdata = np.asarray(lines[0].get_xdata(), dtype=float).copy()
        return lines[0].get_label(), xdata
    finally:
        l5.plt.close(figure)


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "US/F is absent from the sonic table (129–130); the declared spelling "
        "is looked up at 258, 342, 552, 689 and 15234"
    ),
)
def test_us_f_converts_like_us_ft_and_keeps_the_declared_spelling():
    """DT in US/F comes out like DT in US/FT, and the record still says US/F.

    The curve type is SONIC_COMPRESSIONAL, the type the L5c single-curve
    test uses. The popup's converted line keeps the declared spelling and
    uses the same x values as the US/FT well's converted line.
    """
    values = [80.0, 90.0, 100.0]
    frame = pd.DataFrame({"DEPT": [1000.0, 2000.0, 3048.0], "DT": values})

    def info(unit: str) -> dict:
        return {
            "DEPT": l5._entry("M", "DEPTH_MEASURED", "Depth"),
            "DT": l5._entry(unit, "SONIC_COMPRESSIONAL", "Sonic"),
        }

    host_table, signature_table = _run_well(frame, info("US/FT"))
    host_alias, signature_alias = _run_well(frame, info("US/F"))
    _require_converted(host_table, signature_table, "DT", "US/FT")
    table_popup = _converted_popup(host_table, "DT")
    if table_popup is None:
        pytest.fail("US/FT well's popup has no converted line")

    _columns_table, values_table, units_table, _types_table = signature_table
    _columns_alias, values_alias, units_alias, _types_alias = signature_alias
    assert units_alias["DT"] == units_table["DT"]
    assert values_alias["DT"] == values_table["DT"]
    alias_entry = _converted(host_alias, "DT")
    assert alias_entry is not None and alias_entry.get("from_unit") == "US/F"
    assert host_alias.curve_info["DT"].get("original_unit") == "US/F"
    alias_popup = _converted_popup(host_alias, "DT")
    assert alias_popup is not None
    assert alias_popup[0] == "Original (converted from US/F)"
    assert np.allclose(alias_popup[1], table_popup[1])


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason=(
        "G/C3 is absent from the density table (63–64); the declared spelling "
        "is looked up at 258, 342, 552, 689 and 15234"
    ),
)
def test_g_c3_converts_like_g_cc_and_keeps_the_declared_spelling():
    """RHOB in G/C3 comes out like RHOB in G/CC, and the record still says G/C3.

    The curve type is density, the type the L6 report test uses. No popup.
    """
    values = [2.2, 2.4, 2.6]
    frame = pd.DataFrame({"DEPT": [1000.0, 1001.0, 1002.0], "RHOB": values})

    def info(unit: str) -> dict:
        return {
            "DEPT": l5._entry("M", "depth", "Measured depth"),
            "RHOB": l5._entry(unit, "density", "Bulk density"),
        }

    host_table, signature_table = _run_well(frame, info("G/CC"))
    host_alias, signature_alias = _run_well(frame, info("G/C3"))
    _require_converted(host_table, signature_table, "RHOB", "G/CC")

    _columns_table, values_table, units_table, _types_table = signature_table
    _columns_alias, values_alias, units_alias, _types_alias = signature_alias
    assert units_alias["RHOB"] == units_table["RHOB"]
    assert values_alias["RHOB"] == values_table["RHOB"]
    alias_entry = _converted(host_alias, "RHOB")
    assert alias_entry is not None and alias_entry.get("from_unit") == "G/C3"
    assert host_alias.curve_info["RHOB"].get("original_unit") == "G/C3"
