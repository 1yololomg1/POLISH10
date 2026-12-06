"""The report must list a conversion that was done by a function.

One synthetic well. The depth curve, the factor curve and the function curve
use a name, a category and a unit from core/unit_standardization.py. The run
and the report host are the L5 helpers. Nothing here changes the app.
"""

from __future__ import annotations

import pandas as pd
import pytest

from tests.legacy import test_old_app_l5 as l5
from tests.legacy import test_old_app_l5c as l5c


@pytest.mark.xfail(
    strict=True,
    raises=KeyError,
    reason=(
        "report reads conv['factor'] at 11608; function conversions are "
        "recorded without it, core/unit_standardization.py 405-406"
    ),
)
def test_report_lists_a_function_conversion():
    """A factor conversion and an apply conversion are both listed.

    DEPT is depth in M, already the standard unit. RHOB is density in G/CC,
    converted by the factor 1000 to KG/M3. TEMP is temperature in DEGF,
    converted by the Fahrenheit apply function to DEGC. The report replacement
    from the L5c helper is undone so the text is read from that record.
    """
    frame = pd.DataFrame(
        {
            "DEPT": [1000.0, 1001.0, 1002.0],
            "RHOB": [2.2, 2.4, 2.6],
            "TEMP": [68.0, 104.0, 212.0],
        }
    )
    info = {
        "DEPT": l5._entry("M", "depth", "Measured depth"),
        "RHOB": l5._entry("G/CC", "density", "Bulk density"),
        "TEMP": l5._entry("DEGF", "temperature", "Temperature"),
    }
    host = l5._host(frame, info)
    l5._run(host, rename=False, standardize=True, unit="m")
    l5c._equip(host)
    read_record = host.unit_standardizer.get_unit_analysis_for_report
    l5c._prepare_report(host)
    host.unit_standardizer.get_unit_analysis_for_report = read_record

    applied = host.unit_standardizer.get_unit_analysis_for_report()["conversions_applied"]
    by_curve = {entry["curve"]: entry for entry in applied}
    assert set(by_curve) == {"RHOB", "TEMP"}, applied
    factor_conversion = by_curve["RHOB"]
    function_conversion = by_curve["TEMP"]
    assert factor_conversion["from_unit"] == "G/CC", factor_conversion
    assert factor_conversion["to_unit"] == "KG/M3", factor_conversion
    assert "factor" in factor_conversion, factor_conversion
    assert function_conversion["from_unit"] == "DEGF", function_conversion
    assert function_conversion["to_unit"] == "DEGC", function_conversion
    assert "factor" not in function_conversion, function_conversion

    text = host.create_comprehensive_report()
    assert isinstance(text, str) and text
    for entry in (factor_conversion, function_conversion):
        listed = f"{entry['curve']}: {entry['from_unit']} → {entry['to_unit']}"
        assert listed in text, listed
    factor_text = f"×{factor_conversion['factor']:.4f}"
    factor_line = next(
        line for line in text.splitlines() if "RHOB: G/CC → KG/M3" in line
    )
    assert factor_text in factor_line, factor_line
