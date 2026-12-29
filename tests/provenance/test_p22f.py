"""Not done by POLISH rows from a made-up review document. D106, D110.

The gap heading in the inventory: tests/provenance/test_p22e.py
test_review_markdown_uses_plain_words_and_the_gap_heading.
"""

from __future__ import annotations

from polish.model.states import GapClass
from polish.provenance.review import _declined_rows


def test_a_tool_absence_gap_row_says_the_gap_was_not_filled():
    """One TOOL_ABSENCE_EVIDENCED gap becomes one 'Gap not filled' row. D106, D110."""

    document = {
        "refusals": [],
        "non_eligibility": [],
        "gap_inventory": [
            {
                "mnemonic": "GR",
                "sample_start": 20,
                "sample_end": 25,
                "depth_at_start": 1010.0,
                "depth_at_end": 1012.0,
                "class": GapClass.TOOL_ABSENCE_EVIDENCED.value,
            }
        ],
        "depth": {"depth_unit": "M"},
    }
    assert _declined_rows(document) == ["Gap not filled: GR, 1010.00 to 1012.00 M, 5 samples"]


def test_an_empty_curve_part_is_left_out_of_the_row():
    """A not-validated row leaves out a name, a reason or evidence that is empty. D106, D110."""

    document = {
        "refusals": [],
        "non_eligibility": [
            {
                "field": "validity",
                "mnemonic": "RM",
                "reason": "",
                "evidence": "An evidence tier of CITED, OBSERVED, or USER_DEFINED.",
            }
        ],
        "gap_inventory": [],
        "depth": {"depth_unit": "M"},
    }
    assert _declined_rows(document) == [
        "Not automatically validated: RM. "
        "Evidence that would make them eligible: An evidence tier of CITED, OBSERVED, or USER_DEFINED."
    ]
