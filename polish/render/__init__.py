"""Headless display model. No UI toolkit is imported here. D73, D74, D78, D104.

Structure
---------
depth_pixels
    The one depth-to-pixel mapping, shared by bins and the coverage strip.
bin_curve, PixelBins
    Per-pixel bins of one curve over a depth window.
hit_test
    The nearest actual sample to a depth.
annotate, SampleAnnotation
    What a hover readout states about one sample.
coverage_rows, combine_rows, CoverageRows, RowBody, state_sentence
    Full-well coverage rows: gap, measured, not logged, and the changed gutter.
"""

from polish.render.bins import PixelBins, SampleAnnotation, annotate, bin_curve, depth_pixels, hit_test
from polish.render.coverage import CoverageRows, RowBody, combine_rows, coverage_rows, state_sentence

__all__ = [
    "CoverageRows",
    "PixelBins",
    "RowBody",
    "SampleAnnotation",
    "annotate",
    "bin_curve",
    "combine_rows",
    "coverage_rows",
    "depth_pixels",
    "hit_test",
    "state_sentence",
]
