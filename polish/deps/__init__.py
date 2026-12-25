"""What a stage result was built from, and what is now out of date. D80, D102, UXC3.

Structure
---------
ResultStamp, StampedRun
    One stage result's answers, the decisions its selectors were given, the
    rule and table versions, and the upstream results.
freshness
    Compare a stamp with a session. Write nothing and run nothing.
parameter_records
    The one parameter declaration: a depth-derived quantity after a unit change.
stale_stage_numbers
    Stage numbers a caller can pass to the runner.
impact_summary
    The stages and decisions one trigger made stale.
"""

from polish.deps.staleness import (
    ImpactSummary,
    ResultStamp,
    StampedRun,
    freshness,
    impact_summary,
    parameter_records,
    stale_stage_numbers,
    stamp_run,
)

__all__ = [
    "ResultStamp",
    "StampedRun",
    "ImpactSummary",
    "stamp_run",
    "freshness",
    "parameter_records",
    "stale_stage_numbers",
    "impact_summary",
]
