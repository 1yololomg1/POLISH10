"""A recorded prefix strip. D103, UXC4.

This module imports neither polish.decisions nor polish.stages. Stage 2 and
the decisions layer both import it, so neither has to import the other to
share the choice record.

Structure
---------
PrefixChoice
    One prefix, the curves the decision left out, and the decision that
    recorded the strip.
"""

from __future__ import annotations

from dataclasses import dataclass

from polish.model.ids import CurveRef


def _nonempty(text: str | None) -> bool:
    return isinstance(text, str) and text.strip() != ""


@dataclass(frozen=True)
class PrefixChoice:
    """One recorded prefix strip for this file. D103, UXC4.

    Stage 2 applies this only when the caller passes it. ``excluded`` are
    members of the prefix group the decision left out. ``decision_id`` is
    the decision that recorded the strip.

    Parameters
    ----------
    prefix:
        The recognised vendor prefix, as the prefix table writes it.
    excluded:
        Curve references the decision left out. Empty when none were left out.
    decision_id:
        The decision that recorded the strip.
    """

    prefix: str
    excluded: tuple[CurveRef, ...]
    decision_id: str

    def __post_init__(self) -> None:
        if not _nonempty(self.prefix):
            raise ValueError("A prefix choice requires a prefix.")
        if type(self.excluded) is not tuple or any(not isinstance(item, CurveRef) for item in self.excluded):
            raise TypeError("excluded must be a tuple of CurveRef.")
        if len(set(self.excluded)) != len(self.excluded):
            raise ValueError("A prefix choice lists an excluded curve more than once.")
        if not _nonempty(self.decision_id):
            raise ValueError("A prefix choice requires a decision id.")
