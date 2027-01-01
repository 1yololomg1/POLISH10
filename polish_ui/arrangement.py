"""Coverage columns: slots, the other stack, and presentation-only moves. D104, UXC5.

Matching is by Stage 2 family, never by mnemonic. The INDEX curve gets no
column. Stack onto, Pull out, and Reset change only this arrangement. Nothing
here writes a file or calls an engine function.

Structure
---------
StripCurve
    One curve the strip may give a column: identity, family, and role.
StripColumn
    One header in the current arrangement, and the curves it holds.
Arrangement
    The opening columns and the moves that return to them.
arrange
    Build the opening arrangement from curves in file order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from polish.model.states import CurveRole
from polish_ui.wording import (
    NO_CURVE_OF_THAT_KIND,
    NO_WATER_SATURATION_FAMILY,
    curve_header_tip,
    other_header,
    stack_header,
)

# Left to right. Sw has an empty family list: families.json has no water-saturation family.
SLOTS: tuple[tuple[str, frozenset[str]], ...] = (
    ("DTP", frozenset({"SONIC_COMPRESSIONAL"})),
    ("DTS", frozenset({"SONIC_SHEAR"})),
    ("Density", frozenset({"BULK_DENSITY"})),
    ("Porosity", frozenset({
        "NEUTRON_POROSITY",
        "NEUTRON_COMPENSATED",
        "NEUTRON_EPITHERMAL",
        "NEUTRON_DUAL",
        "NMR_POROSITY",
    })),
    ("Sw", frozenset()),
    ("GR", frozenset({"GAMMA_RAY_TOTAL"})),
    ("ILD", frozenset({"RESISTIVITY_DEEP"})),
    ("Caliper", frozenset({"CALIPER"})),
)

_SLOT_OF = {family: name for name, families in SLOTS for family in families}
_OTHER = "Other"


def slot_for(family_id: str | None) -> str | None:
    """The slot a family opens in, or None when it has no slot. D104, D105.

    ``SLOTS`` is the one definition. A missing family is not given a slot.
    """

    if family_id is None:
        return None
    return _SLOT_OF.get(family_id)


@dataclass(frozen=True)
class StripCurve:
    """One curve considered for a column. D104.

    ``slot_name`` is the slot it opened in, or "Other". It stays on the curve
    so a pulled-out column can still name that slot.
    """

    column_index: int
    mnemonic: str
    family_id: str | None
    role: CurveRole
    family_words: str
    slot_name: str


@dataclass
class StripColumn:
    """One column header and the curves drawn in it. D104, UXC5."""

    header: str
    tooltip: str
    kind: str
    slot: str | None
    members: list[StripCurve]


class Arrangement:
    """The columns on screen, and the three presentation moves. D104, UXC5.

    ``columns`` is the live order. Reset copies the opening arrangement back.
    """

    def __init__(self, opening: tuple[StripColumn, ...]) -> None:
        self._opening = opening
        self.columns: list[StripColumn] = []
        self._pull_at = 0
        self.reset()

    def headers(self) -> tuple[str, ...]:
        """The header text of each column, left to right. D104."""

        return tuple(column.header for column in self.columns)

    def tooltips(self) -> tuple[str, ...]:
        """The tooltip of each column, left to right. D104."""

        return tuple(column.tooltip for column in self.columns)

    def stack_onto(self, source: int, target: int) -> None:
        """Join ``source`` to ``target``. The stack stays at the target. D104, UXC5.

        The columns that were to the right of the source close up. The result
        is a stack the user made, headed "k curves".
        """

        if source == target or not 0 <= source < len(self.columns) or not 0 <= target < len(self.columns):
            return
        source_column = self.columns[source]
        target_column = self.columns[target]
        target_column.members = list(target_column.members) + list(source_column.members)
        target_column.kind = "stack"
        target_column.slot = None
        target_column.header = stack_header(len(target_column.members))
        target_column.tooltip = _members_tooltip(target_column.header, target_column.members)
        del self.columns[source]
        if source < self._pull_at:
            self._pull_at -= 1
        self._clamp_pull_at()

    def pull_out(self, column: int, member: int) -> None:
        """Give one stack member its own column, right after the Caliper slot. D104, UXC5.

        Pulled curves stay in the order they were pulled. An opening "Other"
        stack keeps that header at any count, including one. A stack the
        user made keeps "k curves" while it still holds several curves.
        When one curve is left, that stack becomes the remaining curve's
        own column, in the stack's place.
        """

        if not 0 <= column < len(self.columns):
            return
        host = self.columns[column]
        if host.kind not in ("other", "stack") or not 0 <= member < len(host.members):
            return
        taken = host.members.pop(member)
        removed_host = False
        if host.kind == "other":
            host.header = other_header(len(host.members))
            host.tooltip = _members_tooltip(host.header, host.members)
        elif len(host.members) > 1:
            host.header = stack_header(len(host.members))
            host.tooltip = _members_tooltip(host.header, host.members)
        elif len(host.members) == 1:
            _as_own_column(host, host.members[0])
        else:
            del self.columns[column]
            if column < self._pull_at:
                self._pull_at -= 1
            removed_host = True
        pulled = StripColumn(
            header=taken.mnemonic,
            tooltip=curve_header_tip(taken.mnemonic, taken.slot_name, taken.family_words),
            kind="pulled",
            slot=None,
            members=[taken],
        )
        if removed_host:
            self._clamp_pull_at()
        self.columns.insert(self._pulled_end(), pulled)

    def reset(self) -> None:
        """Return to the columns the file opened with. D104, UXC5."""

        self.columns = [
            StripColumn(column.header, column.tooltip, column.kind, column.slot, list(column.members))
            for column in self._opening
        ]
        self._set_pull_at()

    def _set_pull_at(self) -> None:
        """The pull-out zone starts just after the Caliper slot."""

        self._pull_at = len(self.columns)
        for index, column in enumerate(self.columns):
            if column.slot == "Caliper":
                self._pull_at = index + 1

    def _clamp_pull_at(self) -> None:
        if self._pull_at < 0:
            self._pull_at = 0
        if self._pull_at > len(self.columns):
            self._pull_at = len(self.columns)

    def _pulled_end(self) -> int:
        """Index just after the curves already pulled, still after Caliper."""

        index = min(self._pull_at, len(self.columns))
        while index < len(self.columns) and self.columns[index].kind == "pulled":
            index += 1
        return index


def arrange(curves: Sequence[StripCurve]) -> Arrangement:
    """Opening columns for one file, in file order inside each slot. D104.

    A curve whose role is INDEX is left out. A family that belongs to a slot
    goes there. Every other curve goes in the one "Other N" stack. A slot
    with no curve is one empty column. Sw is always that empty column.
    """

    grouped: dict[str, list[StripCurve]] = {name: [] for name, _families in SLOTS}
    other: list[StripCurve] = []
    for curve in curves:
        if curve.role is CurveRole.INDEX:
            continue
        slot = _SLOT_OF.get(curve.family_id) if curve.family_id is not None else None
        placed = _with_slot(curve, slot if slot is not None else _OTHER)
        if slot is None:
            other.append(placed)
        else:
            grouped[slot].append(placed)
    columns: list[StripColumn] = []
    for name, _families in SLOTS:
        found = grouped[name]
        if not found:
            columns.append(_empty(name))
            continue
        for curve in found:
            columns.append(_curve_column(curve, name))
    columns.append(_other(other))
    opening = tuple(
        StripColumn(column.header, column.tooltip, column.kind, column.slot, list(column.members))
        for column in columns
    )
    return Arrangement(opening)


def _with_slot(curve: StripCurve, slot_name: str) -> StripCurve:
    return StripCurve(
        curve.column_index,
        curve.mnemonic,
        curve.family_id,
        curve.role,
        curve.family_words,
        slot_name,
    )


def _as_own_column(column: StripColumn, curve: StripCurve) -> None:
    """Turn a stack column into this one curve, where the stack stood. D104, UXC5.

    The header, tooltip, and kind are the curve's own, so the strip paints
    that curve's colour. The opening "Other" stack stays a stack and keeps
    its own header.
    """

    column.header = curve.mnemonic
    column.tooltip = curve_header_tip(curve.mnemonic, curve.slot_name, curve.family_words)
    column.kind = "curve"
    column.slot = None if curve.slot_name == _OTHER else curve.slot_name
    column.members = [curve]


def _curve_column(curve: StripCurve, slot: str) -> StripColumn:
    return StripColumn(
        header=curve.mnemonic,
        tooltip=curve_header_tip(curve.mnemonic, slot, curve.family_words),
        kind="curve",
        slot=slot,
        members=[curve],
    )


def _empty(slot: str) -> StripColumn:
    tooltip = NO_WATER_SATURATION_FAMILY if slot == "Sw" else NO_CURVE_OF_THAT_KIND
    return StripColumn(header=slot, tooltip=tooltip, kind="empty", slot=slot, members=[])


def _other(members: list[StripCurve]) -> StripColumn:
    header = other_header(len(members))
    return StripColumn(
        header=header,
        tooltip=_members_tooltip(header, members),
        kind="other",
        slot=None,
        members=list(members),
    )


def _members_tooltip(header: str, members: Sequence[StripCurve]) -> str:
    lines = [header]
    for member in members:
        lines.append(f"{member.mnemonic}, {member.family_words}")
    return "\n".join(lines)
