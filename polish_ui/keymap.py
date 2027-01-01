"""Keyboard map for the shell. D100, D83, UXC5.

One tuple of bindings. The window handles keys only from this module, and
the help overlay is drawn from the same tuple. A binding whose ``prompt``
is None is built here. Any other prompt names where that action is built.

Structure
---------
Binding
    Keys, where they act, the action words, and the prompt that builds it.
BINDINGS
    The approved map (3 Dec 2026).
key_token
    The binding key for one Qt press, or None when the map does not use it.
binding_for
    The binding for that key in a place.
overlay_text
    The help overlay, one line per binding.
"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6 import QtCore, QtGui

# Single-character presses, including the shifted forms of + ? and the letters.
_TEXT_KEYS = {
    "j": "J",
    "k": "K",
    "a": "A",
    "x": "X",
    "m": "M",
    "d": "D",
    "b": "B",
    "o": "O",
    "g": "G",
    "z": "Z",
    "?": "?",
    "+": "+",
    "-": "−",
    "−": "−",
    "[": "[",
    "]": "]",
    "1": "1",
    "2": "2",
    "3": "3",
    "4": "4",
    "5": "5",
    "6": "6",
    "7": "7",
    "8": "8",
    "9": "9",
}


@dataclass(frozen=True)
class Binding:
    """One keyboard binding. D100, UXC5.

    ``keys`` are the labels in the help overlay and the tokens ``key_token``
    returns. ``prompt`` is None when the action is built.
    """

    keys: tuple[str, ...]
    acts_in: str
    action: str
    prompt: str | None


# Approved 3 Dec 2026. Letter keys, digits, + − [ ] and ? act in the findings
# list. Enter and Esc act in the action form. Ctrl+O, Ctrl+R, Ctrl+E and F1 act anywhere.
BINDINGS: tuple[Binding, ...] = (
    Binding(
        ("J", "↓"),
        "findings list",
        "Next finding (skips group headings; with nothing selected, the first)",
        None,
    ),
    Binding(("K", "↑"), "findings list", "Previous finding", None),
    Binding(("Enter",), "findings list", "Open the item's record", None),
    Binding(("A",), "findings list", "Acknowledge: recorded at once", None),
    Binding(
        ("1", "2", "3", "4", "5", "6", "7", "8", "9"),
        "findings list",
        "Choose option n: selects it, cursor to the reason box",
        None,
    ),
    Binding(("X",), "findings list", "Reject POLISH's proposal: cursor to the reason box", None),
    Binding(("M",), "findings list", "Map explicitly: cursor to the family box", None),
    Binding(("D",), "findings list", "Defer: cursor to the reason box", None),
    Binding(("B",), "findings list", "Batch review for this item's group", None),
    Binding(("O",), "findings list", "Overlay on or off", "P27"),
    Binding(("G",), "findings list", "Go to the item's depth", None),
    Binding(("Z",), "findings list", "Full-well view", None),
    Binding(("+", "−"), "findings list", "Zoom the depth axis in or out by 2, about the centre of the view", None),
    Binding(("[", "]"), "findings list", "Previous / next stage in the rail", None),
    Binding(("?",), "findings list", "Show this keymap", None),
    Binding(("F1",), "anywhere", "Show this keymap", None),
    Binding(("Enter",), "action form", "Record", None),
    Binding(("Esc",), "action form", "Close without recording; clear its fields", None),
    Binding(("Ctrl+O",), "anywhere", "Open a LAS file", None),
    Binding(("Ctrl+R",), "anywhere", "Re-run with the recorded decisions", None),
    Binding(("Ctrl+E",), "anywhere", "Show the export review", None),
)


def key_token(key: int, text: str, modifiers: QtCore.Qt.KeyboardModifier) -> str | None:
    """The binding token for one Qt key press, or None. D100.

    Control is only Ctrl+O, Ctrl+R and Ctrl+E. A letter keeps its map token whether
    or not Shift is held. A key the map does not use returns None so the
    widget can take it.
    """

    control = int(modifiers) & int(QtCore.Qt.KeyboardModifier.ControlModifier)
    if control:
        if key == int(QtCore.Qt.Key.Key_O):
            return "Ctrl+O"
        if key == int(QtCore.Qt.Key.Key_R):
            return "Ctrl+R"
        if key == int(QtCore.Qt.Key.Key_E):
            return "Ctrl+E"
        return None
    if key == int(QtCore.Qt.Key.Key_F1):
        return "F1"
    if key in (int(QtCore.Qt.Key.Key_Return), int(QtCore.Qt.Key.Key_Enter)):
        return "Enter"
    if key == int(QtCore.Qt.Key.Key_Escape):
        return "Esc"
    if key == int(QtCore.Qt.Key.Key_Down):
        return "↓"
    if key == int(QtCore.Qt.Key.Key_Up):
        return "↑"
    if key == int(QtCore.Qt.Key.Key_BracketLeft):
        return "["
    if key == int(QtCore.Qt.Key.Key_BracketRight):
        return "]"
    if key in (int(QtCore.Qt.Key.Key_Plus), int(QtCore.Qt.Key.Key_Equal)) and text in {"", "+"}:
        return "+"
    if key == int(QtCore.Qt.Key.Key_Minus) and text in {"", "-", "−"}:
        return "−"
    if key == int(QtCore.Qt.Key.Key_Question):
        return "?"
    if text in _TEXT_KEYS:
        return _TEXT_KEYS[text]
    lowered = text.lower() if text else ""
    if lowered in _TEXT_KEYS:
        return _TEXT_KEYS[lowered]
    return None


def sequence_for(token: str) -> QtGui.QKeySequence:
    """The Qt sequence for one binding token. D100.

    The window installs one shortcut per token. The sequence is the key the
    binding names, so the window does not invent a second map.
    """

    named = {
        "↓": QtCore.Qt.Key.Key_Down,
        "↑": QtCore.Qt.Key.Key_Up,
        "Enter": QtCore.Qt.Key.Key_Return,
        "Esc": QtCore.Qt.Key.Key_Escape,
        "F1": QtCore.Qt.Key.Key_F1,
        "+": QtCore.Qt.Key.Key_Plus,
        "−": QtCore.Qt.Key.Key_Minus,
        "?": QtCore.Qt.Key.Key_Question,
        "[": QtCore.Qt.Key.Key_BracketLeft,
        "]": QtCore.Qt.Key.Key_BracketRight,
    }
    if token in named:
        return QtGui.QKeySequence(named[token])
    if token == "Ctrl+O":
        return QtGui.QKeySequence("Ctrl+O")
    if token == "Ctrl+R":
        return QtGui.QKeySequence("Ctrl+R")
    if token == "Ctrl+E":
        return QtGui.QKeySequence("Ctrl+E")
    if len(token) == 1 and token.isalpha():
        return QtGui.QKeySequence(getattr(QtCore.Qt.Key, f"Key_{token}"))
    if len(token) == 1 and token.isdigit():
        return QtGui.QKeySequence(getattr(QtCore.Qt.Key, f"Key_{token}"))
    raise KeyError(token)


def binding_for(token: str, place: str) -> Binding | None:
    """The binding for ``token`` in ``place``. D100.

    A binding that acts anywhere matches every place. Enter in the findings
    list and Enter in the action form stay two bindings.
    """

    for item in BINDINGS:
        if token not in item.keys:
            continue
        if item.acts_in == "anywhere" or item.acts_in == place:
            return item
    return None


def overlay_text() -> str:
    """Every binding, with "Not built yet (Pnn)" where a later prompt builds it. D100."""

    lines: list[str] = []
    for item in BINDINGS:
        keys = " / ".join(item.keys)
        sentence = item.action if item.action.endswith(".") else f"{item.action}."
        if item.prompt is not None:
            sentence = f"{sentence} Not built yet ({item.prompt})."
        lines.append(f"{keys} — {item.acts_in} — {sentence}")
    return "\n".join(lines)
