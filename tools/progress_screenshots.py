"""Grab readable progress screenshots on the normal Windows platform.

The offscreen Qt platform draws no letters, so this tool refuses to run
when QT_QPA_PLATFORM is offscreen. Synthetic copies of the well files are
opened from a temporary folder. The grab is the window itself: nothing is
pasted or drawn onto it.

Structure
---------
Shot
    One output name, the well file to open, the finding check to select,
    and optional keys to press before the grab. A finding of "-" selects nothing.
grab
    Open each shot in the shell and write docs/review/progress/<prompt>_<name>.png.
main
    Command line. Exit 2 when the platform is offscreen.

Usage
-----
python tools/progress_screenshots.py PROMPT --shot NAME PATH FINDING

FINDING is "-" when the shot should not select a finding. CHECK@n selects
the n-th finding with that check, in display order. A plain CHECK must match
exactly one. Repeat --shot for each picture. Example:

python tools/progress_screenshots.py P13k --shot 159 tests/fixtures/159-19A_LFP.las - --shot null_question C:\\temp\\null.las null_undeclared
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

# The repository root is the parent of tools/, so polish_ui imports resolve
# when this file is run as a script.
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

_OUTPUT = _ROOT / "docs" / "review" / "progress"


@dataclass(frozen=True)
class Shot:
    """One picture: a name, a well file, and the finding check to select."""

    name: str
    path: Path
    finding: str
    keys: tuple[str, ...] = ()
    tab: str = "findings"


def _refuse_offscreen() -> str | None:
    """The message when this process would draw no letters, else None."""

    platform = os.environ.get("QT_QPA_PLATFORM", "")
    if platform.lower() == "offscreen":
        return (
            "Refusing to grab screenshots: QT_QPA_PLATFORM is offscreen, "
            "which draws no letters. Run this on the normal Windows platform."
        )
    return None


def _parse(argv: list[str]) -> tuple[str, Path, tuple[Shot, ...]]:
    parser = argparse.ArgumentParser(description="Grab readable POLISH progress screenshots.")
    parser.add_argument("prompt", help="Prompt name, used as the file prefix.")
    parser.add_argument(
        "--shot",
        nargs=3,
        action="append",
        metavar=("NAME", "PATH", "FINDING"),
        required=True,
        help="Output name, well file, and finding check. Use - to select nothing.",
    )
    parser.add_argument(
        "--keys",
        nargs=2,
        action="append",
        metavar=("NAME", "KEYS"),
        help="Keys to press for NAME after its finding is selected. Space-separated.",
    )
    parser.add_argument(
        "--tab",
        nargs=2,
        action="append",
        metavar=("NAME", "TAB"),
        help="Queue tab for NAME: findings or refusals. The default is findings.",
    )
    parser.add_argument("--dir", default=None, help="Folder for the PNG files. The default is docs/review/progress.")
    args = parser.parse_args(argv)
    keys_for = {name: tuple(keys.split()) for name, keys in (args.keys or [])}
    tabs_for = {name: tab for name, tab in (args.tab or [])}
    known = {name for name, _path, _finding in args.shot}
    unknown = sorted((set(keys_for) | set(tabs_for)) - known)
    if unknown:
        raise RuntimeError(f"A shot option names {', '.join(unknown)}, which has no --shot.")
    bad_tabs = sorted(name for name, tab in tabs_for.items() if tab not in {"findings", "refusals"})
    if bad_tabs:
        raise RuntimeError(f"The tab for {', '.join(bad_tabs)} must be findings or refusals.")
    shots = tuple(
        Shot(name, Path(path), finding, keys_for.get(name, ()), tabs_for.get(name, "findings"))
        for name, path, finding in args.shot
    )
    folder = _OUTPUT if args.dir is None else Path(args.dir)
    return args.prompt, folder, shots


def _select_match(findings: list, spec: str):
    """The finding ``spec`` names. CHECK@n is the n-th match, in display order.

    A plain CHECK must match exactly one finding. ``None`` means the spec
    named nothing. A CHECK that matches several findings raises.
    """

    check, mark, index_text = spec.rpartition("@")
    if mark != "@":
        check = spec
        index = None
    else:
        if not index_text.isdecimal() or int(index_text) < 1:
            raise RuntimeError(f"{spec} is not CHECK or CHECK@n.")
        index = int(index_text)
    matches = [item for item in findings if item.check == check]
    if index is None:
        if len(matches) != 1:
            shown = sorted({item.check for item in findings})
            raise RuntimeError(f"{spec} matched {len(matches)} findings. Shown: {shown}.")
        return matches[0]
    if index > len(matches):
        raise RuntimeError(f"{spec} asks for match {index} of {len(matches)}.")
    return matches[index - 1]


def grab(prompt: str, shots: tuple[Shot, ...], output_dir: Path = _OUTPUT) -> None:
    """Open each shot and write one PNG. Refuses the offscreen platform.

    Each well file is copied into a temporary folder and opened from there.
    The window is shown on the normal platform, then closed.
    """

    refusal = _refuse_offscreen()
    if refusal is not None:
        raise RuntimeError(refusal)
    from PySide6 import QtWidgets

    from polish_ui.window import MainWindow

    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    output_dir.mkdir(parents=True, exist_ok=True)
    for shot in shots:
        if not shot.path.is_file():
            raise FileNotFoundError(f"{shot.path} is not a file.")
        folder = Path(tempfile.mkdtemp())
        try:
            copy = folder / shot.path.name
            shutil.copyfile(shot.path, copy)
            window = MainWindow(
                app_data=folder / "app",
                local_tables_directory=folder / "tables",
                synchronous=True,
            )
            window.resize(1500, 900)
            window.show()
            application.processEvents()
            window.open_path(copy)
            application.processEvents()
            if shot.finding != "-":
                chosen = _select_match(window.queue.findings_shown(), shot.finding)
                if chosen is None:
                    shown = sorted({item.check for item in window.queue.findings_shown()})
                    raise RuntimeError(f"{shot.name}: {shot.finding} matched no finding. Shown: {shown}.")
                if not window.queue.select_finding(chosen.id):
                    raise RuntimeError(f"{shot.name}: {shot.finding} could not be selected.")
                application.processEvents()
            if shot.keys:
                _press_keys(window, application, shot.keys)
            if shot.tab == "refusals":
                window.tabs.setCurrentIndex(1)
                application.processEvents()
                if window.refusals.list.count() and window.refusals.list.currentRow() < 0:
                    window.refusals.list.setCurrentRow(0)
                    application.processEvents()
            pixmap = window.grab()
            if pixmap.isNull() or pixmap.width() < 1:
                raise RuntimeError(f"{shot.name}: the window grab is empty.")
            destination = output_dir / f"{prompt}_{shot.name}.png"
            if not pixmap.save(str(destination), "PNG"):
                raise RuntimeError(f"{shot.name}: the grab was not written to {destination}.")
            window.close()
            application.processEvents()
        finally:
            shutil.rmtree(folder, ignore_errors=True)


def _qt_key(token: str):
    """Qt key and modifiers for one --keys token."""

    from PySide6 import QtCore

    no = QtCore.Qt.KeyboardModifier.NoModifier
    named = {
        "Down": QtCore.Qt.Key.Key_Down,
        "Up": QtCore.Qt.Key.Key_Up,
        "Enter": QtCore.Qt.Key.Key_Return,
        "Return": QtCore.Qt.Key.Key_Return,
        "Escape": QtCore.Qt.Key.Key_Escape,
        "Esc": QtCore.Qt.Key.Key_Escape,
        "F1": QtCore.Qt.Key.Key_F1,
        "Plus": QtCore.Qt.Key.Key_Plus,
        "Minus": QtCore.Qt.Key.Key_Minus,
        "+": QtCore.Qt.Key.Key_Plus,
        "-": QtCore.Qt.Key.Key_Minus,
        "−": QtCore.Qt.Key.Key_Minus,
        "?": QtCore.Qt.Key.Key_Question,
        "[": QtCore.Qt.Key.Key_BracketLeft,
        "]": QtCore.Qt.Key.Key_BracketRight,
    }
    if token in named:
        return named[token], no
    if len(token) == 1 and token.isalpha():
        return getattr(QtCore.Qt.Key, f"Key_{token.upper()}"), no
    if len(token) == 1 and token.isdigit():
        return getattr(QtCore.Qt.Key, f"Key_{token}"), no
    raise RuntimeError(f"Unknown key {token!r}.")


def _press_keys(window: object, application: object, keys: tuple[str, ...]) -> None:
    """Press each key to the widget that has focus. D100, D102.

    Focus starts in the findings list. A key that moves focus, such as a
    numbered option, is followed by keys to that widget. When nothing has
    focus, the key goes to the findings list.
    """

    from PySide6.QtTest import QTest

    window.show()
    window.activateWindow()
    window.queue.tree.setFocus()
    application.processEvents()
    for token in keys:
        key, modifiers = _qt_key(token)
        target = application.focusWidget() or window.queue.tree
        QTest.keyClick(target, key, modifiers)
        application.processEvents()


def main(argv: list[str] | None = None) -> int:
    """Parse the command line and grab the shots. Returns a process status."""

    refusal = _refuse_offscreen()
    if refusal is not None:
        print(refusal, file=sys.stderr)
        return 2
    try:
        prompt, folder, shots = _parse(sys.argv[1:] if argv is None else argv)
        grab(prompt, shots, folder)
    except (FileNotFoundError, RuntimeError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
