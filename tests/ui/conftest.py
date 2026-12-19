"""One Qt application for the UI tests, and disposal of every test window. P18c.

The application is created once and kept for the whole session. Each test
window is closed and deleted while that application is still running, so Qt
does not destroy it later, during interpreter shutdown.

Structure
---------
qapp
    The session QApplication. A module global keeps the reference.
dispose
    Close one widget, delete it, and deliver the deferred delete.
_no_main_window_left
    After each test, no MainWindow remains among the top-level widgets.
"""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

if os.environ.get("POLISH_REQUIRE_UI"):
    import PySide6.QtWidgets  # noqa: F401
else:
    pytest.importorskip("PySide6.QtWidgets")

import shiboken6
from PySide6 import QtCore, QtWidgets

from polish_ui.window import MainWindow

# Held until the interpreter exits. The session fixture stores the application
# here so pytest dropping the fixture does not destroy Qt first.
_application: QtWidgets.QApplication | None = None


def dispose(window: QtWidgets.QWidget) -> None:
    """Close ``window`` and delete it while the QApplication is still running. P18c.

    A child listed as top-level can already have been deleted with its parent.
    Those wrappers are skipped.
    """

    if not shiboken6.isValid(window):
        return
    window.close()
    window.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    QtWidgets.QApplication.processEvents()


@pytest.fixture(scope="session")
def qapp() -> QtWidgets.QApplication:
    """The one QApplication for every UI test. P18c."""

    global _application
    application = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    _application = application
    yield application
    for widget in list(QtWidgets.QApplication.topLevelWidgets()):
        dispose(widget)


@pytest.fixture(autouse=True)
def _no_main_window_left(qapp: QtWidgets.QApplication, request: pytest.FixtureRequest) -> None:
    """Fail a test that leaves a MainWindow open, after deleting that window. P18c."""

    yield
    left = [widget for widget in QtWidgets.QApplication.topLevelWidgets() if isinstance(widget, MainWindow)]
    if not left:
        return
    names = ", ".join(widget.windowTitle() or widget.objectName() or type(widget).__name__ for widget in left)
    for widget in left:
        dispose(widget)
    pytest.fail(f"{request.node.name} left a MainWindow open: {names}")
