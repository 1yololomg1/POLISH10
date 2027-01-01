"""The percent dialog keeps its buttons, and Start Processing applies no environmental correction.

The monolith is not imported. The dialog, Start Processing, and the depth-error
dialog are compiled out of it the way tests/legacy/test_old_app_l7_dispatch.py
compiles its button path. Synthetic columns only.

Structure:
- _compile loads the named methods and the module constants they read.
- _open_dialog builds the percent dialog for a given column count.
- The dialog tests check 3 columns and 40 columns, then Convert Selected.
- The Start Processing tests call start_processing with the environmental
  switch off, then on.
- The last test forces the depth-validation data dialog with a ValueError.
"""

from __future__ import annotations

import ast
import gc
from pathlib import Path
from types import MethodType, SimpleNamespace

import pandas as pd
import pytest

from core.gap_filling import GapFillingParameters
from tests.legacy import test_old_app_l5 as l5
from ui.constants import FONT_DEFAULT

_APP = Path(__file__).resolve().parents[2] / "advanced_preprocessing_system10.py"

_DIALOG_NAMES = (
    "open_percent_conversion_dialog",
    "create_button",
)

_PIPELINE_NAMES = (
    "start_processing",
    "_apply_environmental_corrections",
    "process_data_thread",
    "_validate_and_standardize_depth",
    "categorize_error",
)

_CONSTANTS = (
    "ENV_CORRECTIONS_NOT_AVAILABLE",
    "ERROR_TITLE_DATA",
    "ERROR_TITLE_MEMORY",
    "ERROR_TITLE_FILE",
    "ERROR_TITLE_PROCESSING",
)

_NOTICE = "Environmental corrections are not available in this version. No values were changed."


class _Messagebox:
    """Records every dialog the compiled code asks the user to see."""

    def __init__(self):
        self.infos: list[tuple[str, str]] = []
        self.errors: list[tuple[str, str]] = []
        self.warnings: list[tuple[str, str]] = []

    def showinfo(self, title, message="", **_kwargs):
        self.infos.append((str(title), str(message)))

    def showerror(self, title, message="", **_kwargs):
        self.errors.append((str(title), str(message)))

    def showwarning(self, title, message="", **_kwargs):
        self.warnings.append((str(title), str(message)))


class _InlineThread:
    """Runs Start Processing on this thread. The test then sees the result."""

    def __init__(self, target=None, daemon=False):
        self.target = target
        self.daemon = daemon

    def start(self):
        self.target()


class _Threading:
    Thread = _InlineThread


class _Root:
    """Runs a scheduled UI call immediately. The L5 root drops it."""

    def after(self, _delay, callback=None, *args, **_kwargs):
        if callback is not None:
            callback(*args)
        return None


class _Label:
    def __init__(self):
        self.text = ""

    def config(self, **kwargs):
        if "text" in kwargs:
            self.text = kwargs["text"]

    configure = config


class _Corrections:
    """Fails the test if a correction is applied."""

    def __init__(self):
        self.calls: list[tuple] = []

    def apply_environmental_corrections(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        raise AssertionError("environmental correction was applied")

    apply_all_corrections = apply_environmental_corrections


def _compile(names: tuple[str, ...], extra: dict) -> dict:
    """Compile methods and constants out of the monolith. The module is not imported."""
    tree = ast.parse(_APP.read_text(encoding="utf-8"))
    functions: dict[str, ast.AST] = {}
    constants: dict[str, ast.AST] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in _CONSTANTS and target.id not in constants:
                    constants[target.id] = node
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in names and item.name not in functions:
                    functions[item.name] = item
    missing = [name for name in names if name not in functions]
    if missing:
        raise AssertionError(f"not found in {_APP.name}: {missing}")
    body = [constants[name] for name in _CONSTANTS if name in constants]
    body.extend(functions[name] for name in names)
    module = ast.Module(body=body, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = dict(extra)
    exec(compile(module, str(_APP), "exec"), namespace)
    return namespace


def _tk():
    import tkinter as tk
    from tkinter import ttk

    return tk, ttk


_tk_mod, _ttk = _tk()
_DIALOG_BOX = _Messagebox()
_DIALOG = _compile(
    _DIALOG_NAMES,
    {
        "tk": _tk_mod,
        "ttk": _ttk,
        "pd": pd,
        "messagebox": _DIALOG_BOX,
        "FONT_DEFAULT": FONT_DEFAULT,
        "ErrorSeverity": SimpleNamespace(ERROR="ERROR"),
    },
)
_PIPELINE_BOX = _Messagebox()
_PIPELINE = _compile(
    _PIPELINE_NAMES,
    {
        "np": l5.np,
        "pd": pd,
        "gc": gc,
        "plt": l5.plt,
        "threading": _Threading,
        "messagebox": _PIPELINE_BOX,
        "warnings": l5.warnings,
        "BETA_SYSTEM_AVAILABLE": False,
        "GapFillingParameters": GapFillingParameters,
        "format_max_gap_length": (
            lambda max_gap_ft, metre_decimals=2: (
                f"{int(round(float(max_gap_ft)))} ft ({float(max_gap_ft) * 0.3048:.1f} m)"
                if metre_decimals == 1
                else f"{int(round(float(max_gap_ft)))} ft ({float(max_gap_ft) * 0.3048:.2f} m)"
            )
        ),
    },
)


def _descendants(widget):
    found = [widget]
    for child in widget.winfo_children():
        found.extend(_descendants(child))
    return found


def _buttons(dialog):
    found = []
    for widget in _descendants(dialog):
        if widget.winfo_class() in ("Button", "TButton"):
            found.append(widget)
    return found


def _one_button(dialog, text: str):
    found = [button for button in _buttons(dialog) if button.cget("text") == text]
    if len(found) != 1:
        labels = [button.cget("text") for button in _buttons(dialog)]
        pytest.fail(f"expected one {text!r} button, found {labels}")
    return found[0]


def _canvas(dialog):
    found = [widget for widget in _descendants(dialog) if widget.winfo_class() == "Canvas"]
    if len(found) != 1:
        pytest.fail(f"expected one list canvas, found {len(found)}")
    return found[0]


_ROOT = None


@pytest.fixture(scope="module", autouse=True)
def _close_tk_root():
    """Hide the shared root after the dialog tests. Do not destroy it.

    A second Tk() in this process fails with tcl_findLibrary once the first
    interpreter has been destroyed. Later dialog tests reuse this root.
    """
    yield
    global _ROOT
    if _ROOT is not None:
        try:
            _ROOT.withdraw()
        except _tk_mod.TclError:
            _ROOT = None


def _root():
    """One Tk root for the dialog tests. A second Tk() in this process can fail."""
    global _ROOT
    if _ROOT is None:
        existing = getattr(_tk_mod, "_default_root", None)
        if existing is not None:
            try:
                if existing.winfo_exists():
                    _ROOT = existing
            except _tk_mod.TclError:
                _ROOT = None
    if _ROOT is None:
        _ROOT = _tk_mod.Tk()
    return _ROOT


def _close(root) -> None:
    """Drop dialogs opened on the shared root. The root itself stays up."""
    try:
        for child in list(root.winfo_children()):
            if child.winfo_class() != "Toplevel":
                continue
            try:
                child.grab_release()
            except _tk_mod.TclError:
                pass
            child.destroy()
        root.update_idletasks()
    except _tk_mod.TclError:
        pass


def _button_owner():
    """The real create_button, with the colours it reads. No tooltip is asked for."""
    owner = SimpleNamespace(
        colors={
            "primary": "#2b78c9",
            "primary_hover": "#1a67b8",
            "secondary": "#f2f4f7",
            "secondary_hover": "#e6e9ed",
            "text_light": "#ffffff",
            "text_dark": "#222222",
        }
    )
    owner.create_button = MethodType(_DIALOG["create_button"], owner)
    return owner


def _open_dialog(count: int):
    """A percent dialog listing `count` columns, each with its own unit."""
    _DIALOG_BOX.infos.clear()
    _DIALOG_BOX.errors.clear()
    _DIALOG_BOX.warnings.clear()
    root = _root()
    names = [f"C{index:02d}" for index in range(count)]
    units = {name: f"U{name}" for name in names}
    frame = pd.DataFrame({name: [1.0, 2.0] for name in names})
    host = SimpleNamespace(
        root=root,
        current_data=frame,
        ui=_button_owner(),
        error_handler=None,
        status_manager=None,
    )
    host._loaded_column_unit = lambda column: units[column]
    host._is_fractional_family_name = lambda _name: False
    host.open_percent_conversion_dialog = MethodType(_DIALOG["open_percent_conversion_dialog"], host)
    host.open_percent_conversion_dialog()
    dialogs = [child for child in root.winfo_children() if child.winfo_class() == "Toplevel"]
    if _DIALOG_BOX.errors or len(dialogs) != 1:
        detail = _DIALOG_BOX.errors or _DIALOG_BOX.warnings
        _close(root)
        pytest.fail(f"percent dialog did not open: {detail}")
    dialog = dialogs[0]
    dialog.update()
    root.update()
    return root, dialog, host, units


def _assert_action_buttons(dialog) -> None:
    """Convert Selected and Cancel are mapped, full size, inside the dialog, and below the list."""
    canvas = _canvas(dialog)
    scrollbars = [
        widget for widget in _descendants(dialog) if widget.winfo_class() in ("Scrollbar", "TScrollbar")
    ]
    if len(scrollbars) != 1:
        pytest.fail(f"expected the list scrollbar, found {len(scrollbars)}")
    scrollbar = scrollbars[0]
    if canvas.master is not scrollbar.master:
        pytest.fail("the list and its scrollbar are not in the same frame")
    if canvas.master is dialog:
        pytest.fail("the list is packed directly on the dialog, not in its own frame")
    horizontal, vertical = dialog.resizable()
    if not horizontal or not vertical:
        pytest.fail(f"dialog is not resizable: {(horizontal, vertical)}")
    if not dialog.geometry().startswith("600x500"):
        pytest.fail(f"dialog geometry is {dialog.geometry()}, not 600x500")
    checks = [widget for widget in _descendants(dialog) if widget.winfo_class() == "TCheckbutton"]
    for text in ("Convert Selected", "Cancel"):
        button = _one_button(dialog, text)
        if canvas.master is button.master or canvas.master is button.master.master:
            pytest.fail(f"{text} is inside the list frame")
        if not button.winfo_ismapped():
            pytest.fail(f"{text} is not mapped")
        if button.winfo_width() != button.winfo_reqwidth() or button.winfo_height() != button.winfo_reqheight():
            pytest.fail(
                f"{text} is {button.winfo_width()}x{button.winfo_height()}, "
                f"requested {button.winfo_reqwidth()}x{button.winfo_reqheight()}"
            )
        left = button.winfo_rootx()
        top = button.winfo_rooty()
        right = left + button.winfo_width()
        bottom = top + button.winfo_height()
        dialog_left = dialog.winfo_rootx()
        dialog_top = dialog.winfo_rooty()
        dialog_right = dialog_left + dialog.winfo_width()
        dialog_bottom = dialog_top + dialog.winfo_height()
        if left < dialog_left or top < dialog_top or right > dialog_right or bottom > dialog_bottom:
            pytest.fail(f"{text} is not fully inside the dialog")
        list_bottom = canvas.winfo_rooty() + canvas.winfo_height()
        if top < list_bottom:
            pytest.fail(f"{text} is not below the list")
    if not checks:
        pytest.fail("the dialog listed no columns")
    _one_button(dialog, "Select All").invoke()
    dialog.update()
    if not all(check.instate(["selected"]) for check in checks):
        pytest.fail("Select All did not set every box")
    _one_button(dialog, "Deselect All").invoke()
    dialog.update()
    if any(check.instate(["selected"]) for check in checks):
        pytest.fail("Deselect All left a box set")
    return checks


@pytest.mark.parametrize("count", [3, 40])
def test_percent_dialog_keeps_both_buttons_below_the_list(count):
    """Convert Selected and Cancel stay fully visible below the list for 3 and 40 columns."""
    root, dialog, _host, units = _open_dialog(count)
    try:
        checks = _assert_action_buttons(dialog)
        if len(checks) != count:
            pytest.fail(f"the dialog listed {len(checks)} columns, not {count}")
        texts = []
        for widget in _descendants(dialog):
            if widget.winfo_class() == "TLabel":
                texts.append(str(widget.cget("text")))
        shown = "\n".join(texts)
        missing = [unit for unit in units.values() if f"Unit: {unit}" not in shown]
        if missing:
            pytest.fail(f"units not shown on their rows: {missing}")
    finally:
        _close(root)


def test_convert_selected_records_v_over_v_and_refreshes_the_display():
    """Today's conversion path: loaded unit, v/v note, statistics, loaded record, display."""
    _DIALOG_BOX.infos.clear()
    _DIALOG_BOX.errors.clear()
    _DIALOG_BOX.warnings.clear()
    root = _root()
    try:
        frame = pd.DataFrame({"NPOR": [20.0, 30.0, 40.0]})
        host = l5._host(frame, {"NPOR": l5._entry("%", "NEUTRON", "Neutron porosity")})
        host.root = root
        host.ui = _button_owner()
        host.error_handler = None
        host.status_manager = None
        shown: list[str] = []
        host.update_data_display = lambda: shown.append("display")
        host.open_percent_conversion_dialog = MethodType(
            _DIALOG["open_percent_conversion_dialog"], host
        )
        host.open_percent_conversion_dialog()
        dialog = [child for child in root.winfo_children() if child.winfo_class() == "Toplevel"][0]
        dialog.update()
        _one_button(dialog, "Convert Selected").invoke()
        root.update()
        values = host.current_data["NPOR"].to_numpy(dtype=float)
        if values.shape != (3,) or not l5.np.allclose(values, [0.2, 0.3, 0.4]):
            pytest.fail(f"NPOR is {values.tolist()}, not 0.2, 0.3, 0.4")
        unit = host.loaded_curve_info["NPOR"].get("unit")
        if unit != "v/v":
            pytest.fail(f"loaded unit is {unit!r}, not v/v")
        if shown != ["display"]:
            pytest.fail(f"update_data_display calls: {shown}")
        if _DIALOG_BOX.errors:
            pytest.fail(f"conversion reported {_DIALOG_BOX.errors}")
    finally:
        _close(root)


def _depth_parameters() -> dict:
    return {
        "depth_spacing": 0.5,
        "spacing_ratio": 1.0,
        "depth_unit": "m",
        "geological_gap_threshold": 200,
        "geological_gap_meters": 100.0,
        "large_gap_threshold": 500,
        "large_gap_meters": 250.0,
        "max_gap_size": 1000,
        "max_gap_meters": 500.0,
    }


class _History:
    """Records each saved processing state. The L5 history drops the arguments."""

    def __init__(self):
        self.saved: list[tuple[str, dict]] = []

    def save_state(self, _data, _curve_info, operation_name, parameters=None):
        self.saved.append((str(operation_name), dict(parameters or {})))

    def clear_history(self):
        return None


def _assert_complete_state_says_no_correction(host) -> None:
    """The saved Enhanced Processing Complete state says no correction was applied."""
    saved = [
        parameters
        for name, parameters in host.processing_history.saved
        if name == "Enhanced Processing Complete"
    ]
    if len(saved) != 1:
        pytest.fail(f"Enhanced Processing Complete was saved {len(saved)} times")
    applied = saved[0].get("environmental_corrections_applied")
    if applied is not False:
        pytest.fail(f"environmental_corrections_applied is {applied!r}, not False")


def _start(env_on: bool):
    """Start Processing on the L5 well. Returns the host, the step record, and the error calls."""
    _PIPELINE_BOX.infos.clear()
    _PIPELINE_BOX.errors.clear()
    _PIPELINE_BOX.warnings.clear()
    host = l5._host(l5._fact4_frame(), l5._fact4_info())
    host.processing_history = _History()
    host.root = _Root()
    host.status_label = _Label()
    host.progress_bar = _Label()
    host.apply_env_corrections_var = l5._Flag(env_on)
    host.normalize_var = l5._Flag(False)
    host.use_crosswell_priors_var = l5._Flag(False)
    host.physics_informed_var = l5._Flag(False)
    host.multi_curve_var = l5._Flag(False)
    host.range_validation_var = l5._Flag(False)
    host.outlier_detection_var = l5._Flag(False)
    host.two_pass_refinement_var = l5._Flag(False)
    host.priors_depth_binning_var = l5._Flag(False)
    host.denoise_method_var = l5._Flag("auto")
    host._processing_active = False
    host.environmental_corrections = _Corrections()
    host.get_depth_aware_parameters = _depth_parameters
    host._validate_and_standardize_depth = lambda: True
    host._detect_geological_zones = lambda: []
    host._uniformize_data = lambda: None
    host.evaluate_curve_viability = lambda _column, _data: ("SKIP_INSUFFICIENT_DATA", 0.0)
    host.petrophysical_validator = SimpleNamespace(
        validate_relationships=lambda *_args, **_kwargs: ({}, [])
    )
    host.finalize_uniformization = lambda: None
    host._emit_range_validation_summary = lambda: None
    host._schedule_visualization_update_safely = lambda: None
    errors: list[tuple[str, str]] = []
    host.show_error_dialog = lambda title, message: errors.append((str(title), str(message)))
    host.start_processing = MethodType(_PIPELINE["start_processing"], host)
    host.process_data_thread = MethodType(_PIPELINE["process_data_thread"], host)
    impl = host._apply_environmental_corrections = MethodType(
        _PIPELINE["_apply_environmental_corrections"], host
    )
    record = {"calls": 0, "same": None, "equal": None}

    def _watch(self):
        before_obj = self.processed_data
        before = before_obj.copy(deep=True)
        impl()
        record["calls"] += 1
        record["same"] = self.processed_data is before_obj
        record["equal"] = bool(self.processed_data.equals(before))

    host._apply_environmental_corrections = MethodType(_watch, host)
    dpi = l5.plt.rcParams["figure.dpi"]
    warning_limit = l5.plt.rcParams["figure.max_open_warning"]
    try:
        host.start_processing()
    finally:
        l5.plt.rcParams["figure.dpi"] = dpi
        l5.plt.rcParams["figure.max_open_warning"] = warning_limit
    return host, record, errors


def test_start_processing_with_the_switch_off_does_not_run_the_environmental_step():
    """The switch defaults off. Start Processing must not call the step or an error dialog."""
    host, record, errors = _start(False)
    if record["calls"] != 0:
        pytest.fail(f"the environmental step was called {record['calls']} times")
    if errors:
        pytest.fail(f"show_error_dialog was called: {errors}")
    if _PIPELINE_BOX.errors or _PIPELINE_BOX.infos:
        pytest.fail(f"a dialog was shown: {_PIPELINE_BOX.errors} {_PIPELINE_BOX.infos}")
    _assert_complete_state_says_no_correction(host)


def test_start_processing_with_the_switch_on_shows_the_notice_once_and_keeps_the_values():
    """The notice is shown once. processed_data after the step equals processed_data before it."""
    host, record, errors = _start(True)
    if record["calls"] != 1:
        pytest.fail(f"the environmental step was called {record['calls']} times")
    if not record["same"] or not record["equal"]:
        pytest.fail(
            f"processed_data changed across the step (same object {record['same']}, equal {record['equal']})"
        )
    notices = [message for _title, message in _PIPELINE_BOX.infos if message == _NOTICE]
    if notices != [_NOTICE]:
        pytest.fail(f"notice dialogs: {_PIPELINE_BOX.infos}")
    logged = [line for line in host._log if line == _NOTICE]
    if logged != [_NOTICE]:
        pytest.fail(f"notice was logged {len(logged)} times")
    if host.environmental_corrections.calls:
        pytest.fail("a correction was applied")
    if errors:
        pytest.fail(f"show_error_dialog was called: {errors}")
    if _PIPELINE["ENV_CORRECTIONS_NOT_AVAILABLE"] != _NOTICE:
        pytest.fail("the compiled notice is not the sentence this version shows")
    _assert_complete_state_says_no_correction(host)


def test_depth_data_error_dialog_names_the_value_error():
    """A ValueError in depth validation keeps its message and adds Details: ValueError."""
    host = SimpleNamespace(
        root=_Root(),
        status_label=_Label(),
        processed_data=l5._fact4_frame(),
        curve_info=l5._fact4_info(),
        _log=[],
    )
    host.log_processing = lambda message: host._log.append(str(message))
    errors: list[tuple[str, str]] = []
    host.show_error_dialog = lambda title, message: errors.append((str(title), str(message)))

    def _raise(*_args, **_kwargs):
        raise ValueError("bad depth")

    host.depth_validator = SimpleNamespace(validate_and_identify_depth=_raise)
    host.categorize_error = MethodType(_PIPELINE["categorize_error"], host)
    host._validate_and_standardize_depth = MethodType(
        _PIPELINE["_validate_and_standardize_depth"], host
    )
    finished = host._validate_and_standardize_depth()
    if finished:
        pytest.fail("depth validation continued after a ValueError")
    if len(errors) != 1:
        pytest.fail(f"expected one data dialog, got {errors}")
    title, message = errors[0]
    if title != _PIPELINE["ERROR_TITLE_DATA"]:
        pytest.fail(f"dialog title is {title!r}")
    if "Invalid or unidentifiable depth data. Check your input files." not in message:
        pytest.fail(f"the depth message was replaced: {message}")
    if "Details: ValueError" not in message:
        pytest.fail(f"dialog text has no Details line: {message}")
    if "bad depth" not in message:
        pytest.fail(f"dialog text omitted the exception message: {message}")
