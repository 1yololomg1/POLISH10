"""Load stops for memory, size, and the well limit, and Remove Selected unloads every selected well.

The monolith is not imported. The load and remove methods are compiled out of
it the way tests/legacy/test_old_app_l7_dispatch.py compiles a button path.
Synthetic files only. Nothing here is a real well.

Structure:
- _compile loads the named methods. The module is not imported.
- _Box records every question and error the compiled code shows.
- The load tests patch memory and file size, then call load_file or
  load_multiple_files.
- The remove tests open the real Remove / Cancel dialog on one Tk root.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
from types import MethodType, SimpleNamespace

import pandas as pd
import pytest
import tkinter as tk
from tkinter import ttk

_APP = Path(__file__).resolve().parents[2] / "advanced_preprocessing_system10.py"

_NAMES = (
    "load_file",
    "load_multiple_files",
    "check_system_memory",
    "warn_if_memory_high",
    "check_well_count_limit",
    "check_file_size_warning",
    "get_memory_usage_summary",
    "_well_id_for_loaded_file",
    "on_remove_selected_wells",
    "_selected_well_ids",
    "_well_display_name",
    "_confirm_remove_wells",
    "_forget_wells",
    "_clear_well_keyed_cache",
    "_refresh_cohort_listbox",
    "_set_remaining_wells_status",
    "reset_application_state",
    "_clear_per_file_state",
    "update_well_list_display",
    "_update_well_info_display",
)

_CONSTANTS = ("MAX_ACTIVE_WELLS", "LARGE_FILE_WARNING_MB", "MEMORY_WARNING_THRESHOLD")


class _Box:
    """Records every dialog the compiled load path asks the user to answer."""

    def __init__(self):
        self.memory_yes = False
        self.size_yes = False
        self.clear()

    def clear(self):
        self.asks: list[tuple[str, str]] = []
        self.errors: list[tuple[str, str]] = []
        self.warnings: list[tuple[str, str]] = []
        self.infos: list[tuple[str, str]] = []

    def askyesno(self, title, message="", **_kwargs):
        self.asks.append((str(title), str(message)))
        if title == "Memory Warning":
            return self.memory_yes
        if title == "Large File Warning":
            return self.size_yes
        return True

    def showerror(self, title, message="", **_kwargs):
        self.errors.append((str(title), str(message)))

    def showwarning(self, title, message="", **_kwargs):
        self.warnings.append((str(title), str(message)))

    def showinfo(self, title, message="", **_kwargs):
        self.infos.append((str(title), str(message)))


class _Memory:
    """Stand-in for psutil.virtual_memory. fail makes the probe raise."""

    def __init__(self):
        self.percent = 10.0
        self.used = 1024 ** 3
        self.total = 8 * (1024 ** 3)
        self.calls = 0
        self.fail = False

    def read(self):
        self.calls += 1
        if self.fail:
            raise OSError("memory probe failed")
        return self


class _Psutil:
    Error = OSError

    def __init__(self):
        self.memory = _Memory()

    def virtual_memory(self):
        return self.memory.read()

    def Process(self):
        return SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=50 * 1024 * 1024))


class _Files:
    """Stand-in for the Load Multiple Files dialog."""

    paths: tuple[str, ...] = ()

    @staticmethod
    def askopenfilenames(**_kwargs):
        return _Files.paths


class _Safe:
    """Path, size and extension checks. 500 MB is the app's hard ceiling."""

    MAX_FILE_SIZE_MB = 500.0

    @staticmethod
    def validate_file_path(path):
        if path and os.path.isfile(path):
            return path
        return None

    @staticmethod
    def validate_file_size(path, max_size_mb=None):
        if max_size_mb is None:
            max_size_mb = _Safe.MAX_FILE_SIZE_MB
        if not os.path.isfile(path):
            return False
        return os.path.getsize(path) / (1024 * 1024) <= max_size_mb

    @staticmethod
    def validate_file_extension(path, mode="read"):
        return os.path.splitext(str(path))[1].lower() in {".las", ".csv", ".xlsx", ".xls", ".dlis", ".lis"}

    @staticmethod
    def sanitize_path_for_display(path):
        return os.path.basename(str(path))


class _Gc:
    calls = 0

    @staticmethod
    def collect():
        _Gc.calls += 1
        return 0


class _Var:
    def __init__(self, value=""):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class _Label:
    def __init__(self, text=""):
        self.text = text
        self.foreground = ""

    def config(self, **kwargs):
        if "text" in kwargs:
            self.text = kwargs["text"]
        if "foreground" in kwargs:
            self.foreground = kwargs["foreground"]

    configure = config


def _class_constants() -> dict[str, int]:
    """The three load-guard numbers on AdvancedPreprocessingApplication."""
    tree = ast.parse(_APP.read_text(encoding="utf-8"))
    found: dict[str, int] = {}
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name != "AdvancedPreprocessingApplication":
            continue
        for item in node.body:
            if not isinstance(item, ast.Assign):
                continue
            for target in item.targets:
                if isinstance(target, ast.Name) and target.id in _CONSTANTS and isinstance(item.value, ast.Constant):
                    if isinstance(item.value.value, int):
                        found[target.id] = item.value.value
    missing = [name for name in _CONSTANTS if name not in found]
    if missing:
        pytest.fail(f"missing load-guard constants: {missing}")
    return found


def _defined_functions() -> set[str]:
    tree = ast.parse(_APP.read_text(encoding="utf-8"))
    return {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}


def _compile() -> dict:
    """Compile the load and remove methods. The module is not imported."""
    tree = ast.parse(_APP.read_text(encoding="utf-8"))
    found: dict[str, ast.AST] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in _NAMES and node.name not in found:
            found[node.name] = node
    missing = [name for name in _NAMES if name not in found]
    if missing:
        raise AssertionError(f"not found in {_APP.name}: {missing}")
    module = ast.Module(body=[found[name] for name in _NAMES], type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "os": os,
        "pd": pd,
        "tk": tk,
        "ttk": ttk,
        "messagebox": _BOX,
        "filedialog": _Files,
        "SafeFileHandler": _Safe,
        "gc": _Gc,
        "psutil": _PSUTIL,
        "PSUTIL_AVAILABLE": True,
        "BETA_SYSTEM_AVAILABLE": False,
        "ERROR_TITLE_SECURITY": "Security",
    }
    exec(compile(module, str(_APP), "exec"), namespace)
    return namespace


_BOX = _Box()
_PSUTIL = _Psutil()
_NS = _compile()
_CONST = _class_constants()


def _bind(host, names: tuple[str, ...]) -> None:
    for name in names:
        setattr(host, name, MethodType(_NS[name], host))


def _touch(path: Path) -> str:
    path.write_text("~Version\nVERS. 2.0:\n~A DEPT GR\n", encoding="utf-8")
    return str(path)


def _stored(count: int, keep: dict[str, str] | None = None) -> dict:
    """count wells already loaded. keep maps a well id to the path it replaces."""
    keep = keep or {}
    datasets = {}
    for index in range(count):
        well_id = f"W{index:02d}"
        datasets[well_id] = {
            "file_path": keep.get(well_id, f"stored-{index}.las"),
            "well_info": {"well_name": f"Well {index}"},
        }
    return datasets


def _load_host(path: str):
    """A host whose load stops at the reader unless the checks allow it through."""
    _BOX.clear()
    _NS["PSUTIL_AVAILABLE"] = True
    _PSUTIL.memory.fail = False
    _PSUTIL.memory.calls = 0
    _PSUTIL.memory.percent = 10.0
    host = SimpleNamespace(
        file_path_var=_Var(path),
        status_label=_Label(),
        progress_bar={},
        well_datasets={},
        active_well_id=None,
        current_data=pd.DataFrame({"DEPT": [1.0]}),
        processed_data=None,
        curve_info={},
        processing_results={},
        well_info={"well_name": "ON SCREEN"},
        standardize_on_upload_var=_Var(False),
        _upload_standardization_note="",
        error_handler=None,
        readers=[],
        generated=[],
        calls=[],
        MAX_ACTIVE_WELLS=_CONST["MAX_ACTIVE_WELLS"],
        LARGE_FILE_WARNING_MB=_CONST["LARGE_FILE_WARNING_MB"],
        MEMORY_WARNING_THRESHOLD=_CONST["MEMORY_WARNING_THRESHOLD"],
    )

    def reader(kind):
        def read(filepath):
            host.readers.append((kind, filepath))
            return pd.DataFrame({"DEPT": [1.0], "GR": [2.0]})

        return read

    def record(name):
        def fn(*_args, **_kwargs):
            host.calls.append(name)

        return fn

    host.load_las_file = reader("las")
    host.load_csv_file = reader("csv")
    host.load_excel_file = reader("excel")
    host.load_dlis_file = reader("dlis")
    host._gen_well_id_from_info = lambda filepath: host.generated.append(filepath) or f"NEW{len(host.generated)}"
    host._dataset_from_current_state = lambda filepath: {"file_path": str(filepath), "well_info": {"well_name": "Loaded"}}
    for name in (
        "_save_active_well_to_dataset",
        "reset_application_state",
        "_update_well_info_display",
        "_update_window_title_with_well_info",
        "update_well_list_display",
        "_reconcile_null_value_convention",
        "_sync_depth_spacing_default",
        "analyze_curves",
        "update_data_display",
        "update_curve_options",
        "ensure_curve_statistics",
        "_keep_loaded_curve_record",
        "preview_original_las",
        "set_active_well",
        "log_processing",
    ):
        setattr(host, name, record(name))
    _bind(
        host,
        (
            "load_file",
            "load_multiple_files",
            "check_system_memory",
            "warn_if_memory_high",
            "check_well_count_limit",
            "check_file_size_warning",
            "get_memory_usage_summary",
            "_well_id_for_loaded_file",
        ),
    )
    return host


def _memory_asks() -> list[tuple[str, str]]:
    return [ask for ask in _BOX.asks if ask[0] == "Memory Warning"]


def _size_asks() -> list[tuple[str, str]]:
    return [ask for ask in _BOX.asks if ask[0] == "Large File Warning"]


def test_load_guard_constants_and_no_unload_well():
    """The three numbers are the ones this task set, and unload_well did not come back."""
    assert _CONST["MAX_ACTIVE_WELLS"] == 20
    assert _CONST["LARGE_FILE_WARNING_MB"] == 100
    assert _CONST["MEMORY_WARNING_THRESHOLD"] == 85
    defined = _defined_functions()
    assert "unload_well" not in defined
    for name in (
        "check_system_memory",
        "warn_if_memory_high",
        "check_well_count_limit",
        "check_file_size_warning",
        "get_memory_usage_summary",
    ):
        assert name in defined


def test_memory_at_86_percent_no_stops_before_any_reader(tmp_path):
    """86 percent asks. No leaves the session untouched and calls no reader."""
    path = _touch(tmp_path / "quiet.las")
    host = _load_host(path)
    marker = host.current_data
    _PSUTIL.memory.percent = 86.0
    _BOX.memory_yes = False
    host.load_file()
    assert len(_memory_asks()) == 1
    assert "86.0%" in _memory_asks()[0][1]
    assert host.readers == []
    assert host.calls == []
    assert host.current_data is marker
    assert host.well_datasets == {}


def test_memory_at_84_percent_asks_nothing_and_loads(tmp_path):
    """84 percent is under the threshold. No dialog, and the reader runs."""
    path = _touch(tmp_path / "ordinary.las")
    host = _load_host(path)
    _PSUTIL.memory.percent = 84.0
    host.load_file()
    assert _BOX.asks == []
    assert _BOX.errors == []
    assert _BOX.warnings == []
    assert _BOX.infos == []
    assert host.readers == [("las", path)]
    assert host.status_label.text == "File loaded successfully"


def test_file_of_120_mb_no_stops_before_any_reader(tmp_path, monkeypatch):
    """A file reported as 120 MB is asked about. No stops the load."""
    path = _touch(tmp_path / "wide.las")
    host = _load_host(path)
    marker = host.current_data
    _PSUTIL.memory.percent = 10.0
    _BOX.size_yes = False
    monkeypatch.setattr(os.path, "getsize", lambda _path: 120 * 1024 * 1024)
    host.load_file()
    assert len(_size_asks()) == 1
    assert "120.0 MB" in _size_asks()[0][1]
    assert _memory_asks() == []
    assert host.readers == []
    assert "reset_application_state" not in host.calls
    assert host.current_data is marker


def test_twenty_wells_refuse_a_new_well_and_allow_a_reload(tmp_path):
    """A 21st well is refused by name. Reloading one of the 20 is not refused."""
    fresh = _touch(tmp_path / "fresh.las")
    again = _touch(tmp_path / "again.las")
    refused = _load_host(fresh)
    refused.well_datasets = _stored(_CONST["MAX_ACTIVE_WELLS"])
    refused.load_file()
    assert refused.readers == []
    assert len(_BOX.errors) == 1
    message = _BOX.errors[0][1]
    assert "Remove Selected" in message
    assert "Data tab" in message
    assert "Unload Well" not in message
    assert len(refused.well_datasets) == _CONST["MAX_ACTIVE_WELLS"]

    reloaded = _load_host(again)
    reloaded.well_datasets = _stored(_CONST["MAX_ACTIVE_WELLS"], {"W00": again})
    reloaded._gen_well_id_from_info = lambda _filepath: reloaded.generated.append("gen") or "SHOULD_NOT"
    reloaded.load_file()
    assert _BOX.errors == []
    assert reloaded.readers == [("las", again)]
    assert reloaded.generated == []
    assert "SHOULD_NOT" not in reloaded.well_datasets
    assert reloaded.well_datasets["W00"]["file_path"] == again
    assert len(reloaded.well_datasets) == _CONST["MAX_ACTIVE_WELLS"]


def test_load_multiple_files_stops_at_the_limit_and_asks_memory_once(tmp_path):
    """19 wells and 3 files: one loads, two were not loaded, memory is asked once."""
    paths = tuple(_touch(tmp_path / f"batch{index}.las") for index in range(3))
    host = _load_host(paths[0])
    host.well_datasets = _stored(_CONST["MAX_ACTIVE_WELLS"] - 1)
    _Files.paths = paths
    _PSUTIL.memory.percent = 86.0
    _BOX.memory_yes = True
    host.load_multiple_files()
    assert len(_memory_asks()) == 1
    assert _size_asks() == []
    assert [item[1] for item in host.readers] == [paths[0]]
    assert len(host.well_datasets) == _CONST["MAX_ACTIVE_WELLS"]
    assert len(_BOX.errors) == 1
    assert "2 were not loaded" in _BOX.errors[0][1]
    assert "Loaded 1." in _BOX.errors[0][1]


def test_load_multiple_files_no_on_size_skips_that_file_only(tmp_path, monkeypatch):
    """No on a large file skips that file. The next file still loads."""
    big = _touch(tmp_path / "big.las")
    small = _touch(tmp_path / "small.las")
    host = _load_host(big)
    _Files.paths = (big, small)
    _PSUTIL.memory.percent = 10.0
    _BOX.size_yes = False

    def getsize(path):
        if str(path).endswith("big.las"):
            return 120 * 1024 * 1024
        return 100

    monkeypatch.setattr(os.path, "getsize", getsize)
    host.load_multiple_files()
    assert len(_size_asks()) == 1
    assert _memory_asks() == []
    assert [item[1] for item in host.readers] == [small]
    assert _BOX.errors == []
    stored = [dataset.get("file_path") for dataset in host.well_datasets.values()]
    assert small in stored
    assert big not in stored


def test_without_psutil_there_is_no_memory_warning_and_the_load_continues(tmp_path):
    """PSUTIL_AVAILABLE false: memory is not read, nothing is asked, the reader runs."""
    path = _touch(tmp_path / "nopsutil.las")
    host = _load_host(path)
    _NS["PSUTIL_AVAILABLE"] = False
    _PSUTIL.memory.percent = 86.0
    _PSUTIL.memory.fail = True
    host.load_file()
    assert _PSUTIL.memory.calls == 0
    assert _BOX.asks == []
    assert _BOX.errors == []
    assert host.readers == [("las", path)]
    assert host.status_label.text == "File loaded successfully"


_ROOT = None


@pytest.fixture(scope="module", autouse=True)
def _close_tk_root():
    """Hide the shared root. Destroying it makes a later Tk() fail in this process."""
    yield
    global _ROOT
    if _ROOT is not None:
        try:
            _ROOT.withdraw()
        except tk.TclError:
            _ROOT = None


def _root():
    """The process Tk root. A second Tk() fails after the first interpreter is destroyed."""
    global _ROOT
    if _ROOT is not None:
        try:
            if _ROOT.winfo_exists():
                return _ROOT
        except tk.TclError:
            _ROOT = None
    existing = getattr(tk, "_default_root", None)
    if existing is not None:
        try:
            if existing.winfo_exists():
                _ROOT = existing
                _ROOT.withdraw()
                return _ROOT
        except tk.TclError:
            pass
    _ROOT = tk.Tk()
    _ROOT.withdraw()
    return _ROOT


def _close_children(root) -> None:
    for child in list(root.winfo_children()):
        try:
            child.destroy()
        except tk.TclError:
            pass


def _descendants(widget):
    found = [widget]
    for child in widget.winfo_children():
        found.extend(_descendants(child))
    return found


def _buttons(dialog):
    return [widget for widget in _descendants(dialog) if widget.winfo_class() in ("Button", "TButton")]


def _one_button(dialog, text: str):
    found = [button for button in _buttons(dialog) if button.cget("text") == text]
    if len(found) != 1:
        labels = [button.cget("text") for button in _buttons(dialog)]
        pytest.fail(f"expected one {text!r} button, found {labels}")
    return found[0]


def _dialog_text(dialog) -> str:
    texts = []
    for widget in _descendants(dialog):
        if widget.winfo_class() in ("Label", "TLabel"):
            texts.append(str(widget.cget("text")))
    return "\n".join(texts)


def _remove_host():
    """Two selected wells, one of them on screen, plus a third that stays."""
    _NS["PSUTIL_AVAILABLE"] = True
    _PSUTIL.memory.percent = 40.0
    _PSUTIL.memory.fail = False
    _Gc.calls = 0
    root = _root()
    frame = pd.DataFrame({"DEPT": [1.0, 2.0], "GR": [3.0, 4.0]})
    datasets = {
        "ALPHA": {
            "file_path": "alpha.las",
            "well_info": {"well_name": "Alpha"},
            "current_data": frame,
        },
        "BETA": {
            "file_path": "beta.las",
            "well_info": {"well_name": "Beta"},
            "current_data": frame.copy(),
        },
        "GAMMA": {
            "file_path": "gamma.las",
            "well_info": {"well_name": "Gamma"},
            "current_data": frame.copy(),
        },
    }
    history = SimpleNamespace(cleared=False, clear_history=lambda: None)
    history.clear_history = lambda: setattr(history, "cleared", True)
    host = SimpleNamespace(
        root=root,
        well_datasets=datasets,
        active_well_id="ALPHA",
        current_data=frame,
        processed_data=frame.copy(),
        curve_info={"GR": {"unit": "API"}},
        loaded_curve_info={"GR": {"unit": "API"}},
        rename_map={"GR": "GR"},
        processing_results={"GR": {"filled": 1}},
        original_las_header="header",
        well_info={"well_name": "Alpha", "uwi": "A-1", "field": "Field", "company": "Co"},
        curve_info_describes_loaded=False,
        _upload_standardization_note="note",
        cohort_selected_well_ids=["ALPHA", "BETA", "GAMMA"],
        crosswell_priors={"BETA": {"sample": 1}, "curves": {"GR": {"median": 2.0}}},
        crosswell_prior_manager=SimpleNamespace(
            priors={"ALPHA": {"sample": 1}, "families": {"GR": {"median": 3.0}}}
        ),
        file_path_var=_Var("alpha.las"),
        status_label=_Label("Ready"),
        well_name_label=_Label("Well: Alpha"),
        field_label=_Label("Field: Field"),
        uwi_label=_Label("UWI: A-1"),
        company_label=_Label("Company: Co"),
        depth_range_label=_Label("Depth Range: 1 to 2"),
        processing_history=history,
        rrp_model="old-model",
        _depth_spacing_user_chosen=True,
        _cleaned=False,
        _log=[],
        _errors=[],
        MAX_ACTIVE_WELLS=_CONST["MAX_ACTIVE_WELLS"],
        LARGE_FILE_WARNING_MB=_CONST["LARGE_FILE_WARNING_MB"],
        MEMORY_WARNING_THRESHOLD=_CONST["MEMORY_WARNING_THRESHOLD"],
    )
    host.cleanup_visualization = lambda: setattr(host, "_cleaned", True)
    host.log_processing = lambda message: host._log.append(str(message))
    host.handle_ui_error = lambda *_args, **_kwargs: None
    host.handle_processing_error = lambda *args, **_kwargs: host._errors.append(args)
    listbox = tk.Listbox(root, selectmode="extended")
    cohort = tk.Listbox(root, selectmode="multiple")
    for well_id, dataset in datasets.items():
        name = dataset["well_info"]["well_name"]
        listbox.insert(tk.END, f"{well_id}  |  {name}  |  2x2")
        cohort.insert(tk.END, well_id)
    listbox.selection_set(0, 1)
    host.well_listbox = listbox
    host.cohort_listbox = cohort
    _bind(host, _NAMES)
    # reset_application_state calls this. Set it after bind so the stub stays.
    host.cleanup_visualization = lambda: setattr(host, "_cleaned", True)
    return host


def _press(root, button_text: str, seen: dict) -> None:
    """Click Remove or Cancel once the dialog is up. Capture its text first."""

    def poke():
        dialogs = [child for child in root.winfo_children() if child.winfo_class() == "Toplevel"]
        if not dialogs:
            root.after(20, poke)
            return
        dialog = dialogs[0]
        dialog.update()
        seen["text"] = _dialog_text(dialog)
        seen["cancel_default"] = _one_button(dialog, "Cancel").cget("default")
        seen["remove_default"] = _one_button(dialog, "Remove").cget("default")
        _one_button(dialog, button_text).invoke()

    root.after(20, poke)


def test_remove_selected_drops_both_wells_and_clears_the_screen():
    """Remove takes both selected wells out of every store and clears the one on screen."""
    host = _remove_host()
    root = host.root
    seen: dict = {}
    try:
        root.update()
        assert host.well_listbox.curselection() == (0, 1)
        _press(root, "Remove", seen)
        host.on_remove_selected_wells()
        assert host._errors == []
        assert seen["cancel_default"] == "active"
        assert seen["remove_default"] == "normal"
        assert "Alpha" in seen["text"]
        assert "Beta" in seen["text"]
        assert "Gamma" not in seen["text"]
        assert "have not been exported are lost" in seen["text"]
        assert "loaded again from their files" in seen["text"]
        assert list(host.well_datasets) == ["GAMMA"]
        assert host.cohort_selected_well_ids == ["GAMMA"]
        assert host.crosswell_priors == {}
        assert host.crosswell_prior_manager.priors == {}
        assert host.active_well_id is None
        assert host.current_data is None
        assert host.processed_data is None
        assert host.curve_info == {}
        assert host.processing_results == {}
        assert host.well_info.get("well_name") == "UNKNOWN"
        assert host._cleaned is True
        assert host.processing_history.cleared is True
        assert host.rrp_model is None
        assert host._depth_spacing_user_chosen is False
        assert "Well: Alpha" not in host.well_name_label.text
        assert host.well_listbox.size() == 1
        assert host.well_listbox.get(0).startswith("GAMMA")
        assert host.cohort_listbox.size() == 1
        assert host.cohort_listbox.get(0) == "GAMMA"
        assert _Gc.calls == 1
        assert "Removed well: ALPHA" in host._log
        assert "Removed well: BETA" in host._log
        assert "1 well left." in host.status_label.text
        assert "System Memory:" in host.status_label.text
        assert "Wells Loaded: 1" in host.status_label.text
    finally:
        _close_children(root)


def test_remove_selected_cancel_changes_nothing():
    """Cancel is the default. Nothing is removed and the screen stays."""
    host = _remove_host()
    root = host.root
    seen: dict = {}
    before_ids = list(host.well_datasets)
    before_frame = host.current_data
    before_priors = dict(host.crosswell_priors)
    before_manager = dict(host.crosswell_prior_manager.priors)
    before_cohort = list(host.cohort_selected_well_ids)
    try:
        root.update()
        _press(root, "Cancel", seen)
        host.on_remove_selected_wells()
        assert host._errors == []
        assert seen["cancel_default"] == "active"
        assert list(host.well_datasets) == before_ids
        assert host.current_data is before_frame
        assert host.active_well_id == "ALPHA"
        assert host.curve_info == {"GR": {"unit": "API"}}
        assert host.processing_results == {"GR": {"filled": 1}}
        assert host.cohort_selected_well_ids == before_cohort
        assert host.crosswell_priors == before_priors
        assert host.crosswell_prior_manager.priors == before_manager
        assert host._cleaned is False
        assert host.processing_history.cleared is False
        assert host.rrp_model == "old-model"
        assert host.well_listbox.size() == 3
        assert host.cohort_listbox.size() == 3
        assert host.status_label.text == "Ready"
        assert _Gc.calls == 0
        assert host._log == []
        assert host.well_name_label.text == "Well: Alpha"
    finally:
        _close_children(root)
