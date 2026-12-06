"""Headless host for the legacy app's real load, run, and draw path.

The monolith is not imported. Its classes and methods are compiled out of
advanced_preprocessing_system10.py, the same way the L5 modules compile the
helpers they call. This module is the only host builder for the L6 matrix.
Dialog answers match tests/legacy/test_old_app_l5c.py: keep the duplicate
with the lower missing percentage, and accept every percent conversion.

Structure:
- _compile_legacy: parse the monolith and exec the classes and methods.
- Widget stand-ins: Tk windows, the matplotlib Tk canvas, and the toolbar.
- build_host: a namespace with the real processing and plotting methods.
- capture_state / restore_state: one snapshot per matrix state.
- draw: the Visualize button, popup or embedded.

Replacements are listed in REPLACEMENTS. Everything else is a compiled method
or a core class the monolith itself constructs.
"""

from __future__ import annotations

import ast
import copy
import gc
import json
import os
import sys
import threading
import time
import warnings
from datetime import datetime
from pathlib import Path
from types import FunctionType, MethodType, ModuleType, SimpleNamespace

import numpy as np
import pandas as pd

if "matplotlib" not in sys.modules:
    import matplotlib

    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.figure import Figure

from core.curve_identification import CurveIdentificationEngine
from core.denoising import AdvancedSignalProcessor
from core.environmental_corrections import EnvironmentalCorrectionsManager
from core.error_handler import ErrorCategory, ErrorContext, ErrorSeverity
from core.gap_filling import AdvancedGapFiller, GapFillingParameters, GeologicalContext
from core.las_loading import LASStandardsCompliance
from core.petrophysical_relationship_validation import PetrophysicalRelationshipValidator
from core.reporting import StandardizationReporter
from core.unit_standardization import IndustryUnitStandardizer
from core.well_loaders import WellLoadingMixin
from petrophysics.constants import PHYSICAL_CONSTANTS, PetrophysicalConstants
import tkinter as tk

_APP = Path(__file__).resolve().parents[2] / "advanced_preprocessing_system10.py"

# Why each stand-in exists. The plotting and processing methods stay compiled.
REPLACEMENTS = (
    (
        "threading.Thread",
        "start_processing starts a daemon thread. The stand-in runs process_data_thread "
        "on the caller so the real gap-filling, denoising, and statistics path finishes "
        "before the test looks at the well.",
    ),
    (
        "root.after and root.after_idle",
        "There is no Tk main loop. Each callback is run before after returns, including "
        "the post-run preview scheduled at the end of process_data_thread.",
    ),
    (
        "tk.Toplevel and the other Tk widget classes",
        "Popup plots construct a Toplevel, and ttk.Frame packs the toolbar. A real "
        "window cannot be driven from the test. The stand-ins record the title and "
        "accept pack, destroy, and protocol.",
    ),
    (
        "FigureCanvasTkAgg and NavigationToolbar2Tk",
        "Embedding the figure needs a Tk parent. The canvas stand-in keeps the Figure "
        "the plotting method already drew and does not open a window. The toolbar "
        "stand-in accepts update, pack, and destroy.",
    ),
    (
        "messagebox",
        "Load, run, and draw call messagebox. The stand-in records every call. "
        "askyesno returns True so a later load is not blocked on an unsaved-data question. "
        "No real dialog is opened.",
    ),
    (
        "show_duplicate_resolution_dialog",
        "The duplicate chooser is a Tk dialog. The stand-in keeps the candidate with "
        "the lower missing percentage, the same answer as test_old_app_l5c.py.",
    ),
    (
        "_show_conversion_confirmation_dialog",
        "The percent-conversion chooser is a Tk dialog. The stand-in accepts every "
        "candidate, the same answer as test_old_app_l5c.py.",
    ),
    (
        "seaborn as sns",
        "The monolith binds seaborn at import. The popup correlation method uses that "
        "global. Compiling the methods does not run the import, so the namespace binds "
        "the installed seaborn. The heatmap call itself is the app's.",
    ),
    (
        "error_handler left unset",
        "CentralizedErrorHandler imports tkinter.messagebox and would open a real "
        "dialog. show_error_dialog then uses the recording messagebox.",
    ),
)


def _optional_import(name: str) -> bool:
    try:
        __import__(name)
    except ImportError:
        return False
    return True


_SCIPY = _optional_import("scipy")
_SKLEARN = _optional_import("sklearn")
_PYWT = _optional_import("pywt")
_LASIO = _optional_import("lasio")
_PSUTIL = _optional_import("psutil")

try:
    from scipy import interpolate, optimize, signal, spatial, stats
    from scipy.ndimage import gaussian_filter1d, median_filter
except ImportError:
    signal = interpolate = stats = optimize = spatial = None
    gaussian_filter1d = median_filter = None

try:
    from sklearn.decomposition import PCA
    from sklearn.ensemble import IsolationForest
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, RBF, WhiteKernel
    from sklearn.metrics import mean_squared_error, r2_score
    from sklearn.preprocessing import RobustScaler, StandardScaler
except ImportError:
    GaussianProcessRegressor = RBF = WhiteKernel = Matern = None
    IsolationForest = StandardScaler = RobustScaler = PCA = None
    mean_squared_error = r2_score = None


class _Box:
    """Records messagebox calls. askyesno continues, so a load is not cancelled."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def showerror(self, title=None, message=None, **_kwargs):
        self.calls.append(("showerror", title, message))
        return None

    def showwarning(self, title=None, message=None, **_kwargs):
        self.calls.append(("showwarning", title, message))
        return None

    def showinfo(self, title=None, message=None, **_kwargs):
        self.calls.append(("showinfo", title, message))
        return None

    def askyesno(self, title=None, message=None, **_kwargs):
        self.calls.append(("askyesno", title, message))
        return True

    def askokcancel(self, title=None, message=None, **_kwargs):
        self.calls.append(("askokcancel", title, message))
        return True

    def askquestion(self, title=None, message=None, **_kwargs):
        self.calls.append(("askquestion", title, message))
        return "yes"

    def errors(self) -> list[tuple]:
        return [call for call in self.calls if call[0] == "showerror"]


class _ImmediateThread:
    """Runs the processing target on the caller instead of a daemon thread."""

    def __init__(self, group=None, target=None, name=None, args=(), kwargs=None, *, daemon=None):
        self._target = target
        self._args = args
        self._kwargs = {} if kwargs is None else kwargs
        self.daemon = daemon

    def start(self):
        if self._target is not None:
            self._target(*self._args, **self._kwargs)

    def join(self, timeout=None):
        return None

    def is_alive(self):
        return False


class _ThreadingProxy:
    """Real threading, with Thread replaced by the synchronous runner."""

    Thread = _ImmediateThread

    def __getattr__(self, name):
        return getattr(threading, name)


class _Root:
    """Runs after callbacks immediately. There is no Tk main loop."""

    def __init__(self) -> None:
        self._queue: list[tuple] = []
        self._title = ""

    def after(self, delay, callback=None, *args):
        if callback is None and callable(delay):
            callback = delay
            args = ()
        self._queue.append((callback, args))
        self.drain()
        return "after"

    def after_idle(self, callback, *args):
        self._queue.append((callback, args))
        self.drain()
        return "idle"

    def drain(self) -> None:
        steps = 0
        while self._queue:
            steps += 1
            if steps > 10000:
                raise RuntimeError("root.after did not settle")
            callback, args = self._queue.pop(0)
            callback(*args)

    def winfo_exists(self):
        return True

    def title(self, text=None):
        if text is None:
            return self._title
        self._title = text
        return text

    def update(self):
        self.drain()

    def update_idletasks(self):
        self.drain()

    def bind(self, *_args, **_kwargs):
        return None

    def geometry(self, *_args, **_kwargs):
        return None

    def protocol(self, *_args, **_kwargs):
        return None

    def destroy(self):
        return None


class _Packable:
    """A Tk widget that accepts the calls the compiled methods make."""

    def __init__(self, *args, **kwargs):
        self.args = args
        self.kwargs = kwargs
        self.text = ""
        self._children: list = []

    def pack(self, **_kwargs):
        return None

    def grid(self, **_kwargs):
        return None

    def place(self, **_kwargs):
        return None

    def pack_forget(self):
        return None

    def config(self, **kwargs):
        if "text" in kwargs:
            self.text = kwargs["text"]
        return None

    configure = config

    def destroy(self):
        return None

    def update(self):
        return None

    def winfo_exists(self):
        return True

    def winfo_children(self):
        return list(self._children)

    def cget(self, _key):
        return ""

    def insert(self, *_args, **_kwargs):
        return None

    def delete(self, *_args, **_kwargs):
        return None

    def get(self, *_args, **_kwargs):
        return ""

    def bind(self, *_args, **_kwargs):
        return None

    def geometry(self, spec=None):
        if spec is None:
            return "960x720"
        self._geometry = spec
        return spec

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)

        def _call(*_args, **_kwargs):
            return None

        return _call

    def __setitem__(self, key, value):
        setattr(self, str(key), value)

    def __getitem__(self, key):
        return getattr(self, str(key), None)


class _Toplevel(_Packable):
    def __init__(self, master=None, **kwargs):
        super().__init__(master, **kwargs)
        self.master = master
        self._title = ""

    def title(self, text=None):
        if text is None:
            return self._title
        self._title = text
        return text


class _Text(_Packable):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.body = ""

    def delete(self, *_args, **_kwargs):
        self.body = ""

    def insert(self, index, text, *_args):
        if index in ("1.0", 0, "0"):
            self.body = str(text) + self.body
        else:
            self.body += str(text)

    def get(self, *_args, **_kwargs):
        return self.body


class _TkProxy(ModuleType):
    """tkinter, with window and widget classes replaced by stand-ins."""

    def __init__(self):
        super().__init__("tkinter")
        for key, value in vars(tk).items():
            if key.startswith("_"):
                continue
            setattr(self, key, value)
        self.Tk = _Root
        self.Toplevel = _Toplevel
        self.Frame = _Packable
        self.Label = _Packable
        self.Button = _Packable
        self.Listbox = _Packable
        self.Text = _Text
        self.Canvas = _Packable
        self.Scrollbar = _Packable
        self.Entry = _Packable
        self.Spinbox = _Packable
        self.Scale = _Packable
        self.Menu = _Packable
        self.PanedWindow = _Packable
        self.LabelFrame = _Packable
        self.Checkbutton = _Packable
        self.Radiobutton = _Packable
        self.Message = _Packable


class _TtkProxy:
    def __getattr__(self, _name):
        return _Packable


class _FigureCanvas:
    """Keeps the Figure a plotting method drew. No Tk parent is created."""

    made: list[_FigureCanvas] = []

    def __init__(self, fig, master=None):
        self.figure = fig
        self.master = master
        _FigureCanvas.made.append(self)

    def draw(self):
        return None

    def draw_idle(self):
        return None

    def get_tk_widget(self):
        return _Packable()

    def mpl_connect(self, *_args, **_kwargs):
        return 0

    def mpl_disconnect(self, *_args, **_kwargs):
        return None

    def get_renderer(self):
        return None


class _Toolbar:
    def __init__(self, canvas=None, master=None):
        self.canvas = canvas
        self.master = master

    def update(self):
        return None

    def pack(self, **_kwargs):
        return None

    def destroy(self):
        return None


class _Listbox:
    def __init__(self):
        self._items: list[str] = []
        self._selected: set[int] = set()

    def delete(self, _start, _end=None):
        self._items.clear()
        self._selected.clear()

    def insert(self, _index, value):
        self._items.append(str(value))

    def curselection(self):
        return tuple(sorted(self._selected))

    def get(self, index):
        return self._items[index]

    def selection_set(self, index, end=None):
        if end is None:
            self._selected.add(int(index))
            return
        last = len(self._items) - 1 if end == tk.END else int(end)
        for item in range(int(index), last + 1):
            self._selected.add(item)

    def select_set(self, first, last=None):
        self.selection_set(first, last)

    def selection_clear(self, _first=None, _last=None):
        self._selected.clear()

    def yview(self, *_args, **_kwargs):
        return None

    def xview(self, *_args, **_kwargs):
        return None


class _Combo:
    def __init__(self):
        self.values = ()
        self._index = 0
        self._state = "normal"

    def __setitem__(self, key, value):
        if key == "values":
            self.values = value
        elif key == "state":
            self._state = value

    def current(self, index=None):
        if index is None:
            return self._index
        self._index = index
        return None


class _Progress:
    def __init__(self):
        self.value = 0

    def configure(self, **kwargs):
        if "value" in kwargs:
            self.value = kwargs["value"]

    config = configure

    def __setitem__(self, key, value):
        if key == "value":
            self.value = value

    def __getitem__(self, key):
        if key == "value":
            return self.value
        raise KeyError(key)


class _Flag:
    """Stand-in for a Tk variable. The compiled code calls get and set."""

    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


def _keep_lower_missing(info):
    """Keep the duplicate with the lower missing percentage.

    Same answer as test_old_app_l5c._keep_lower_missing. The real method
    opens a Tk dialog, so the host does not call it.
    """
    picks = {}
    for curve_type in info.get("resolution_needed", []):
        candidates = info["duplicates_found"][curve_type]
        picks[curve_type] = min(candidates, key=lambda item: item["missing_pct"])["name"]
    return picks


def _accept_conversion(candidates):
    """Accept every percent conversion the upload dialog offers."""
    return [item["name"] for item in candidates]


def _compile_legacy(box: _Box) -> dict:
    """Compile the monolith's classes and methods into one namespace."""
    tree = ast.parse(_APP.read_text(encoding="utf-8"))
    classes: list[ast.ClassDef] = []
    functions: list[ast.FunctionDef] = []
    methods: list[ast.FunctionDef] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "AdvancedPreprocessingApplication":
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    methods.append(item)
        elif isinstance(node, ast.ClassDef):
            classes.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name != "main":
            functions.append(node)
    namespace = {
        "sns": __import__("seaborn"),
        "np": np,
        "pd": pd,
        "plt": plt,
        "copy": copy,
        "os": os,
        "gc": gc,
        "json": json,
        "sys": sys,
        "time": time,
        "warnings": warnings,
        "threading": _ThreadingProxy(),
        "datetime": datetime,
        "Path": Path,
        "Figure": Figure,
        "tk": _TkProxy(),
        "ttk": _TtkProxy(),
        "messagebox": box,
        "FigureCanvasTkAgg": _FigureCanvas,
        "NavigationToolbar2Tk": _Toolbar,
        "filedialog": SimpleNamespace(
            askopenfilename=lambda **_kwargs: "",
            asksaveasfilename=lambda **_kwargs: "",
        ),
        "dataclass": __import__("dataclasses").dataclass,
        "field": __import__("dataclasses").field,
        "Dict": dict,
        "List": list,
        "Optional": __import__("typing").Optional,
        "Tuple": tuple,
        "Any": object,
        "Callable": __import__("typing").Callable,
        "PHYSICAL_CONSTANTS": PHYSICAL_CONSTANTS,
        "PetrophysicalConstants": PetrophysicalConstants,
        "AdvancedGapFiller": AdvancedGapFiller,
        "GapFillingParameters": GapFillingParameters,
        "GeologicalContext": GeologicalContext,
        "CurveIdentificationEngine": CurveIdentificationEngine,
        "IndustryUnitStandardizer": IndustryUnitStandardizer,
        "WellLoadingMixin": WellLoadingMixin,
        "StandardizationReporter": StandardizationReporter,
        "ErrorSeverity": ErrorSeverity,
        "ErrorCategory": ErrorCategory,
        "ErrorContext": ErrorContext,
        "OHM_M_UNITS": ["OHMM", "ohm.m", "OHM-M"],
        "ERROR_TITLE_MEMORY": "Memory Error",
        "ERROR_TITLE_DATA": "Data Error",
        "ERROR_TITLE_FILE": "File Error",
        "ERROR_TITLE_PROCESSING": "Processing Error",
        "ERROR_TITLE_SECURITY": "Security Error",
        "ERROR_TITLE_VISUALIZATION": "Visualization Error",
        "LABEL_PROCESSED_DATA": "Processed Data",
        "LABEL_ORIGINAL_DATA": "Original Data",
        "LABEL_MISSING_DATA": "Missing Data",
        "LABEL_SIGNIFICANT_CHANGES": "Significant Changes",
        "LABEL_OFFSET_POINTS": "Offset Points",
        "LABEL_NUMBER_OF_CURVES": "Number of Curves",
        "LABEL_UPPER_RIGHT": "upper right",
        "LABEL_UPPER_LEFT": "upper left",
        "GAP_THRESHOLD_GEOLOGICAL": 200,
        "GAP_THRESHOLD_LARGE": 500,
        "GAP_THRESHOLD_MAX": 1000,
        "MEMORY_LIMIT_DEFAULT_MB": 2048,
        "QUALITY_THRESHOLD_LOW": 0.5,
        "QUALITY_THRESHOLD_MEDIUM": 0.7,
        "QUALITY_THRESHOLD_HIGH": 0.9,
        "BETA_SYSTEM_AVAILABLE": False,
        "LASIO_AVAILABLE": _LASIO,
        "PSUTIL_AVAILABLE": _PSUTIL,
        "SCIPY_AVAILABLE": _SCIPY,
        "SKLEARN_AVAILABLE": _SKLEARN,
        "PYWT_AVAILABLE": _PYWT,
        "ADVANCED_LIBS": _SCIPY and _SKLEARN and _PYWT,
        "signal": signal,
        "interpolate": interpolate,
        "stats": stats,
        "optimize": optimize,
        "spatial": spatial,
        "gaussian_filter1d": gaussian_filter1d,
        "median_filter": median_filter,
        "GaussianProcessRegressor": GaussianProcessRegressor,
        "RBF": RBF,
        "WhiteKernel": WhiteKernel,
        "Matern": Matern,
        "IsolationForest": IsolationForest,
        "StandardScaler": StandardScaler,
        "RobustScaler": RobustScaler,
        "PCA": PCA,
        "mean_squared_error": mean_squared_error,
        "r2_score": r2_score,
        "random": __import__("random"),
        "platform": __import__("platform"),
        "traceback": __import__("traceback"),
        "weakref": __import__("weakref"),
        "contextmanager": __import__("contextlib").contextmanager,
        "queue": __import__("queue"),
        "math": __import__("math"),
    }
    if _PSUTIL:
        namespace["psutil"] = __import__("psutil")
    class_module = ast.Module(body=classes, type_ignores=[])
    ast.fix_missing_locations(class_module)
    exec(compile(class_module, str(_APP), "exec"), namespace)
    function_module = ast.Module(body=functions + methods, type_ignores=[])
    ast.fix_missing_locations(function_module)
    exec(compile(function_module, str(_APP), "exec"), namespace)
    namespace["_methods"] = {node.name: namespace[node.name] for node in methods}
    return namespace


_COMPILED: dict | None = None


def _namespace(box: _Box) -> dict:
    global _COMPILED
    if _COMPILED is None:
        _COMPILED = _compile_legacy(box)
        return _COMPILED
    _COMPILED["messagebox"] = box
    return _COMPILED


def _bind(host, namespace: dict) -> None:
    for name, func in namespace["_methods"].items():
        if isinstance(func, FunctionType):
            setattr(host, name, MethodType(func, host))
    for name, attr in WellLoadingMixin.__dict__.items():
        func = attr.__func__ if isinstance(attr, staticmethod) else attr
        if isinstance(func, FunctionType) and not hasattr(host, name):
            setattr(host, name, MethodType(func, host))


def build_host():
    """A host whose load, run, and draw methods are the compiled app methods."""
    box = _Box()
    namespace = _namespace(box)
    host = SimpleNamespace(
        _box=box,
        _log=[],
        root=_Root(),
        current_data=None,
        processed_data=None,
        curve_info={},
        loaded_curve_info={},
        rename_map={},
        processing_results={},
        range_validation_outcomes=[],
        original_las_header=None,
        well_info={},
        well_datasets={},
        active_well_id=None,
        curve_info_describes_loaded=True,
        file_path_var=_Flag(""),
        fig=None,
        canvas=None,
        geological_context=None,
        _gamma_ray_curves=[],
        _upload_standardization_note="",
        _depth_spacing_unit="m",
        _depth_spacing_user_chosen=False,
        _depth_spacing_setting_default=False,
        _depth_output_unit_user_chosen=False,
        _depth_output_setting_default=False,
        _spacing_unit_user_chosen=False,
        _spacing_unit_setting_default=False,
        popup_windows=[],
        popup_figures=[],
        beta_analytics=None,
        feature_flags=None,
        feedback_collector=None,
        error_handler=None,
        crosswell_prior_manager=None,
        crosswell_priors={},
        rrp_model=None,
        batch_manager=None,
        status_manager=None,
        cohort_selected_well_ids=[],
        rename_curves_var=_Flag(True),
        standardize_units_var=_Flag(False),
        depth_output_unit_var=_Flag("m"),
        resample_var=_Flag(False),
        null_value_var=_Flag("-999.25"),
        gap_method_var=_Flag("auto"),
        physics_informed_var=_Flag(True),
        multi_curve_var=_Flag(True),
        denoise_method_var=_Flag("auto"),
        depth_spacing_var=_Flag(0.1),
        max_gap_var=_Flag(500),
        large_gap_var=_Flag("formation_based"),
        large_gap_threshold_var=_Flag(1000),
        geological_gap_threshold_var=_Flag(200),
        qc_enabled_var=_Flag(True),
        outlier_detection_var=_Flag(False),
        range_validation_var=_Flag(True),
        parallel_processing_var=_Flag(False),
        uncertainty_quantification_var=_Flag(True),
        confidence_intervals_var=_Flag(True),
        memory_limit_var=_Flag(2048),
        auto_cleanup_var=_Flag(True),
        plot_in_new_window_var=_Flag(True),
        standardize_porosity_var=_Flag(True),
        standardize_saturation_var=_Flag(True),
        standardize_volume_var=_Flag(True),
        standardize_probability_var=_Flag(True),
        standardize_on_upload_var=_Flag(True),
        use_crosswell_priors_var=_Flag(False),
        two_pass_refinement_var=_Flag(True),
        priors_depth_binning_var=_Flag(True),
        auto_select_cohort_var=_Flag(True),
        apply_env_corrections_var=_Flag(False),
        tool_type_var=_Flag("generic"),
        bit_size_var=_Flag("8.5"),
        mud_weight_var=_Flag("10.0"),
        matrix_type_var=_Flag("sandstone"),
        compute_saturation_var=_Flag(False),
        archie_a_var=_Flag("1.0"),
        archie_m_var=_Flag("2.0"),
        archie_n_var=_Flag("2.0"),
        rw_var=_Flag("0.05"),
        gr_clean_var=_Flag("20.0"),
        gr_shale_var=_Flag("120.0"),
        rsh_var=_Flag("2.0"),
        basin_var=_Flag("Generic Clean Sandstone"),
        output_format_var=_Flag("Company Standard"),
        normalize_var=_Flag(False),
        viz_type_var=_Flag("comparison"),
        viz_curve_var=_Flag(""),
        viz_curve2_var=_Flag(""),
        viz_curve3_var=_Flag(""),
        _processing_active=False,
    )
    host.log_processing = lambda message: host._log.append(str(message))
    host.viz_content = _Packable()
    host.viz_curve_combo = _Combo()
    host.viz_curve2_combo = _Combo()
    host.viz_curve3_combo = _Combo()
    host.curve_listbox = _Listbox()
    host.well_listbox = _Listbox()
    host.data_tree = _Tree()
    host.status_label = _Packable()
    host.progress_bar = _Progress()
    host.original_las_preview_text = _Text()
    host.processed_las_preview_text = _Text()
    host.results_text = _Text()
    host.multi_curve_frame = _Packable()
    host.third_curve_frame = _Packable()
    _bind(host, namespace)
    host.show_duplicate_resolution_dialog = _keep_lower_missing
    host._show_conversion_confirmation_dialog = _accept_conversion
    host.curve_identifier = CurveIdentificationEngine()
    host.standardization_reporter = StandardizationReporter()
    host.unit_standardizer = IndustryUnitStandardizer()
    host.unit_standardizer.standardize_units_var = host.standardize_units_var
    host.unit_standardizer.app = host
    if hasattr(host.unit_standardizer, "set_application_reference"):
        host.unit_standardizer.set_application_reference(host)
    host.depth_validator = namespace["DepthValidationManager"](log_processing=host.log_processing)
    host.depth_validator.app = host
    host.reservoir_depth_manager = namespace["ReservoirDepthManager"]()
    host.geological_zone_manager = namespace["GeologicalZoneManager"]()
    host.zone_aware_gap_filler = namespace["ZoneAwareGapFiller"](
        GapFillingParameters(),
        host.geological_zone_manager,
        error_callback=host.show_error_dialog,
    )
    host.petrophysical_validator = PetrophysicalRelationshipValidator()
    host.environmental_corrections = EnvironmentalCorrectionsManager()
    host.scale_aware_processor = namespace["ScaleAwareProcessor"]()
    host.processing_history = namespace["ProcessingHistoryManager"](
        log_processing=host.log_processing,
        app=host,
    )
    host.las_compliance = LASStandardsCompliance()
    host.geological_context = GeologicalContext()
    host.gap_filler = AdvancedGapFiller(
        GapFillingParameters(),
        error_handler=None,
        log_processing=host.log_processing,
    )
    host.signal_processor = AdvancedSignalProcessor(
        error_handler=None,
        log_processing=host.log_processing,
    )
    host.implement_comprehensive_memory_management()
    return host


class _Tree:
    """Data-tab tree. insert records the row the report and the tab show."""

    def __init__(self):
        self.rows: list[tuple] = []
        self._children: list[int] = []

    def get_children(self):
        return list(self._children)

    def delete(self, item):
        if item in self._children:
            self._children.remove(item)

    def insert(self, _parent, _index, values):
        self.rows.append(tuple(values))
        token = len(self.rows)
        self._children.append(token)
        return token


def capture_state(host) -> dict:
    """Copy the well so a later cell can put this state back."""
    def _frame(frame):
        if isinstance(frame, pd.DataFrame):
            return frame.copy()
        return None

    datasets = {}
    for key, dataset in host.well_datasets.items():
        datasets[key] = copy.deepcopy(dataset)
    return {
        "current_data": _frame(host.current_data),
        "processed_data": _frame(host.processed_data),
        "curve_info": copy.deepcopy(host.curve_info),
        "loaded_curve_info": copy.deepcopy(host.loaded_curve_info),
        "rename_map": copy.deepcopy(host.rename_map),
        "processing_results": copy.deepcopy(host.processing_results),
        "range_validation_outcomes": copy.deepcopy(host.range_validation_outcomes),
        "original_las_header": host.original_las_header,
        "well_info": copy.deepcopy(host.well_info),
        "well_datasets": datasets,
        "active_well_id": host.active_well_id,
        "curve_info_describes_loaded": bool(host.curve_info_describes_loaded),
        "file_path": host.file_path_var.get(),
        "upload_note": getattr(host, "_upload_standardization_note", ""),
        "rename": bool(host.rename_curves_var.get()),
        "standardize": bool(host.standardize_units_var.get()),
        "depth_unit": host.depth_output_unit_var.get(),
        "depth_chosen": bool(host._depth_output_unit_user_chosen),
        "null_value": host.null_value_var.get(),
        "spacing": host.depth_spacing_var.get(),
        "spacing_unit": host._depth_spacing_unit,
    }


def restore_state(host, snap: dict) -> None:
    """Put a captured well back. The figure is left for the next draw to replace."""
    host.current_data = snap["current_data"].copy() if snap["current_data"] is not None else None
    host.processed_data = snap["processed_data"].copy() if snap["processed_data"] is not None else None
    host.curve_info = copy.deepcopy(snap["curve_info"])
    host.loaded_curve_info = copy.deepcopy(snap["loaded_curve_info"])
    host.rename_map = copy.deepcopy(snap["rename_map"])
    host.processing_results = copy.deepcopy(snap["processing_results"])
    host.range_validation_outcomes = copy.deepcopy(snap["range_validation_outcomes"])
    host.original_las_header = snap["original_las_header"]
    host.well_info = copy.deepcopy(snap["well_info"])
    host.well_datasets = copy.deepcopy(snap["well_datasets"])
    host.active_well_id = snap["active_well_id"]
    host.curve_info_describes_loaded = snap["curve_info_describes_loaded"]
    host.file_path_var.set(snap["file_path"])
    host._upload_standardization_note = snap["upload_note"]
    host.rename_curves_var.set(snap["rename"])
    host.standardize_units_var.set(snap["standardize"])
    host.depth_output_unit_var.set(snap["depth_unit"])
    host._depth_output_unit_user_chosen = snap["depth_chosen"]
    host.null_value_var.set(snap["null_value"])
    host.depth_spacing_var.set(snap["spacing"])
    host._depth_spacing_unit = snap["spacing_unit"]
    host.unit_standardizer.standardize_units_var = host.standardize_units_var
    host._box.calls.clear()
    _FigureCanvas.made.clear()
    if host.fig is not None:
        plt.close(host.fig)
        host.fig = None
    host.canvas = None


def run_processing(host, *, rename: bool, standardize: bool, depth_unit: str, depth_chosen: bool) -> None:
    """Press Process. The thread stand-in runs the real pipeline before returning."""
    host.rename_curves_var.set(rename)
    host.standardize_units_var.set(standardize)
    host.depth_output_unit_var.set(depth_unit)
    host._depth_output_unit_user_chosen = depth_chosen
    host.unit_standardizer.standardize_units_var = host.standardize_units_var
    host._box.calls.clear()
    host.start_processing()
    host.root.drain()


def select_pick(host, pick: str, secondary: str, third: str) -> None:
    """Point the picker at loaded column names, and select those curves in the list."""
    host.viz_curve_var.set(pick)
    host.viz_curve2_var.set(secondary)
    host.viz_curve3_var.set(third)
    names = list(host.current_data.columns) if isinstance(host.current_data, pd.DataFrame) else []
    host.curve_listbox.delete(0, tk.END)
    for name in names:
        host.curve_listbox.insert(tk.END, name)
    for name in (pick, secondary, third):
        if name in names:
            host.curve_listbox.selection_set(names.index(name))


def draw(host, view: str, mode: str, pick: str, secondary: str, third: str):
    """Press Visualize. Returns the Figure the button drew."""
    _FigureCanvas.made.clear()
    host.plot_in_new_window_var.set(mode == "popup")
    host.viz_type_var.set(view)
    select_pick(host, pick, secondary, third)
    host._box.calls.clear()
    host.update_visualization_enhanced()
    host.root.drain()
    if _FigureCanvas.made:
        return _FigureCanvas.made[-1].figure
    return host.fig
