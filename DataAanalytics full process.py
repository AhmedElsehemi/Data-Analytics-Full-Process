from __future__ import annotations

import argparse
import ast
import base64
import difflib
import atexit
import fnmatch
import glob
import shutil
import tempfile
import html
import json
import logging
import math
import os
import platform
import re
import sqlite3
import sys
import time
import warnings
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any, Callable

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from scipy import stats

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.exceptions import FitFailedWarning
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    IsolationForest, RandomForestClassifier, RandomForestRegressor,
)
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, calinski_harabasz_score, confusion_matrix,
    davies_bouldin_score, explained_variance_score, f1_score, get_scorer,
    log_loss, matthews_corrcoef, mean_absolute_error, mean_squared_error,
    median_absolute_error, precision_recall_curve, precision_score,
    r2_score, recall_score, roc_auc_score, silhouette_score,
)
from sklearn.model_selection import (
    GroupKFold, GroupShuffleSplit, KFold, RandomizedSearchCV, StratifiedKFold,
    TimeSeriesSplit, cross_val_predict, cross_validate, learning_curve,
    train_test_split,
)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

try:  # sklearn >= 1.3
    from sklearn.preprocessing import TargetEncoder
except ImportError:  # pragma: no cover
    TargetEncoder = None

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*Could not infer format.*")
warnings.filterwarnings("ignore", message=".*does not have valid feature names.*")  # LightGBM/sklearn noise
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=FitFailedWarning)

VERSION = "2.0"
MAX_CLASSES = 50
SUPPORTED = {".csv", ".tsv", ".txt", ".xlsx", ".xls", ".xlsm", ".json", ".jsonl",
             ".ndjson", ".parquet", ".feather", ".db", ".sqlite", ".sqlite3"}
COMPRESSION = {".gz", ".bz2", ".xz", ".zip"}
META_COLS = {"_source_file", "_sheet"}
MISSING_TOKENS = {"", "na", "n/a", "#n/a", "nan", "null", "none", "nil", "missing", "?",
                  "-", "--", "—", "n.a.", "#null!", "not available", "undefined"}
TRUE_TOKENS = {"true", "t", "yes", "y"}
FALSE_TOKENS = {"false", "f", "no", "n"}
DATE_PATTERN = re.compile(
    r"(\d{4}[-/.]\d{1,2}[-/.]\d{1,2})|(\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4})|"
    r"([A-Za-z]{3,9}\.? \d{1,2},? \d{4})|(\d{1,2} [A-Za-z]{3,9}\.? \d{4})")
ID_NAME_PATTERN = re.compile(r"(^|_)(id|key|idx|index|uuid|guid)($|_)", re.I)

_STATE: dict[str, Any] = {"interactive": True}
STAGE_LOG: list[dict] = []


# Configuration
@dataclass
class Config:
    inputs: list[str] = field(default_factory=list)
    output: str = ""
    target: str | None = None
    id_col: str | None = None
    time_col: str | None = None
    group_col: str | None = None
    task: str = "auto"
    interactive: bool = True
    fast: bool = False
    tune: bool = False
    seed: int = 42
    feature_engine: str = "native"
    max_auto_features: int = 20
    custom_features: list[str] = field(default_factory=list)
    test_size: float = 0.2
    cv_folds: int = 5
    contamination: float = 0.03
    max_missing_pct: float = 60.0
    normalize_names: bool = False
    keep_leaky: bool = False
    sqlite_table: str | None = None
    sheet: str | None = None
    gemini: bool = False
    csv_safe: bool = False
    decimal: str = "auto"
    date_order: str = "auto"
    combine: str = "auto"
    merge_key: str | None = None
    merge_how: str = "outer"
    zip_member: str | None = None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Advanced Data Analytics Studio: cleaning, features, statistics, ML, charts, report.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Run with no arguments for the fully interactive wizard.")
    p.add_argument("inputs", nargs="*", help="files, folders or glob patterns")
    p.add_argument("-o", "--output", help="output folder (default: ./analysis_results)")
    p.add_argument("-t", "--target", help="target column (enables supervised analysis)")
    p.add_argument("--id-col", help="identifier column (excluded from modelling)")
    p.add_argument("--time-col", help="date column -> chronological train/test split")
    p.add_argument("--group-col", help="group column -> group-aware split (no group leakage)")
    p.add_argument("--task", choices=["auto", "classification", "regression", "none"], default="auto")
    p.add_argument("--yes", "--non-interactive", dest="non_interactive", action="store_true",
                   help="never prompt; use smart defaults")
    p.add_argument("--fast", action="store_true", help="fewer trees/repeats, skip heavy diagnostics")
    p.add_argument("--tune", action="store_true", help="randomized hyper-parameter search on the best model")
    p.add_argument("--feature-engine", choices=["native", "featuretools", "none"], default="native")
    p.add_argument("--max-auto-features", type=int, default=20)
    p.add_argument("--feature", action="append", default=[], metavar='"name = expr"',
                   help="custom feature, e.g. --feature 'ratio = a / (b + 1)' (repeatable)")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--contamination", type=float, default=0.03, help="expected anomaly share")
    p.add_argument("--max-missing", type=float, default=60.0, help="drop predictors above this %% missing")
    p.add_argument("--normalize-names", action="store_true", help="snake_case all column names")
    p.add_argument("--keep-leaky", action="store_true", help="do not auto-exclude suspected leaky columns")
    p.add_argument("--sqlite-table", help="table name or 'SELECT ...' query for SQLite inputs")
    p.add_argument("--sheet", help="Excel sheet name (default: first, or prompt)")
    p.add_argument("--gemini", action="store_true", help="add optional Gemini executive summary")
    p.add_argument("--csv-safe", action="store_true",
                   help="prefix cells starting with = + - @ in the data exports too (tables/ are always protected against Excel formula injection)")
    p.add_argument("--decimal", choices=["auto", "dot", "comma"], default="auto",
                   help="decimal mark for ambiguous text numbers such as 1,234 / 0.125 (auto infers it from unambiguous values)")
    p.add_argument("--date-order", choices=["auto", "dayfirst", "monthfirst"], default="auto",
                   help="how to read ambiguous numeric dates such as 03/04/2024 (auto infers it from values > 12)")
    p.add_argument("--combine", choices=["auto", "concat", "merge"], default="auto",
                   help="multi-file strategy: stack rows, merge on a key, or auto (headless auto stacks when columns overlap)")
    p.add_argument("--merge-key", help="merge key: one name for all files, a comma list (one per file, in order), "
                                       "or file=key pairs, e.g. 'a.csv=id,b.csv=customer_id'")
    p.add_argument("--merge-how", choices=["left", "inner", "outer"], default="outer")
    p.add_argument("--zip-member", help="member name / glob to load from ZIP archives (default: every data file inside)")
    p.add_argument("--seed", type=int, default=42)
    return p


def config_from_args(argv: list[str] | None = None) -> Config:
    a = build_parser().parse_args(argv)
    cfg = Config(
        inputs=a.inputs, output=a.output or "", target=a.target, id_col=a.id_col, time_col=a.time_col,
        group_col=a.group_col, task=a.task, interactive=not a.non_interactive, fast=a.fast, tune=a.tune,
        seed=a.seed, feature_engine=a.feature_engine, max_auto_features=a.max_auto_features,
        custom_features=a.feature, test_size=a.test_size, cv_folds=a.cv_folds,
        contamination=a.contamination, max_missing_pct=a.max_missing, normalize_names=a.normalize_names,
        keep_leaky=a.keep_leaky, sqlite_table=a.sqlite_table, sheet=a.sheet, gemini=a.gemini, csv_safe=a.csv_safe, decimal=a.decimal, date_order=a.date_order,
        combine=a.combine, merge_key=a.merge_key, merge_how=a.merge_how, zip_member=a.zip_member)
    try:
        return validate_config(cfg)
    except ValueError as exc:
        raise SystemExit(f"ERROR: {exc}") from None


def validate_config(cfg: Config) -> Config:

    problems: list[str] = []

    def number(name: str, value: Any, ok: Callable[[float], bool], rule: str) -> None:
        try:
            v = float(value)
        except (TypeError, ValueError):
            problems.append(f"{name} must be a number (got {value!r})")
            return
        if not math.isfinite(v) or not ok(v):
            problems.append(f"{name} must be {rule} (got {value})")

    number("test_size", cfg.test_size, lambda v: 0 < v < 1, "greater than 0 and less than 1, e.g. 0.2")
    number("contamination", cfg.contamination, lambda v: 0 < v <= 0.5, "in (0, 0.5]")
    number("max_auto_features", cfg.max_auto_features, lambda v: v >= 0 and v == int(v), "a whole number >= 0")
    number("cv_folds", cfg.cv_folds, lambda v: v >= 2 and v == int(v), "a whole number >= 2")
    number("max_missing_pct", cfg.max_missing_pct, lambda v: 0 <= v <= 100, "between 0 and 100")
    number("seed", cfg.seed, lambda v: v == int(v), "a whole number")
    for name, value, allowed in (("task", cfg.task, {"auto", "classification", "regression", "none"}),
                                 ("feature_engine", cfg.feature_engine, {"native", "featuretools", "none"}),
                                 ("combine", cfg.combine, {"auto", "concat", "merge"}),
                                 ("merge_how", cfg.merge_how, {"left", "inner", "outer"}),
                                 ("date_order", cfg.date_order, {"auto", "dayfirst", "monthfirst"}),
                                 ("decimal", cfg.decimal, {"auto", "dot", "comma"})):
        if value not in allowed:
            problems.append(f"{name} must be one of {sorted(allowed)} (got {value!r})")
    if problems:
        raise ValueError("invalid settings:\n  - " + "\n  - ".join(problems))
    return cfg


# Generic helpers

def ask(prompt: str, default: str = "") -> str:
    if not _STATE["interactive"]:
        return default
    suffix = f" [{default}]" if default else ""
    try:
        value = input(f"{prompt}{suffix}: ").strip()
    except EOFError:
        return default
    return value if value else default


def confirm(prompt: str, default: bool = False) -> bool:
    return ask(f"{prompt} (y/n)", "y" if default else "n").lower() in {"y", "yes", "1", "true"}


def safe_name(value: Any) -> str:
    value = re.sub(r"[^A-Za-z0-9_]+", "_", str(value)).strip("_")
    return value[:100] or "feature"


def canon(name: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")


def neutralise_formulas(frame: pd.DataFrame) -> pd.DataFrame:

    def fix(v: Any) -> Any:
        return "'" + v if isinstance(v, str) and v[:1] in ("=", "+", "-", "@", "\t", "\r") else v

    out = frame.copy()
    for c in out.columns:
        if is_text(out[c]):
            out[c] = out[c].map(fix)
    out.columns = [fix(c) for c in out.columns]
    if out.index.dtype == object:
        out.index = out.index.map(fix)
    return out


def safe_to_csv(frame: pd.DataFrame, path: Path, *args: Any, **kwargs: Any) -> Path:

    path = Path(path)
    if _STATE.get("csv_safe") or path.parent.name == "tables":
        frame = neutralise_formulas(frame)
    try:
        frame.to_csv(path, *args, **kwargs)
        return path
    except PermissionError:
        alt = path.with_name(f"{path.stem}_{datetime.now():%Y%m%d_%H%M%S}{path.suffix}")
        frame.to_csv(alt, *args, **kwargs)
        logging.warning("Could not overwrite %s (locked). Saved to %s", path, alt)
        return alt


def json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return json_safe(obj.tolist())
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, pd.Series):
        return json_safe(obj.to_dict())
    if isinstance(obj, pd.DataFrame):
        return json_safe(obj.to_dict(orient="records"))
    try:
        if pd.isna(obj):
            return None
    except (TypeError, ValueError):
        pass
    return str(obj)


def save_json(data: Any, path: Path) -> None:
    Path(path).write_text(json.dumps(json_safe(data), indent=2, ensure_ascii=False), encoding="utf-8")


def is_text(s: pd.Series) -> bool:
    if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
        return False
    return (pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)
            or isinstance(s.dtype, pd.CategoricalDtype))


def text_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if is_text(df[c])]


def numeric_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]


def as_text(s: pd.Series) -> pd.Series:
    out = s.astype("string").astype(object)
    out[s.isna().to_numpy()] = np.nan
    return out


def elementwise(df: pd.DataFrame, fn: Callable) -> pd.DataFrame:
    return df.map(fn) if hasattr(df, "map") else df.applymap(fn)


def sample_rows(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    return df if len(df) <= n else df.sample(n, random_state=seed)


def fdr_bh(p_values: np.ndarray | list[float]) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    out = np.full_like(p, np.nan)
    ok = np.isfinite(p)
    if ok.sum() == 0:
        return out
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * len(pv) / (np.arange(len(pv)) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty_like(pv)
    adj[order] = np.clip(ranked, 0, 1)
    out[ok] = adj
    return out


def setup_logging(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    console, logfile = logging.StreamHandler(sys.stdout), logging.FileHandler(root / "analytics_pipeline.log", encoding="utf-8")
    console.setLevel(logging.INFO)
    logfile.setLevel(logging.DEBUG)
    logging.basicConfig(level=logging.DEBUG, format="%(asctime)s | %(levelname)s | %(message)s", force=True,
                        handlers=[console, logfile])
    for noisy in ("matplotlib", "PIL", "fontTools"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def run_stage(name: str, fn: Callable, *args: Any, default: Any = None, **kwargs: Any) -> Any:
    t0 = time.perf_counter()
    status = "ok"
    logging.info("=== %s ===", name)
    try:
        result = fn(*args, **kwargs)
    except KeyboardInterrupt:
        raise
    except Exception as exc:  # noqa: BLE001
        status = f"failed: {exc}"
        logging.exception("Stage '%s' failed", name)
        print(f"WARNING: stage '{name}' failed ({exc}); continuing with the remaining stages.")
        result = default
    STAGE_LOG.append({"stage": name, "seconds": round(time.perf_counter() - t0, 2), "status": status})
    return result


class Out:

    def __init__(self, root: Path):
        self.root = root
        self.tables, self.charts = root / "tables", root / "charts"
        self.models, self.data = root / "models", root / "data"
        for d in (self.root, self.tables, self.charts, self.models, self.data):
            d.mkdir(parents=True, exist_ok=True)


# Report builder (Markdown + self-contained HTML from one structure)
def _fmt(v: Any) -> str:
    if isinstance(v, (float, np.floating)):
        return "" if not np.isfinite(v) else f"{v:,.4g}"
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return f"{v:,}"
    return "" if v is None or (not isinstance(v, str) and pd.isna(v)) else str(v)


class Report:
    CSS = ("body{font-family:Segoe UI,Arial,sans-serif;max-width:1100px;margin:30px auto;padding:0 18px;"
           "color:#1f2933;line-height:1.5}h1{border-bottom:3px solid #2b6cb0;padding-bottom:6px}"
           "h2{margin-top:36px;color:#2b6cb0;border-bottom:1px solid #d9e2ec;padding-bottom:4px}"
           "table{border-collapse:collapse;margin:10px 0;font-size:13px}th,td{border:1px solid #d9e2ec;"
           "padding:4px 9px;text-align:right}th{background:#f0f4f8}td:first-child,th:first-child{text-align:left}"
           "img{max-width:100%;border:1px solid #e4e7eb;margin:8px 0}.cap{color:#627d98;font-size:12px;margin-top:-4px}"
           ".warn{background:#fff8e1;border-left:4px solid #f59e0b;padding:6px 12px;margin:8px 0}"
           "code,pre{background:#f0f4f8;padding:2px 5px;border-radius:3px}")

    def __init__(self, title: str):
        self.title = title
        self.sections: list[dict] = []

    def section(self, title: str) -> None:
        self.sections.append({"title": title, "blocks": []})

    def _add(self, **block: Any) -> None:
        if not self.sections:
            self.section("Overview")
        self.sections[-1]["blocks"].append(block)

    def text(self, s: str) -> None: self._add(kind="text", text=s)
    def warn(self, s: str) -> None: self._add(kind="warn", text=s)
    def bullets(self, items: list[str]) -> None: self._add(kind="bullets", items=[i for i in items if i])
    def image(self, path: Path | None, caption: str = "") -> None:
        if path and Path(path).exists():
            self._add(kind="image", path=Path(path), caption=caption)

    def table(self, df: pd.DataFrame | None, caption: str = "", max_rows: int = 25, index: bool = False) -> None:
        if df is None or df.empty:
            return
        d = df.head(max_rows).reset_index() if index else df.head(max_rows)
        self._add(kind="table", df=elementwise(d, _fmt), caption=caption, more=max(0, len(df) - max_rows))

    def to_markdown(self, path: Path, root: Path) -> None:
        L = [f"# {self.title}", ""]
        for sec in self.sections:
            L += [f"## {sec['title']}", ""]
            for b in sec["blocks"]:
                k = b["kind"]
                if k == "text": L += [b["text"], ""]
                elif k == "warn": L += [f"> **Warning:** {b['text']}", ""]
                elif k == "bullets": L += [f"- {i}" for i in b["items"]] + [""]
                elif k == "image":
                    L += [f"![{b['caption']}]({os.path.relpath(b['path'], root).replace(os.sep, '/')})", ""]
                elif k == "table":
                    d = b["df"]
                    if b["caption"]: L.append(f"**{b['caption']}**\n")
                    L.append("| " + " | ".join(map(str, d.columns)) + " |")
                    L.append("|" + "---|" * len(d.columns))
                    for row in d.itertuples(index=False):
                        L.append("| " + " | ".join(str(x).replace("|", "\\|") for x in row) + " |")
                    L.append("" if not b["more"] else f"\n_...{b['more']} more rows in the CSV tables._\n")
        Path(path).write_text("\n".join(L), encoding="utf-8")

    def to_html(self, path: Path) -> None:
        H = [f"<!doctype html><html><head><meta charset='utf-8'><title>{html.escape(self.title)}</title>"
             f"<style>{self.CSS}</style></head><body><h1>{html.escape(self.title)}</h1>"]
        for sec in self.sections:
            H.append(f"<h2>{html.escape(sec['title'])}</h2>")
            for b in sec["blocks"]:
                k = b["kind"]
                if k == "text": H.append(f"<p>{html.escape(b['text'])}</p>")
                elif k == "warn": H.append(f"<div class='warn'>{html.escape(b['text'])}</div>")
                elif k == "bullets": H.append("<ul>" + "".join(f"<li>{html.escape(i)}</li>" for i in b["items"]) + "</ul>")
                elif k == "image":
                    data = base64.b64encode(Path(b["path"]).read_bytes()).decode()
                    H.append(f"<img src='data:image/png;base64,{data}' alt=''><div class='cap'>{html.escape(b['caption'])}</div>")
                elif k == "table":
                    if b["caption"]: H.append(f"<b>{html.escape(b['caption'])}</b>")
                    H.append(b["df"].to_html(index=False, border=0, escape=True))
                    if b["more"]: H.append(f"<div class='cap'>... {b['more']} more rows in the CSV tables.</div>")
        H.append("</body></html>")
        Path(path).write_text("".join(H), encoding="utf-8")


# DATA LOADING
def effective_suffix(path: Path) -> str:
    suffixes = [s.lower() for s in path.suffixes]
    if len(suffixes) >= 2 and suffixes[-1] in COMPRESSION:
        return suffixes[-2]
    return suffixes[-1] if suffixes else ""


def is_supported(path: Path) -> bool:
    return effective_suffix(path) in SUPPORTED or path.suffix.lower() == ".zip"


_TEMP_DIRS: list[str] = []
_DISPLAY_NAMES: dict[Path, str] = {}


def _cleanup_temp() -> None:
    for d in _TEMP_DIRS:
        shutil.rmtree(d, ignore_errors=True)


atexit.register(_cleanup_temp)


def display_name(path: Path) -> str:
    """Name shown in logs and in the _source_file column ('archive.zip::inner.csv' for ZIP members)."""
    return _DISPLAY_NAMES.get(path, path.name)


def require_parquet_engine(action: str) -> str:
    for mod in ("pyarrow", "fastparquet"):
        try:
            __import__(mod)
            return mod
        except ImportError:
            continue
    raise ImportError(f"Parquet/Feather {action} needs the optional package 'pyarrow'  ->  pip install pyarrow")


def write_parquet(df: pd.DataFrame, path: Path) -> str:
    try:
        require_parquet_engine("output")
        df.to_parquet(path, index=False)
        return f"written: {path.name}"
    except ImportError as exc:
        msg = f"Parquet file NOT written ({exc}). The same data was saved as CSV instead."
    except Exception as exc:  # noqa: BLE001
        msg = f"Parquet file NOT written ({exc}). The same data was saved as CSV instead."
    logging.warning(msg)
    print("WARNING: " + msg)
    return "skipped: " + msg


def zip_supported_members(path: Path) -> list:
    import zipfile
    with zipfile.ZipFile(path) as z:
        return [i for i in z.infolist()
                if not i.is_dir() and "__MACOSX" not in i.filename and not Path(i.filename).name.startswith(".")
                and effective_suffix(Path(i.filename)) in SUPPORTED]


def extract_zip(path: Path, cfg: Config) -> list[Path]:
    """List the members of a ZIP, let the user (or --zip-member) choose, extract the chosen ones safely."""
    import zipfile
    try:
        members = zip_supported_members(path)
    except zipfile.BadZipFile:
        print(f"Not a valid ZIP archive: {path.name}")
        return []
    if not members:
        print(f"No supported data files inside {path.name} (supported: {', '.join(sorted(SUPPORTED))}).")
        return []
    if cfg.zip_member:
        pat = cfg.zip_member.lower()
        chosen = [m for m in members if fnmatch.fnmatch(Path(m.filename).name.lower(), pat) or pat in m.filename.lower()]
        if not chosen:
            print(f"No member of {path.name} matches --zip-member '{cfg.zip_member}'. Members: "
                  + ", ".join(m.filename for m in members))
            return []
    elif len(members) > 1 and _STATE["interactive"]:
        print(f"\nArchive {path.name} contains {len(members)} data files:")
        for i, m in enumerate(members, 1):
            print(f"  {i}. {m.filename} ({m.file_size:,} bytes)")
        choice = ask("Load which? all | numbers e.g. 1,3 | name filter", "all").strip().lower()
        if choice in {"", "all"}:
            chosen = members
        elif re.fullmatch(r"[\d,\s\-]+", choice):
            chosen = [members[i] for i in parse_selection(choice.replace(" ", ""), len(members))]
        else:
            chosen = [m for m in members if choice in m.filename.lower()]
    else:
        chosen = members
    if sum(m.file_size for m in chosen) > 5 * 1024 ** 3:
        print(f"Selected members of {path.name} exceed 5 GiB uncompressed; refusing to extract (use --zip-member).")
        return []
    tmp = Path(tempfile.mkdtemp(prefix="ada_zip_"))
    _TEMP_DIRS.append(str(tmp))
    extracted: list[Path] = []
    with zipfile.ZipFile(path) as z:
        for m in chosen:
            base = Path(m.filename).name
            target, n = tmp / f"{safe_name(path.stem)}__{base}", 1
            while target.exists():
                n += 1
                target = tmp / f"{safe_name(path.stem)}__{n}_{base}"
            try:
                with z.open(m) as fin, open(target, "wb") as fout:
                    shutil.copyfileobj(fin, fout)
            except RuntimeError:
                print(f"Cannot read '{m.filename}': the archive is password-protected.")
                continue
            resolved = target.resolve()
            _DISPLAY_NAMES[resolved] = f"{path.name}::{m.filename}"
            extracted.append(resolved)
    if extracted:
        print(f"Extracted {len(extracted)} file(s) from {path.name}: " + ", ".join(display_name(p) for p in extracted))
    return extracted


def expand_paths(items: list[str], cfg: Config) -> list[Path]:
    found: list[Path] = []
    for item in items:
        item = item.strip().strip('"').strip("'")
        if not item:
            continue
        matches = [Path(m) for m in glob.glob(os.path.expanduser(item))] if any(ch in item for ch in "*?[") \
            else [Path(item).expanduser()]
        ok = False
        for p in matches:
            if p.is_dir():
                for q in sorted(p.iterdir()):
                    if q.is_file() and q.suffix.lower() == ".zip":
                        found += extract_zip(q, cfg)
                    elif q.is_file() and is_supported(q):
                        found.append(q)
                ok = True
            elif p.is_file() and p.suffix.lower() == ".zip":
                found += extract_zip(p, cfg)
                ok = True
            elif p.is_file() and is_supported(p):
                found.append(p)
                ok = True
        if not ok:
            print(f"Not found or unsupported: {item}")
    return list(dict.fromkeys(p.resolve() for p in found))


def resolve_inputs(cfg: Config) -> list[Path]:
    if cfg.inputs:
        paths = expand_paths(cfg.inputs, cfg)
        if not paths:
            raise SystemExit("No supported input files were found.")
        return paths
    print("\n=== DATASET INPUT ===")
    print("Enter a file path, several paths separated by semicolons, a glob (data/*.csv) or a folder.")
    while True:
        raw = ask("Dataset path(s) or folder")
        if not raw:
            print("A dataset path is required.")
            if not _STATE["interactive"]:
                raise SystemExit("No input given.")
            continue
        found = expand_paths([p for p in raw.split(";")], cfg)
        if found:
            print("\nFiles selected:")
            for i, p in enumerate(found, 1):
                print(f"  {i}. {p}")
            return found
        print("No supported dataset files were found. Please try again.")


def read_sample(path: Path, size: int = 1 << 16) -> bytes:
    suffix = path.suffix.lower()
    import bz2, gzip, lzma, zipfile
    if suffix == ".gz": f = gzip.open(path, "rb")
    elif suffix == ".bz2": f = bz2.open(path, "rb")
    elif suffix == ".xz": f = lzma.open(path, "rb")
    elif suffix == ".zip":
        z = zipfile.ZipFile(path); f = z.open(z.namelist()[0])
    else: f = open(path, "rb")
    with f:
        return f.read(size)


def detect_encoding(raw: bytes, truncated: bool = False) -> str:
    import codecs
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return "utf-16"
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        for cut in ((0, 1, 2, 3) if truncated and enc == "utf-8-sig" else (0,)):
            try:
                (raw[:len(raw) - cut] if cut else raw).decode(enc)
                return enc
            except UnicodeDecodeError:
                continue
    return "latin-1"


def decode_bytes(blob: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16") if blob[:2] in (b"\xff\xfe", b"\xfe\xff") else ("utf-8-sig", "cp1252"):
        try:
            return blob.decode(enc)
        except UnicodeDecodeError:
            continue
    return blob.decode("latin-1")


def read_csv_robust(path: Path, sep: str, enc: str) -> tuple[pd.DataFrame, str]:
    last: Exception | None = None
    for e in [enc] + [x for x in ("utf-8-sig", "cp1252", "latin-1") if x != enc]:
        try:
            return pd.read_csv(path, sep=sep, encoding=e, low_memory=False, on_bad_lines="warn"), e
        except UnicodeDecodeError as exc:
            last = exc
    raise last  # pragma: no cover


def detect_delimiter(text: str) -> str:
    lines = [ln for ln in text.splitlines()[:60] if ln.strip()]
    best, best_score = ",", (-1.0, -1)
    for sep in (",", ";", "\t", "|"):
        counts = [ln.count(sep) for ln in lines]
        if not counts:
            continue
        mode, freq = Counter(counts).most_common(1)[0]
        if mode == 0:
            continue
        score = (freq / len(counts), mode)
        if score > best_score:
            best, best_score = sep, score
    return best


def unique_names(names: list[str]) -> list[str]:
    taken, out = set(names), []
    used: set[str] = set()
    for n in names:
        if n not in used:
            used.add(n)
            out.append(n)
            continue
        i = 2
        while f"{n}_{i}" in taken or f"{n}_{i}" in used:
            i += 1
        used.add(f"{n}_{i}")
        out.append(f"{n}_{i}")
    return out


def tidy_frame(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    names = []
    for i, c in enumerate(frame.columns):
        c = str(c).strip()
        names.append(c if c else f"column_{i + 1}")
    seen: dict[str, int] = {}
    final = []
    for c in names:
        seen[c] = seen.get(c, 0) + 1
        final.append(c if seen[c] == 1 else f"{c}_{seen[c]}")
    frame.columns = final
    drop = []
    for c in frame.columns:
        if c.startswith("Unnamed:"):
            s = frame[c]
            if s.isna().all():
                drop.append(c)
            elif pd.api.types.is_numeric_dtype(s) and len(s) > 1:
                arr = s.to_numpy(dtype=float)
                if np.isfinite(arr).all() and (np.array_equal(arr, np.arange(len(arr))) or
                                               np.array_equal(arr, np.arange(1, len(arr) + 1))):
                    drop.append(c)
    frame = frame.drop(columns=drop).dropna(how="all").reset_index(drop=True)
    for c in frame.columns:
        s = frame[c]
        if isinstance(s.dtype, pd.CategoricalDtype):
            frame[c] = s.astype(object)
        elif s.dtype == object:
            first = s.dropna().head(1)
            if len(first) and isinstance(first.iloc[0], (list, dict, set, tuple)):
                frame[c] = s.map(lambda v: json.dumps(v, default=str) if isinstance(v, (list, dict, set, tuple)) else v)
    return frame


def read_one_file(path: Path, cfg: Config) -> pd.DataFrame:
    ext = effective_suffix(path)
    if ext in {".csv", ".tsv", ".txt"}:
        raw = read_sample(path)
        enc = detect_encoding(raw, truncated=len(raw) >= (1 << 16))
        sep = "\t" if ext == ".tsv" else detect_delimiter(raw.decode(enc, errors="replace"))
        frame, enc = read_csv_robust(path, sep, enc)
        frame.attrs["delimiter"] = sep
        print(f"  {path.name}: encoding={enc}, delimiter={sep!r}, columns={frame.shape[1]}")
        return frame
    if ext in {".xlsx", ".xls", ".xlsm"}:
        book = pd.ExcelFile(path)
        names = book.sheet_names
        choice = cfg.sheet or names[0]
        if len(names) > 1 and not cfg.sheet:
            print(f"\nExcel file {path.name}. Sheets: {', '.join(names)}")
            choice = ask("Sheet name(s), comma-separated, or 'all'", names[0])
        wanted = names if choice.strip().lower() == "all" else [s.strip() for s in choice.split(",")]
        for s in wanted:
            if s not in names:
                raise ValueError(f"Sheet '{s}' does not exist in {path.name}.")
        frames = [book.parse(s).assign(_sheet=s) if len(wanted) > 1 else book.parse(s) for s in wanted]
        return pd.concat(frames, ignore_index=True, sort=False)
    if ext in {".json", ".jsonl", ".ndjson"}:
        if ext in {".jsonl", ".ndjson"}:
            return pd.json_normalize(pd.read_json(path, lines=True).to_dict("records"))
        try:
            payload = json.loads(decode_bytes(read_sample(path, 1 << 30)))
        except ValueError:
            return pd.read_json(path, lines=True)
        if isinstance(payload, dict):
            lists = [v for v in payload.values() if isinstance(v, list) and v and isinstance(v[0], dict)]
            payload = lists[0] if lists else [payload]
        return pd.json_normalize(payload)
    if ext == ".parquet":
        require_parquet_engine("reading")
        return pd.read_parquet(path)
    if ext == ".feather":
        require_parquet_engine("reading")
        return pd.read_feather(path)
    if ext in {".db", ".sqlite", ".sqlite3"}:
        with sqlite3.connect(path) as conn:
            tables = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type IN ('table','view') ORDER BY name",
                                       conn)["name"].tolist()
            if not tables:
                raise ValueError(f"No tables found in database {path.name}.")
            choice = cfg.sqlite_table or tables[0]
            if not cfg.sqlite_table and len(tables) > 1:
                print(f"\nDatabase {path.name}. Tables: {', '.join(tables)}")
                choice = ask("Table name (or a full SELECT query)", tables[0])
            if choice.strip().lower().startswith("select"):
                return pd.read_sql_query(choice, conn)
            if choice not in tables:
                raise ValueError(f"Table '{choice}' does not exist in {path.name}.")
            quoted = choice.replace('"', '""')  # identifier was validated against sqlite_master; quotes escaped anyway
            return pd.read_sql_query(f'SELECT * FROM "{quoted}"', conn)  # nosec B608  # noqa: S608
    raise ValueError(f"Unsupported file format: {path.suffix}")


def apply_column_operations(frame: pd.DataFrame, filename: str) -> pd.DataFrame:
    result = frame.copy()
    print(f"\n=== PREPARE COLUMNS: {filename} ===")
    for col in result.columns:
        print(f"  - {col} ({result[col].dtype})")
    if not confirm("Apply column changes to this file?", False):
        return result
    print("\nOperations (blank line finishes): rename old = new | drop col | strip col | lower col | upper col |")
    print("  numeric col | datetime col | dropna col | fillna col = value")
    while True:
        command = input("Column operation: ").strip() if _STATE["interactive"] else ""
        if not command or command.lower() == "skip":
            break
        try:
            action, _, arg = command.partition(" ")
            action, arg = action.lower(), arg.strip()
            if action == "rename":
                old, sep, new = (x.strip() for x in arg.partition("="))
                if not sep or old not in result.columns or not new:
                    raise ValueError("Use: rename existing_column = new_column")
                if new in result.columns and new != old:
                    raise ValueError(f"Column '{new}' already exists.")
                result = result.rename(columns={old: new})
            elif action == "fillna":
                col, sep, value = (x.strip() for x in arg.partition("="))
                if not sep or col not in result.columns:
                    raise ValueError("Use: fillna existing_column = replacement_value")
                result[col] = result[col].fillna(float(value) if pd.api.types.is_numeric_dtype(result[col]) else value)
            elif action in {"drop", "strip", "lower", "upper", "numeric", "datetime", "dropna"}:
                if arg not in result.columns:
                    raise ValueError(f"Column '{arg}' was not found.")
                if action == "drop": result = result.drop(columns=[arg])
                elif action == "dropna": result = result.dropna(subset=[arg]).reset_index(drop=True)  # fixed: was a crash
                elif action == "strip": result[arg] = result[arg].astype("string").str.strip()
                elif action == "lower": result[arg] = result[arg].astype("string").str.lower()
                elif action == "upper": result[arg] = result[arg].astype("string").str.upper()
                elif action == "numeric": result[arg] = pd.to_numeric(result[arg], errors="coerce")
                elif action == "datetime": result[arg] = pd.to_datetime(result[arg], errors="coerce")
            else:
                raise ValueError("Unknown operation.")
            print(f"OK: {command}")
        except Exception as exc:  # noqa: BLE001
            print(f"Operation not applied: {exc}")
    return result


def harmonize_names(frames: list[tuple[str, pd.DataFrame]]) -> list[tuple[str, pd.DataFrame]]:
    ref: dict[str, str] = {}
    out = []
    for name, f in frames:
        keys = [canon(c) for c in f.columns]
        if len(set(keys)) != len(keys):
            out.append((name, f)); continue
        mapping = {}
        for c, k in zip(f.columns, keys):
            first = ref.setdefault(k, c)
            if first != c and first not in f.columns:
                mapping[c] = first
        if mapping:
            print(f"  Harmonised column names in {name}: " + ", ".join(f"{a}->{b}" for a, b in mapping.items()))
        out.append((name, f.rename(columns=mapping)))
    return out


def suggest_merge_key(frames: list[tuple[str, pd.DataFrame]]) -> str | None:
    common = set.intersection(*[set(f.columns) for _, f in frames])
    best, best_score = None, 0.0
    for c in common:
        uniq = min(f[c].nunique(dropna=True) / max(f[c].notna().sum(), 1) for _, f in frames)
        score = uniq + (0.25 if ID_NAME_PATTERN.search(c) else 0)
        if uniq >= 0.9 and score > best_score:
            best, best_score = c, score
    return best


def _match_col(frame: pd.DataFrame, key: str | None) -> str | None:
    if not key:
        return None
    if key in frame.columns:
        return key
    return {canon(c): c for c in frame.columns}.get(canon(key))


def parse_merge_keys(spec: str | None) -> tuple[dict[str, str], list[str]]:
    by_name: dict[str, str] = {}
    positional: list[str] = []
    for part in (spec or "").split(","):
        part = part.strip()
        if "=" in part:
            f, k = part.split("=", 1)
            by_name[f.strip().lower()] = k.strip()
        elif part:
            positional.append(part)
    return by_name, positional


def key_for(i: int, name: str, by_name: dict[str, str], positional: list[str]) -> str | None:
    for n in (name.lower(), Path(name.split("::")[-1]).name.lower()):
        if n in by_name:
            return by_name[n]
    if len(positional) == 1:
        return positional[0]
    return positional[i] if i < len(positional) else None


def combine_frames(frames: list[tuple[str, pd.DataFrame]], cfg: Config) -> tuple[pd.DataFrame, dict]:
    info: dict[str, Any] = {"method": "single_file"}
    if len(frames) == 1:
        res = frames[0][1].copy()
        res["_source_file"] = frames[0][0]
        return res, info
    print("\nMultiple files selected - checking schemas.")
    frames = harmonize_names(frames)
    if _STATE["interactive"]:
        frames = [(n, apply_column_operations(f, n)) for n, f in frames]
    sets = [set(f.columns) for _, f in frames]
    jaccard = len(set.intersection(*sets)) / max(len(set.union(*sets)), 1)
    info["column_overlap"] = round(jaccard, 3)
    suggestion = suggest_merge_key(frames)
    mode = cfg.combine
    if mode == "auto":
        if jaccard >= 0.6:
            if _STATE["interactive"]:
                print(f"Column overlap across files: {jaccard:.0%}.\n1. Concatenate rows (union of columns)\n2. Merge columns on a key")
                mode = "merge" if ask("Choose combination method (1/2)", "1") == "2" else "concat"
            else:
                mode = "concat"
                note = (f"Headless auto mode: {jaccard:.0%} column overlap, so rows are CONCATENATED. To merge on a key instead "
                        f"pass --combine merge --merge-key <column>" + (f" (suggested key: {suggestion})" if suggestion else ""))
                print("WARNING: " + note)
                logging.warning(note)
                info["combine_note"] = note
        else:
            mode = "merge"
    info["requested"] = cfg.combine
    if mode == "concat":
        if jaccard < 0.3:
            print(f"WARNING: the files share only {jaccard:.0%} of their columns; the stacked table will be sparse.")
        info["method"] = "concat_rows"
        return pd.concat([f.assign(_source_file=n) for n, f in frames], ignore_index=True, sort=False), info

    by_name, positional = parse_merge_keys(cfg.merge_key)
    name0, first = frames[0]
    if _STATE["interactive"]:
        print(f"\nMerge-key candidates in {name0}:")
        for col in first.columns:
            print(f"  - {col} ({first[col].dtype}, unique={first[col].nunique(dropna=True):,})")
        if suggestion:
            print(f"Suggested key (unique in every file): {suggestion}")
    left_key = _match_col(first, ask("Key column in the first file", key_for(0, name0, by_name, positional) or suggestion or ""))
    if left_key is None:
        raise ValueError(f"No usable merge key for {name0}. Pass --merge-key <column>"
                         + (f" (suggested: {suggestion})" if suggestion else "") + ".")
    how = ask("Merge type: left / inner / outer", cfg.merge_how).lower()
    how = how if how in {"left", "inner", "outer"} else "outer"
    result = first.copy()
    result["_source_file"] = name0
    info.update(method=f"merge_{how}", key=left_key, merges=[])
    for i, (name, frame) in enumerate(frames[1:], start=1):
        default_right = key_for(i, name, by_name, positional) or _match_col(frame, left_key) or ""
        right_key = _match_col(frame, ask(f"Corresponding key in {name}", default_right))
        if right_key is None:
            raise ValueError(f"Merge key not found in {name}. Pass --merge-key with one entry per file (e.g. 'a.csv=id,b.csv=cust_id').")
        frame = frame.copy()
        if result[left_key].dtype != frame[right_key].dtype:
            print(f"Key types differ ({result[left_key].dtype} vs {frame[right_key].dtype}); normalising.")
            if ask("Normalise keys as text or numbers? (text/numbers)", "text").lower().startswith("num"):
                result[left_key] = pd.to_numeric(result[left_key], errors="coerce")
                frame[right_key] = pd.to_numeric(frame[right_key], errors="coerce")
            else:
                result[left_key] = result[left_key].astype("string").str.strip()
                frame[right_key] = frame[right_key].astype("string").str.strip()
        lu, ru = result[left_key].is_unique, frame[right_key].is_unique
        rel = {(True, True): "one_to_one", (True, False): "one_to_many",
               (False, True): "many_to_one", (False, False): "many_to_many"}[(lu, ru)]
        if rel == "many_to_many" and not (_STATE["interactive"] and confirm(
                "Both files repeat their merge key; rows may multiply. Continue?", False)):
            raise ValueError(f"Merge cancelled for {name}: many-to-many key relationship (rows would multiply).")
        stem = safe_name(Path(name.split("::")[-1]).stem)
        overlap = (set(result.columns) & set(frame.columns)) - {left_key, right_key, "_source_file"}
        frame = frame.rename(columns={c: f"{c}__{stem}" for c in overlap})
        if right_key != left_key:
            frame = frame.rename(columns={right_key: left_key})
        merged = result.merge(frame, on=left_key, how=how, validate=rel, indicator="_merge_ind")
        counts = merged["_merge_ind"].astype(str).value_counts().to_dict()
        merged = merged.drop(columns="_merge_ind")
        merged["_source_file"] = merged["_source_file"].fillna(name)
        info["merges"].append({"file": name, "relationship": rel, "match_counts": counts, "rows_after": len(merged)})
        print(f"Merged {name}: {rel}, match counts {counts}, shape {merged.shape}")
        result = merged
    return result.reset_index(drop=True), info


def load_datasets(paths: list[Path], cfg: Config) -> tuple[pd.DataFrame, dict]:
    frames: list[tuple[str, pd.DataFrame]] = []
    for path in paths:
        shown = display_name(path)
        try:
            raw_frame = read_one_file(path, cfg)
            delim = raw_frame.attrs.get("delimiter")
            frame = tidy_frame(raw_frame)
            frame.attrs["delimiter"] = delim
        except Exception as exc:  # noqa: BLE001
            logging.error("Could not read %s: %s", shown, exc)
            print(f"WARNING: skipping {shown}: {exc}")
            continue
        if frame.empty:
            logging.warning("Skipping empty dataset: %s", shown)
            continue
        print(f"Loaded {shown}: {frame.shape[0]:,} rows x {frame.shape[1]} columns")
        frames.append((shown, frame))
    if not frames:
        raise ValueError("No readable, non-empty datasets were found.")
    data, info = combine_frames(frames, cfg)
    info["files"] = [{"file": n, "rows": len(f), "columns": f.shape[1]} for n, f in frames]
    if cfg.normalize_names:
        old = list(data.columns)
        new = unique_names([c if c in META_COLS else (canon(c) or c) for c in old])
        data.columns = new
        info["renamed_columns"] = {a: b for a, b in zip(old, new) if a != b}
    out = data.reset_index(drop=True)
    if out.columns.duplicated().any():
        out.columns = unique_names(list(out.columns))
    out.attrs["decimal_hint"] = "comma" if frames and all(f.attrs.get("delimiter") == ";" for _, f in frames) else None
    return out, info


def resolve_column(df: pd.DataFrame, name: str | None, what: str = "column") -> str | None:
    if name is None or str(name).strip().lower() in {"", "none", "skip", "no", "-"}:
        return None
    n = str(name).strip()
    if n in df.columns:
        return n
    for fn in (str.lower, lambda x: safe_name(x).lower(), canon):
        mapping = {fn(c): c for c in df.columns}
        if fn(n) in mapping:
            return mapping[fn(n)]
    close = difflib.get_close_matches(n, list(df.columns), n=1, cutoff=0.7)
    if _STATE["interactive"]:
        if close and confirm(f"{what} '{n}' not found. Use '{close[0]}'?", True):
            return close[0]
        print(f"{what} '{n}' was not found; skipping.")
        return None
    raise ValueError(f"{what} '{n}' not found." + (f" Did you mean '{close[0]}'?" if close else ""))


def suggest_target(df: pd.DataFrame) -> str | None:
    hints = ("target", "label", "class", "outcome", "churn", "default", "survived", "price", "status", "response")
    for c in df.columns:
        if canon(c) in hints or canon(c).endswith(("_target", "_label")):
            return c
    return None


def choose_column(df: pd.DataFrame, prompt: str, default: str = "", what: str = "Column", show: bool = True) -> str | None:
    if show and _STATE["interactive"]:
        print("\nAvailable columns:")
        for col in df.columns:
            print(f"  - {col} ({df[col].dtype}, {df[col].nunique(dropna=True):,} unique)")
    return resolve_column(df, ask(prompt, default), what)


# CLEANING  (every action is logged so nothing happens silently)
_US_CERTAIN = (r"^-?\d{1,3}(,\d{3})+\.\d+$", r"^-?\d{1,3}(,\d{3}){2,}$", r"^-?\d*\.\d{1,2}$", r"^-?\d*\.\d{4,}$")
_EU_CERTAIN = (r"^-?\d{1,3}(\.\d{3})+,\d+$", r"^-?\d{1,3}(\.\d{3}){2,}$", r"^-?\d+,\d{1,2}$", r"^-?\d+,\d{4,}$")
_AMBIGUOUS_NUM = r"^-?\d{1,3}[.,]\d{3}$"  # 1,234 / 0.125 : thousands separator or decimals? the text alone cannot say


def _count_matches(x: pd.Series, patterns: tuple[str, ...] | list[str]) -> int:
    hit = np.zeros(len(x), dtype=bool)
    for pat in patterns:
        hit |= x.str.match(pat).fillna(False).to_numpy(dtype=bool)
    return int(hit.sum())


def numeric_style(x: pd.Series, decimal: str = "auto", hint: str | None = None) -> tuple[str, str]:
    if decimal == "dot":
        return "us", ""
    if decimal == "comma":
        return "eu", ""
    us, eu = _count_matches(x, _US_CERTAIN), _count_matches(x, _EU_CERTAIN)
    if eu and not us:
        return "eu", "decimal comma / dot thousands (inferred from the values)"
    if us and not eu:
        return "us", ""
    if us and eu:
        style = "eu" if eu > us else "us"
        return style, f"MIXED number formats (US-style and European-style values in one column); used {style.upper()}-style - check this column"
    if _count_matches(x, [_AMBIGUOUS_NUM]):
        style = "eu" if hint == "comma" else "us"
        why = "the file uses ';' delimiters" if hint == "comma" else "default"
        return style, (f"AMBIGUOUS decimal/thousands separator (values like 1,234 or 0.125); assumed "
                       f"{'decimal comma' if style == 'eu' else 'dot decimal / comma thousands'} ({why}); pass --decimal comma|dot to override")
    return "us", ""


def parse_numeric(t: pd.Series, decimal: str = "auto", hint: str | None = None, return_info: bool = False):
    x = t.astype("string")
    neg = x.str.match(r"^\(.+\)$").fillna(False).to_numpy(dtype=bool)
    x = x.str.replace(r"^\((.+)\)$", r"\1", regex=True)
    # NB: literal characters (no \u escapes / scoped flags) so the pattern also works on Arrow-backed strings (RE2)
    x = x.str.replace("[\\s\u00a0'’$€£¥₹%]", "", regex=True).str.replace("(?i)usd|eur|gbp", "", regex=True)
    style, note = numeric_style(x, decimal, hint)
    x = x.str.replace(".", "", regex=False).str.replace(",", ".", regex=False) if style == "eu" \
        else x.str.replace(",", "", regex=False)
    num = pd.to_numeric(x, errors="coerce").astype("float64")
    num = num.where(~neg, -num)
    return (num, note) if return_info else num


def _to_datetime(t: pd.Series, dayfirst: bool) -> pd.Series:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            parsed = pd.to_datetime(t, errors="coerce", dayfirst=dayfirst, format="mixed", utc=True)
        except (TypeError, ValueError):
            parsed = pd.to_datetime(t, errors="coerce", dayfirst=dayfirst, utc=True)
    return parsed.dt.tz_convert(None)


_NUMERIC_DATE = re.compile(r"^\s*(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})")


def infer_dayfirst(values: pd.Series, date_order: str = "auto") -> tuple[bool, str]:
    if date_order == "dayfirst":
        return True, "forced"
    if date_order == "monthfirst":
        return False, "forced"
    day_ev = month_ev = matched = 0
    for v in values.astype(str).head(20000):
        m = _NUMERIC_DATE.match(v)
        if not m:
            continue
        matched += 1
        a, b = int(m.group(1)), int(m.group(2))
        day_ev += a > 12
        month_ev += b > 12
    if not matched:
        return False, "unambiguous"
    if day_ev and not month_ev:
        return True, "evidence"
    if month_ev and not day_ev:
        return False, "evidence"
    if day_ev and month_ev:
        return day_ev > month_ev, "mixed"
    return False, "ambiguous"


def try_datetime(t: pd.Series, date_order: str = "auto", return_info: bool = False):
    none = (None, "") if return_info else None
    sample = t.dropna().astype(str).head(400)
    if sample.empty or sample.map(lambda v: bool(DATE_PATTERN.search(v))).mean() < 0.8:
        return none
    dayfirst, basis = infer_dayfirst(t.dropna(), date_order)
    parsed = _to_datetime(t, dayfirst)
    if parsed.notna().sum() / max(t.notna().sum(), 1) < 0.9:
        return none
    order = "day-first" if dayfirst else "month-first"
    note = {"forced": f"{order} (forced by --date-order)", "evidence": f"{order} (inferred from values > 12)",
            "mixed": f"MIXED day/month evidence (inconsistent formats); used {order} - check this column",
            "ambiguous": "AMBIGUOUS day/month order (every value <= 12): assumed month-first; pass --date-order dayfirst if that is wrong",
            "unambiguous": "format detected from content"}[basis]
    return (parsed, note) if return_info else parsed


def unify_variants(s: pd.Series) -> tuple[pd.Series, int]:
    t = s.dropna().astype(str)
    if t.nunique() < 2 or t.nunique() > 300 or t.str.len().mean() > 40:
        return s, 0
    key = t.str.lower().str.replace(r"[\s_\-\.]+", " ", regex=True).str.strip()
    freq = pd.DataFrame({"orig": t, "key": key}).value_counts().reset_index(name="n")
    chosen = freq.sort_values("n", ascending=False).drop_duplicates("key").set_index("key")["orig"]
    mapping = {o: chosen[k] for o, k in zip(freq["orig"], freq["key"]) if o != chosen[k]}
    if not mapping:
        return s, 0
    return s.map(lambda v: mapping.get(v, v) if isinstance(v, str) else v), len(mapping)


def clean_dataset(df: pd.DataFrame, protect: set[str] | None = None, date_order: str = "auto",
                  decimal: str = "auto") -> tuple[pd.DataFrame, list[dict]]:
    protect = protect or set()
    data = df.copy()
    log: list[dict] = []

    def note(step: str, column: str = "*", detail: str = "", count: int = 0) -> None:
        log.append({"step": step, "column": column, "detail": detail, "count": int(count)})

    for col in list(data.columns):
        if col in META_COLS:
            continue
        s = data[col]
        if pd.api.types.is_bool_dtype(s):
            if col not in protect:
                data[col] = s.astype("float64")
                note("bool_to_numeric", col, "boolean -> 0/1")
            continue
        if not is_text(s):
            if pd.api.types.is_numeric_dtype(s):
                n_inf = int(np.isinf(s.to_numpy(dtype=float, na_value=np.nan)).sum()) if len(s) else 0
                if n_inf:
                    data[col] = s.replace([np.inf, -np.inf], np.nan)
                    note("infinite_to_missing", col, "+-inf -> NaN", n_inf)
            continue
        t = s.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
        is_tok = t.str.lower().isin(MISSING_TOKENS).fillna(False).to_numpy(dtype=bool) & t.notna().to_numpy()
        if is_tok.any():
            t = t.mask(is_tok)
            note("missing_tokens", col, "'', NA, N/A, null, ?, -, ... -> missing", is_tok.sum())
        nn = int(t.notna().sum())
        if nn == 0:
            data[col] = np.nan
            continue
        vals = set(t.dropna().str.lower().unique())
        if col not in protect and vals and vals <= (TRUE_TOKENS | FALSE_TOKENS):
            data[col] = t.str.lower().map({**{k: 1.0 for k in TRUE_TOKENS}, **{k: 0.0 for k in FALSE_TOKENS}}).astype("float64")
            note("text_to_boolean", col, f"{sorted(vals)} -> 0/1")
            continue
        lead_zero = t.str.match(r"^0\d+$").fillna(False).mean()
        if lead_zero < 0.01:
            num, dec_note = parse_numeric(t, decimal, df.attrs.get("decimal_hint"), return_info=True)
            ok = num.notna().sum() / nn
            if ok >= 0.9:
                failed = int(nn - num.notna().sum())
                if dec_note:
                    note("numeric_format", col, dec_note)
                    if dec_note.startswith(("AMBIGUOUS", "MIXED")):
                        print(f"WARNING: column '{col}': {dec_note}")
                data[col] = num
                note("text_to_numeric", col, "parsed messy numbers" + (f"; {failed} unparseable -> missing" if failed else ""), failed)
                continue
        if col not in protect:
            parsed, date_note = try_datetime(t, date_order, return_info=True)
            if parsed is not None:
                data[col] = parsed
                note("text_to_datetime", col, date_note)
                if date_note.startswith(("AMBIGUOUS", "MIXED")):
                    print(f"WARNING: column '{col}': {date_note}")
                continue
        t_obj = as_text(t)
        fixed, n_map = unify_variants(t_obj)
        if n_map:
            note("unified_category_variants", col, f"{n_map} spelling/case variants merged", n_map)
        data[col] = fixed
    before = len(data)
    subset = [c for c in data.columns if c not in META_COLS]
    try:
        data = data.drop_duplicates(subset=subset).reset_index(drop=True)
    except TypeError:
        pass
    if before - len(data):
        note("duplicate_rows_removed", "*", "exact duplicate records", before - len(data))
    empty = [c for c in data.columns if c not in META_COLS and c not in protect and data[c].isna().all()]  # never drop the target / id
    if empty:
        data = data.drop(columns=empty)
        note("empty_columns_removed", ",".join(empty), "all values missing", len(empty))
    return data, log


# COLUMN ROLES, PROFILING, MISSINGNESS
def classify_columns(df: pd.DataFrame, target: str | None = None, id_col: str | None = None,
                     group_col: str | None = None) -> dict[str, str]:
    roles: dict[str, str] = {}
    n = len(df)
    for c in df.columns:
        s = df[c]
        nn, nu = int(s.notna().sum()), int(s.nunique(dropna=True))
        if c in META_COLS: roles[c] = "meta"
        elif c == target: roles[c] = "target"
        elif c == id_col: roles[c] = "id"
        elif c == group_col: roles[c] = "group"
        elif nn == 0 or nu <= 1: roles[c] = "constant"
        elif pd.api.types.is_datetime64_any_dtype(s): roles[c] = "datetime"
        elif pd.api.types.is_bool_dtype(s): roles[c] = "numeric"
        elif pd.api.types.is_numeric_dtype(s):
            arr = s.dropna()
            integer = bool((arr % 1 == 0).all())
            looks_id = integer and n >= 50 and nu / nn >= 0.98 and (
                bool(ID_NAME_PATTERN.search(c)) or arr.is_monotonic_increasing or arr.is_monotonic_decreasing)
            roles[c] = "id_like" if looks_id else "numeric"
        else:
            t = s.dropna().astype(str).head(3000)
            avg_len = float(t.str.len().mean())
            avg_words = float(t.str.split().str.len().mean())
            ratio = nu / max(nn, 1)
            if avg_words >= 4 and avg_len >= 30 and ratio > 0.3: roles[c] = "text"
            elif n >= 50 and ratio > 0.9: roles[c] = "id_like"
            elif nu <= 12: roles[c] = "cat_low"
            elif nu > 100 and ratio > 0.5: roles[c] = "id_like"
            else: roles[c] = "cat_high"
    return roles


def cols_with_role(roles: dict[str, str], *wanted: str) -> list[str]:
    return [c for c, r in roles.items() if r in wanted]


def profile_dataset(df: pd.DataFrame, roles: dict[str, str]) -> tuple[pd.DataFrame, dict]:
    rows = {}
    n = max(len(df), 1)
    for c in df.columns:
        s = df[c]
        nn = int(s.notna().sum())
        rec: dict[str, Any] = {"role": roles.get(c, ""), "dtype": str(s.dtype), "non_null": nn,
                               "missing_pct": round(100 * (1 - nn / n), 2), "unique": int(s.nunique(dropna=True))}
        rec["unique_pct"] = round(100 * rec["unique"] / max(nn, 1), 2)
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and nn:
            rec.update(min=s.min(), mean=s.mean(), max=s.max())
        elif nn:
            vc = s.astype(str).value_counts()
            rec.update(top_value=vc.index[0], top_share_pct=round(100 * vc.iloc[0] / nn, 2))
        rows[c] = rec
    profile = pd.DataFrame(rows).T
    miss_cells = int(df.isna().sum().sum())
    try:
        dup = int(df.drop(columns=[c for c in df.columns if c in META_COLS]).duplicated().sum())
    except TypeError:
        dup = 0
    n_cols = max(df.shape[1], 1)
    const = [c for c, r in roles.items() if r == "constant"]
    high_miss = [c for c in df.columns if df[c].isna().mean() * 100 > 60]
    miss_pct = 100 * miss_cells / max(df.size, 1)
    score = 100 - min(30, miss_pct) - min(15, 100 * dup / n * 3) - min(15, 100 * len(const) / n_cols) \
        - min(10, 50 * len(high_miss) / n_cols)
    quality = {
        "rows": len(df), "columns": df.shape[1], "duplicate_rows": dup, "missing_cells": miss_cells,
        "missing_percent_of_cells": round(miss_pct, 2), "constant_columns": const,
        "high_missing_columns_gt60pct": high_miss, "id_like_columns": cols_with_role(roles, "id_like"),
        "text_columns": cols_with_role(roles, "text"), "datetime_columns": cols_with_role(roles, "datetime"),
        "numeric_columns": cols_with_role(roles, "numeric"),
        "categorical_columns": cols_with_role(roles, "cat_low", "cat_high"),
        "memory_mb": round(float(df.memory_usage(deep=True).sum()) / 1e6, 2),
        "data_quality_score_0_100": round(max(0.0, score), 1),
    }
    return profile, quality


def cramers_v(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    ct = pd.crosstab(x, y)
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return np.nan, np.nan
    chi2, p, _, _ = stats.chi2_contingency(ct, correction=False)
    n = ct.values.sum()
    r, k = ct.shape
    phi2c = max(0.0, chi2 / n - ((k - 1) * (r - 1)) / max(n - 1, 1))
    rc, kc = r - (r - 1) ** 2 / max(n - 1, 1), k - (k - 1) ** 2 / max(n - 1, 1)
    denom = min(kc - 1, rc - 1)
    return (float(np.sqrt(phi2c / denom)) if denom > 0 else np.nan), float(p)


def _collapse(s: pd.Series, max_levels: int = 30) -> pd.Series:
    top = s.value_counts().head(max_levels).index
    return s.where(s.isin(top), "__other__")


def association(x: pd.Series, y: pd.Series, x_numeric: bool, y_numeric: bool) -> dict:
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    res = {"n": len(d), "test": None, "statistic": np.nan, "p_value": np.nan, "effect_size": np.nan}
    if len(d) < 8:
        return res
    if x_numeric and y_numeric:
        if d.x.nunique() < 2 or d.y.nunique() < 2:
            return res
        rho, p = stats.spearmanr(d.x, d.y)
        res.update(test="spearman", statistic=rho, p_value=p, effect_size=abs(rho))
    elif x_numeric != y_numeric:
        num, cat = (d.x, d.y.astype(str)) if x_numeric else (d.y, d.x.astype(str))
        cat = _collapse(cat)
        groups = [g.to_numpy(dtype=float) for _, g in num.groupby(cat) if len(g) >= 3]
        if len(groups) < 2 or all(np.ptp(g) == 0 for g in groups):
            return res
        if len(groups) == 2:
            u, p = stats.mannwhitneyu(groups[0], groups[1])
            res.update(test="mann_whitney_u", statistic=u, p_value=p,
                       effect_size=abs(2 * u / (len(groups[0]) * len(groups[1])) - 1))
        else:
            h, p = stats.kruskal(*groups)
            k = len(groups)
            res.update(test="kruskal_wallis", statistic=h, p_value=p, effect_size=max(0.0, (h - k + 1) / max(len(d) - k, 1)))
    else:
        v, p = cramers_v(_collapse(d.x.astype(str)), _collapse(d.y.astype(str)))
        res.update(test="chi2_cramers_v", statistic=v, p_value=p, effect_size=v)
    return res


def missingness_analysis(df: pd.DataFrame, roles: dict, target: str | None, task: str) -> tuple[dict, pd.DataFrame]:
    cols = [c for c in df.columns if c not in META_COLS and df[c].isna().any()]
    res: dict[str, Any] = {"columns_with_missing": len(cols)}
    if not cols:
        return res, pd.DataFrame()
    miss = df[cols].isna()
    res["rows_with_any_missing_pct"] = round(float(miss.any(axis=1).mean() * 100), 2)
    res["rows_over_50pct_missing"] = int((df.drop(columns=[c for c in df.columns if c in META_COLS]).isna().mean(axis=1) > .5).sum())
    pairs = []
    if len(cols) >= 2:
        corr = miss.astype(float).corr()
        for a, b in combinations(cols, 2):
            if abs(corr.loc[a, b]) >= 0.5:
                pairs.append({"column_a": a, "column_b": b, "missing_together_corr": round(float(corr.loc[a, b]), 3)})
    res["columns_missing_together"] = pairs[:25]
    rows = []
    if target and task in {"classification", "regression"}:
        y = df[target]
        for c in cols:
            frac = miss[c].mean()
            if c == target or not 0.02 < frac < 0.98:
                continue
            a = association(miss[c].astype(int), y, True, task == "regression")
            rows.append({"column": c, "missing_pct": round(100 * frac, 2), "test": a["test"],
                         "p_value": a["p_value"], "effect_size": a["effect_size"]})
    table = pd.DataFrame(rows)
    if not table.empty:
        table["p_adj_fdr"] = fdr_bh(table["p_value"].to_numpy())
        table["informative_missingness"] = (table["p_adj_fdr"] < 0.05) & (table["effect_size"] >= 0.1)
        table = table.sort_values("effect_size", ascending=False)
        res["informative_missing_columns"] = table.loc[table["informative_missingness"], "column"].tolist()
    return res, table


# FEATURE ENGINEERING
def mi_scores(df: pd.DataFrame, cols: list[str], target: str, task: str, rows: Any, seed: int,
              max_rows: int = 5000) -> pd.Series:
    if not cols or task not in {"classification", "regression"}:
        return pd.Series(0.0, index=cols, dtype=float)
    idx = pd.Index(rows).intersection(df.index[df[target].notna()])
    if len(idx) > max_rows:
        idx = pd.Index(np.random.default_rng(seed).choice(idx.to_numpy(), max_rows, replace=False))
    if len(idx) < 20:
        return pd.Series(0.0, index=cols, dtype=float)
    X, discrete = {}, []
    for c in cols:
        s = df.loc[idx, c]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            v = s.astype("float64").replace([np.inf, -np.inf], np.nan).clip(-1e30, 1e30)
            X[c] = v.fillna(v.median() if v.notna().any() else 0.0).to_numpy()
            discrete.append(False)
        else:
            X[c] = s.astype(str).astype("category").cat.codes.to_numpy()
            discrete.append(True)
    A = np.column_stack([X[c] for c in cols])
    y = df.loc[idx, target]
    disc = np.array(discrete)
    if task == "classification":
        yy, fn = LabelEncoder().fit_transform(y.astype(str)), mutual_info_classif
    else:
        yy, fn = y.astype(float).clip(-1e30, 1e30).to_numpy(), mutual_info_regression
    try:
        mi = fn(A, yy, discrete_features=disc, random_state=seed)
    except ValueError:
        mi = np.zeros(A.shape[1])
        for j in range(A.shape[1]):
            try:
                mi[j] = fn(A[:, [j]], yy, discrete_features=disc[[j]], random_state=seed)[0]
            except ValueError as exc:
                logging.debug("MI undefined for column %s: %s", cols[j], exc)
    return pd.Series(mi, index=cols)


def add_datetime_features(df: pd.DataFrame, roles: dict, time_col: str | None) -> tuple[pd.DataFrame, list[str]]:
    new: dict[str, pd.Series] = {}
    dts = [c for c in cols_with_role(roles, "datetime") if df[c].notna().sum() >= 5]
    for c in dts:
        s, p = df[c], f"dt_{safe_name(c)}"
        parts = {"month": s.dt.month, "day": s.dt.day, "dayofweek": s.dt.dayofweek, "quarter": s.dt.quarter,
                 "is_weekend": (s.dt.dayofweek >= 5).astype(float).where(s.notna()), "hour": s.dt.hour,
                 "dayofyear": s.dt.dayofyear}
        if c != time_col:
            parts["year"] = s.dt.year
            parts["elapsed_days"] = (s - s.min()).dt.total_seconds() / 86400
        parts["month_sin"] = np.sin(2 * np.pi * s.dt.month / 12)
        parts["month_cos"] = np.cos(2 * np.pi * s.dt.month / 12)
        parts["dow_sin"] = np.sin(2 * np.pi * s.dt.dayofweek / 7)
        parts["dow_cos"] = np.cos(2 * np.pi * s.dt.dayofweek / 7)
        for k, v in parts.items():
            v = v.astype("float64")
            if v.nunique(dropna=True) > 1:
                new[f"{p}_{k}"] = v
    for a, b in combinations(dts[:4], 2):
        new[f"dt_diff_{safe_name(a)}__{safe_name(b)}_days"] = (df[a] - df[b]).dt.total_seconds() / 86400
    new = {k: v for k, v in new.items() if v.nunique(dropna=True) > 1}
    return (pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1) if new else df), list(new)


def add_text_features(df: pd.DataFrame, roles: dict) -> tuple[pd.DataFrame, list[str]]:
    new = {}
    for c in cols_with_role(roles, "text"):
        t = df[c].astype("string")
        p = f"txt_{safe_name(c)}"
        new[f"{p}_chars"] = t.str.len().astype("float64")
        new[f"{p}_words"] = t.str.split().str.len().astype("float64")
        new[f"{p}_digits"] = t.str.count(r"\d").astype("float64")
        new[f"{p}_upper_ratio"] = (t.str.count(r"[A-Z]") / t.str.len().replace(0, np.nan)).astype("float64")
    new = {k: v for k, v in new.items() if v.nunique(dropna=True) > 1}
    return (pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1) if new else df), list(new)


def _group_mean_feature(x: pd.Series, g: pd.Series, train_idx: pd.Index, time_values: pd.Series | None) -> pd.Series:

    xt, gt = x.loc[train_idx], g.loc[train_idx]
    out = g.map(xt.groupby(gt).mean()).astype("float64")
    if time_values is not None:
        order = time_values.loc[train_idx].sort_values(kind="stable").index
        xs, gs = xt.loc[order], gt.loc[order]
        valid = xs.notna().astype("float64")
        xf = xs.fillna(0.0)
        csum = xf.groupby(gs).cumsum() - xf
        cnt = valid.groupby(gs).cumsum() - valid
        out.loc[order] = (csum / cnt.where(cnt > 0)).to_numpy()
    return out


def native_candidates(df: pd.DataFrame, base_cols: list[str], cat_cols: list[str], rank: pd.Series,
                      train_idx: Any, time_values: pd.Series | None = None,
                      max_base: int = 12) -> dict[str, tuple[pd.Series, str, list[str]]]:
    train_idx = pd.Index(train_idx).intersection(df.index)
    if len(train_idx) == 0:
        train_idx = df.index
    X = df[base_cols].astype("float64").replace([np.inf, -np.inf], np.nan)
    Xt = X.loc[train_idx]
    top = [c for c in rank.sort_values(ascending=False).index if c in base_cols][:max_base] or base_cols[:max_base]
    cands: dict[str, tuple[pd.Series, str, list[str]]] = {}
    for c in base_cols:
        s = Xt[c]
        if s.nunique() > 10 and s.min() >= 0 and abs(s.skew()) > 1:
            cands[f"log1p_{c}"] = (np.log1p(X[c]), f"log(1 + {c})", [c])
    for c in top:
        if Xt[c].nunique() > 10:
            cands[f"{c}_squared"] = (X[c] ** 2, f"{c}²", [c])
    for a, b in combinations(top, 2):
        sa, sb = X[a], X[b]
        cands[f"{a}_x_{b}"] = (sa * sb, f"{a} × {b}", [a, b])
        cands[f"{a}_minus_{b}"] = (sa - sb, f"{a} − {b}", [a, b])
        cands[f"{a}_plus_{b}"] = (sa + sb, f"{a} + {b}", [a, b])
        cands[f"{a}_div_{b}"] = (sa / sb.where(sb != 0), f"{a} / {b}", [a, b])
        cands[f"{b}_div_{a}"] = (sb / sa.where(sa != 0), f"{b} / {a}", [a, b])
    how = "earlier rows only" if time_values is not None else "training rows only"
    for cat in cat_cols[:4]:
        for num in top[:4]:
            gm = _group_mean_feature(X[num], df[cat], train_idx, time_values)
            cands[f"{num}_mean_by_{cat}"] = (gm, f"mean of {num} within each {cat} ({how})", [num])
            cands[f"{num}_minus_mean_by_{cat}"] = (X[num] - gm, f"{num} minus its {cat}-group mean ({how})", [num])
    clean = {}
    for k, (s, d, p) in cands.items():
        s = s.replace([np.inf, -np.inf], np.nan)
        if s.notna().mean() >= 0.5 and s.nunique(dropna=True) > 1:
            clean[k] = (s, d, p)
    return clean


def featuretools_candidates(df: pd.DataFrame, base_cols: list[str]) -> dict[str, tuple[pd.Series, str, list[str]]]:
    import featuretools as ft
    base = df[base_cols[:25]].astype("float64").reset_index(drop=True)
    base.insert(0, "_rid", np.arange(len(base)))
    es = ft.EntitySet(id="data")
    try:
        es.add_dataframe(dataframe_name="records", dataframe=base, index="_rid")
    except Exception:
        es = ft.EntitySet(id="data")
        wb = base.copy()
        wb.ww.init(name="records", index="_rid")
        es.add_dataframe(dataframe=wb, dataframe_name="records")
    defs = None
    for prims in (["add_numeric", "subtract_numeric", "multiply_numeric", "divide_numeric", "absolute"],
                  ["add", "subtract", "multiply", "divide", "absolute"]):
        try:
            defs = ft.dfs(entityset=es, target_dataframe_name="records", trans_primitives=prims,
                          agg_primitives=[], max_depth=1, features_only=True, max_features=80)
            break
        except Exception as exc:
            logging.debug("Optional step skipped: %s", exc)
            continue
    if defs is None:
        raise RuntimeError("Featuretools could not build features with the installed version.")
    chosen = [f for f in defs if f.get_name() not in set(base.columns)]
    matrix = ft.calculate_feature_matrix(features=chosen, entityset=es, verbose=False).reset_index(drop=True)
    out = {}
    for f in chosen:
        name = f.get_name()
        if name in matrix:
            parents = [b.get_name() for b in getattr(f, "base_features", []) if b.get_name() in base_cols]
            out[name] = (pd.to_numeric(matrix[name], errors="coerce").set_axis(df.index), str(f), parents)
    return out


def noise_ceiling(joint: pd.DataFrame, names: list[str], target: str, task: str, rows: Any, cfg: Config) -> float:

    rng = np.random.default_rng(cfg.seed + 7)
    lab = joint[target].notna().to_numpy()
    top = 0.0
    for p in range(3 if cfg.fast else 6):
        jp = joint.copy()
        jp.loc[lab, target] = rng.permutation(joint.loc[lab, target].to_numpy())
        top = max(top, float(mi_scores(jp, names, target, task, rows, cfg.seed + 1 + p).max()))
    return top


def score_candidates(cands: dict, df: pd.DataFrame, parent_mi: pd.Series, base_cols: list[str], target: str | None,
                     task: str, train_rows: Any, cfg: Config) -> pd.DataFrame:
    names = list(cands)
    C = pd.DataFrame({k: cands[k][0] for k in names}, index=df.index)
    table = pd.DataFrame({"name": names, "definition": [cands[k][1] for k in names],
                          "parents": [", ".join(cands[k][2]) for k in names]})
    if not target or task not in {"classification", "regression"}:
        table["mi"], table["parent_best_mi"], table["gain"], table["recommended"] = np.nan, np.nan, np.nan, False
        table["noise_ceiling"] = np.nan
        return table
    joint = pd.concat([df[[target]], C], axis=1)
    cmi = mi_scores(joint, names, target, task, train_rows, cfg.seed)
    table["mi"] = cmi.reindex(names).to_numpy()
    ceiling = noise_ceiling(joint, names, target, task, train_rows, cfg)
    table["noise_ceiling"] = ceiling
    table["parent_best_mi"] = [max([parent_mi.get(p, 0.0) for p in cands[k][2]] or [0.0]) for k in names]
    table["gain"] = table["mi"] / (table["parent_best_mi"] + 1e-6)
    table["recommended"] = (table["mi"] > max(0.01, ceiling)) & (table["mi"] >= 1.1 * table["parent_best_mi"])
    table = table.sort_values("mi", ascending=False).reset_index(drop=True)
    pool_cols = [c for c in base_cols if c in df.columns]
    rec = table.loc[table["recommended"], "name"].tolist()
    if rec:
        pool = pd.concat([df[pool_cols], C[rec]], axis=1)
        pool = sample_rows(pool.loc[pool.index.intersection(pd.Index(train_rows))], 3000, cfg.seed)
        corr = pool.rank().corr()
        kept: list[str] = []
        for name in rec:
            if len(kept) >= cfg.max_auto_features:
                break
            others = [c for c in pool_cols + kept if c != name]
            if not others or corr.loc[name, others].abs().max() < 0.95:
                kept.append(name)
        table["recommended"] = table["name"].isin(kept)
    return table


def parse_selection(choice: str, n: int) -> list[int]:
    selected: set[int] = set()
    try:
        for part in choice.split(","):
            part = part.strip()
            if "-" in part:
                a, b = (int(x) for x in part.split("-", 1))
                if a < 1 or b > n or a > b:
                    raise ValueError
                selected.update(range(a - 1, b))
            else:
                k = int(part)
                if not 1 <= k <= n:
                    raise ValueError
                selected.add(k - 1)
    except ValueError:
        print("Invalid selection; no automated features will be added.")
        return []
    return sorted(selected)


def choose_candidates(table: pd.DataFrame) -> list[int]:
    if table.empty:
        return []
    rec = table.index[table["recommended"]].tolist()
    if not _STATE["interactive"]:
        return rec
    shown = table.head(40)
    print("\n=== REVIEW PROPOSED FEATURES (scored on training rows only) ===")
    for i, r in shown.iterrows():
        mi = "  n/a " if pd.isna(r["mi"]) else f"{r['mi']:.3f}"
        gain = " n/a " if pd.isna(r["gain"]) else f"{r['gain']:>5.1f}x"
        print(f" {i + 1:>3}. {'*' if r['recommended'] else ' '} MI={mi} gain={gain}  {r['name']}  <- {r['definition']}")
    print("  (* = recommended: adds information beyond its parents and is not redundant)")
    choice = ask("Add: recommended | all (listed) | none | numbers e.g. 1,3,5-8", "recommended").strip().lower()
    if choice in {"none", "skip", "n", "no"}: return []
    if choice in {"recommended", "r", ""}: return rec
    if choice in {"all", "a"}: return list(shown.index)
    return [i for i in parse_selection(choice, len(shown)) if i in shown.index]


def automated_feature_engineering(df: pd.DataFrame, roles: dict, target: str | None, task: str, train_rows: Any,
                                  cfg: Config, out: Out, time_values: pd.Series | None = None) -> tuple[pd.DataFrame, list[str], pd.DataFrame]:
    print("\n=== AUTOMATED FEATURE ENGINEERING ===")
    empty = pd.DataFrame()
    if cfg.feature_engine == "none":
        print("Skipped (--feature-engine none).")
        return df, [], empty
    base_cols = [c for c in cols_with_role(roles, "numeric")
                 if not c.startswith(("dt_", "txt_")) and df[c].nunique() > 2 and df[c].notna().mean() > 0.5]
    cat_cols = [c for c in cols_with_role(roles, "cat_low") if 2 <= df[c].nunique() <= 15]
    if len(base_cols) < 2 or len(df) < 30:
        print("Not enough varying numeric columns for engineered features.")
        return df, [], empty
    parent_mi = mi_scores(df, base_cols, target, task, train_rows, cfg.seed) if target else pd.Series(0.0, index=base_cols)
    try:
        if cfg.feature_engine == "featuretools":
            cands = featuretools_candidates(df, base_cols)
        else:
            cands = native_candidates(df, base_cols, cat_cols, parent_mi, train_rows, time_values)
    except Exception as exc:
        note = f"Feature engine '{cfg.feature_engine}' could not run ({str(exc)[:160]}); the built-in engine was used instead."
        logging.warning(note)
        print("WARNING: " + note)
        _STATE["fe_note"] = note
        cands = native_candidates(df, base_cols, cat_cols, parent_mi, train_rows, time_values)
    if not cands:
        print("No candidate features were produced.")
        return df, [], empty
    table = score_candidates(cands, df, parent_mi, base_cols, target, task, train_rows, cfg)
    safe_to_csv(table, out.tables / "feature_candidates.csv", index=False)
    chosen = choose_candidates(table)
    if not chosen:
        print("No automated features added.")
        return df, [], table
    gen, used = {}, set()
    for i in chosen:
        name = table.loc[i, "name"]
        col = f"AUTO_FEATURE__{safe_name(name)}"
        while col in used or col in df.columns:
            col += "_"
        used.add(col)
        gen[col] = cands[name][0].reindex(df.index)
    generated = pd.DataFrame(gen, index=df.index)
    safe_to_csv(generated, out.data / "ai_generated_features.csv", index=False)
    print(f"Added {generated.shape[1]} engineered features (of {len(table)} candidates scored).")
    return pd.concat([df, generated], axis=1), list(generated.columns), table


# ---- user-defined features: a deliberately small, eval()-free expression evaluator --------
def _safe_pow(a: Any, b: Any) -> Any:
    if isinstance(a, (int, float, bool)) and isinstance(b, (int, float, bool)):
        try:
            r = float(a) ** float(b)
        except (OverflowError, ZeroDivisionError):
            return float("inf")
        return float("nan") if isinstance(r, complex) else r
    with np.errstate(all="ignore"):
        return a ** b


def evaluate_feature_expression(expression: str, data: pd.DataFrame, allowed: dict[str, str]) -> pd.Series:
    if len(expression) > 2000:
        raise ValueError("Expression too long (maximum 2000 characters).")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise ValueError(f"Invalid expression syntax: {getattr(exc, 'msg', exc)}") from exc
    if sum(1 for _ in ast.walk(tree)) > 400:
        raise ValueError("Expression too complex (maximum 400 syntax nodes).")
    binary = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
              ast.Div: lambda a, b: a / b, ast.FloorDiv: lambda a, b: a // b, ast.Mod: lambda a, b: a % b,
              ast.Pow: _safe_pow, ast.BitAnd: lambda a, b: a & b, ast.BitOr: lambda a, b: a | b}
    compare = {ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b, ast.Lt: lambda a, b: a < b,
               ast.LtE: lambda a, b: a <= b, ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b}
    funcs = {"abs": (np.abs, 1), "sqrt": (np.sqrt, 1), "log": (np.log, 1), "log1p": (np.log1p, 1),
             "exp": (np.exp, 1), "round": (np.round, 1), "floor": (np.floor, 1), "ceil": (np.ceil, 1),
             "sin": (np.sin, 1), "cos": (np.cos, 1), "minimum": (np.minimum, 2), "maximum": (np.maximum, 2),
             "clip": (np.clip, 3), "where": (np.where, 3)}

    def visit(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression): return visit(node.body)
        if isinstance(node, ast.Name):
            if node.id not in allowed:
                raise ValueError(f"Unknown or unavailable column '{node.id}'. Numeric predictor columns only.")
            return pd.to_numeric(data[allowed[node.id]], errors="coerce").astype("float64")  # float: no silent int64 overflow
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float, bool)): return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in binary: return binary[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp):
            v = visit(node.operand)
            if isinstance(node.op, ast.UAdd): return v
            if isinstance(node.op, ast.USub): return -v
            if isinstance(node.op, ast.Not): return np.logical_not(v)
        if isinstance(node, ast.Compare) and all(type(o) in compare for o in node.ops):
            left, result = visit(node.left), None
            for op, comp in zip(node.ops, node.comparators):
                right = visit(comp)
                piece = compare[type(op)](left, right)
                result = piece if result is None else np.logical_and(result, piece)
                left = right
            return result
        if isinstance(node, ast.BoolOp):
            vals = [visit(v) for v in node.values]
            fn = np.logical_and if isinstance(node.op, ast.And) else np.logical_or
            res = vals[0]
            for v in vals[1:]: res = fn(res, v)
            return res
        if isinstance(node, ast.IfExp): return np.where(visit(node.test), visit(node.body), visit(node.orelse))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            if node.func.id not in funcs:
                raise ValueError(f"Function '{node.func.id}' is not allowed. Available: {', '.join(funcs)}")
            fn, n_args = funcs[node.func.id]
            if len(node.args) != n_args: raise ValueError(f"'{node.func.id}' expects {n_args} argument(s).")
            return fn(*(visit(a) for a in node.args))
        raise ValueError("Unsupported expression. Use numeric columns, arithmetic, comparisons, & | and the listed functions.")

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        result = visit(tree)
    if np.isscalar(result): result = pd.Series(result, index=data.index)
    elif not isinstance(result, pd.Series): result = pd.Series(np.asarray(result), index=data.index)
    else: result = result.reindex(data.index)
    if pd.api.types.is_bool_dtype(result.dtype): result = result.astype("float64")
    return pd.to_numeric(result, errors="coerce").replace([np.inf, -np.inf], np.nan)


def user_defined_feature_engineering(df: pd.DataFrame, roles: dict, cfg: Config, out: Out) -> tuple[pd.DataFrame, list[str]]:
    print("\n=== USER-DEFINED FEATURE ENGINEERING ===")
    pending = list(cfg.custom_features)
    if not pending and _STATE["interactive"]:
        print("Examples: balance_per_age = balance / age | long_call = duration > 300 | lb = log1p(abs(balance))")
        if confirm("Would you like to create specific features?", False):
            print("Enter 'new_name = expression' lines; blank line to finish.")
            while True:
                line = input("Feature definition: ").strip()
                if not line or line.lower() == "skip":
                    break
                pending.append(line)
    if not pending:
        print("No user-defined features.")
        save_json({"skipped": True, "features": []}, out.tables / "user_defined_feature_summary.json")
        return df, []
    excluded = set(cols_with_role(roles, "target", "id", "group", "meta"))
    allowed = {}
    for c in numeric_columns(df):
        if c not in excluded:
            allowed[safe_name(c)] = c
            allowed[c] = c
    working, created, defs = df.copy(), {}, []
    for line in pending:
        if "=" not in line:
            print(f"Skipped '{line}': use new_name = expression"); continue
        raw, expr = line.split("=", 1)
        name = safe_name(raw.strip())
        if not name or not expr.strip() or name in working.columns:
            print(f"Skipped '{line}': empty or already-used name."); continue
        try:
            values = evaluate_feature_expression(expr.strip(), working, allowed)
            if values.notna().sum() == 0 or values.nunique(dropna=True) <= 1:
                print(f"Skipped '{name}': no valid / constant values."); continue
            working[name] = values
            created[name] = values
            allowed[name] = name
            defs.append({"feature": name, "expression": expr.strip()})
            print(f"Added '{name}' ({values.notna().sum():,} valid values).")
        except Exception as exc:
            print(f"Could not create '{name}': {exc}")
    if created:
        safe_to_csv(pd.DataFrame(created), out.data / "user_defined_features.csv", index=False)
    save_json({"skipped": not created, "definitions": defs, "excluded_columns": sorted(excluded)},
              out.tables / "user_defined_feature_summary.json")
    return working, list(created)


# LEAKAGE SCAN
def detect_leakage(df: pd.DataFrame, cols: list[str], target: str, task: str, train_rows: Any, cfg: Config) -> list[dict]:
    from sklearn.model_selection import cross_val_score
    idx = pd.Index(train_rows).intersection(df.index[df[target].notna()])
    if len(idx) > 4000:
        idx = pd.Index(np.random.default_rng(cfg.seed).choice(idx.to_numpy(), 4000, replace=False))
    if len(idx) < 40:
        return []
    y = df.loc[idx, target]
    yy = LabelEncoder().fit_transform(y.astype(str)) if task == "classification" else y.astype(float).to_numpy()
    suspects = []
    for c in cols[:150]:
        s = df.loc[idx, c]
        if pd.api.types.is_datetime64_any_dtype(s):
            continue
        if pd.api.types.is_numeric_dtype(s):
            x = s.astype("float64").replace([np.inf, -np.inf], np.nan)
            x = x.clip(-1e30, 1e30).fillna(x.median() if x.notna().any() else 0).to_numpy()
        else:
            x = s.astype(str).astype("category").cat.codes.to_numpy().astype(float)
        if len(np.unique(x)) < 2:
            continue
        try:
            if task == "regression":
                rho = abs(stats.spearmanr(x, yy)[0])
                tree_r2 = cross_val_score(DecisionTreeRegressor(max_depth=5, random_state=cfg.seed), x.reshape(-1, 1), yy, cv=3, scoring="r2").mean()
                if rho >= 0.995 or tree_r2 >= 0.99:
                    suspects.append({"column": c, "reason": f"single feature reproduces the target (|rho|={rho:.3f}, tree R2={tree_r2:.3f})"})
            else:
                acc = cross_val_score(DecisionTreeClassifier(max_depth=4, random_state=cfg.seed), x.reshape(-1, 1), yy, cv=3, scoring="balanced_accuracy").mean()
                if acc >= 0.98:
                    suspects.append({"column": c, "reason": f"this single column predicts the target almost perfectly (balanced accuracy {acc:.1%}, chance = {1 / len(np.unique(yy)):.0%})"})
        except Exception as exc:
            logging.debug("Optional step skipped: %s", exc)
            continue
    return suspects


# STATISTICAL ANALYSIS
def describe_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = {}
    for c in cols:
        s = df[c].astype("float64").replace([np.inf, -np.inf], np.nan).dropna()
        if s.empty:
            continue
        q = s.quantile([.01, .05, .25, .5, .75, .95, .99])
        iqr = q[.75] - q[.25]
        out_iqr = int(((s < q[.25] - 1.5 * iqr) | (s > q[.75] + 1.5 * iqr)).sum()) if iqr > 0 else 0
        mad = float(np.median(np.abs(s - s.median())))
        robust_z = 0.6745 * (s - s.median()) / mad if mad > 0 else pd.Series(0.0, index=s.index)
        skew = float(s.skew()) if len(s) > 2 else np.nan
        sh_p = np.nan
        if 8 <= len(s):
            samp = s.sample(min(len(s), 5000), random_state=42)
            if samp.nunique() > 3:
                sh_p = float(stats.shapiro(samp)[1])
        rows[c] = {"count": len(s), "missing_pct": round(100 * (1 - len(s) / len(df)), 2), "mean": s.mean(),
                   "std": s.std(), "min": s.min(), "p01": q[.01], "p05": q[.05], "q1": q[.25], "median": q[.5],
                   "q3": q[.75], "p95": q[.95], "p99": q[.99], "max": s.max(), "skew": skew,
                   "kurtosis": float(s.kurt()) if len(s) > 3 else np.nan,
                   "cv": float(s.std() / s.mean()) if s.mean() else np.nan, "iqr": iqr,
                   "zeros_pct": round(100 * float((s == 0).mean()), 2), "iqr_outliers": out_iqr,
                   "iqr_outlier_pct": round(100 * out_iqr / len(s), 2), "robust_z_gt_3_5": int((robust_z.abs() > 3.5).sum()),
                   "shapiro_p": sh_p, "looks_normal": bool(sh_p > 0.05) if np.isfinite(sh_p) else None,
                   "suggested_transform": ("log1p" if s.min() >= 0 and skew > 1 else
                                           "yeo-johnson" if np.isfinite(skew) and abs(skew) > 1 else "none")}
    return pd.DataFrame(rows).T


def categorical_summary(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        vc = df[c].astype(str).where(df[c].notna()).value_counts(dropna=True)
        if vc.empty:
            continue
        p = vc / vc.sum()
        rows.append({"column": c, "levels": len(vc), "top_level": vc.index[0], "top_share_pct": round(100 * p.iloc[0], 2),
                     "entropy_normalised": round(float(-(p * np.log(p)).sum() / np.log(len(vc))), 3) if len(vc) > 1 else 0.0,
                     "rare_levels_lt1pct": int((p < 0.01).sum())})
    return pd.DataFrame(rows)


def vif_table(X: pd.DataFrame) -> pd.DataFrame:
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.loc[:, X.nunique() > 1].iloc[:, :40]
    if X.shape[1] < 2 or len(X) < 10:
        return pd.DataFrame()
    R = X.rank().fillna(X.rank().mean())
    corr = np.corrcoef(R.to_numpy(dtype=float).T)
    if not np.isfinite(corr).all():
        corr = np.nan_to_num(corr, nan=0.0, posinf=1.0, neginf=-1.0)
        np.fill_diagonal(corr, 1.0)
    try:
        vif = np.diag(np.linalg.pinv(corr))
    except np.linalg.LinAlgError:
        logging.warning("VIF skipped: correlation matrix could not be inverted")
        return pd.DataFrame()
    return pd.DataFrame({"feature": X.columns, "vif": vif}).sort_values("vif", ascending=False)


def target_profile(y: pd.Series, task: str) -> dict:
    y = y.dropna()
    if task == "classification":
        vc = y.astype(str).value_counts()
        p = vc / vc.sum()
        return {"task": task, "classes": int(len(vc)), "counts": vc.to_dict(),
                "imbalance_ratio_majority_to_minority": round(float(vc.max() / vc.min()), 2),
                "minority_share_pct": round(float(100 * p.min()), 2),
                "normalised_entropy": round(float(-(p * np.log(p)).sum() / np.log(len(p))), 3) if len(p) > 1 else 0.0}
    d = describe_numeric(pd.DataFrame({"target": y.astype(float)}), ["target"]).iloc[0].to_dict()
    d["task"] = task
    return d


def time_analysis(df: pd.DataFrame, time_col: str, target: str | None, task: str) -> tuple[pd.DataFrame, dict]:
    t = df[time_col]
    span = (t.max() - t.min()).days
    freq = "D" if span <= 120 else "W" if span <= 900 else "M"
    d = pd.DataFrame({"period": t.dt.to_period(freq)})
    d["rows"] = 1
    agg = {"rows": "sum"}
    if target and task == "regression":
        d["target_mean"] = df[target].astype(float)
        agg["target_mean"] = "mean"
    elif target and task == "classification" and df[target].nunique() == 2:
        pos = sorted(df[target].dropna().astype(str).unique())[-1]
        d["positive_rate"] = (df[target].astype(str) == pos).astype(float).where(df[target].notna())
        agg["positive_rate"] = "mean"
    table = d.dropna(subset=["period"]).groupby("period").agg(agg).reset_index()
    table["period"] = table["period"].astype(str)
    summary: dict[str, Any] = {"frequency": freq, "periods": len(table)}
    for col in [c for c in table.columns if c not in {"period"}]:
        v = table[col].to_numpy(dtype=float)
        if len(v) >= 6 and np.nanstd(v) > 0:
            tau, p = stats.kendalltau(np.arange(len(v)), v, nan_policy="omit")
            summary[f"{col}_trend_kendall_tau"], summary[f"{col}_trend_p"] = float(tau), float(p)
    return table, summary


def source_drift(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    if "_source_file" not in df or df["_source_file"].nunique() < 2:
        return pd.DataFrame()
    files = [f for f, n in df["_source_file"].value_counts().items() if n >= 20]
    rows = []
    for c in cols[:60]:
        best = (0.0, 1.0, "")
        for f in files:
            a, b = df.loc[df["_source_file"] == f, c].dropna(), df.loc[df["_source_file"] != f, c].dropna()
            if len(a) >= 20 and len(b) >= 20:
                ks = stats.ks_2samp(a, b)
                if ks.statistic > best[0]:
                    best = (float(ks.statistic), float(ks.pvalue), f)
        if best[2]:
            rows.append({"column": c, "most_different_file": best[2], "ks_statistic": best[0], "p_value": best[1]})
    t = pd.DataFrame(rows)
    if not t.empty:
        t["p_adj_fdr"] = fdr_bh(t["p_value"].to_numpy())
        t["drift_flag"] = (t["p_adj_fdr"] < 0.01) & (t["ks_statistic"] >= 0.2)
        t = t.sort_values("ks_statistic", ascending=False)
    return t


def statistics_analysis(df: pd.DataFrame, roles: dict, target: str | None, task: str,
                        cfg: Config, out: Out, time_col: str | None) -> tuple[dict, dict]:
    num = cols_with_role(roles, "numeric")
    cat = cols_with_role(roles, "cat_low", "cat_high")
    summary: dict[str, Any] = {"rows": len(df), "numeric_columns": len(num), "categorical_columns": len(cat)}
    tables: dict[str, pd.DataFrame] = {}
    desc = describe_numeric(df, num)
    if not desc.empty:
        tables["descriptive"] = desc
        safe_to_csv(desc, out.tables / "descriptive_statistics.csv")
        summary["skewed_columns_abs_gt_1"] = desc.index[desc["skew"].abs() > 1].tolist()[:40]
        summary["columns_with_many_outliers_gt5pct"] = desc.index[desc["iqr_outlier_pct"] > 5].tolist()[:40]
    cs = categorical_summary(df, cat)
    if not cs.empty:
        tables["categorical"] = cs
        safe_to_csv(cs, out.tables / "categorical_summary.csv", index=False)
    if len(num) >= 2:
        pick = num
        if len(num) > 60:
            order = (df[num].corrwith(df[target].astype(float), method="spearman").abs().sort_values(ascending=False).index.tolist()
                     if target and task == "regression" else df[num].var().sort_values(ascending=False).index.tolist())
            pick = order[:60]
        pear, spear = df[pick].corr(min_periods=5), df[pick].corr(method="spearman", min_periods=5)
        safe_to_csv(pear, out.tables / "correlation_pearson.csv")
        safe_to_csv(spear, out.tables / "correlation_spearman.csv")
        tables["corr_spearman"] = spear
        pairs = [{"column_a": a, "column_b": b, "spearman": spear.loc[a, b], "pearson": pear.loc[a, b]}
                 for a, b in combinations(pick, 2) if abs(spear.loc[a, b]) >= 0.8]
        tables["high_corr_pairs"] = pd.DataFrame(pairs).sort_values("spearman", key=abs, ascending=False) if pairs else pd.DataFrame()
        if pairs:
            safe_to_csv(tables["high_corr_pairs"], out.tables / "high_correlation_pairs.csv", index=False)
        vif = vif_table(df[[c for c in pick if c != target]])
        if not vif.empty:
            tables["vif"] = vif
            safe_to_csv(vif, out.tables / "multicollinearity_vif.csv", index=False)
            summary["high_vif_features_gt10"] = vif.loc[vif["vif"] > 10, "feature"].tolist()
    # categorical <-> categorical dependence
    lows = [c for c in cols_with_role(roles, "cat_low") if c != target][:12]
    cv_rows = []
    for a, b in combinations(lows, 2):
        v, p = cramers_v(df[a].astype(str), df[b].astype(str))
        if np.isfinite(v):
            cv_rows.append({"column_a": a, "column_b": b, "cramers_v": v, "p_value": p})
    if cv_rows:
        tables["cramers_v"] = pd.DataFrame(cv_rows).sort_values("cramers_v", ascending=False)
        safe_to_csv(tables["cramers_v"], out.tables / "categorical_associations_cramers_v.csv", index=False)
    # missingness
    mres, mtab = missingness_analysis(df, roles, target, task)
    summary["missingness"] = mres
    if not mtab.empty:
        tables["missingness_vs_target"] = mtab
        safe_to_csv(mtab, out.tables / "missingness_vs_target.csv", index=False)
    # target-centred analysis
    if target and task in {"classification", "regression"}:
        summary["target_profile"] = target_profile(df[target], task)
        feats = [c for c in num + cat if c != target]
        mi = mi_scores(df, feats, target, task, df.index[df[target].notna()], cfg.seed)
        rows = []
        for c in feats:
            stats_row = association(df[c], df[target], c in num, task == "regression")
            rows.append({"feature": c, "kind": "numeric" if c in num else "categorical", **stats_row, "mutual_info": mi.get(c, np.nan)})
        assoc = pd.DataFrame(rows, columns=["feature", "kind", "n", "test", "statistic", "p_value", "effect_size", "mutual_info"])
        assoc["p_adj_fdr"] = fdr_bh(assoc["p_value"].to_numpy())
        assoc["significant_fdr_5pct"] = assoc["p_adj_fdr"] < 0.05
        assoc = assoc.sort_values("effect_size", ascending=False).reset_index(drop=True)
        tables["target_assoc"] = assoc
        safe_to_csv(assoc, out.tables / "target_associations.csv", index=False)
        summary["top_target_associations"] = assoc.head(10)[["feature", "test", "effect_size", "p_adj_fdr"]].to_dict("records")
        summary["n_significant_features_fdr5pct"] = int(assoc["significant_fdr_5pct"].sum())
        if task == "regression":
            yv = df[target].astype(float).dropna().sample(min(5000, df[target].notna().sum()), random_state=cfg.seed).to_numpy()
            rng = np.random.default_rng(cfg.seed)
            means = [rng.choice(yv, len(yv)).mean() for _ in range(500)]
            summary["target_mean_95pct_bootstrap_ci"] = [float(np.quantile(means, .025)), float(np.quantile(means, .975))]
    # time & drift
    if time_col and time_col in df:
        try:
            tt, ts = time_analysis(df, time_col, target, task)
            tables["time"], summary["time_analysis"] = tt, ts
            safe_to_csv(tt, out.tables / "time_series_summary.csv", index=False)
        except Exception as exc:  # noqa: BLE001
            logging.warning("Time analysis skipped: %s", exc)
    drift = source_drift(df, num)
    if not drift.empty:
        tables["drift"] = drift
        safe_to_csv(drift, out.tables / "source_file_drift.csv", index=False)
        summary["columns_drifting_between_files"] = drift.loc[drift["drift_flag"], "column"].tolist()
    save_json(summary, out.tables / "statistical_analysis.json")
    return summary, tables


# TARGET PREPARATION, SPLITTING, CROSS-VALIDATION

def infer_task(y: pd.Series, cfg: Config) -> str:
    if cfg.task in {"classification", "regression", "none"}:
        return cfg.task
    s = y.dropna()
    if s.empty:
        return "none"
    if pd.api.types.is_bool_dtype(s) or not pd.api.types.is_numeric_dtype(s):
        return "classification"
    nu = s.nunique()
    integer = bool((s % 1 == 0).all())
    if nu <= 2 or (integer and nu <= 10) or (integer and nu <= 20 and nu / len(s) < 0.01):
        return "classification"
    return "regression"


def _natural_key(v: str) -> tuple:
    try:
        return (0, float(v), v)
    except ValueError:
        return (1, 0.0, v)


def prepare_target(y_raw: pd.Series, task: str) -> dict:
    lab = y_raw.notna()
    info: dict[str, Any] = {"task": task, "rows_without_target": int((~lab).sum()), "classes": [], "dropped_classes": {}}
    if task == "classification":
        s = y_raw[lab]
        labels = (s.astype(float).astype(int).astype(str)
                  if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s) and (s.astype(float) % 1 == 0).all()
                  else s.astype(str))
        vc = labels.value_counts()
        info["dropped_classes"] = vc[vc < 2].to_dict()
        labels = labels[labels.isin(vc[vc >= 2].index)]
        classes = sorted(labels.unique(), key=_natural_key)
        info["classes"] = classes
        info["y"] = labels.map({c: i for i, c in enumerate(classes)}).astype(int)
    else:
        info["y"] = pd.to_numeric(y_raw[lab], errors="coerce").dropna().astype(float)
    return info


def _check_split_sizes(train: np.ndarray, test: np.ndarray, how: str) -> None:
    if len(train) < 20 or len(test) < 5:
        raise ValueError(f"{how} would leave {len(train)} training and {len(test)} test rows (need >= 20 and >= 5). "
                         "Adjust --test-size or provide more labelled rows.")


def make_split(df: pd.DataFrame, tinfo: dict, cfg: Config, time_col: str | None, group_col: str | None) -> tuple[np.ndarray, np.ndarray, str]:
    validate_config(cfg)
    y = tinfo["y"]
    idx = y.index.to_numpy()
    if time_col and time_col in df and df.loc[idx, time_col].notna().mean() >= 0.8:
        t = df.loc[idx, time_col]
        valid = t.dropna().sort_values(kind="stable").index.to_numpy()
        cut = min(max(int(round(len(valid) * (1 - cfg.test_size))), 1), len(valid) - 1)
        train = np.concatenate([valid[:cut], t.index[t.isna()].to_numpy()])
        test = valid[cut:]
        desc = f"chronological split on '{time_col}' (last {cfg.test_size:.0%} of time is the test set)"
    elif group_col and group_col in df:
        g = df.loc[idx, group_col].astype(str).to_numpy()
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=cfg.test_size, random_state=cfg.seed).split(idx, groups=g))
        train, test = idx[tr], idx[te]
        desc = f"group-aware split on '{group_col}' (no group appears in both sets)"
    else:
        strat = y.to_numpy() if tinfo["task"] == "classification" else None
        try:
            tr, te = train_test_split(idx, test_size=cfg.test_size, random_state=cfg.seed, stratify=strat)
            desc = "stratified random split" if strat is not None else "random split"
        except ValueError:
            tr, te = train_test_split(idx, test_size=cfg.test_size, random_state=cfg.seed)
            desc = "random split (stratification impossible)"
        train, test = tr, te
    _check_split_sizes(train, test, desc)
    return train, test, desc


def make_cv(cfg: Config, y: np.ndarray, classification: bool, groups: np.ndarray | None, chronological: bool):
    k = max(2, cfg.cv_folds)
    if chronological:
        return TimeSeriesSplit(n_splits=min(k, 5))
    if groups is not None and len(np.unique(groups)) >= 2:
        k = min(k, len(np.unique(groups)))
        if classification:
            from sklearn.model_selection import StratifiedGroupKFold
            return StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=cfg.seed)
        return GroupKFold(n_splits=k)
    if classification:
        k2 = min(k, int(np.bincount(y).min()))
        if k2 >= 2:
            return StratifiedKFold(n_splits=k2, shuffle=True, random_state=cfg.seed)
    return KFold(n_splits=k, shuffle=True, random_state=cfg.seed)


def scoring_for(task: str, n_classes: int) -> tuple[dict, str]:
    if task == "classification":
        if n_classes == 2:
            return ({"roc_auc": "roc_auc", "average_precision": "average_precision", "f1": "f1",
                     "balanced_accuracy": "balanced_accuracy", "accuracy": "accuracy", "neg_log_loss": "neg_log_loss"}, "roc_auc")
        return ({"f1_macro": "f1_macro", "balanced_accuracy": "balanced_accuracy", "accuracy": "accuracy",
                 "roc_auc_ovr_weighted": "roc_auc_ovr_weighted", "neg_log_loss": "neg_log_loss"}, "f1_macro")
    return ({"r2": "r2", "neg_rmse": "neg_root_mean_squared_error", "neg_mae": "neg_mean_absolute_error",
             "neg_median_ae": "neg_median_absolute_error"}, "r2")


# PRE-PROCESSING BLOCKS (all fitted inside CV folds => no leakage)

class QuantileClipper(BaseEstimator, TransformerMixin):

    def __init__(self, lower: float = 0.01, upper: float = 0.99):
        self.lower, self.upper = lower, upper

    def fit(self, X, y=None):
        A = np.asarray(X, dtype=float)
        self.lo_, self.hi_ = np.nanquantile(A, self.lower, axis=0), np.nanquantile(A, self.upper, axis=0)
        self.n_features_in_ = A.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else [f"x{i}" for i in range(self.n_features_in_)], dtype=object)


class FrequencyEncoder(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        A = pd.DataFrame(np.asarray(X, dtype=object))
        self.maps_ = [A[c].value_counts(normalize=True).to_dict() for c in A.columns]
        self.n_features_in_ = A.shape[1]
        return self

    def transform(self, X):
        A = pd.DataFrame(np.asarray(X, dtype=object))
        return np.column_stack([A[c].map(self.maps_[i]).fillna(0.0).astype(float).to_numpy() for i, c in enumerate(A.columns)])

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else [f"x{i}" for i in range(self.n_features_in_)], dtype=object)


def make_ohe() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01, sparse_output=False)
    except TypeError:
        try:
            return OneHotEncoder(handle_unknown="ignore", sparse=False)
        except TypeError:
            return OneHotEncoder(handle_unknown="ignore")


def prepare_model_frame(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in X.columns:
        s = X[c]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            v = s.astype("float64").replace([np.inf, -np.inf], np.nan)
            if (v.abs() > 1e30).any():
                _STATE.setdefault("clipped", set()).add(c)
                v = v.clip(-1e30, 1e30)
            X[c] = v
        else:
            X[c] = as_text(s)
    return X


def plan_features(X: pd.DataFrame) -> dict[str, list[str]]:
    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cats = [c for c in X.columns if c not in num]
    return {"numeric": num, "cat_low": [c for c in cats if X[c].nunique(dropna=True) <= 12],
            "cat_high": [c for c in cats if X[c].nunique(dropna=True) > 12]}


def make_preprocessor(plan: dict, linear: bool, hc: str, seed: int) -> ColumnTransformer:
    parts = []
    if plan["numeric"]:
        steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
        if linear:
            steps += [("clip", QuantileClipper()), ("scale", StandardScaler())]
        parts.append(("num", Pipeline(steps), plan["numeric"]))
    if plan["cat_low"]:
        parts.append(("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="__missing__")),
                                       ("onehot", make_ohe())]), plan["cat_low"]))
    if plan["cat_high"]:
        enc = TargetEncoder(random_state=seed) if (hc == "target" and TargetEncoder is not None) else FrequencyEncoder()
        parts.append(("hc", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="__missing__")),
                                      ("encode", enc)]), plan["cat_high"]))
    return ColumnTransformer(parts, remainder="drop", sparse_threshold=0).set_output(transform="default")


def model_catalog(task: str, cfg: Config) -> dict[str, tuple[Any, bool]]:
    n_est, it = (120, 150) if cfg.fast else (300, 300)
    s = cfg.seed
    cat: dict[str, tuple[Any, bool]] = {}
    if task == "classification":
        cat["Baseline (class prior)"] = (DummyClassifier(strategy="prior"), True)
        cat["LogisticRegression"] = (LogisticRegression(max_iter=3000, class_weight="balanced"), True)
        cat["RandomForest"] = (RandomForestClassifier(n_estimators=n_est, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=-1, random_state=s), False)
        cat["ExtraTrees"] = (ExtraTreesClassifier(n_estimators=n_est, min_samples_leaf=2, class_weight="balanced", n_jobs=-1, random_state=s), False)
        cat["HistGradientBoosting"] = (HistGradientBoostingClassifier(max_iter=it, learning_rate=0.08, early_stopping=True, random_state=s), False)
        try:
            import lightgbm as lgb
            cat["LightGBM"] = (lgb.LGBMClassifier(n_estimators=n_est, learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=s, n_jobs=-1, verbose=-1), False)
        except Exception as exc:
            logging.debug("Optional step skipped: %s", exc)
            pass
        try:
            import xgboost as xgb
            cat["XGBoost"] = (xgb.XGBClassifier(n_estimators=n_est, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=s, verbosity=0), False)
        except Exception as exc:
            logging.debug("Optional step skipped: %s", exc)
            pass
    else:
        cat["Baseline (mean)"] = (DummyRegressor(strategy="mean"), True)
        cat["Ridge"] = (RidgeCV(alphas=np.logspace(-3, 3, 13)), True)
        cat["RandomForest"] = (RandomForestRegressor(n_estimators=n_est, min_samples_leaf=2, n_jobs=-1, random_state=s), False)
        cat["ExtraTrees"] = (ExtraTreesRegressor(n_estimators=n_est, min_samples_leaf=2, n_jobs=-1, random_state=s), False)
        cat["HistGradientBoosting"] = (HistGradientBoostingRegressor(max_iter=it, learning_rate=0.08, early_stopping=True, random_state=s), False)
        try:
            import lightgbm as lgb
            cat["LightGBM"] = (lgb.LGBMRegressor(n_estimators=n_est, learning_rate=0.05, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=s, n_jobs=-1, verbose=-1), False)
        except Exception as exc:  # noqa: BLE001
            logging.debug("Optional step skipped: %s", exc)
            pass
        try:
            import xgboost as xgb
            cat["XGBoost"] = (xgb.XGBRegressor(n_estimators=n_est, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=s, verbosity=0), False)
        except Exception as exc:  # noqa: BLE001
            logging.debug("Optional step skipped: %s", exc)
            pass
    return cat


def build_pipeline(name: str, est: Any, linear: bool, plan: dict, hc: str, task: str, log_target: bool, seed: int):
    pipe = Pipeline([("prep", make_preprocessor(plan, linear, hc, seed)), ("model", clone(est))])
    if task == "regression" and log_target and not name.startswith("Baseline"):
        return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)
    return pipe


def param_space(name: str, wrapped: bool) -> dict:
    from scipy.stats import loguniform
    pre = "regressor__model__" if wrapped else "model__"
    if name in {"RandomForest", "ExtraTrees"}:
        space = {"n_estimators": [200, 400, 600], "max_depth": [None, 6, 10, 16, 24], "min_samples_leaf": [1, 2, 4, 8],
                 "max_features": ["sqrt", 0.3, 0.6, 1.0]}
    elif name == "HistGradientBoosting":
        space = {"learning_rate": loguniform(0.02, 0.3), "max_leaf_nodes": [15, 31, 63], "min_samples_leaf": [10, 20, 40],
                 "l2_regularization": [0.0, 0.1, 1.0], "max_iter": [150, 300, 500]}
    elif name == "LogisticRegression":
        space = {"C": loguniform(1e-3, 1e2)}
    else:
        return {}
    return {pre + k: v for k, v in space.items()}


# METRICS
def full_proba(model: Any, proba: np.ndarray, k: int) -> np.ndarray:
    cls = np.asarray(getattr(model, "classes_", np.arange(proba.shape[1]))).astype(int)
    if proba.shape[1] == k and np.array_equal(cls, np.arange(k)):
        return proba
    out = np.zeros((proba.shape[0], k))
    out[:, cls] = proba
    return out


def holdout_metrics(task: str, k: int, y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray | None) -> dict:
    if task == "classification":
        avg = "binary" if k == 2 else "macro"
        m = {"accuracy": accuracy_score(y_true, y_pred), "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
             "f1": f1_score(y_true, y_pred, average=avg, zero_division=0),
             "precision": precision_score(y_true, y_pred, average=avg, zero_division=0),
             "recall": recall_score(y_true, y_pred, average=avg, zero_division=0), "mcc": matthews_corrcoef(y_true, y_pred)}
        if proba is not None:
            try:
                if k == 2:
                    m.update(roc_auc=roc_auc_score(y_true, proba[:, 1]), average_precision=average_precision_score(y_true, proba[:, 1]),
                             brier=brier_score_loss(y_true, proba[:, 1]))
                else:
                    m["roc_auc_ovr_weighted"] = roc_auc_score(y_true, proba, multi_class="ovr", average="weighted", labels=np.arange(k))
                m["log_loss"] = log_loss(y_true, proba, labels=np.arange(k))
            except Exception as exc:  # noqa: BLE001
                logging.debug("Optional step skipped: %s", exc)
                pass
        return m
    nz = np.abs(y_true) > 1e-9
    return {"r2": r2_score(y_true, y_pred), "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": mean_absolute_error(y_true, y_pred), "median_ae": median_absolute_error(y_true, y_pred),
            "mape_pct": float(np.mean(np.abs((y_true[nz] - y_pred[nz]) / y_true[nz])) * 100) if nz.any() else np.nan,
            "explained_variance": explained_variance_score(y_true, y_pred), "bias_mean_error": float(np.mean(y_pred - y_true))}


def bootstrap_ci(fn: Callable, y_true: np.ndarray, y_hat: np.ndarray, n: int = 300, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        s = rng.integers(0, len(y_true), len(y_true))
        try:
            vals.append(fn(y_true[s], y_hat[s]))
        except Exception as exc:  # noqa: BLE001
            logging.debug("Optional step skipped: %s", exc)
            continue
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if len(vals) > 20 else (np.nan, np.nan)


def permutation_importance_manual(model: Any, X: pd.DataFrame, y: np.ndarray, scoring: str, features: list[str],
                                  repeats: int, seed: int) -> pd.DataFrame:
    scorer, rng = get_scorer(scoring), np.random.default_rng(seed)
    X = X.copy()
    base = scorer(model, X, y)
    rows = []
    for f in features:
        orig = X[f].copy()
        drops = []
        for _ in range(repeats):
            X[f] = rng.permutation(orig.to_numpy())
            drops.append(base - scorer(model, X, y))
        X[f] = orig
        rows.append({"feature": f, "importance_mean": float(np.mean(drops)), "importance_std": float(np.std(drops))})
    return pd.DataFrame(rows).sort_values("importance_mean", ascending=False).reset_index(drop=True)


# MODELLING
def select_model_features(df: pd.DataFrame, roles: dict, leaky: list[str], cfg: Config) -> tuple[list[str], pd.DataFrame]:
    rows, keep = [], []
    for c in df.columns:
        r, reason = roles.get(c, ""), ""
        miss = 100 * df[c].isna().mean()
        if r in {"target", "id", "group", "meta"}: reason = f"role: {r}"
        elif r == "datetime": reason = "raw date (calendar features used instead)"
        elif r == "text": reason = "raw free text (length/word statistics used instead)"
        elif r == "id_like": reason = "identifier-like: unique per row"
        elif r == "constant": reason = "constant / empty"
        elif miss > cfg.max_missing_pct: reason = f"{miss:.0f}% missing (> {cfg.max_missing_pct:.0f}%)"
        elif c in leaky: reason = "suspected target leakage"
        rows.append({"column": c, "role": r, "used_in_model": not reason, "reason_excluded": reason, "missing_pct": round(miss, 2)})
        if not reason:
            keep.append(c)
    return keep, pd.DataFrame(rows)


def run_modeling(df: pd.DataFrame, roles: dict, target: str, tinfo: dict, split: tuple, group_col: str | None,
                 time_col: str | None, leaky: list[str], cfg: Config, out: Out) -> dict:
    task, y_all, classes = tinfo["task"], tinfo["y"], tinfo["classes"]
    k = len(classes)
    train_idx, test_idx, split_desc = split
    feats, audit = select_model_features(df, roles, leaky, cfg)
    safe_to_csv(audit, out.tables / "feature_audit.csv", index=False)
    if not feats:
        raise ValueError("No usable predictor columns remain after filtering.")
    _STATE["clipped"] = set()
    X_all = prepare_model_frame(df.loc[y_all.index, feats])
    Xtr, Xte = X_all.loc[train_idx], X_all.loc[test_idx]
    ytr, yte = y_all.loc[train_idx].to_numpy(), y_all.loc[test_idx].to_numpy()
    classification = task == "classification"
    groups = df.loc[train_idx, group_col].astype(str).to_numpy() if group_col else None
    plan = plan_features(Xtr)
    skew = float(stats.skew(ytr)) if not classification and len(ytr) > 2 else 0.0
    log_target = (not classification) and ytr.min() >= 0 and skew > 1
    scoring, primary = scoring_for(task, k)
    cv = make_cv(cfg, ytr, classification, groups, bool(time_col and "chronological" in split_desc))
    hc_order = ["target", "frequency"] if TargetEncoder is not None else ["frequency"]
    print(f"\n=== PREDICTIVE MODELLING ({task.upper()}) ===")
    print(f"Train rows: {len(Xtr):,} | test rows: {len(Xte):,} | predictors: {len(feats)} | split: {split_desc}")
    print(f"Primary metric: {primary} | CV: {type(cv).__name__} ({getattr(cv, 'n_splits', '?')} folds)"
          + (" | target log-transformed for modelling" if log_target else ""))
    res: dict[str, Any] = {"task": task, "target": target, "split": split_desc, "n_train": len(Xtr), "n_test": len(Xte),
                           "n_features": len(feats), "primary_metric": primary, "classes": classes,
                           "log_target_used": log_target, "cv": type(cv).__name__, "notes": []}
    if _STATE["clipped"]:
        res["notes"].append("Values beyond +-1e30 were clipped (tree models compute in float32) in: " + ", ".join(sorted(_STATE["clipped"])[:8])
                            + ". Such magnitudes are usually sentinel codes (e.g. 9.99e99 for 'missing') - consider cleaning them.")
    cv_rows, fitted = [], {}
    for name, (est, linear) in model_catalog(task, cfg).items():
        t0 = time.perf_counter()
        pipe = None
        cvr = None
        selected_hc: str | None = None
        last_err = ""
        if classification and name == "HistGradientBoosting" and int(np.bincount(ytr).min()) < 30:
            est = clone(est).set_params(early_stopping=False)
        for hc in hc_order:
            try:
                candidate_pipe = build_pipeline(name, est, linear, plan, hc, task, log_target, cfg.seed)
                candidate_cvr = cross_validate(
                    candidate_pipe, Xtr, ytr, cv=cv, groups=groups, scoring=scoring,
                    return_train_score=True, n_jobs=1, error_score=np.nan,
                )
                fold_scores = candidate_cvr[f"test_{primary}"]
                n_failed = int(np.isnan(fold_scores).sum())
                if n_failed == len(fold_scores):
                    raise RuntimeError("all CV folds failed")
                if n_failed:
                    res["notes"].append(f"{name}: {n_failed} of {len(fold_scores)} CV folds failed and were ignored in its score.")
                candidate_pipe.fit(Xtr, ytr)
            except Exception as exc:
                last_err = (str(exc).strip().splitlines() or [repr(exc)])[0][:160]
                logging.warning("%s failed with %s encoding: %s", name, hc, last_err)
                continue

            pipe, cvr, selected_hc = candidate_pipe, candidate_cvr, hc
            break

        if pipe is None or cvr is None or selected_hc is None:
            res["notes"].append(f"Model {name} could not be fitted and was skipped ({last_err}).")
            continue
        row: dict[str, Any] = {
            "model": name,
            "high_cardinality_encoding": selected_hc if plan["cat_high"] else "n/a",
        }
        for m in scoring:
            v = cvr[f"test_{m}"]
            sign = -1 if m.startswith("neg_") else 1
            row[f"cv_{m.removeprefix('neg_')}"] = sign * np.nanmean(v)
            if m == primary:
                row["cv_primary_std"] = float(np.nanstd(v))
        row["train_primary"] = float(np.nanmean(cvr[f"train_{primary}"]))
        row["fit_seconds"] = round(time.perf_counter() - t0, 1)
        row["cv_primary"] = row[f"cv_{primary}"]
        cv_rows.append(row)
        fitted[name] = pipe
        print(f"  {name:<24} CV {primary}: {row['cv_primary']:.4f} (+/- {row['cv_primary_std']:.4f})")
    if not fitted:
        raise RuntimeError("All candidate models failed; check the target and the predictors.")
    cv_table = pd.DataFrame(cv_rows)
    contenders = cv_table[~cv_table["model"].str.startswith("Baseline")]
    contenders = contenders if not contenders.empty else cv_table
    best_name = contenders.sort_values(["cv_primary", "cv_primary_std"], ascending=[False, True]).iloc[0]["model"]
    best = fitted[best_name]

    if cfg.tune and param_space(best_name, bool(log_target)):
        try:
            print(f"Tuning {best_name} (randomized search, {6 if cfg.fast else 15} iterations)...")
            search = RandomizedSearchCV(best, param_space(best_name, bool(log_target)), n_iter=6 if cfg.fast else 15,
                                        scoring=scoring[primary], cv=cv, random_state=cfg.seed, n_jobs=1, refit=True)
            search.fit(Xtr, ytr, **({"groups": groups} if groups is not None else {}))
            before = float(cv_table.loc[cv_table["model"] == best_name, "cv_primary"].iloc[0])
            if search.best_score_ > before + 1e-4:
                best = search.best_estimator_
                fitted[best_name + " (tuned)"] = best
                cv_table = pd.concat([cv_table, pd.DataFrame([{
                    "model": best_name + " (tuned)", "cv_primary": float(search.best_score_),
                    "cv_primary_std": float(search.cv_results_["std_test_score"][search.best_index_]),
                    f"cv_{primary}": float(search.best_score_)}])], ignore_index=True)
                res["tuning"] = {"model": best_name, "cv_before": before, "cv_after": float(search.best_score_),
                                 "best_params": {k_.split("__", 1)[-1]: v for k_, v in search.best_params_.items()}}
                print(f"  tuned CV {primary}: {before:.4f} -> {search.best_score_:.4f}")
                best_name = best_name + " (tuned)"
            else:
                res["notes"].append("Hyper-parameter search did not beat the default settings; defaults kept.")
        except Exception as exc:
            logging.warning("Tuning failed: %s", exc)

    hold_rows, preds = [], {}
    for name, model in fitted.items():
        try:
            pred = model.predict(Xte)
            proba = full_proba(model, model.predict_proba(Xte), k) if classification and hasattr(model, "predict_proba") else None
            preds[name] = (pred, proba)
            hold_rows.append({"model": name, **{f"test_{a}": b for a, b in holdout_metrics(task, k, yte, pred, proba).items()}})
        except Exception as exc:
            logging.warning("Hold-out scoring failed for %s: %s", name, exc)
    hold = pd.DataFrame(hold_rows)
    cv_table = cv_table.merge(hold, on="model", how="outer")
    cv_table["selected"] = cv_table["model"] == best_name
    cv_table = cv_table.sort_values("cv_primary", ascending=False).reset_index(drop=True)
    safe_to_csv(cv_table, out.tables / "model_comparison.csv", index=False)
    pred, proba = preds[best_name]
    metrics = holdout_metrics(task, k, yte, pred, proba)
    res.update(best_model=best_name, cv_table=cv_table, holdout_metrics=metrics)

    # --- uncertainty of the hold-out estimate ------------------------------------------
    if classification and k == 2 and proba is not None:
        res["holdout_primary_ci95"] = bootstrap_ci(roc_auc_score, yte, proba[:, 1], seed=cfg.seed)
    elif classification:
        res["holdout_primary_ci95"] = bootstrap_ci(lambda a, b: f1_score(a, b, average="macro", zero_division=0), yte, pred, seed=cfg.seed)
    else:
        res["holdout_primary_ci95"] = bootstrap_ci(r2_score, yte, pred, seed=cfg.seed)
        res["holdout_rmse_ci95"] = bootstrap_ci(lambda a, b: float(np.sqrt(mean_squared_error(a, b))), yte, pred, seed=cfg.seed)
    base_row = cv_table[cv_table["model"].str.startswith("Baseline")]
    if not base_row.empty:
        res["baseline_cv_primary"] = float(base_row["cv_primary"].iloc[0])
    gap = float(cv_table.loc[cv_table["selected"], "train_primary"].iloc[0] - cv_table.loc[cv_table["selected"], "cv_primary"].iloc[0]) \
        if "train_primary" in cv_table and cv_table["selected"].any() and pd.notna(cv_table.loc[cv_table["selected"], "train_primary"].iloc[0]) else np.nan
    res["train_cv_gap"] = gap
    if np.isfinite(gap) and gap > 0.15:
        res["notes"].append(f"Possible over-fitting: train score exceeds CV score by {gap:.2f}. Consider stronger regularisation or more data.")
    hold_primary = metrics.get(primary if primary != "f1_macro" else "f1")
    cvb = float(cv_table.loc[cv_table["selected"], "cv_primary"].iloc[0])
    sd = float(cv_table.loc[cv_table["selected"], "cv_primary_std"].iloc[0])
    if hold_primary is not None and abs(hold_primary - cvb) > max(2 * sd, 0.05):
        res["notes"].append(f"Hold-out {primary} ({hold_primary:.3f}) differs noticeably from CV ({cvb:.3f}); check for drift between train and test or a small test set.")
    if len(yte) < 100:
        res["notes"].append(f"Only {len(yte)} hold-out rows: metrics are noisy; rely on the confidence intervals.")
    if classification:
        res["class_balance_train"] = {classes[i]: int(c) for i, c in enumerate(np.bincount(ytr, minlength=k))}

    # --- binary threshold tuned on out-of-fold predictions (never on the test set) -------
    if classification and k == 2 and proba is not None and not (time_col and "chronological" in split_desc):
        try:
            oof = cross_val_predict(clone(best), Xtr, ytr, cv=StratifiedKFold(3, shuffle=True, random_state=cfg.seed), method="predict_proba")[:, 1]
            pr, rc, th = precision_recall_curve(ytr, oof)
            f1s = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-12, None)
            thr = float(th[int(np.nanargmax(f1s))])
            at = (proba[:, 1] >= thr).astype(int)
            res["threshold"] = {"f1_optimal_threshold_from_oof": thr,
                                "test_f1_at_0.5": float(f1_score(yte, pred)), "test_f1_at_tuned": float(f1_score(yte, at)),
                                "test_precision_at_tuned": float(precision_score(yte, at, zero_division=0)),
                                "test_recall_at_tuned": float(recall_score(yte, at, zero_division=0))}
        except Exception as exc:  # noqa: BLE001
            logging.warning("Threshold analysis skipped: %s", exc)

    # --- permutation importance on the hold-out set -------------------------------------
    try:
        ps = "roc_auc" if (classification and k == 2) else "balanced_accuracy" if classification else "r2"
        take = min(len(Xte), 1500)
        sel = np.random.default_rng(cfg.seed).choice(len(Xte), take, replace=False)
        mi = mi_scores(df.loc[y_all.index], feats, target, task, train_idx, cfg.seed)
        top = mi.sort_values(ascending=False).index.tolist()[:(30 if cfg.fast else 60)]
        imp = permutation_importance_manual(best, Xte.iloc[sel].reset_index(drop=True), yte[sel], ps, top, 3 if cfg.fast else 6, cfg.seed)
        imp["mutual_info"] = imp["feature"].map(mi)
        safe_to_csv(imp, out.tables / "feature_importance_permutation.csv", index=False)
        res["importance"], res["importance_scoring"] = imp, ps
    except Exception as exc:  # noqa: BLE001
        logging.warning("Permutation importance skipped: %s", exc)

    # --- error analysis --------------------------------------------------------------------
    try:
        ea = df.loc[test_idx].copy()
        ea["_actual"] = [classes[i] for i in yte] if classification else yte
        ea["_predicted"] = [classes[int(i)] for i in pred] if classification else pred
        if classification and proba is not None:
            ea["_confidence"] = proba.max(axis=1)
            wrong = ea[ea["_actual"] != ea["_predicted"]].sort_values("_confidence", ascending=False)
        else:
            ea["_abs_error"] = np.abs(yte - pred)
            wrong = ea.sort_values("_abs_error", ascending=False)
        keep_cols = [c for c in ["_actual", "_predicted", "_confidence", "_abs_error"] if c in wrong] + \
                    [c for c, r in roles.items() if r == "id"] + feats[:12]
        safe_to_csv(wrong[list(dict.fromkeys(keep_cols))].head(50), out.tables / "worst_predictions.csv")
    except Exception as exc:  # noqa: BLE001
        logging.warning("Error analysis skipped: %s", exc)

    # --- learning curve ---------------------------------------------------------------------
    if not cfg.fast and len(Xtr) >= 200 and not (time_col and "chronological" in split_desc):
        try:
            sub = np.random.default_rng(cfg.seed).choice(len(Xtr), min(len(Xtr), 6000), replace=False)
            lc_cv = StratifiedKFold(3, shuffle=True, random_state=cfg.seed) if classification and np.bincount(ytr).min() >= 3 else KFold(3, shuffle=True, random_state=cfg.seed)
            sizes, trs, vas = learning_curve(clone(best), Xtr.iloc[sub], ytr[sub], cv=lc_cv, train_sizes=np.linspace(0.2, 1.0, 5),
                                             scoring=scoring[primary], n_jobs=1, error_score=np.nan)
            res["learning_curve"] = {"sizes": sizes.tolist(), "train": trs.mean(axis=1).tolist(), "valid": vas.mean(axis=1).tolist()}
        except Exception as exc:  # noqa: BLE001
            logging.warning("Learning curve skipped: %s", exc)

    # --- residual diagnostics ----------------------------------------------------------------
    if not classification:
        resid = yte - pred
        res["residuals"] = {"mean": float(resid.mean()), "std": float(resid.std()), "skew": float(stats.skew(resid)),
                            "heteroscedasticity_spearman_abs_resid_vs_pred": float(stats.spearmanr(np.abs(resid), pred)[0])}
        if abs(res["residuals"]["heteroscedasticity_spearman_abs_resid_vs_pred"]) > 0.3:
            res["notes"].append("Errors grow with the predicted value (heteroscedasticity); consider modelling log(target) or a relative-error metric.")

    # --- persistence --------------------------------------------------------------------------
    tp = pd.DataFrame({"actual": [classes[i] for i in yte] if classification else yte,
                       "predicted": [classes[int(i)] for i in pred] if classification else pred}, index=Xte.index)
    if proba is not None:
        for i, c in enumerate(classes):
            tp[f"proba_{c}"] = proba[:, i]
    safe_to_csv(tp, out.tables / "test_predictions.csv")
    meta = {"task": task, "target": target, "classes": classes, "feature_columns": feats, "model_name": best_name,
            "trained_at": datetime.now().isoformat(timespec="seconds"), "sklearn": sklearn.__version__, "pandas": pd.__version__,
            "split": split_desc, "holdout_metrics": metrics}
    joblib.dump({"pipeline": best, **meta}, out.models / "best_model_train_only.joblib")
    try:
        final = clone(best).fit(X_all, y_all.to_numpy())
        joblib.dump({"pipeline": final, **meta, "note": "refit on train+test rows for deployment"}, out.models / "best_model_all_labelled_rows.joblib")
    except Exception as exc:  # noqa: BLE001
        logging.warning("Full-data refit skipped: %s", exc)
    save_json(meta, out.models / "model_card.json")
    res["_model"], res["_Xte"], res["_yte"], res["_pred"], res["_proba"] = best, Xte, yte, pred, proba
    print(f"Best model: {best_name} | hold-out {', '.join(f'{a}={b:.4f}' for a, b in list(metrics.items())[:4])}")
    return res


# ANOMALY DETECTION & SEGMENTATION (target-free, so they can never leak the label)
def numeric_matrix(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:

    X = df[cols].astype("float64").replace([np.inf, -np.inf], np.nan)
    X = X.loc[:, (X.notna().mean() > 0.4) & (X.nunique() > 1)]
    peak = X.abs().max().replace(0, 1.0)
    X = X / peak
    return X.loc[:, np.isfinite(X.to_numpy(dtype=float)).any(axis=0)]


def anomaly_detection(df: pd.DataFrame, cols: list[str], cfg: Config, out: Out) -> tuple[pd.DataFrame, dict]:
    X = numeric_matrix(df, cols)
    if X.shape[1] == 0 or len(X) < 30:
        print("Anomaly detection skipped: need >= 30 rows and one varying numeric column.")
        return pd.DataFrame(index=df.index), {}
    Xi = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(X), columns=X.columns, index=X.index)
    Z = np.clip(RobustScaler().fit_transform(Xi), -15, 15)
    iso = IsolationForest(n_estimators=100 if cfg.fast else 250, contamination=cfg.contamination, random_state=cfg.seed, n_jobs=-1).fit(Z)
    iso_flag, score = iso.predict(Z) == -1, -iso.score_samples(Z)
    med = Xi.median()
    mad = (Xi - med).abs().median().replace(0, np.nan)
    rz = 0.6745 * (Xi - med) / mad
    rz_flag = (rz.abs().max(axis=1) > 5).to_numpy()
    lof_flag = np.zeros(len(Z), dtype=bool)
    if len(Z) <= 20000:
        try:
            lof_flag = LocalOutlierFactor(n_neighbors=min(20, len(Z) - 1), contamination=cfg.contamination).fit_predict(Z) == -1
        except Exception as exc:
            logging.debug("Optional step skipped: %s", exc)
            pass
    votes = iso_flag.astype(int) + rz_flag.astype(int) + lof_flag.astype(int)
    info = pd.DataFrame({"anomaly_flag": iso_flag.astype(int), "anomaly_score": score, "anomaly_votes": votes}, index=df.index)
    reasons = pd.Series("", index=df.index, dtype=object)
    for i in np.flatnonzero(iso_flag):
        row = rz.iloc[i].abs().sort_values(ascending=False).head(3)
        reasons.iloc[i] = "; ".join(f"{c} (robust z={rz.iloc[i][c]:+.1f})" for c in row.index if pd.notna(row[c]))
    info["anomaly_reason"] = reasons
    flagged = df.join(info).loc[iso_flag].sort_values("anomaly_score", ascending=False)
    safe_to_csv(flagged, out.tables / "detected_anomalies.csv")
    summary = {"features_used": X.shape[1], "flagged_isolation_forest": int(iso_flag.sum()),
               "confirmed_by_2plus_methods": int((votes >= 2).sum()), "contamination_assumed": cfg.contamination}
    print(f"Anomalies flagged: {summary['flagged_isolation_forest']:,} ({summary['confirmed_by_2plus_methods']:,} confirmed by >= 2 methods)")
    return info, summary


def pca_coords(df: pd.DataFrame, cols: list[str], seed: int) -> tuple[np.ndarray | None, np.ndarray | None, pd.Index]:
    X = numeric_matrix(df, cols)
    if X.shape[1] < 2 or len(X) < 5:
        return None, None, X.index
    Z = StandardScaler().fit_transform(QuantileClipper().fit_transform(SimpleImputer(strategy="median").fit_transform(X)))
    pca = PCA(n_components=min(10, Z.shape[1]), random_state=seed).fit(Z)
    return pca.transform(Z)[:, :2], pca.explained_variance_ratio_, X.index


def segmentation(df: pd.DataFrame, cols: list[str], target: str | None, task: str, cfg: Config, out: Out) -> tuple[pd.Series | None, dict, dict]:
    X = numeric_matrix(df, cols)
    if X.shape[1] < 2 or len(X) < 40:
        print("Segmentation skipped: need >= 40 rows and 2 varying numeric columns.")
        return None, {}, {}
    Z = StandardScaler().fit_transform(QuantileClipper().fit_transform(SimpleImputer(strategy="median").fit_transform(X)))
    if Z.shape[1] > 10:
        Z = PCA(n_components=0.9, svd_solver="full", random_state=cfg.seed).fit_transform(Z)[:, :20]
    rng = np.random.default_rng(cfg.seed)
    samp = rng.choice(len(Z), min(len(Z), 5000), replace=False)
    scan = []
    for k in range(2, min(8, max(2, len(Z) // 20)) + 1):
        km = KMeans(n_clusters=k, n_init=3 if cfg.fast else 10, random_state=cfg.seed).fit(Z)
        lab = km.labels_
        if len(np.unique(lab[samp])) < 2:
            continue
        scan.append({"k": k, "silhouette": silhouette_score(Z[samp], lab[samp]), "calinski_harabasz": calinski_harabasz_score(Z, lab),
                     "davies_bouldin": davies_bouldin_score(Z, lab), "inertia": km.inertia_})
    if not scan:
        return None, {}, {}
    sc = pd.DataFrame(scan)
    sc["rank_avg"] = (sc["silhouette"].rank(ascending=False) + sc["calinski_harabasz"].rank(ascending=False)
                      + sc["davies_bouldin"].rank(ascending=True)) / 3
    best_k = int(sc.sort_values(["rank_avg", "silhouette"], ascending=[True, False]).iloc[0]["k"])
    km = KMeans(n_clusters=best_k, n_init=3 if cfg.fast else 10, random_state=cfg.seed).fit(Z)
    labels = pd.Series(km.labels_, index=X.index, name="cluster")
    sil = float(sc.loc[sc["k"] == best_k, "silhouette"].iloc[0])
    Xi = X.fillna(X.median())
    z = (Xi.groupby(labels).mean() - Xi.mean()) / Xi.std().replace(0, np.nan)
    prof = Xi.groupby(labels).median()
    prof.insert(0, "size", labels.value_counts().sort_index())
    prof.insert(1, "share_pct", (100 * prof["size"] / len(labels)).round(1))
    prof["defining_features"] = [", ".join(f"{c} ({z.loc[i, c]:+.1f}sd)" for c in z.loc[i].abs().sort_values(ascending=False).head(3).index) for i in prof.index]
    tables: dict[str, Any] = {"k_scan": sc, "profile": prof, "zprofile": z}
    if target and task in {"classification", "regression"} and target in df:
        y = df.loc[labels.index, target]
        if task == "regression":
            tables["target_by_cluster"] = y.astype(float).groupby(labels).agg(["count", "mean", "median", "std"])
        else:
            tables["target_by_cluster"] = pd.crosstab(labels, y.astype(str), normalize="index").mul(100).round(1)
    safe_to_csv(sc, out.tables / "cluster_selection_metrics.csv", index=False)
    safe_to_csv(prof, out.tables / "cluster_profiles.csv")
    if "target_by_cluster" in tables:
        safe_to_csv(tables["target_by_cluster"], out.tables / "target_by_cluster.csv")
    joblib.dump(km, out.models / "kmeans_model.joblib")
    summary = {"selected_clusters": best_k, "silhouette": sil, "features_used": X.shape[1],
               "structure": "strong" if sil > 0.5 else "reasonable" if sil > 0.25 else "weak (clusters overlap)"}
    print(f"Segmentation: {best_k} clusters | silhouette {sil:.3f} ({summary['structure']})")
    return labels, summary, tables


# VISUALISATION  (each chart is isolated: one failing chart never stops the run)

def savefig(fig: plt.Figure, out: Out, name: str) -> Path:
    fig.tight_layout()
    path = out.charts / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def safe_plot(fn: Callable, *args: Any, **kwargs: Any) -> Path | None:
    try:
        return fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001
        logging.warning("Chart '%s' skipped: %s", fn.__name__, exc)
        plt.close("all")
        return None


def plot_missing(df: pd.DataFrame, out: Out) -> Path | None:
    miss = df.drop(columns=[c for c in df.columns if c in META_COLS]).isna().mean().mul(100)
    miss = miss[miss > 0].sort_values(ascending=False)
    if miss.empty:
        return None
    cols = list(miss.index[:40])
    fig, ax = plt.subplots(1, 2, figsize=(14, max(4, 0.3 * len(cols) + 1.5)), gridspec_kw={"width_ratios": [1, 1.5]})
    ax[0].barh(cols[::-1], miss.loc[cols].to_numpy()[::-1], color="#2b6cb0")
    ax[0].set_title("Missing values by column (%)")
    m = sample_rows(df[cols], 300, 42).isna()
    sns.heatmap(m.T.astype(int), cbar=False, cmap="Blues", xticklabels=False, yticklabels=cols, ax=ax[1])
    ax[1].set_title("Missingness map (dark = missing; 300 sampled rows)")
    return savefig(fig, out, "01_missing_values.png")


def plot_correlation(spear: pd.DataFrame, out: Out) -> Path | None:
    if spear.shape[0] < 2:
        return None
    if spear.shape[0] > 30:
        keep = spear.abs().mean().sort_values(ascending=False).index[:30]
        spear = spear.loc[keep, keep]
    n = spear.shape[0]
    fig, ax = plt.subplots(figsize=(max(7, n * 0.5), max(6, n * 0.45)))
    sns.heatmap(spear, mask=np.triu(np.ones_like(spear, dtype=bool), k=1), cmap="vlag", center=0, vmin=-1, vmax=1,
                annot=n <= 12, fmt=".2f", square=True, cbar_kws={"shrink": .7}, ax=ax)
    ax.set_title("Spearman correlation (rank-based, robust to outliers)")
    return savefig(fig, out, "02_correlation_heatmap.png")


def plot_distributions(df: pd.DataFrame, desc: pd.DataFrame, out: Out) -> Path | None:
    if desc.empty:
        return None
    score = desc["skew"].abs().fillna(0) + desc["iqr_outlier_pct"].astype(float) / 10
    cols = score.sort_values(ascending=False).index[:12]
    rows = math.ceil(len(cols) / 3)
    fig, axes = plt.subplots(rows, 3, figsize=(15, 3.4 * rows))
    for ax, c in zip(np.atleast_1d(axes).ravel(), cols):
        v = df[c].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        try:
            sns.histplot(v, bins=30, kde=v.nunique() > 3, stat="density", ax=ax, color="#2b6cb0")
        except Exception:  # noqa: BLE001
            ax.hist(v, bins=30, color="#2b6cb0")
        ax.axvline(v.median(), color="#c05621", ls="--", lw=1)
        ax.set_title(f"{c}  (skew {desc.loc[c, 'skew']:+.1f})", fontsize=10)
        ax.set_xlabel("")
    for ax in np.atleast_1d(axes).ravel()[len(cols):]:
        ax.axis("off")
    fig.suptitle("Most skewed / outlier-prone numeric columns (dashed = median)", y=1.0)
    return savefig(fig, out, "03_distributions.png")


def plot_boxplots(df: pd.DataFrame, desc: pd.DataFrame, out: Out) -> Path | None:
    if desc.empty or len(desc) < 2:
        return None
    cols = desc["iqr_outlier_pct"].astype(float).sort_values(ascending=False).index[:20]
    Z = {}
    for c in cols:
        v = df[c].astype(float).replace([np.inf, -np.inf], np.nan)
        mad = np.nanmedian(np.abs(v - np.nanmedian(v)))
        Z[c] = (0.6745 * (v - np.nanmedian(v)) / mad if mad > 0 else v * 0).clip(-12, 12)
    fig, ax = plt.subplots(figsize=(10, max(4, 0.4 * len(cols) + 1)))
    sns.boxplot(data=pd.DataFrame(Z), orient="h", fliersize=2, color="#90cdf4", ax=ax)
    ax.axvline(3.5, color="#c53030", ls=":", lw=1); ax.axvline(-3.5, color="#c53030", ls=":", lw=1)
    ax.set_title("Outlier view: robust z-scores (dotted = +/-3.5, clipped at +/-12)")
    return savefig(fig, out, "04_outlier_boxplots.png")


def plot_categoricals(df: pd.DataFrame, roles: dict, out: Out) -> Path | None:
    cols = (cols_with_role(roles, "cat_low") + cols_with_role(roles, "cat_high"))[:6]
    if not cols:
        return None
    rows = math.ceil(len(cols) / 3)
    fig, axes = plt.subplots(rows, 3, figsize=(15, 3.6 * rows))
    for ax, c in zip(np.atleast_1d(axes).ravel(), cols):
        vc = df[c].astype(str).where(df[c].notna()).value_counts(normalize=True).head(10).mul(100)
        ax.barh(vc.index[::-1], vc.to_numpy()[::-1], color="#38a169")
        ax.set_title(f"{c} (top levels, % of rows)", fontsize=10)
    for ax in np.atleast_1d(axes).ravel()[len(cols):]:
        ax.axis("off")
    return savefig(fig, out, "05_categorical_levels.png")


def plot_target_distribution(df: pd.DataFrame, target: str, task: str, out: Out) -> Path | None:
    y = df[target].dropna()
    if task == "classification":
        vc = y.astype(str).value_counts()
        fig, ax = plt.subplots(figsize=(max(6, 0.7 * len(vc)), 4.5))
        bars = ax.bar(vc.index.astype(str), vc.to_numpy(), color="#2b6cb0")
        for b, v in zip(bars, vc.to_numpy()):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{100 * v / vc.sum():.1f}%", ha="center", va="bottom", fontsize=9)
        ax.set_title(f"Class distribution: {target}")
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        return savefig(fig, out, "06_target_distribution.png")
    y = y.astype(float)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    sns.histplot(y, bins=40, kde=True, ax=ax[0], color="#2b6cb0"); ax[0].set_title(f"{target}")
    if y.min() >= 0:
        sns.histplot(np.log1p(y), bins=40, kde=True, ax=ax[1], color="#38a169"); ax[1].set_title(f"log(1 + {target})")
    else:
        ax[1].axis("off")
    stats.probplot(y.sample(min(len(y), 5000), random_state=42), dist="norm", plot=ax[2]); ax[2].set_title("Normal Q-Q plot")
    return savefig(fig, out, "06_target_distribution.png")


def _binned_trend(x: pd.Series, y: pd.Series, bins: int = 12) -> tuple[np.ndarray, np.ndarray]:
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    q = pd.qcut(d["x"], q=min(bins, d["x"].nunique()), duplicates="drop")
    g = d.groupby(q, observed=True).agg(x=("x", "mean"), y=("y", "mean"))
    return g["x"].to_numpy(), g["y"].to_numpy()


def plot_target_relationships(df: pd.DataFrame, assoc: pd.DataFrame, target: str, task: str, out: Out) -> Path | None:
    top = assoc.head(6)
    if top.empty:
        return None
    d = sample_rows(df, 4000, 42)
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    for ax, (_, r) in zip(axes.ravel(), top.iterrows()):
        c, numeric = r["feature"], r["kind"] == "numeric"
        if task == "classification":
            top_cls = d[target].astype(str).value_counts().head(8).index
            dd = d[d[target].astype(str).isin(top_cls)]
            if numeric:
                sns.boxplot(x=dd[target].astype(str), y=dd[c].astype(float), ax=ax, fliersize=1.5, color="#90cdf4")
            else:
                lv = dd[c].astype(str).value_counts().head(8).index
                ct = pd.crosstab(dd.loc[dd[c].astype(str).isin(lv), c].astype(str), dd[target].astype(str), normalize="index").mul(100)
                ct.plot(kind="bar", stacked=True, ax=ax, legend=False, width=0.85)
                ax.set_ylabel("% of level")
        else:
            if numeric:
                ax.scatter(d[c], d[target], s=6, alpha=0.25, color="#4a5568")
                bx, by = _binned_trend(d[c].astype(float), d[target].astype(float))
                ax.plot(bx, by, color="#c53030", lw=2.2, marker="o", ms=4, label="binned mean")
            else:
                lv = d[c].astype(str).value_counts().head(8).index
                dd = d[d[c].astype(str).isin(lv)]
                sns.boxplot(x=dd[c].astype(str), y=dd[target].astype(float), ax=ax, fliersize=1.5, color="#90cdf4")
        ax.set_title(f"{c}  (effect {r['effect_size']:.2f})", fontsize=10)
        plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    for ax in axes.ravel()[len(top):]:
        ax.axis("off")
    fig.suptitle(f"Strongest relationships with the target '{target}'", y=1.0)
    return savefig(fig, out, "07_target_relationships.png")


def plot_association_bars(assoc: pd.DataFrame, out: Out) -> Path | None:
    top = assoc.head(15).iloc[::-1]
    if top.empty:
        return None
    fig, ax = plt.subplots(1, 2, figsize=(14, max(4, 0.35 * len(top) + 1.5)))
    colors = np.where(top["significant_fdr_5pct"], "#2b6cb0", "#a0aec0")
    ax[0].barh(top["feature"], top["effect_size"], color=colors)
    ax[0].set_title("Effect size vs target (blue = significant after FDR correction)")
    mi = assoc.sort_values("mutual_info", ascending=False).head(15).iloc[::-1]
    ax[1].barh(mi["feature"], mi["mutual_info"], color="#38a169")
    ax[1].set_title("Mutual information with target (captures non-linear effects)")
    return savefig(fig, out, "08_target_associations.png")


def plot_time(tt: pd.DataFrame, out: Out) -> Path | None:
    if tt.empty or len(tt) < 3:
        return None
    cols = [c for c in tt.columns if c != "period"]
    fig, axes = plt.subplots(len(cols), 1, figsize=(12, 3 * len(cols)), sharex=True)
    for ax, c in zip(np.atleast_1d(axes), cols):
        ax.plot(tt["period"], tt[c], marker="o", ms=3, color="#2b6cb0")
        ax.set_ylabel(c)
    step = max(1, len(tt) // 12)
    np.atleast_1d(axes)[-1].set_xticks(range(0, len(tt), step))
    np.atleast_1d(axes)[-1].set_xticklabels(tt["period"].iloc[::step], rotation=40, ha="right")
    return savefig(fig, out, "09_time_trend.png")


def plot_model_comparison(res: dict, out: Out) -> Path | None:
    t = res["cv_table"].dropna(subset=["cv_primary"]).sort_values("cv_primary")
    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.55 * len(t) + 1.5)))
    colors = ["#2b6cb0" if s else "#a0aec0" for s in t["selected"]]
    ax.barh(t["model"], t["cv_primary"], xerr=t["cv_primary_std"].fillna(0), color=colors, capsize=3)
    hp = "test_" + (res["primary_metric"] if res["primary_metric"] != "f1_macro" else "f1")
    if hp in t:
        ax.scatter(t[hp], t["model"], color="#c53030", zorder=5, label="hold-out")
        ax.legend()
    ax.set_xlabel(f"{res['primary_metric']} (bars = cross-validation mean +/- sd)")
    ax.set_title("Model comparison (selected on CV only; hold-out shown as a check)")
    return savefig(fig, out, "10_model_comparison.png")


def plot_classification_diagnostics(res: dict, out: Out) -> Path | None:
    from sklearn.calibration import calibration_curve
    from sklearn.metrics import auc, roc_curve
    y, pred, proba, classes = res["_yte"], res["_pred"], res["_proba"], res["classes"]
    k = len(classes)
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    cm = confusion_matrix(y, pred, labels=np.arange(k))
    cmn = cm / np.clip(cm.sum(axis=1, keepdims=True), 1, None)
    sns.heatmap(cmn, annot=cm if k <= 12 else False, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=axes[0, 0], vmin=0, vmax=1)
    axes[0, 0].set_title("Confusion matrix (colour = row-normalised recall; numbers = counts)")
    axes[0, 0].set_xlabel("Predicted"); axes[0, 0].set_ylabel("Actual")
    if proba is not None and k == 2:
        fpr, tpr, _ = roc_curve(y, proba[:, 1])
        ci = res.get("holdout_primary_ci95", (np.nan, np.nan))
        axes[0, 1].plot(fpr, tpr, lw=2, label=f"AUC {auc(fpr, tpr):.3f} (95% CI {ci[0]:.3f}-{ci[1]:.3f})")
        axes[0, 1].plot([0, 1], [0, 1], "k:", lw=1); axes[0, 1].legend(loc="lower right"); axes[0, 1].set_title("ROC curve")
        pr, rc, _ = precision_recall_curve(y, proba[:, 1])
        axes[1, 0].plot(rc, pr, lw=2, label=f"AP {average_precision_score(y, proba[:, 1]):.3f}")
        axes[1, 0].axhline(y.mean(), color="k", ls=":", label=f"prevalence {y.mean():.2f}"); axes[1, 0].legend()
        axes[1, 0].set_xlabel("Recall"); axes[1, 0].set_ylabel("Precision"); axes[1, 0].set_title("Precision-recall curve")
        fp, mp = calibration_curve(y, proba[:, 1], n_bins=10, strategy="quantile")
        axes[1, 1].plot(mp, fp, marker="o"); axes[1, 1].plot([0, 1], [0, 1], "k:")
        axes[1, 1].set_xlabel("Predicted probability"); axes[1, 1].set_ylabel("Observed frequency"); axes[1, 1].set_title("Calibration (closer to the diagonal = more trustworthy probabilities)")
    elif proba is not None:
        for i, c in enumerate(classes[:8]):
            if (y == i).sum() > 0 and (y != i).sum() > 0:
                fpr, tpr, _ = roc_curve((y == i).astype(int), proba[:, i])
                axes[0, 1].plot(fpr, tpr, label=f"{c} (AUC {auc(fpr, tpr):.2f})")
        axes[0, 1].plot([0, 1], [0, 1], "k:"); axes[0, 1].legend(fontsize=8); axes[0, 1].set_title("One-vs-rest ROC")
        f1s = f1_score(y, pred, average=None, labels=np.arange(k), zero_division=0)
        axes[1, 0].bar(classes, f1s, color="#2b6cb0"); axes[1, 0].set_title("F1 by class"); plt.setp(axes[1, 0].get_xticklabels(), rotation=30, ha="right")
        axes[1, 1].axis("off")
    else:
        axes[0, 1].axis("off"); axes[1, 0].axis("off"); axes[1, 1].axis("off")
    return savefig(fig, out, "11_classification_diagnostics.png")


def plot_regression_diagnostics(res: dict, out: Out) -> Path | None:
    y, p = res["_yte"], res["_pred"]
    r = y - p
    fig, ax = plt.subplots(2, 2, figsize=(13, 10))
    ax[0, 0].scatter(p, y, s=8, alpha=0.4)
    lo, hi = min(y.min(), p.min()), max(y.max(), p.max())
    ax[0, 0].plot([lo, hi], [lo, hi], "r--"); ax[0, 0].set_xlabel("Predicted"); ax[0, 0].set_ylabel("Actual"); ax[0, 0].set_title("Actual vs predicted")
    ax[0, 1].scatter(p, r, s=8, alpha=0.4); ax[0, 1].axhline(0, color="r", ls="--")
    bx, by = _binned_trend(pd.Series(p), pd.Series(np.abs(r)))
    ax[0, 1].plot(bx, by, color="#c05621", marker="o", label="mean |error| by prediction"); ax[0, 1].legend()
    ax[0, 1].set_xlabel("Predicted"); ax[0, 1].set_ylabel("Residual"); ax[0, 1].set_title("Residuals vs predicted (fan shape = heteroscedasticity)")
    sns.histplot(r, bins=40, kde=True, ax=ax[1, 0], color="#38a169"); ax[1, 0].set_title("Residual distribution")
    stats.probplot(r, dist="norm", plot=ax[1, 1]); ax[1, 1].set_title("Residual normal Q-Q")
    return savefig(fig, out, "11_regression_diagnostics.png")


def plot_importance(res: dict, out: Out) -> Path | None:
    imp = res.get("importance")
    if imp is None or imp.empty:
        return None
    top = imp.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, max(4, 0.35 * len(top) + 1.5)))
    ax.barh(top["feature"], top["importance_mean"], xerr=top["importance_std"], color="#2b6cb0", capsize=2)
    ax.set_xlabel(f"Drop in {res.get('importance_scoring')} when the column is shuffled (hold-out)")
    ax.set_title("Permutation importance of original columns")
    return savefig(fig, out, "12_feature_importance.png")


def plot_pdp(res: dict, out: Out, cfg: Config) -> Path | None:
    from sklearn.inspection import PartialDependenceDisplay
    imp, X, model = res.get("importance"), res["_Xte"], res["_model"]
    if imp is None:
        return None
    feats = [f for f in imp["feature"] if f in X and pd.api.types.is_numeric_dtype(X[f]) and X[f].nunique() > 5][:4]
    if not feats:
        return None
    Xs = sample_rows(X, 800, cfg.seed).copy()
    for f in feats:
        Xs[f] = Xs[f].fillna(Xs[f].median())
    fig, axes = plt.subplots(1, len(feats), figsize=(4.3 * len(feats), 4))
    kw = {"target": 0} if len(res["classes"]) > 2 else {}
    PartialDependenceDisplay.from_estimator(model, Xs, feats, kind="average", ax=list(np.atleast_1d(axes)), grid_resolution=25, **kw)
    fig.suptitle("Partial dependence: average predicted response as one feature varies", y=1.02)
    return savefig(fig, out, "13_partial_dependence.png")


def plot_learning_curve(res: dict, out: Out) -> Path | None:
    lc = res.get("learning_curve")
    if not lc:
        return None
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(lc["sizes"], lc["train"], marker="o", label="train"); ax.plot(lc["sizes"], lc["valid"], marker="o", label="validation")
    ax.set_xlabel("Training rows"); ax.set_ylabel(res["primary_metric"]); ax.legend()
    ax.set_title("Learning curve (rising validation line = more data would help)")
    return savefig(fig, out, "14_learning_curve.png")


def plot_anomalies(df: pd.DataFrame, info: pd.DataFrame, cols: list[str], cfg: Config, out: Out) -> Path | None:
    if info.empty:
        return None
    coords, _, idx = pca_coords(df, cols, cfg.seed)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    sns.histplot(info["anomaly_score"], bins=50, ax=ax[0], color="#a0aec0")
    cut = info.loc[info["anomaly_flag"] == 1, "anomaly_score"].min()
    ax[0].axvline(cut, color="#c53030", ls="--", label="flag threshold"); ax[0].legend(); ax[0].set_title("Isolation-Forest anomaly score")
    if coords is not None:
        f = info.loc[idx, "anomaly_flag"].to_numpy() == 1
        ax[1].scatter(coords[~f, 0], coords[~f, 1], s=6, alpha=0.35, color="#a0aec0", label="normal")
        ax[1].scatter(coords[f, 0], coords[f, 1], s=18, color="#c53030", label="anomaly"); ax[1].legend()
        ax[1].set_xlabel("PC1"); ax[1].set_ylabel("PC2"); ax[1].set_title("Anomalies in PCA space")
    return savefig(fig, out, "15_anomalies.png")


def plot_clusters(df: pd.DataFrame, labels: pd.Series, seg_tables: dict, cols: list[str], cfg: Config, out: Out) -> Path | None:
    coords, evr, idx = pca_coords(df, cols, cfg.seed)
    fig, ax = plt.subplots(1, 3, figsize=(19, 5.5))
    if coords is not None:
        lab = labels.reindex(idx).to_numpy()
        sc = ax[0].scatter(coords[:, 0], coords[:, 1], c=lab, cmap="tab10", s=8, alpha=0.6)
        ax[0].legend(*sc.legend_elements(), title="cluster", loc="best")
        ax[0].set_xlabel(f"PC1 ({evr[0]:.0%})"); ax[0].set_ylabel(f"PC2 ({evr[1]:.0%})"); ax[0].set_title("Segments in PCA space")
    sc_df = seg_tables["k_scan"]
    ax[1].plot(sc_df["k"], sc_df["silhouette"], marker="o", color="#2b6cb0"); ax[1].set_ylabel("silhouette", color="#2b6cb0")
    a2 = ax[1].twinx(); a2.plot(sc_df["k"], sc_df["davies_bouldin"], marker="s", color="#c05621"); a2.set_ylabel("Davies-Bouldin (lower better)", color="#c05621")
    ax[1].set_xlabel("k"); ax[1].set_title("Choosing the number of clusters")
    z = seg_tables["zprofile"]
    keep = z.abs().max().sort_values(ascending=False).index[:12]
    sns.heatmap(z[keep].T, cmap="vlag", center=0, annot=True, fmt=".1f", ax=ax[2], cbar_kws={"label": "sd from overall mean"})
    ax[2].set_title("What defines each cluster"); ax[2].set_xlabel("cluster")
    return savefig(fig, out, "16_segments.png")


def plot_pairplot(df: pd.DataFrame, assoc: pd.DataFrame, target: str, task: str, out: Out, seed: int) -> Path | None:
    cols = assoc.loc[assoc["kind"] == "numeric", "feature"].head(4).tolist()
    if len(cols) < 2:
        return None
    d = sample_rows(df[cols + [target]].dropna(), 500, seed)
    hue = None
    if task == "classification" and d[target].nunique() <= 8:
        d = d.assign(**{target: d[target].astype(str)}); hue = target
    g = sns.pairplot(d, vars=cols, hue=hue, corner=True, plot_kws={"alpha": 0.5, "s": 14}, diag_kind="hist")
    path = out.charts / "17_pairplot_top_features.png"
    g.figure.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(g.figure)
    return path


def create_visualizations(ctx: dict) -> dict[str, Path]:
    sns.set_theme(style="whitegrid", context="notebook")
    df, roles, out, cfg = ctx["df"], ctx["roles"], ctx["out"], ctx["cfg"]
    target, task, tabs, model = ctx["target"], ctx["task"], ctx["stats_tables"], ctx.get("model")
    charts: dict[str, Path] = {}

    def add(name: str, fn: Callable, *a: Any, **k: Any) -> None:
        p = safe_plot(fn, *a, **k)
        if p:
            charts[name] = p

    add("missing", plot_missing, df, out)
    if "corr_spearman" in tabs: add("correlation", plot_correlation, tabs["corr_spearman"], out)
    if "descriptive" in tabs:
        add("distributions", plot_distributions, df, tabs["descriptive"], out)
        add("outliers", plot_boxplots, df, tabs["descriptive"], out)
    add("categoricals", plot_categoricals, df, roles, out)
    if target and task in {"classification", "regression"}:
        add("target", plot_target_distribution, df, target, task, out)
        if "target_assoc" in tabs:
            add("target_relationships", plot_target_relationships, df, tabs["target_assoc"], target, task, out)
            add("target_associations", plot_association_bars, tabs["target_assoc"], out)
            if not cfg.fast: add("pairplot", plot_pairplot, df, tabs["target_assoc"], target, task, out, cfg.seed)
    if "time" in tabs: add("time", plot_time, tabs["time"], out)
    if model:
        add("model_comparison", plot_model_comparison, model, out)
        if model["task"] == "classification": add("model_diagnostics", plot_classification_diagnostics, model, out)
        else: add("model_diagnostics", plot_regression_diagnostics, model, out)
        add("importance", plot_importance, model, out)
        if not cfg.fast: add("pdp", plot_pdp, model, out, cfg)
        add("learning_curve", plot_learning_curve, model, out)
    if ctx.get("anomalies") is not None and not ctx["anomalies"].empty:
        add("anomalies", plot_anomalies, df, ctx["anomalies"], ctx["base_numeric"], cfg, out)
    if ctx.get("seg_labels") is not None:
        add("segments", plot_clusters, df, ctx["seg_labels"], ctx["seg_tables"], ctx["base_numeric"], cfg, out)
    return charts


# FINDINGS, REPORT, OPTIONAL GEMINI SUMMARY

def build_findings(ctx: dict) -> tuple[list[str], list[str]]:
    q, task, target = ctx["quality"], ctx["task"], ctx["target"]
    st, model = ctx.get("stats_summary", {}), ctx.get("model")
    F: list[str] = []
    W: list[str] = []
    F.append(f"Analysed {q['rows']:,} rows x {q['columns']} columns from {ctx['n_files']} file(s); data-quality score {q['data_quality_score_0_100']}/100.")
    log = ctx["clean_log"]
    dup = sum(x["count"] for x in log if x["step"] == "duplicate_rows_removed")
    conv = [x["column"] for x in log if x["step"] in {"text_to_numeric", "text_to_datetime", "text_to_boolean"}]
    if dup: F.append(f"Removed {dup:,} exact duplicate rows.")
    if conv: F.append(f"Converted {len(conv)} text columns to proper types: {', '.join(conv[:8])}{'...' if len(conv) > 8 else ''}.")
    miss = st.get("missingness", {})
    if miss.get("columns_with_missing"):
        F.append(f"{miss['columns_with_missing']} columns contain missing values ({q['missing_percent_of_cells']}% of all cells).")
    if miss.get("informative_missing_columns"):
        W.append("Missingness itself predicts the target in: " + ", ".join(miss["informative_missing_columns"][:6]) +
                 ". The models receive missing-value indicators so this signal is kept.")
    if q["high_missing_columns_gt60pct"]: W.append("Columns with > 60% missing values are excluded from modelling: " + ", ".join(q["high_missing_columns_gt60pct"][:8]))
    tp = st.get("target_profile", {})
    if task == "classification" and tp:
        F.append(f"Target '{target}' has {tp['classes']} classes; minority class = {tp['minority_share_pct']}% of rows.")
        if tp["imbalance_ratio_majority_to_minority"] >= 3:
            W.append(f"Class imbalance {tp['imbalance_ratio_majority_to_minority']}:1 - accuracy is misleading; judge models by ROC-AUC / balanced accuracy / F1 (reported below).")
    elif task == "regression" and tp:
        F.append(f"Target '{target}': mean {tp['mean']:.4g}, median {tp['median']:.4g}, skew {tp['skew']:+.2f}" +
                 (f" -> a {tp['suggested_transform']} transform is suggested" if tp.get("suggested_transform") not in (None, "none") else "") + ".")
    top = st.get("top_target_associations", [])
    if top:
        F.append("Strongest univariate drivers of the target: " + ", ".join(f"{t['feature']} (effect {t['effect_size']:.2f})" for t in top[:3]) +
                 f"; {st.get('n_significant_features_fdr5pct', 0)} features significant after FDR correction.")
    if ctx.get("leaks"):
        W.append("Suspected target leakage (excluded from modelling" + ("" if not ctx["cfg"].keep_leaky else " - NOT excluded, --keep-leaky set") +
                 "): " + "; ".join(f"{l['column']} - {l['reason']}" for l in ctx["leaks"][:5]))
    if model:
        m, p = model["holdout_metrics"], model["primary_metric"]
        key = p if p != "f1_macro" else "f1"
        ci = model.get("holdout_primary_ci95", (np.nan, np.nan))
        line = f"Best model: {model['best_model']} - hold-out {key} {m.get(key, float('nan')):.3f} (95% CI {ci[0]:.3f} to {ci[1]:.3f}) on {model['n_test']:,} unseen rows"
        if "baseline_cv_primary" in model: line += f"; a naive baseline scores {model['baseline_cv_primary']:.3f}"
        F.append(line + ".")
        if "threshold" in model:
            t = model["threshold"]
            F.append(f"Tuning the decision threshold on out-of-fold data (to {t['f1_optimal_threshold_from_oof']:.2f}) moves test F1 from {t['test_f1_at_0.5']:.3f} to {t['test_f1_at_tuned']:.3f}.")
        if "baseline_cv_primary" in model and model["cv_table"].loc[model["cv_table"]["selected"], "cv_primary"].iloc[0] - model["baseline_cv_primary"] < 0.02:
            W.append("The best model barely beats the naive baseline: the available columns carry little predictive signal for this target.")
        imp = model.get("importance")
        if imp is not None and not imp.empty:
            F.append("Most important predictors (permutation on hold-out): " + ", ".join(imp["feature"].head(3)) + ".")
        W += model.get("notes", [])
    an = ctx.get("anomaly_summary", {})
    if an: F.append(f"{an['flagged_isolation_forest']:,} unusual records flagged; {an['confirmed_by_2plus_methods']:,} confirmed by at least two independent methods (see detected_anomalies.csv for the reasons).")
    sg = ctx.get("seg_summary", {})
    if sg: F.append(f"{sg['selected_clusters']} natural segments found (silhouette {sg['silhouette']:.2f}: {sg['structure']} structure).")
    if st.get("columns_drifting_between_files"): W.append("Source files differ systematically in: " + ", ".join(st["columns_drifting_between_files"][:8]) + " (possible batch effect).")
    if st.get("high_vif_features_gt10"): W.append("Strong multicollinearity (VIF > 10): " + ", ".join(st["high_vif_features_gt10"][:8]) + " - coefficients of linear models are unstable; tree models are unaffected.")
    return F, W


def write_reports(ctx: dict, charts: dict[str, Path], findings: list[str], warnings_: list[str]) -> None:
    out, cfg, q = ctx["out"], ctx["cfg"], ctx["quality"]
    tabs, model = ctx.get("stats_tables", {}), ctx.get("model")
    R = Report("Advanced Data Analytics Report")
    R.section("1. Key findings")
    R.bullets(findings)
    for w in warnings_:
        R.warn(w)
    if ctx.get("gemini_text"):
        R.text("AI executive summary (Gemini, generated only from the aggregated results):")
        R.text(ctx["gemini_text"])
    R.section("2. Data loading and cleaning")
    R.text(f"Source: {ctx['load_info'].get('method')} of {ctx['n_files']} file(s). Every cleaning action is listed below (also in tables/cleaning_log.json).")
    R.table(pd.DataFrame(ctx["clean_log"]).groupby(["step", "detail"], as_index=False)["count"].sum() if ctx["clean_log"] else pd.DataFrame(), "Cleaning actions", 40)
    R.section("3. Data quality")
    R.table(pd.DataFrame([{k: v for k, v in q.items() if not isinstance(v, list)}]).T.reset_index().rename(columns={"index": "metric", 0: "value"}), "Quality summary")
    R.table(ctx["profile"].reset_index().rename(columns={"index": "column"}), "Column profile", 40)
    R.image(charts.get("missing"), "Missing values")
    R.table(tabs.get("missingness_vs_target"), "Is missingness informative? (association of 'is missing' with the target)", 15)
    R.section("4. Feature engineering")
    if _STATE.get("fe_note"):
        R.warn(_STATE["fe_note"])
    R.bullets([f"Calendar features from date columns: {len(ctx['dt_feats'])}", f"Text statistics features: {len(ctx['txt_feats'])}",
               f"Automatically engineered features kept: {len(ctx['auto_feats'])}", f"User-defined features: {len(ctx['custom_feats'])}",
               f"Split strategy: {ctx['split'][2]}" if ctx.get("split") else ""])
    R.table(ctx.get("cand_table"), "Candidate features ranked by mutual information (training rows only)", 15)
    R.section("5. Statistical analysis")
    R.image(charts.get("distributions"), "Distributions"); R.image(charts.get("outliers"), "Outliers")
    R.image(charts.get("categoricals"), "Categorical levels"); R.image(charts.get("correlation"), "Correlation")
    R.table(tabs.get("high_corr_pairs"), "Highly correlated column pairs (|rho| >= 0.8)", 15)
    R.table(tabs.get("vif"), "Variance inflation factors", 10)
    R.image(charts.get("target"), "Target"); R.image(charts.get("target_associations"), "Associations")
    R.image(charts.get("target_relationships"), "Relationships"); R.image(charts.get("pairplot"), "Pairplot")
    R.table(tabs.get("target_assoc"), "Target associations (effect size, FDR-adjusted p, mutual information)", 20)
    R.image(charts.get("time"), "Time trend"); R.table(tabs.get("drift"), "Drift between source files", 10)
    if model:
        R.section("6. Predictive modelling")
        R.text(f"Task: {model['task']} | target: {model['target']} | split: {model['split']} | CV: {model['cv']} | predictors used: {model['n_features']}.")
        R.image(charts.get("model_comparison"), "Model comparison")
        cols = ["model", "cv_primary", "cv_primary_std", "train_primary"] + [c for c in model["cv_table"].columns if c.startswith("test_")][:5]
        R.table(model["cv_table"][[c for c in cols if c in model["cv_table"]]], "Cross-validation and hold-out results", 12)
        R.table(pd.DataFrame([model["holdout_metrics"]]).T.reset_index().rename(columns={"index": "metric", 0: "hold-out value"}), "Hold-out metrics of the selected model")
        if "tuning" in model: R.text(f"Hyper-parameter tuning improved CV {model['primary_metric']} from {model['tuning']['cv_before']:.4f} to {model['tuning']['cv_after']:.4f}: {model['tuning']['best_params']}")
        R.image(charts.get("model_diagnostics"), "Diagnostics"); R.image(charts.get("importance"), "Importance")
        R.image(charts.get("pdp"), "Partial dependence"); R.image(charts.get("learning_curve"), "Learning curve")
    if ctx.get("anomaly_summary"):
        R.section("7. Anomalies"); R.image(charts.get("anomalies"), "Anomalies")
    if ctx.get("seg_summary"):
        R.section("8. Segmentation"); R.image(charts.get("segments"), "Segments")
        R.table(ctx["seg_tables"]["profile"].reset_index().rename(columns={"index": "cluster"}), "Cluster profiles (medians)", 10)
    R.section("9. How to read this report responsibly")
    R.bullets(["Correlation, mutual information and feature importance do not establish causation.",
               "Hold-out metrics come from rows the model never saw; CV metrics drive model selection so the hold-out stays honest.",
               "p-values are FDR-adjusted (Benjamini-Hochberg) because many columns are tested at once; look at effect sizes, not only p-values.",
               "Engineered features were scored on training rows only, so the hold-out estimate is not inflated by feature selection.",
               "Review sampling bias, target definition, and whether every predictor is available at prediction time."])
    R.section("10. Reproducibility")
    R.bullets([f"Python {platform.python_version()}, pandas {pd.__version__}, scikit-learn {sklearn.__version__}, seed {cfg.seed}",
               "All settings are stored in run_config.json; rerun headless with the same flags to reproduce the results.",
               f"Parquet output: {ctx.get('parquet_status', 'n/a')}",
               f"File combination: {ctx['load_info'].get('method')}" + (f" - {ctx['load_info']['combine_note']}" if ctx["load_info"].get("combine_note") else "")])
    R.to_html(out.root / "analytics_report.html")
    R.to_markdown(out.root / "analytics_report.md", out.root)


def optional_gemini_summary(ctx: dict) -> str | None:
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        print("Gemini summary skipped: GEMINI_API_KEY is not configured.")
        return None
    try:
        from google import genai
        payload = {"quality": ctx["quality"], "statistics": {k: v for k, v in ctx.get("stats_summary", {}).items() if k != "missingness"},
                   "model": {k: v for k, v in (ctx.get("model") or {}).items() if not k.startswith("_") and k not in {"cv_table", "importance"}},
                   "findings": ctx["findings"]}
        client = genai.Client(api_key=key)
        resp = client.models.generate_content(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            contents="Write a concise executive summary of ONLY these aggregated analytics results. Separate observed facts from suggestions. "
                     "Do not invent numbers or make causal claims.\n\n" + json.dumps(json_safe(payload), indent=2)[:30000])
        text = resp.text or ""
        (ctx["out"].root / "AI_Executive_Summary.md").write_text(text, encoding="utf-8")
        print("AI executive summary saved (only aggregated results were sent; no raw rows).")
        return text
    except Exception as exc:  # noqa: BLE001
        logging.exception("Gemini summary failed: %s", exc)
        return None


# MAIN

def main(argv: list[str] | None = None) -> int:
    try:
        return _run(argv)
    except (ValueError, ImportError, OSError) as exc:  # OSError: missing/unwritable/not-a-folder paths, disk full, ...
        logging.debug("Run stopped", exc_info=True)
        print(f"\nERROR: {exc}")
        return 1


def _run(argv: list[str] | None = None) -> int:
    cfg = validate_config(config_from_args(argv))
    _STATE["interactive"] = cfg.interactive
    _STATE["fe_note"] = None
    _STATE["csv_safe"] = cfg.csv_safe
    print("=" * 74 + f"\nADVANCED DATA ANALYTICS STUDIO v{VERSION}\n" + "=" * 74)
    paths = resolve_inputs(cfg)
    out_dir = cfg.output or ask("Output folder", str(Path.cwd() / "analysis_results"))
    out = Out(Path(out_dir).expanduser().resolve())
    setup_logging(out.root)

    raw, load_info = load_datasets(paths, cfg)
    print(f"\nCombined dataset: {raw.shape[0]:,} rows x {raw.shape[1]} columns")
    target = resolve_column(raw, cfg.target, "Target") if cfg.target else None
    id_col = resolve_column(raw, cfg.id_col, "Identifier") if cfg.id_col else None
    group_col = resolve_column(raw, cfg.group_col, "Group") if cfg.group_col else None
    if _STATE["interactive"]:
        if not cfg.target:
            hint = suggest_target(raw)
            target = choose_column(raw, "Target column (type 'skip' for none)" + (f"; suggestion: {hint}" if hint else ""), hint or "", "Target")
        if not cfg.id_col:
            hint = next((c for c in raw.columns if ID_NAME_PATTERN.search(c) and raw[c].nunique() / max(len(raw), 1) > 0.9), "")
            id_col = choose_column(raw, "Identifier column to exclude (type 'skip' if none)", hint, "Identifier", show=False)
    protect = {c for c in (target, id_col) if c}

    clean, clean_log = clean_dataset(raw, protect, cfg.date_order, cfg.decimal)
    safe_to_csv(clean, out.data / "cleaned_dataset.csv", index=False)
    save_json(clean_log, out.tables / "cleaning_log.json")
    print(f"Cleaning: {len(clean_log)} actions logged; {len(raw) - len(clean):,} duplicate rows removed.")

    roles0 = classify_columns(clean, target, id_col, group_col)
    profile, quality = profile_dataset(clean, roles0)
    safe_to_csv(profile, out.tables / "data_profile.csv")
    save_json(quality, out.tables / "data_quality_summary.json")
    print(f"Data-quality score: {quality['data_quality_score_0_100']}/100 | missing cells: {quality['missing_percent_of_cells']}%")

    if target and target not in clean.columns:
        print(f"WARNING: target '{target}' disappeared during cleaning; supervised analysis disabled.")
        target = None
    task = infer_task(clean[target], cfg) if target else "none"
    if target and _STATE["interactive"]:
        task = ask(f"Detected task for '{target}': {task}. Press Enter to accept or type classification/regression", task).lower()
        task = task if task in {"classification", "regression", "none"} else infer_task(clean[target], cfg)
    if target and clean[target].notna().sum() == 0:
        print(f"WARNING: target '{target}' has no values; supervised analysis disabled.")
        task = "none"
    elif target and task == "regression" and not pd.api.types.is_numeric_dtype(clean[target]):
        print(f"WARNING: target '{target}' is not numeric, so regression is impossible; supervised analysis disabled "
              "(use --task classification or fix the column).")
        task = "none"
    if target:
        print(f"Task: {task}")
    time_col = resolve_column(clean, cfg.time_col, "Time") if cfg.time_col else None
    dts = cols_with_role(roles0, "datetime")
    if _STATE["interactive"] and not time_col and dts and task in {"classification", "regression"}:
        time_col = resolve_column(clean, ask(f"Date columns found: {', '.join(dts)}. Use one for a chronological split? (blank = random split)", ""), "Time")

    tinfo, split = None, None
    if task in {"classification", "regression"}:
        tinfo = prepare_target(clean[target], task)
        if tinfo["task"] == "classification" and len(tinfo["classes"]) < 2:
            print("Target has fewer than 2 usable classes; supervised analysis disabled.")
            task, tinfo = "none", None
        elif tinfo["task"] == "classification" and len(tinfo["classes"]) > MAX_CLASSES:
            print(f"WARNING: target '{target}' has {len(tinfo['classes'])} distinct classes (limit {MAX_CLASSES}); it looks like an "
                  "identifier or free text, so supervised analysis is disabled. Choose another target, bin it, or use --task regression.")
            task, tinfo = "none", None
        elif len(tinfo["y"]) < 40:
            print(f"Only {len(tinfo['y'])} labelled rows (< 40); modelling disabled, descriptive statistics only.")
        else:
            try:
                split = make_split(clean, tinfo, cfg, time_col, group_col)
                print(f"Split: {split[2]} -> {len(split[0]):,} train / {len(split[1]):,} test rows")
            except ValueError as exc:
                print(f"WARNING: supervised modelling disabled - {exc}")
                logging.warning("Split failed: %s", exc)
                split = None
    train_rows = split[0] if split else clean.index

    df, dt_feats = add_datetime_features(clean, roles0, time_col)
    df, txt_feats = add_text_features(df, roles0)
    roles1 = classify_columns(df, target, id_col, group_col)
    chrono = bool(split and time_col and "chronological" in split[2])
    time_values = df[time_col] if chrono else None  # chronological split => aggregates may only look backwards in time
    df, auto_feats, cand_table = run_stage("Automated feature engineering", automated_feature_engineering, df, roles1, target,
                                           task, train_rows, cfg, out, time_values, default=(df, [], pd.DataFrame()))
    df, custom_feats = run_stage("User-defined features", user_defined_feature_engineering, df, roles1, cfg, out, default=(df, []))
    roles = classify_columns(df, target, id_col, group_col)
    base_numeric = [c for c in cols_with_role(roles0, "numeric") if c in df.columns]

    ctx: dict[str, Any] = {"cfg": cfg, "out": out, "df": df, "roles": roles, "target": target, "task": task, "quality": quality,
                           "clean_log": clean_log, "profile": profile, "n_files": len(paths), "load_info": load_info,
                           "dt_feats": dt_feats, "txt_feats": txt_feats, "auto_feats": auto_feats, "custom_feats": custom_feats,
                           "cand_table": cand_table, "split": split, "base_numeric": base_numeric}

    stats_summary, stats_tables = run_stage("Statistical analysis", statistics_analysis, df, roles, target, task, cfg, out, time_col,
                                            default=({}, {}))
    ctx.update(stats_summary=stats_summary, stats_tables=stats_tables)

    leaks: list[dict] = []
    if split and tinfo:
        eligible = cols_with_role(roles, "numeric", "cat_low", "cat_high")
        leaks = run_stage("Leakage scan", detect_leakage, df, eligible, target, task, split[0], cfg, default=[]) or []
        save_json(leaks, out.tables / "suspected_leakage.json")
        for l in leaks:
            print(f"WARNING: possible target leakage in '{l['column']}': {l['reason']}")
    ctx["leaks"] = leaks

    anomalies, anomaly_summary = run_stage("Anomaly detection", anomaly_detection, df, base_numeric, cfg, out, default=(pd.DataFrame(index=df.index), {}))
    ctx.update(anomalies=anomalies, anomaly_summary=anomaly_summary)

    model = None
    if split and tinfo:
        leaky = [] if cfg.keep_leaky else [l["column"] for l in leaks]
        model = run_stage("Predictive modelling", run_modeling, df, roles, target, tinfo, split, group_col, time_col, leaky, cfg, out)
    ctx["model"] = model

    seg_labels, seg_summary, seg_tables = run_stage("Segmentation", segmentation, df, base_numeric, target, task, cfg, out, default=(None, {}, {}))
    ctx.update(seg_labels=seg_labels, seg_summary=seg_summary, seg_tables=seg_tables)

    final = df.copy()
    if not anomalies.empty:
        final = final.join(anomalies)
    if seg_labels is not None:
        final = final.join(seg_labels)
    safe_to_csv(final, out.data / "final_analytics_dataset.csv", index=False)
    ctx["parquet_status"] = write_parquet(final, out.data / "final_analytics_dataset.parquet")
    charts = run_stage("Visualisation", create_visualizations, ctx, default={}) or {}
    findings, warns = build_findings(ctx)
    ctx["findings"] = findings
    if cfg.gemini or (_STATE["interactive"] and confirm("Generate an optional Gemini AI executive summary?", False)):
        ctx["gemini_text"] = optional_gemini_summary(ctx)
    run_stage("Report writing", write_reports, ctx, charts, findings, warns)

    save_json({"version": VERSION, "config": asdict(cfg), "inputs": [str(p) for p in paths], "target": target, "task": task,
               "stages": STAGE_LOG, "parquet_output": ctx.get("parquet_status"), "split": split[2] if split else None, "python": platform.python_version(), "pandas": pd.__version__, "sklearn": sklearn.__version__,
               "numpy": np.__version__, "finished": datetime.now().isoformat(timespec="seconds")}, out.root / "run_config.json")

    print("\n" + "=" * 74 + "\nANALYSIS COMPLETED\n" + "=" * 74)
    for f in findings:
        print(" *", f)
    for w in warns:
        print(" ! WARNING:", w)
    print(f"\nOutputs in: {out.root}\n  analytics_report.html  <- open this first\n  tables/  charts/  models/  data/  run_config.json")
    print("Stage timings: " + ", ".join(f"{s['stage']} {s['seconds']}s" for s in STAGE_LOG))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nCancelled by user.")
        sys.exit(130)
    except Exception as error:
        logging.exception("Analytics pipeline stopped: %s", error)
        print(f"\nERROR: {error}")
        sys.exit(1)
        
