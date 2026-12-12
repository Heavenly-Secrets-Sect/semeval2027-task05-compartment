"""Loader and validator for the ComPartMENT training TSVs.

Raw columns
  NN: ContextID Compound Mod Head ModAvg ModStd HeadAvg HeadStd Context
  PV: ContextID ParticleVerb Base Particle Avg Std Context
Unified frame (one row per context): lang, task, context_id, target, part1, part2,
text, y1 (+ y2 for NN), s1 (+ s2).  For NN y1=modifier rating, y2=head rating;
for PV y1=rating and y2/s2 are NaN.  `part1/part2` = Mod/Head or Base/Particle.
"""
from __future__ import annotations

import csv
import html
import io
import os
from pathlib import Path

import numpy as np
import pandas as pd

LANGS = ("en", "de")
TASKS = ("nn", "pv")
NN_COLS = ["ContextID", "Compound", "Mod", "Head", "ModAvg", "ModStd", "HeadAvg", "HeadStd", "Context"]
PV_COLS = ["ContextID", "ParticleVerb", "Base", "Particle", "Avg", "Std", "Context"]
RATING_RANGE = (0.0, 5.0)
# Row counts stated in the Codabench page (STATUS.md) and confirmed on the files.
EXPECTED_ROWS = {("en", "nn"): 3480, ("en", "pv"): 1557, ("de", "nn"): 3298, ("de", "pv"): 1490}


def default_data_dir() -> Path:
    env = os.environ.get("COMPARTMENT_DATA")
    if env:
        return Path(env)
    here = Path(__file__).resolve().parents[2]
    for cand in (here / "data" / "files" / "train", here / "data" / "train"):
        if cand.exists():
            return cand
    return here / "data" / "files" / "train"


def read_raw(path: str | Path, task: str) -> pd.DataFrame:
    cols = NN_COLS if task == "nn" else PV_COLS
    # quoting=QUOTE_NONE: the contexts contain stray double quotes ("" patterns).
    df = pd.read_csv(path, sep="\t", quoting=csv.QUOTE_NONE, dtype={"ContextID": str},
                     keep_default_na=False, encoding="utf-8")
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}; got {list(df.columns)}")
    return df[cols].copy()


def to_unified(raw: pd.DataFrame, lang: str, task: str, unescape: bool = True) -> pd.DataFrame:
    if task == "nn":
        out = pd.DataFrame({
            "lang": lang, "task": task, "context_id": raw["ContextID"].astype(str),
            "target": raw["Compound"], "part1": raw["Mod"], "part2": raw["Head"],
            "text": raw["Context"],
            "y1": pd.to_numeric(raw["ModAvg"], errors="coerce"),
            "y2": pd.to_numeric(raw["HeadAvg"], errors="coerce"),
            "s1": pd.to_numeric(raw["ModStd"], errors="coerce"),
            "s2": pd.to_numeric(raw["HeadStd"], errors="coerce"),
        })
    else:
        out = pd.DataFrame({
            "lang": lang, "task": task, "context_id": raw["ContextID"].astype(str),
            "target": raw["ParticleVerb"], "part1": raw["Base"], "part2": raw["Particle"],
            "text": raw["Context"],
            "y1": pd.to_numeric(raw["Avg"], errors="coerce"), "y2": np.nan,
            "s1": pd.to_numeric(raw["Std"], errors="coerce"), "s2": np.nan,
        })
    if unescape:
        out["text"] = out["text"].map(html.unescape)
    return out.reset_index(drop=True)


def load(lang: str, task: str, data_dir: str | Path | None = None, unescape: bool = True) -> pd.DataFrame:
    d = Path(data_dir) if data_dir else default_data_dir()
    return to_unified(read_raw(d / f"{lang}-{task}-train.tsv", task), lang, task, unescape)


def load_all(data_dir: str | Path | None = None, unescape: bool = True) -> dict[tuple[str, str], pd.DataFrame]:
    return {(l, t): load(l, t, data_dir, unescape) for l in LANGS for t in TASKS}


def validate(df: pd.DataFrame, expected_rows: int | None = None) -> list[str]:
    """Return a list of problems (empty list = OK)."""
    p: list[str] = []
    if expected_rows is not None and len(df) != expected_rows:
        p.append(f"row count {len(df)} != expected {expected_rows}")
    ycols = ["y1"] + (["y2"] if df["task"].iloc[0] == "nn" else [])
    for c in ycols:
        v = df[c]
        if v.isna().any():
            p.append(f"{c}: {int(v.isna().sum())} NaN ratings")
        if ((v < RATING_RANGE[0]) | (v > RATING_RANGE[1])).any():
            p.append(f"{c}: values outside {RATING_RANGE}")
    if df["context_id"].duplicated().any():
        p.append(f"{int(df['context_id'].duplicated().sum())} duplicated ContextID")
    if (df["text"].str.strip() == "").any():
        p.append("empty context text")
    if (df["target"].str.strip() == "").any():
        p.append("empty target")
    return p


# ------------------------------------------------------------------ test / trial inputs and the official submission file
# Official format (Codabench 17971, Data page "Submission format", read 2026-12-12): one zip of
# `[language]-[task]-pred.tsv` files, NO header, tab-separated; NN: ContextID, modifier prediction, head prediction;
# PV: ContextID, single prediction.  Test files have the training columns minus every *Avg / *Std column.
ID_COLS = {"nn": ["ContextID", "Compound", "Mod", "Head", "Context"], "pv": ["ContextID", "ParticleVerb", "Base", "Particle", "Context"]}
GOLD_COLS = {"nn": ["ModAvg", "HeadAvg"], "pv": ["Avg"]}


def pred_filename(lang: str, task: str) -> str:
    if lang not in LANGS or task not in TASKS:
        raise ValueError(f"unknown set {lang}-{task}")
    return f"{lang}-{task}-pred.tsv"


def read_input(path: str | Path, lang: str, task: str, unescape: bool = True) -> pd.DataFrame:
    """Read a trial/test (or train) file into the unified frame.  Gold columns are optional (absent in test):
    y1/y2 are NaN then.  Same quoting/unescaping as the training loader."""
    df = pd.read_csv(path, sep="\t", quoting=csv.QUOTE_NONE, dtype={"ContextID": str}, keep_default_na=False,
                     encoding="utf-8")
    missing = [c for c in ID_COLS[task] if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}; got {list(df.columns)}")
    raw = df.copy()
    for c in NN_COLS if task == "nn" else PV_COLS:
        if c not in raw.columns:
            raw[c] = np.nan
    out = to_unified(raw[NN_COLS if task == "nn" else PV_COLS], lang, task, unescape)
    if out["context_id"].duplicated().any():
        raise ValueError(f"{path}: duplicated ContextID")
    return out


def find_inputs(d: str | Path, split: str | None = None) -> dict[tuple[str, str], Path]:
    """Find `<lang>-<task>-<split>.tsv` files under d (recursively; any split name when split is None, never
    `train` or `pred`).  Raises on two candidates for one set."""
    found: dict[tuple[str, str], Path] = {}
    for p in sorted(Path(d).rglob("*.tsv")):
        parts = p.stem.split("-")
        if len(parts) < 3 or parts[0] not in LANGS or parts[1] not in TASKS or p.name.startswith("."):
            continue
        sp = "-".join(parts[2:])
        if sp in ("train", "pred") or (split is not None and sp != split):
            continue
        k = (parts[0], parts[1])
        if k in found:
            raise ValueError(f"two input files for {k[0]}-{k[1]}: {found[k]} and {p}")
        found[k] = p
    return found


def write_pred_tsv(df: pd.DataFrame, preds: np.ndarray, path: str | Path) -> None:
    """Write one official prediction file: NO header, tab-separated, one line per row of df in df order.
    NN: ContextID<TAB>modifier<TAB>head; PV: ContextID<TAB>prediction.  preds: (n, 2) for NN, (n,) / (n, 1) / (n, 2)
    for PV (column 0 is used)."""
    preds = np.asarray(preds, dtype=float)
    if preds.ndim == 1:
        preds = preds[:, None]
    if len(preds) != len(df):
        raise ValueError(f"{len(preds)} predictions for {len(df)} rows")
    nn = df["task"].iloc[0] == "nn"
    cols = preds[:, :2] if nn else preds[:, :1]
    if nn and cols.shape[1] != 2:
        raise ValueError("NN needs two prediction columns (modifier, head)")
    if not np.isfinite(cols).all():
        raise ValueError("non-finite predictions")
    ids = df["context_id"].astype(str).tolist()
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for cid, row in zip(ids, cols):
            fh.write("\t".join([cid] + [f"{v:.6f}" for v in row]) + "\n")
