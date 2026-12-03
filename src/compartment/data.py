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


def write_pred_tsv(df: pd.DataFrame, preds: np.ndarray, path: str | Path) -> None:
    """UNVERIFIED submission layout (no official format file seen).  Writes ContextID plus the
    rating column(s) named like the training file.  Re-check against the Codabench trial/format
    files before the evaluation phase."""
    preds = np.asarray(preds, dtype=float)
    if df["task"].iloc[0] == "nn":
        out = pd.DataFrame({"ContextID": df["context_id"], "ModAvg": preds[:, 0], "HeadAvg": preds[:, 1]})
    else:
        out = pd.DataFrame({"ContextID": df["context_id"], "Avg": preds.reshape(-1)})
    out.to_csv(path, sep="\t", index=False, float_format="%.6f")
