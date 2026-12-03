"""Metrics.  ALL DEFINITIONS UNVERIFIED against the official scorer (Codabench page not read
for the scorer details): Spearman (main), context-variance correlation, RMSE.  We report:
  target_rho   Spearman between per-target mean prediction and per-target mean gold
  context_rho  Spearman over all contexts pooled
  within_rho   mean over targets (>=3 contexts, non-constant gold and pred) of the Spearman across
               that target's contexts  (candidate reading of "context-variance correlation")
  within_r_dev Pearson over all contexts of (pred - target mean pred) vs (gold - target mean gold)
               (second candidate reading; also pooled)
  rmse         over contexts
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def _rho(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0:  # constant gold: undefined
        return float("nan")
    if np.ptp(b) == 0:  # constant prediction carries no rank information: 0 by convention
        return 0.0
    return float(spearmanr(a, b)[0])


def _nm(v):
    v = [x for x in v if x == x]
    return float(np.mean(v)) if v else float("nan")


def score(groups, y, p) -> dict:
    g = np.asarray(groups)
    df = pd.DataFrame({"g": g, "y": np.asarray(y, float), "p": np.asarray(p, float)})
    tm = df.groupby("g")[["y", "p"]].mean()
    out = {"target_rho": _rho(tm["y"], tm["p"]), "context_rho": _rho(df["y"], df["p"]),
           "rmse": float(np.sqrt(np.mean((df["y"] - df["p"]) ** 2)))}
    ws = []
    for _, d in df.groupby("g"):
        if len(d) >= 3:
            r = _rho(d["y"], d["p"])
            if not np.isnan(r):
                ws.append(r)
    out["within_rho"] = float(np.mean(ws)) if ws else float("nan")
    out["within_rho_ntargets"] = len(ws)
    dy = df["y"] - df.groupby("g")["y"].transform("mean")
    dp = df["p"] - df.groupby("g")["p"].transform("mean")
    out["within_r_dev"] = float(pearsonr(dy, dp)[0]) if dy.std() > 0 and dp.std() > 0 else (0.0 if dy.std() > 0 else float("nan"))
    return out


def score_frame(df: pd.DataFrame, P: np.ndarray) -> dict:
    """df unified frame, P (n,) for PV or (n,2) for NN.  Returns {'y1':{...},'y2':{...},'mean':{...}}."""
    P = np.asarray(P, float)
    if P.ndim == 1:
        P = P[:, None]
    res = {"y1": score(df["target"], df["y1"], P[:, 0])}
    if df["task"].iloc[0] == "nn":
        res["y2"] = score(df["target"], df["y2"], P[:, 1])
        res["mean"] = {k: _nm([res["y1"][k], res["y2"][k]]) for k in res["y1"]}
    else:
        res["mean"] = dict(res["y1"])
    return res


def mean_sd(vals) -> tuple[float, float]:
    v = np.asarray([x for x in vals if x == x], float)
    return (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else float("nan")) if len(v) else (float("nan"),) * 2
