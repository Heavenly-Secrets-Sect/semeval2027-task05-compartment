"""Official metric definitions, reimplemented from the Codabench 17971 Evaluation page (read 2026-12-12); the
organisers' scoring program itself (Starting Kit, login) was NOT read, so details below marked [U] may differ.

Per subtask/language combination (en-nn-mod, en-nn-head, en-pv, de-nn-mod, de-nn-head, de-pv):
  spearman  (MAIN)   Spearman rho between system and gold ratings over ALL instances (sentences) of the combination
  ctxvar_rho          per target, SD of the system ratings across its sentences and SD of the gold ratings; Spearman
                      between the two SD vectors over targets  [U: SD ddof (we use ddof=1, pandas default); targets with
                      one sentence (SD undefined) are dropped]
  rmse                root mean squared error over instances
Overall: the plain mean of each metric over the combinations present (6 for a full submission).
Our PROTOCOL proxy `target_rho` (Spearman of per-target means) is reported next to it, never instead of it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

METRICS = ("spearman", "ctxvar_rho", "rmse")


def _sp(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    if len(a) < 2 or np.ptp(a) == 0:
        return float("nan")
    if np.ptp(b) == 0:
        return 0.0
    return float(spearmanr(a, b)[0])


def score_output(targets, gold, pred) -> dict:
    df = pd.DataFrame({"g": np.asarray(targets), "y": np.asarray(gold, float), "p": np.asarray(pred, float)})
    sd = df.groupby("g")[["y", "p"]].std(ddof=1).dropna()
    tm = df.groupby("g")[["y", "p"]].mean()
    return {"spearman": _sp(df["y"], df["p"]), "ctxvar_rho": _sp(sd["y"], sd["p"]),
            "rmse": float(np.sqrt(np.mean((df["y"] - df["p"]) ** 2))), "target_rho_proxy": _sp(tm["y"], tm["p"]),
            "n": int(len(df)), "n_targets": int(df["g"].nunique())}


def combos(lang: str, task: str):
    return [(f"{lang}-nn-mod", 0), (f"{lang}-nn-head", 1)] if task == "nn" else [(f"{lang}-pv", 0)]


def score_sets(frames: dict, preds: dict) -> dict:
    """frames {(l,t): unified df with gold y1/y2}, preds {(l,t): (n,2)} -> {combo: metrics, 'mean': metrics}."""
    out = {}
    for (l, t), df in sorted(frames.items()):
        P = np.asarray(preds[(l, t)], float)
        if P.ndim == 1:
            P = P[:, None]
        for name, c in combos(l, t):
            y = df["y1" if c == 0 else "y2"].to_numpy(float)
            if not np.isfinite(y).all():
                continue  # no gold (test): nothing to score
            out[name] = score_output(df["target"].to_numpy(), y, P[:, c])
    if out:
        keys = ("spearman", "ctxvar_rho", "rmse", "target_rho_proxy")
        n = len(out)
        out["mean"] = {k: float(np.nanmean([v[k] for v in out.values()])) for k in keys}
        out["mean"]["n_combos"] = n
    return out


def fmt(res: dict) -> str:
    rows = ["| combo | spearman (official main) | ctxvar_rho | rmse | target_rho (proxy) | n |", "|---|---|---|---|---|---|"]
    for k, v in res.items():
        rows.append(f"| {k} | {v['spearman']:.4f} | {v['ctxvar_rho']:.4f} | {v['rmse']:.4f} | {v['target_rho_proxy']:.4f} "
                    f"| {v.get('n', v.get('n_combos', ''))} |")
    return "\n".join(rows)
