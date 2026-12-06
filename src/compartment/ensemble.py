"""OOF ensembles of fine-tuned arms (C3, pre-registered in PROTOCOL.md).  Pure numpy/pandas, CPU seconds.

For every (set, seed) and every outer fold f: the weight vector w (simplex grid, step STEP) is chosen to maximise
target_rho (NN: mean over the two outputs) of sum_a w_a * OOF_a on the rows of the OTHER folds (train folds only;
the gold of fold f is never read), then applied to fold f.  Arms are paired by seed (same seed = same folds).
Secondary reading (no selection): the plain mean (`_avg`).
Output: job dirs (job.json, oof.npy, rows.csv) for compare.load_runs, model "ens", scope "multi".
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import cv
from .metrics import score_frame

STEP = 0.05
KEY = ["lang", "task", "context_id"]


def simplex_grid(n: int, step: float = STEP):
    m = int(round(1 / step))
    for c in itertools.product(range(m + 1), repeat=n - 1):
        if sum(c) <= m:
            yield np.array(list(c) + [m - sum(c)], float) / m


def _rho(df, P):
    nout = 2 if df["task"].iloc[0] == "nn" else 1
    return score_frame(df, P[:, :nout])["mean"]["target_rho"]


def choose_weights(df, Ps, rows, step=STEP):
    best, bw = -9.0, None
    sub = df.iloc[rows].reset_index(drop=True)
    for w in simplex_grid(len(Ps), step):
        r = _rho(sub, sum(wi * P[rows] for wi, P in zip(w, Ps)))
        if r == r and r > best + 1e-12:
            best, bw = r, w
    return bw if bw is not None else np.full(len(Ps), 1 / len(Ps))


def ensemble_set(df, Ps, seed, k=cv.K, step=STEP):
    """df: one (lang, task) gold frame; Ps: list of (n, 2) OOF arrays aligned to df.  -> (oof, weights per fold)."""
    folds = cv.group_folds(df["target"].to_numpy(), k, seed)
    out = np.zeros_like(Ps[0]); W = {}
    for f in range(k):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        w = choose_weights(df, Ps, tr, step)
        out[te] = sum(wi * P[te] for wi, P in zip(w, Ps))
        W[f] = [float(x) for x in w]
    return out, W


def load_job_oof(job_dir, gold: pd.DataFrame):
    """job_dir: one job dir, or (c4) a list of per-language job dirs of one seed (e.g. gbm_ctx en-nn/de-nn/en-pv/de-pv),
    concatenated into one member aligned on (lang, task, context_id)."""
    dirs = [Path(d) for d in job_dir] if isinstance(job_dir, (list, tuple)) else [Path(job_dir)]
    rows = pd.concat([pd.read_csv(d / "rows.csv", dtype={"context_id": str}) for d in dirs], ignore_index=True)
    P = np.concatenate([np.load(d / "oof.npy") for d in dirs], 0)
    return rows.assign(_i=np.arange(len(rows))), P


def build(arms: dict, gold: pd.DataFrame, out_dir, name: str, seeds, log=print, step=STEP):
    """arms: {arm_label: {seed: job_dir | [per-language job dirs]}}; the FIRST arm must cover all four sets.  Writes ens__<name>__multi__s<seed> and ..._avg jobs."""
    from .stage import finalize_job
    gold = gold.assign(context_id=gold["context_id"].astype(str))
    written = []
    for seed in seeds:
        if not all(seed in a for a in arms.values()):
            log(f"ensemble {name} s{seed}: missing arm(s), skipped"); continue
        loaded = [load_job_oof(a[seed], gold) for a in arms.values()]
        base = gold.merge(loaded[0][0][KEY + ["_i"]], on=KEY, how="inner")
        Ps = []
        for rows, P in loaded:
            m = base[KEY].merge(rows[KEY + ["_i"]], on=KEY, how="left")
            if m["_i"].isna().any():
                raise ValueError(f"ensemble {name} s{seed}: rows do not align")
            Ps.append(P[m["_i"].astype(int).to_numpy()])
        df = base.drop(columns=["_i"]).reset_index(drop=True)
        oof, oof_avg, weights = np.zeros_like(Ps[0]), np.zeros_like(Ps[0]), {}
        for (l, t), sub in df.groupby(["lang", "task"]):
            ix = sub.index.to_numpy()
            sdf = df.iloc[ix].reset_index(drop=True)
            o, W = ensemble_set(sdf, [P[ix] for P in Ps], seed, step=step)
            oof[ix] = o; oof_avg[ix] = np.mean([P[ix] for P in Ps], 0); weights[f"{l}-{t}"] = W
        for variant, O, extra in ((name, oof, {"weights": weights}), (name + "_avg", oof_avg, {})):
            job = {"id": f"ens__{variant}__multi__s{seed}", "model": "ens", "variant": variant, "scope": "multi",
                   "seed": seed}
            finalize_job(job, df, None, {0: (np.arange(len(df)), O)}, {}, out_dir,
                         {"kind": "ensemble", "members": list(arms), "selection": "simplex grid on train folds", **extra})
            written.append(job["id"])
        log(f"ensemble {name} s{seed}: weights {json.dumps(weights)[:300]}")
    return written
