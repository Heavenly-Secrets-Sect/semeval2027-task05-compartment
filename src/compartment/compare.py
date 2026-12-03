"""Cross-run tables and paired bootstrap by target.  Pure python (numpy/pandas/scipy), CPU seconds.

Input: one or more result dirs holding jobs/<id>/{job.json, oof.npy, rows.csv[, oof_prior.npy, oof_dev.npy]}
(C1 zips and C2 zips, unzipped), plus the gold training files (joined on lang, task, context_id).
Arm key = <model>__<variant>__<perlang | multi | nn-multi | pv-multi | en2de | de2en>[__<run>].
Per arm and set: every metric (target_rho, context_rho, within_rho, within_r_dev, rmse) as mean +- SD over seeds
(NN = mean of the modifier and head outputs), and avg4 per seed over the four sets.
PD jobs also yield derived arms (post hoc, CPU): <arm>_lam0 (prior only), <arm>_lam05 (prior + 0.5 dev),
<arm>_priororacle (GOLD target mean + predicted deviation: upper bound of the deviation head, not a system).
Paired bootstrap: resample targets with replacement (same targets for both arms), metric of an arm on a resample =
mean over that arm's seeds; report mean difference A-B, 95% percentile CI and P(diff <= 0).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .metrics import score_frame

SUBS = ("en-nn", "de-nn", "en-pv", "de-pv")
METRICS = ("target_rho", "context_rho", "within_rho", "within_r_dev", "rmse")
BOOT_METRICS = ("target_rho", "context_rho", "within_rho", "rmse")


def load_gold(data_dir) -> pd.DataFrame:
    from . import data as D
    g = pd.concat(D.load_all(data_dir).values(), ignore_index=True)
    return g[["lang", "task", "context_id", "target", "y1", "y2"]]


def arm_key(j: dict) -> str:
    sc = j["scope"]
    kind = "perlang" if sc in SUBS else sc
    return f"{j['model']}__{j['variant']}__{kind}" + (f"__{j['run']}" if j.get("run") else "")


def load_runs(dirs, gold: pd.DataFrame, log=print):
    """-> runs[arm][subset][seed] = (df with target,y1,y2,task ; P (n,2)).  Later dirs override earlier duplicates."""
    runs = defaultdict(lambda: defaultdict(dict))
    gold = gold.assign(context_id=gold["context_id"].astype(str))
    for d in dirs:
        for p in sorted(Path(d).glob("**/jobs/*/job.json")):
            j = json.loads(p.read_text())
            if "pooled" not in j or not (p.parent / "rows.csv").exists() or not (p.parent / "oof.npy").exists():
                continue
            rows = pd.read_csv(p.parent / "rows.csv", dtype={"context_id": str})
            P = np.load(p.parent / "oof.npy")
            prior = np.load(p.parent / "oof_prior.npy") if (p.parent / "oof_prior.npy").exists() else None
            dev = np.load(p.parent / "oof_dev.npy") if (p.parent / "oof_dev.npy").exists() else None
            m = rows.reset_index().merge(gold.drop(columns=["target"]), on=["lang", "task", "context_id"], how="left")
            if m["y1"].isna().any():
                log(f"WARN {p}: {int(m['y1'].isna().sum())} rows without gold, skipped"); continue
            m = m.sort_values("index")
            key = arm_key(j)
            for (l, t), sub in m.groupby(["lang", "task"]):
                ix = sub["index"].to_numpy()
                s = f"{l}-{t}"
                df = sub[["task", "target", "y1", "y2"]].reset_index(drop=True)
                if j["seed"] in runs[key][s]:
                    log(f"WARN duplicate {key} {s} s{j['seed']} (kept the later one from {p.parent})")
                runs[key][s][j["seed"]] = (df, P[ix])
                if prior is not None:
                    tm = df.groupby("target")[["y1", "y2"]].transform("mean").to_numpy()
                    runs[key + "_lam0"][s][j["seed"]] = (df, prior[ix])
                    runs[key + "_lam05"][s][j["seed"]] = (df, prior[ix] + 0.5 * dev[ix])
                    runs[key + "_priororacle"][s][j["seed"]] = (df, np.nan_to_num(tm) + dev[ix])
    return runs


def _nout(df):
    return 2 if df["task"].iloc[0] == "nn" else 1


def arm_tables(runs):
    """{arm: {subset|'avg4': {metric: {'mean','sd','n'}}}}"""
    out = {}
    for arm, subs in runs.items():
        res, per_seed = {}, defaultdict(dict)
        for s, by_seed in subs.items():
            vals = defaultdict(list)
            for seed, (df, P) in sorted(by_seed.items()):
                sc = score_frame(df, P[:, :_nout(df)])["mean"]
                for m in METRICS:
                    vals[m].append(sc[m]); per_seed[seed][(s, m)] = sc[m]
            res[s] = {m: _msd(v) for m, v in vals.items()}
        full = [sd for sd, d in per_seed.items() if all((s, "target_rho") in d for s in SUBS)]
        if full:
            res["avg4"] = {m: _msd([np.mean([per_seed[sd][(s, m)] for s in SUBS]) for sd in full]) for m in METRICS}
        out[arm] = res
    return out


def _msd(v):
    v = [x for x in v if x == x]
    if not v:
        return {"mean": float("nan"), "sd": float("nan"), "n": 0}
    return {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"), "n": len(v)}


# ------------------------------------------------------------------ bootstrap
def _spear(a, b):
    if np.ptp(a) == 0:
        return np.nan
    if np.ptp(b) == 0:
        return 0.0
    ra, rb = rankdata(a), rankdata(b)
    ra -= ra.mean(); rb -= rb.mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else np.nan


def _prep(by_seed, targets):
    """Per seed, per output: per-target arrays aligned to `targets`."""
    out = []
    for seed, (df, P) in sorted(by_seed.items()):
        tix = {t: i for i, t in enumerate(targets)}
        g = df["target"].map(tix).to_numpy()
        rows_of = [np.where(g == i)[0] for i in range(len(targets))]
        outs = []
        for c, yc in enumerate(["y1", "y2"][:_nout(df)]):
            y = df[yc].to_numpy(float); p = P[:, c].astype(float)
            gm = np.array([y[r].mean() for r in rows_of]); pm = np.array([p[r].mean() for r in rows_of])
            wr = np.array([(_spear(y[r], p[r]) if len(r) >= 3 else np.nan) for r in rows_of])
            sse = np.array([((y[r] - p[r]) ** 2).sum() for r in rows_of]); n = np.array([len(r) for r in rows_of])
            outs.append({"y": y, "p": p, "rows": rows_of, "gm": gm, "pm": pm, "wr": wr, "sse": sse, "n": n})
        out.append(outs)
    return out


def _metric(prep, idx, metric):
    vals = []
    for outs in prep:
        v = []
        for o in outs:
            if metric == "target_rho":
                v.append(_spear(o["gm"][idx], o["pm"][idx]))
            elif metric == "within_rho":
                w = o["wr"][idx]; v.append(np.nanmean(w) if np.isfinite(w).any() else np.nan)
            elif metric == "rmse":
                v.append(np.sqrt(o["sse"][idx].sum() / o["n"][idx].sum()))
            else:  # context_rho
                r = np.concatenate([o["rows"][i] for i in idx])
                v.append(_spear(o["y"][r], o["p"][r]))
        vals.append(np.nanmean(v))
    return float(np.nanmean(vals))


def paired_bootstrap(by_seed_a, by_seed_b, n_boot=1000, seed=0, metrics=BOOT_METRICS):
    ta = set().union(*[set(df["target"]) for df, _ in by_seed_a.values()])
    tb = set().union(*[set(df["target"]) for df, _ in by_seed_b.values()])
    targets = sorted(ta & tb)
    if len(targets) < 5:
        return None
    pa, pb = _prep(by_seed_a, targets), _prep(by_seed_b, targets)
    rng = np.random.RandomState(seed)
    full = np.arange(len(targets))
    samples = [rng.randint(0, len(targets), len(targets)) for _ in range(n_boot)]
    res = {"n_targets": len(targets), "seeds_a": sorted(by_seed_a), "seeds_b": sorted(by_seed_b)}
    for m in metrics:
        obs = _metric(pa, full, m) - _metric(pb, full, m)
        d = np.array([_metric(pa, s, m) - _metric(pb, s, m) for s in samples])
        d = d[np.isfinite(d)]
        res[m] = {"diff": obs, "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)),
                  "p_le0": float((d <= 0).mean())}
    return res


def full_report(runs, pairs, n_boot=1000):
    rep = {"tables": arm_tables(runs), "bootstrap": {}}
    for a, b in pairs:
        if a not in runs or b not in runs:
            continue
        for s in SUBS:
            if s in runs[a] and s in runs[b]:
                r = paired_bootstrap(runs[a][s], runs[b][s], n_boot)
                if r:
                    rep["bootstrap"][f"{a} vs {b} | {s}"] = r
    return rep


def markdown(rep) -> str:
    T = rep["tables"]
    L = ["| arm | " + " | ".join(SUBS) + " | avg4 | ctx avg4 | within avg4 | rmse avg4 |", "|---|" + "---|" * 8]
    f = lambda d: f"{d['mean']:.3f}±{d['sd']:.3f} (n={d['n']})" if d and d["n"] else "-"
    for arm in sorted(T):
        r = T[arm]
        L.append(f"| {arm} | " + " | ".join(f(r.get(s, {}).get("target_rho")) for s in SUBS) + " | " +
                 " | ".join(f(r.get("avg4", {}).get(m)) for m in ("target_rho", "context_rho", "within_rho", "rmse")) + " |")
    L += ["", "Per-set metrics (mean±SD over seeds): see report.json `tables`.", "",
          "| paired bootstrap by target (A - B) | " + " | ".join(BOOT_METRICS) + " |", "|---|" + "---|" * len(BOOT_METRICS)]
    for k, r in rep.get("bootstrap", {}).items():
        L.append(f"| {k} (targets {r['n_targets']}) | " + " | ".join(
            f"{r[m]['diff']:+.3f} [{r[m]['lo']:+.3f},{r[m]['hi']:+.3f}]" for m in BOOT_METRICS) + " |")
    return "\n".join(L)
