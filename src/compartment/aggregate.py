"""Aggregate job.json files into per-arm tables and the kill-criterion verdict.  Pure python."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

SUBSETS = ("en-nn", "de-nn", "en-pv", "de-pv")
BAD_FLOORS = ("constant", "oracle_target_mean")  # never "light floors to beat"


def _ms(v):
    v = [x for x in v if x == x]
    if not v:
        return float("nan"), float("nan")
    return float(np.mean(v)), (float(np.std(v, ddof=1)) if len(v) > 1 else float("nan"))


def collect(out_dir):
    """arm -> subset -> {seed: metrics-dict(mean block)}.  arm = model__variant__perlang|multi."""
    arms = defaultdict(lambda: defaultdict(dict))
    for p in sorted(Path(out_dir).glob("jobs/*/job.json")):
        j = json.loads(p.read_text())
        if "pooled" not in j:
            continue
        kind = "perlang" if j["scope"] in SUBSETS else j["scope"]
        arm = f"{j['model']}__{j['variant']}__{kind}" + (f"__{j['run']}" if j.get("run") else "")
        for sub, res in j["pooled"].items():
            arms[arm][sub][j["seed"]] = res
    return arms


def arm_table(arms, metric="target_rho"):
    rows = {}
    for arm, subs in arms.items():
        row = {}
        for sub, by_seed in subs.items():
            m, s = _ms([r["mean"][metric] for r in by_seed.values()])
            row[sub] = {"mean": m, "sd": s, "n_seeds": len(by_seed), "seeds": sorted(by_seed)}
        rows[arm] = row
    return rows


def task_score(by_seed, task, metric="target_rho"):
    """Average over the two languages of the per-seed metric; returns (mean over seeds, sd over seeds, n)."""
    seeds = None
    per = {}
    for lang in ("en", "de"):
        sub = f"{lang}-{task}"
        if sub not in by_seed:
            return float("nan"), float("nan"), 0
        per[lang] = by_seed[sub]
        seeds = set(per[lang]) if seeds is None else seeds & set(per[lang])
    vals = [np.mean([per[l][s]["mean"][metric] for l in per]) for s in sorted(seeds)]
    m, sd = _ms(vals)
    return m, sd, len(vals)


def floor_task_scores(floor_summary):
    """floor_summary: {'en-nn/ridge_char_parts': {'mean_target_rho': {'mean','sd'}}, ...} (run_floors.py).
    Returns {task: (best_name, mean_over_langs, sd_over_langs_seed_avg)} among light floors."""
    best = {}
    for task in ("nn", "pv"):
        names = {k.split("/")[1] for k in floor_summary if k.startswith(("en-" + task, "de-" + task))}
        for n in sorted(names):
            if n in BAD_FLOORS:
                continue
            a, b = floor_summary.get(f"en-{task}/{n}"), floor_summary.get(f"de-{task}/{n}")
            if not a or not b:
                continue
            m = (a["mean_target_rho"]["mean"] + b["mean_target_rho"]["mean"]) / 2
            sd = (a["mean_target_rho"]["sd"] + b["mean_target_rho"]["sd"]) / 2
            if task not in best or m > best[task][1]:
                best[task] = (n, m, sd)
    return best


def kill_check(arms, floor_summary, require_seeds=3, ft_prefix=None):
    """Kill criterion (cycles.md C1): the best FINE-TUNED arm (not frozen) must beat the best light floor by
    more than 1 seed SD on grouped-CV target-level Spearman (language-averaged), per task (NN, PV).
    Verdict PARK if it fails for BOTH tasks; per-task results are reported either way."""
    fl = floor_task_scores(floor_summary)
    res = {"floors": {t: {"name": v[0], "mean": v[1], "sd": v[2]} for t, v in fl.items()}, "tasks": {}}
    for task in ("nn", "pv"):
        cands = []
        for arm, subs in arms.items():
            if "__frozen__" in arm:
                continue
            m, sd, n = task_score(subs, task)
            need = 2 if "large" in arm else require_seeds   # xlmr-large only gets 2 seeds in session 1 and 1 in session 2
            if n >= need and m == m:
                cands.append((m, sd, n, arm))
        if not cands or task not in fl:
            res["tasks"][task] = {"status": "NO_DATA"}
            continue
        m, sd, n, arm = max(cands)
        fname, fm, fsd = fl[task]
        margin = max(sd if sd == sd else 0.0, fsd if fsd == fsd else 0.0)
        res["tasks"][task] = {"best_arm": arm, "enc_mean": m, "enc_sd": sd, "n_seeds": n, "floor": fname,
                              "floor_mean": fm, "floor_sd": fsd, "gain": m - fm, "margin_1sd": margin,
                              "beats": bool(m - fm > margin)}
    st = [v.get("status") == "NO_DATA" for v in res["tasks"].values()]
    beats = [v.get("beats") for v in res["tasks"].values() if "beats" in v]
    if all(st):
        res["verdict"] = "NO_DATA"
    elif any(st):
        res["verdict"] = "INCONCLUSIVE: one task has no usable fine-tuned arm (NO_DATA); do not park fine-tuning on the other task alone"
    elif not any(beats):
        res["verdict"] = "KILL: fine-tuning does not beat the best light floor by >1 seed SD for NN and PV -> park fine-tuning, write up floors"
    else:
        res["verdict"] = "CONTINUE for " + ",".join(t for t, v in res["tasks"].items() if v.get("beats"))
    return res


def markdown(arms, floor_summary, kill):
    L = ["| arm | " + " | ".join(SUBSETS) + " |", "|---|" + "---|" * len(SUBSETS)]
    for arm, row in sorted(arm_table(arms).items()):
        L.append(f"| {arm} | " + " | ".join(
            f"{row[s]['mean']:.3f}±{row[s]['sd']:.3f} (n={row[s]['n_seeds']})" if s in row else "-" for s in SUBSETS) + " |")
    for k in sorted(floor_summary):
        pass
    L.append("")
    L.append("KILL CHECK: " + kill["verdict"])
    return "\n".join(L)
