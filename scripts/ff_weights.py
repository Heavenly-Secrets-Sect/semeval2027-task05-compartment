"""Ingest-time (CPU, seconds): dev check of the final-system candidates on the all-target CV OOF + the final-system
switch.  Run at the c4-r1 ingest, after H4 is decided by scripts/compare_runs.py (PROTOCOL rule).
  python3 -I scripts/ff_weights.py --runs <unzipped C2/C3/C4 dirs> [--data DIR] [--h4 supported|not_supported --write]
Per set: w = [w_mdeberta, w_xlmr-large] on the simplex grid 0.05 maximising the mean over the 8 seeds of target_rho
(NN: mean of modifier and head) of w . OOF on ALL targets (pre-registered objective; ties go to the larger mdeberta
weight = cheaper).  These weights are applied to the final-fit models at test time.  Reported for mdeberta alone,
xlmr-large alone, the equal-weight mean and the chosen weights: our proxy target_rho (mean +- SD over seeds) next to
the OFFICIAL main metric (Spearman over all sentences, per combination en-nn-mod / en-nn-head / en-pv / de-*,
compartment/official.py), the context-variance correlation and RMSE.  The chosen-weight row is IN-SAMPLE (weights
picked on the same OOF): the honest CV number for the ensemble is the nested H4 reading of scripts/ensemble_oof.py.
--write updates configs/ff_final_system.json: system = ens_mdeb_xlmrl if --h4 supported else mdeberta (PROTOCOL)."""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compartment import compare as C, data as D, ensemble as E, ff, official as O  # noqa: E402
from compartment.metrics import score_frame  # noqa: E402

MEMBER_KEYS = {"mdeberta": ("mdeberta__ft_mdeb_span__multi", "mdeberta__span__multi"),
               "xlmr-large": ("xlmr-large__span__multi",)}
SETS = [(l, t) for l, t in ff.SUBSETS]


def find_members(dirs):
    found = defaultdict(dict)
    for d in dirs:
        for p in sorted(Path(d).glob("**/jobs/*/job.json")):
            j = json.loads(p.read_text())
            if j.get("run") or "pooled" not in j:
                continue
            for m, keys in MEMBER_KEYS.items():
                if C.arm_key(j) in keys:
                    found[m][j["seed"]] = p.parent
    return found


def aligned(found, gold, seeds):
    """-> gold multi frame, {member: {seed: (n,2) OOF aligned to it}}"""
    base = None
    out = defaultdict(dict)
    for m in ff.SYSTEMS["ens_mdeb_xlmrl"]:
        for s in seeds:
            rows, P = E.load_job_oof(found[m][s], gold)
            if base is None:
                base = gold.merge(rows[E.KEY + ["_i"]], on=E.KEY, how="inner").drop(columns=["_i"]).reset_index(drop=True)
            mm = base[E.KEY].merge(rows[E.KEY + ["_i"]], on=E.KEY, how="left")
            if mm["_i"].isna().any():
                raise SystemExit(f"{m} s{s}: rows do not align with the gold")
            out[m][s] = P[mm["_i"].astype(int).to_numpy()]
    return base, out


def set_rows(df, l, t):
    return np.where((df["lang"] == l) & (df["task"] == t))[0]


def target_rho(sub, P):
    t = sub["task"].iloc[0]
    return score_frame(sub, P if t == "nn" else P[:, :1])["mean"]["target_rho"]


def choose(df, oof, seeds, step=E.STEP):
    W = {}
    for l, t in SETS:
        ix = set_rows(df, l, t); sub = df.iloc[ix].reset_index(drop=True)
        best, bw = -9.0, None
        for k in range(int(round(1 / step)), -1, -1):          # w_mdeberta from 1.0 down: ties keep more mdeberta
            w = np.array([k * step, 1 - k * step])
            r = np.mean([target_rho(sub, w[0] * oof["mdeberta"][s][ix] + w[1] * oof["xlmr-large"][s][ix]) for s in seeds])
            if r > best + 1e-12:
                best, bw = r, w
        W[f"{l}-{t}"] = [round(float(x), 4) for x in bw]
    return W


def evaluate(df, oof, seeds, weights):
    """weights {set: [w_mdeb, w_xlmrl]} -> per seed: proxy target_rho per set and official metrics."""
    per_seed = []
    for s in seeds:
        frames, preds, prox = {}, {}, {}
        for l, t in SETS:
            ix = set_rows(df, l, t); sub = df.iloc[ix].reset_index(drop=True)
            w = weights[f"{l}-{t}"]
            P = np.clip(w[0] * oof["mdeberta"][s][ix] + w[1] * oof["xlmr-large"][s][ix], *ff.CLIP)
            frames[(l, t)], preds[(l, t)] = sub, P
            prox[f"{l}-{t}"] = target_rho(sub, P)
        per_seed.append({"proxy": prox, "official": O.score_sets(frames, preds)})
    return per_seed


def summarise(name, per_seed):
    ms = lambda v: f"{np.nanmean(v):.4f}±{np.nanstd(v, ddof=1) if len(v) > 1 else 0:.4f}"  # noqa: E731
    prox = {k: [p["proxy"][k] for p in per_seed] for k in per_seed[0]["proxy"]}
    avg4 = [np.mean(list(p["proxy"].values())) for p in per_seed]
    combos = [k for k in per_seed[0]["official"] if k != "mean"]
    off = {k: [p["official"][k]["spearman"] for p in per_seed] for k in combos + ["mean"]}
    cv = [p["official"]["mean"]["ctxvar_rho"] for p in per_seed]
    rm = [p["official"]["mean"]["rmse"] for p in per_seed]
    lines = [f"### {name}",
             "proxy target_rho: " + ", ".join(f"{k} {ms(v)}" for k, v in prox.items()) + f", avg4 {ms(avg4)}",
             "OFFICIAL spearman (all sentences): " + ", ".join(f"{k} {ms(v)}" for k, v in off.items()),
             f"official ctxvar_rho mean {ms(cv)}, rmse mean {ms(rm)}"]
    return lines, {"proxy_avg4": float(np.mean(avg4)), "official_mean_spearman": float(np.mean(off["mean"])),
                   "official_ctxvar": float(np.mean(cv)), "official_rmse": float(np.mean(rm))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--data", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=list(ff.SEEDS8))
    ap.add_argument("--h4", choices=["supported", "not_supported"]); ap.add_argument("--write", action="store_true")
    ap.add_argument("--config", default=str(ff.CONFIG)); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    gold = C.load_gold(a.data or D.default_data_dir())
    found = find_members(a.runs)
    for m in ff.SYSTEMS["ens_mdeb_xlmrl"]:
        miss = [s for s in a.seeds if s not in found[m]]
        if miss:
            raise SystemExit(f"{m}: seeds {miss} missing in {a.runs} (H4 needs all 8)")
    df, oof = aligned(found, gold, a.seeds)
    W = choose(df, oof, a.seeds)
    rows = {"mdeberta alone": {f"{l}-{t}": [1.0, 0.0] for l, t in SETS},
            "xlmr-large alone": {f"{l}-{t}": [0.0, 1.0] for l, t in SETS},
            "ens equal weights": {f"{l}-{t}": [0.5, 0.5] for l, t in SETS},
            "ens chosen weights (IN-SAMPLE)": W}
    lines = [f"# Final-system dev check ({len(a.seeds)} seeds, all-target CV OOF, {time.strftime('%Y-%m-%d')})",
             f"chosen weights [w_mdeberta, w_xlmr-large] per set: {json.dumps(W)}", ""]
    summary = {}
    for name, w in rows.items():
        ls, sm = summarise(name, evaluate(df, oof, a.seeds, w))
        lines += ls + [""]; summary[name] = sm
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "ff_dev_check.md").write_text(text + "\n")
        (Path(a.out) / "ff_dev_check.json").write_text(json.dumps({"weights": W, "summary": summary}, indent=1))
    if a.write:
        if not a.h4:
            raise SystemExit("--write needs --h4 (decided by the PROTOCOL rule at the c4-r1 ingest)")
        cfg = json.loads(Path(a.config).read_text())
        cfg.update(system="ens_mdeb_xlmrl" if a.h4 == "supported" else "mdeberta", h4=a.h4,
                   decided=time.strftime("%Y-%m-%d"), weights=W,
                   weights_source={"runs": [str(r) for r in a.runs], "seeds": a.seeds, "objective": "target_rho",
                                   "grid": E.STEP, "dev_check": summary})
        Path(a.config).write_text(json.dumps(cfg, indent=2) + "\n")
        bad = ff.system_ready(ff.load_config(a.config))
        if bad:
            raise SystemExit("config written but not ready: " + "; ".join(bad))
        print(f"wrote {a.config}: system {cfg['system']}")


if __name__ == "__main__":
    main()
