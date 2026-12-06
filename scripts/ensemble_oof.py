"""Ingest-time (CPU): OOF ensembles, pre-registered in PROTOCOL.md (C3).  Weights per (set, seed, outer fold) chosen
on the train folds only (simplex grid 0.05, target_rho); plain mean as the secondary reading.
Usage: python -I scripts/ensemble_oof.py --runs <unzipped C1/C2/C3 dirs> --out results/c3_ens [--data DIR]
Ensembles (multi-scope jobs, seeds paired):
  ens_mdeb_xlmrl      = mdeberta span multi + xlmr-large span multi                (pre-registered, primary)
  ens_mdeb_xlmrl_xlmrb = + xlmr-base span multi                                      (exploratory)
  ens_mdeb_xlmrl_gbm  = + gbm_ctx (per-language LightGBM jobs, concatenated per seed) (exploratory, c4; PAPER_PLAN row 9)
Seeds (c4): 42/123/2024/7/99/314/555/1234; an ensemble is written only for seeds where every member exists (H4 = 8 seeds).
Then run scripts/compare_runs.py with --runs ... results/c3_ens --ref mdeberta__span__multi."""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compartment import compare as C, data as D, ensemble as E  # noqa: E402

# arm key (compare.arm_key) -> label; mdeberta's C2 variant id was ft_mdeb_span, C3 uses span: both are the same arm
MEMBERS = {
    "mdeb": ("mdeberta__ft_mdeb_span__multi", "mdeberta__span__multi"),
    "xlmrl": ("xlmr-large__span__multi",),
    "xlmrb": ("xlmr-base__span__multi",),
}
PERLANG_MEMBERS = {"gbm": "gbm__gbm_ctx__perlang"}   # one job per (set, seed): concatenated when all 4 sets exist
SETS = ("en-nn", "de-nn", "en-pv", "de-pv")
ENSEMBLES = {"ens_mdeb_xlmrl": ("mdeb", "xlmrl"), "ens_mdeb_xlmrl_xlmrb": ("mdeb", "xlmrl", "xlmrb"),
             "ens_mdeb_xlmrl_gbm": ("mdeb", "xlmrl", "gbm")}

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--data", default=None); ap.add_argument("--seeds", nargs="*", type=int, default=[42, 123, 2024, 7, 99, 314, 555, 1234])
a = ap.parse_args()
found = defaultdict(dict)
perlang = defaultdict(lambda: defaultdict(dict))
for d in a.runs:
    for p in sorted(Path(d).glob("**/jobs/*/job.json")):
        j = json.loads(p.read_text())
        if j.get("run") or "pooled" not in j:
            continue  # reruns / merged redos are not ensemble members
        key = C.arm_key(j)
        for lab, keys in MEMBERS.items():
            if key in keys:
                found[lab][j["seed"]] = p.parent
        for lab, k in PERLANG_MEMBERS.items():
            if key == k:
                perlang[lab][j["seed"]][j["scope"]] = p.parent
for lab, by_seed in perlang.items():
    for seed, by_set in by_seed.items():
        if all(s in by_set for s in SETS):
            found[lab][seed] = [by_set[s] for s in SETS]
gold = C.load_gold(a.data or D.default_data_dir())
for name, labs in ENSEMBLES.items():
    arms = {lab: found[lab] for lab in labs}
    print(name, {lab: sorted(v) for lab, v in arms.items()})
    E.build(arms, gold, a.out, name, a.seeds)
