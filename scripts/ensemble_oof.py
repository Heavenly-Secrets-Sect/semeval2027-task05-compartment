"""Ingest-time (CPU): OOF ensembles, pre-registered in PROTOCOL.md (C3).  Weights per (set, seed, outer fold) chosen
on the train folds only (simplex grid 0.05, target_rho); plain mean as the secondary reading.
Usage: python -I scripts/ensemble_oof.py --runs <unzipped C1/C2/C3 dirs> --out results/c3_ens [--data DIR]
Ensembles (multi-scope jobs, seeds paired):
  ens_mdeb_xlmrl      = mdeberta span multi + xlmr-large span multi                (pre-registered, primary)
  ens_mdeb_xlmrl_xlmrb = + xlmr-base span multi                                      (exploratory)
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
ENSEMBLES = {"ens_mdeb_xlmrl": ("mdeb", "xlmrl"), "ens_mdeb_xlmrl_xlmrb": ("mdeb", "xlmrl", "xlmrb")}

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--data", default=None); ap.add_argument("--seeds", nargs="*", type=int, default=[42, 123, 2024, 7, 99])
a = ap.parse_args()
found = defaultdict(dict)
for d in a.runs:
    for p in sorted(Path(d).glob("**/jobs/*/job.json")):
        j = json.loads(p.read_text())
        if j.get("run") or "pooled" not in j:
            continue  # reruns / merged redos are not ensemble members
        key = C.arm_key(j)
        for lab, keys in MEMBERS.items():
            if key in keys:
                found[lab][j["seed"]] = p.parent
gold = C.load_gold(a.data or D.default_data_dir())
for name, labs in ENSEMBLES.items():
    arms = {lab: found[lab] for lab in labs}
    print(name, {lab: sorted(v) for lab, v in arms.items()})
    E.build(arms, gold, a.out, name, a.seeds)
