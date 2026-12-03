"""Run the light floors with grouped CV by target.  Seconds-minutes, CPU only, no downloads.
Usage: python -I scripts/run_floors.py [--out DIR] [--data DIR]"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compartment import data as D, floors as F  # noqa: E402
from compartment.metrics import mean_sd  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results/floors")
ap.add_argument("--data", default=None)
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
summary = {}
for (lang, task), df in D.load_all(a.data).items():
    probs = D.validate(df, D.EXPECTED_ROWS[(lang, task)])
    assert not probs, probs
    for name in F.FLOORS:
        per_seed, per_fold, oof = F.run_floor(df, name)
        key = f"{lang}-{task}/{name}"
        keys = [k for k in per_seed[0] if k != "seed"]
        summary[key] = {k: dict(zip(("mean", "sd"), mean_sd([r[k] for r in per_seed]))) for k in keys}
        (out / f"{lang}-{task}__{name}.json").write_text(json.dumps({"per_seed": per_seed, "per_fold": per_fold}, indent=1))
        np.save(out / f"{lang}-{task}__{name}__oof.npy", oof)
        m = summary[key]
        print(f"{key:34s} target_rho {m['mean_target_rho']['mean']:+.3f}±{m['mean_target_rho']['sd']:.3f}  "
              f"ctx_rho {m['mean_context_rho']['mean']:+.3f}  within_rho {m['mean_within_rho']['mean']:+.3f}  "
              f"rmse {m['mean_rmse']['mean']:.3f}", flush=True)
(out / "summary.json").write_text(json.dumps(summary, indent=1))
