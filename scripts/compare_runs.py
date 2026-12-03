"""Ingest-time analysis (CPU, seconds-minutes, no models): tables over C1 + C2 result dirs and paired bootstrap by target.
Usage:
  python -I scripts/compare_runs.py --runs runs_inbox/x/c1 runs_inbox/x/c2_s1 ... [--data DIR]
         [--ref xlmr-large__span__multi] [--pairs A:B ...] [--boot 1000] --out results/c2_compare
--ref pairs EVERY other arm against the reference arm (same targets; seeds may differ, e.g. xling or gbm 5 seeds)."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compartment import compare as C  # noqa: E402
from compartment import data as D  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--runs", nargs="+", required=True)
ap.add_argument("--data", default=None)
ap.add_argument("--ref", default=None)
ap.add_argument("--pairs", nargs="*", default=[])
ap.add_argument("--boot", type=int, default=1000)
ap.add_argument("--out", required=True)
a = ap.parse_args()
gold = C.load_gold(a.data or D.default_data_dir())
runs = C.load_runs(a.runs, gold)
pairs = [tuple(p.split(":", 1)) for p in a.pairs]
if a.ref:
    pairs += [(arm, a.ref) for arm in sorted(runs) if arm != a.ref]
rep = C.full_report(runs, pairs, a.boot)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
(out / "compare.json").write_text(json.dumps(rep, indent=1, default=float))
md = C.markdown(rep)
(out / "COMPARE.md").write_text(md + "\n")
print(md)
