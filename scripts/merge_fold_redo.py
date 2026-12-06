"""Ingest-time (CPU): rebuild a fold job from an old run's folds plus re-run fold(s) (C3: pd_pooled xlmr-large s2024
fold 2, which never trained in c2-r1).  Writes a complete job dir (job.json, oof.npy, oof_prior/dev, rows.csv) named
`<job>__merged` into --out, for compare_runs.py; job.json has no `run` tag, so the merged seed joins its arm (pass the
merged dir AFTER the original run dirs: a later dir overrides the same seed).
Usage: python -I scripts/merge_fold_redo.py --old <c2 dir>/jobs/xlmr-large__pd_pooled__multi__s2024 \
         --redo <c3 dir>/jobs/xlmr-large__pd_pooled__multi__s2024__redo_f2 --out results/c3_merged [--data DIR]"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compartment import merge  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--old", required=True); ap.add_argument("--redo", required=True, nargs="+")
ap.add_argument("--out", required=True); ap.add_argument("--data", default=None)
a = ap.parse_args()
print(merge.merge_redo(a.old, a.redo, a.out, a.data))
