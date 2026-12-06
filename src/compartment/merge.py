"""Merge re-run folds into an old fold job (ingest, CPU).  The redo folds replace the old ones with the same index.

C3 ingest issue (fixed for c4): the merged job must (a) carry rows.csv next to oof.npy, written explicitly here exactly
as `stage.finalize_job` does (compare.load_runs skips a job without it), and (b) join its arm: job.json has no `run`
tag (compare.arm_key would make `..__merged_redo` a separate arm); the redo provenance is in `merged_from`.  The job
DIRECTORY keeps the `__merged` suffix, and a later --runs dir overrides the original seed in compare.load_runs."""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from . import c2, data as D
from .stage import find_data


def merge_redo(old_dir, redo_dirs, out_dir, data_dir=None):
    old_dir = Path(old_dir)
    old = json.loads((old_dir / "job.json").read_text()) if (old_dir / "job.json").exists() else None
    name = old_dir.name
    model, variant, scope, seed = name.split("__")[:4]
    job = {"kind": "pd" if variant.startswith("pd_") else "ft", "model": model, "variant": variant, "scope": scope,
           "seed": int(seed[1:])}
    job["id"] = f"{model}__{variant}__{scope}__{seed}__merged"
    all_data = D.load_all(data_dir or find_data())
    df = c2.scope_frame(all_data, scope)
    with tempfile.TemporaryDirectory() as tmp:
        jd = c2.job_dir(tmp, job); jd.mkdir(parents=True)
        for p in old_dir.glob("fold*.npz"):
            shutil.copy(p, jd / p.name)
        replaced = []
        for r in redo_dirs:
            for p in Path(r).glob("fold*.npz"):
                shutil.copy(p, jd / p.name); replaced.append(p.stem)
        if not replaced:
            raise SystemExit(f"no redo fold npz in {redo_dirs}")
        if not c2.try_finalize(job, df, tmp, print):
            raise SystemExit("merge: folds incomplete")
        res = json.loads((jd / "job.json").read_text())
        df[["lang", "task", "context_id", "target"]].to_csv(jd / "rows.csv", index=False)   # as stage.py:128
        res["run"] = None
        res["merged_from"] = {"old": str(old_dir), "redo": [str(r) for r in redo_dirs], "replaced": sorted(replaced),
                              "old_sha": old.get("sha") if old else None}
        (jd / "job.json").write_text(json.dumps(res, indent=1, default=float))
        dest = c2.job_dir(out_dir, job)
        if dest.exists():
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        for p in jd.glob("fold*.npz"):
            p.unlink()
        shutil.copytree(jd, dest)
    if not (dest / "rows.csv").exists() or not (dest / "oof.npy").exists():
        raise SystemExit(f"merge: {dest} lacks rows.csv/oof.npy")
    return str(dest)
