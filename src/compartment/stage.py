"""c1_night stage driver.  Subcommands: smoke | work | report.
Run as:  python -m compartment.stage <cmd> --out DIR [--session K --worker G --workers N]
Resume-safe: every fold is saved as soon as it finishes; finished jobs (job.json) are skipped; workers claim
jobs with an atomic mkdir.  Time guard: BUDGET_HOURS and SESSION_T0 (epoch s) from run_kaggle.sh."""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from . import aggregate as A, cv, data as D
from .metrics import score_frame

SEEDS = cv.SEEDS
SUBSETS = [("en", "nn"), ("de", "nn"), ("en", "pv"), ("de", "pv")]
ZIP_MARGIN_S = 15 * 60
DEFAULT_FOLD_S = {"xlmr-base": 420, "mdeberta": 700, "xlmr-large": 1500}  # unmeasured guesses; replaced by measured


# ------------------------------------------------------------------ job list (pure)
def job_id(model, variant, scope, seed):
    return f"{model}__{variant}__{scope}__s{seed}"


def job_list(session: int):
    """Ordered list of dicts.  Seed-major so a truncated session still has complete seeds for the early arms."""
    J = []
    def add(model, variant, seed):
        for scope in ("en-nn", "de-nn", "en-pv", "de-pv", "multi"):
            J.append({"kind": "ft", "model": model, "variant": variant, "scope": scope, "seed": seed})
    if session == 1:
        J.append({"kind": "frozen", "model": "xlmr-base", "variant": "frozen", "scope": "perlang", "seed": 0})
        for seed in SEEDS:
            for variant in ("span", "cls"):
                add("xlmr-base", variant, seed)
        for seed in (42, 123):
            add("xlmr-large", "span", seed)
    elif session == 2:
        J.append({"kind": "frozen", "model": "mdeberta", "variant": "frozen", "scope": "perlang", "seed": 0})
        for seed in SEEDS:
            for variant in ("span", "cls"):
                add("mdeberta", variant, seed)
        add("xlmr-large", "span", 2024)
    else:
        raise SystemExit(f"c1_night has sessions 1 and 2, got {session}")
    for j in J:
        j["id"] = job_id(j["model"], j["variant"], j["scope"], j["seed"]) if j["kind"] == "ft" else f"{j['model']}__frozen"
    return J


def time_left_s(budget_h=None, t0=None):
    budget_h = float(os.environ.get("BUDGET_HOURS", "8")) if budget_h is None else budget_h
    t0 = float(os.environ.get("SESSION_T0", time.time())) if t0 is None else t0
    return budget_h * 3600 - (time.time() - t0) - ZIP_MARGIN_S


def scope_frame(all_data, scope):
    """(df, fold_ids per row for a seed -> function)."""
    if scope == "multi":
        import pandas as pd
        df = pd.concat([all_data[s] for s in SUBSETS], ignore_index=True)
    else:
        l, t = scope.split("-")
        df = all_data[(l, t)].reset_index(drop=True)
    return df


def fold_ids(df, seed, k=cv.K):
    """Folds are drawn separately inside every (lang, task) subset with the same function the floors use,
    so per-language arms, the multilingual arm and the light floors share identical folds."""
    f = np.zeros(len(df), dtype=int)
    for (l, t), sub in df.groupby(["lang", "task"]).groups.items():
        idx = np.asarray(list(sub))
        f[idx] = cv.group_folds(df["target"].to_numpy()[idx], k, seed)
    return f


# ------------------------------------------------------------------ io helpers
def make_logger(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a", buffering=1)
    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True); fh.write(line + "\n")
    return log


def write_json_atomic(path, obj):
    tmp = str(path) + ".tmp"
    Path(tmp).write_text(json.dumps(obj, indent=1, default=float))
    os.replace(tmp, path)


def subset_metrics(df, oof, mask_rows=None):
    """Metrics per (lang-task) subset of df from oof (n,2)."""
    out = {}
    for (l, t), sub in df.groupby(["lang", "task"]).groups.items():
        idx = np.asarray(list(sub))
        if mask_rows is not None:
            idx = idx[mask_rows[idx]]
        if len(idx) == 0:
            continue
        P = oof[idx] if t == "nn" else oof[idx, :1]
        out[f"{l}-{t}"] = score_frame(df.iloc[idx], P)
    return out


def finalize_job(job, df, folds, oof_by_fold, infos, out_dir, extra=None):
    n = len(df)
    oof = np.full((n, 2), np.nan)
    per_fold = []
    for f, (idx, pred) in sorted(oof_by_fold.items()):
        oof[idx] = pred
        mask = np.zeros(n, bool); mask[idx] = True
        per_fold.append({"fold": f, "metrics": subset_metrics(df, oof, mask), **infos.get(f, {})})
    assert not np.isnan(oof[:, 0]).any(), "OOF incomplete"
    d = Path(out_dir) / "jobs" / job["id"]
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "oof.npy", oof)
    df[["lang", "task", "context_id", "target"]].to_csv(d / "rows.csv", index=False)
    res = {"job": job["id"], "model": job["model"], "variant": job["variant"], "scope": job["scope"],
           "seed": job["seed"], "sha": os.environ.get("CI_SHA", "unknown"),
           "pooled": subset_metrics(df, oof), "per_fold": per_fold, **(extra or {})}
    write_json_atomic(d / "job.json", res)
    return res


# ------------------------------------------------------------------ jobs
_TOK = {}
def get_tok(model):
    from transformers import AutoTokenizer
    from .encoder import MODEL_IDS
    if model not in _TOK:
        _TOK[model] = AutoTokenizer.from_pretrained(MODEL_IDS[model], use_fast=True)
        if not getattr(_TOK[model], "is_fast", False):
            raise RuntimeError(f"{model}: no fast tokenizer (offset mapping needed)")
    return _TOK[model]


def run_ft_job(job, all_data, out_dir, log, fold_s_hint):
    from .encoder import MODEL_IDS, default_cfg, encode_frame, fit_predict
    jd = Path(out_dir) / "jobs" / job["id"]
    if (jd / "job.json").exists():
        log(f"skip done {job['id']}"); return True
    df = scope_frame(all_data, job["scope"])
    tok = get_tok(job["model"])
    enc = encode_frame(tok, df, job["variant"], default_cfg(job["model"]).max_len)
    log(f"job {job['id']}: rows={len(df)} span_fallback={enc['n_fallback']}")
    folds = fold_ids(df, job["seed"])
    cfg = default_cfg(job["model"])
    oof_by_fold, infos = {}, {}
    for f in range(cv.K):
        fp = jd / f"fold{f}.npz"
        if fp.exists():
            z = np.load(fp, allow_pickle=True); oof_by_fold[f] = (z["idx"], z["pred"]); infos[f] = json.loads(str(z["info"])); continue
        need = fold_s_hint.get(job["model"], 900) * 1.25
        if time_left_s() < need:
            log(f"STOP time guard: left {time_left_s():.0f}s < {need:.0f}s (fold hint) before {job['id']} fold {f}")
            return False
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        t0 = time.time()
        try:
            pred, info = fit_predict(tok, df, enc, tr, te, job["model"], job["variant"], cfg, job["seed"] * 10 + f, log)
        except Exception as e:  # OOM or other: log, mark job failed, continue with the next job
            import torch
            oom = "out of memory" in str(e).lower()
            log(f"FAILED {job['id']} fold {f}: {'OOM' if oom else type(e).__name__}: {str(e)[:300]}")
            (jd).mkdir(parents=True, exist_ok=True)
            (jd / "FAILED.txt").write_text(traceback.format_exc())
            torch.cuda.empty_cache()
            return True
        dt = time.time() - t0
        fold_s_hint[job["model"]] = dt
        info["fold_s"] = dt
        log(f"{job['id']} fold {f} done in {dt:.0f}s pred_sd={info['pred_sd']:.3f}{' COLLAPSED' if info['collapsed'] else ''}")
        jd.mkdir(parents=True, exist_ok=True)
        np.savez(fp, idx=te, pred=pred, info=json.dumps(info))
        oof_by_fold[f] = (te, pred); infos[f] = info
    finalize_job(job, df, folds, oof_by_fold, infos, out_dir, {"span_fallback": enc["n_fallback"], "cfg": cfg.__dict__})
    log(f"job {job['id']} complete")
    return True


def run_frozen_job(job, all_data, out_dir, log):
    from .encoder import MODEL_IDS, default_cfg, encode_frame
    from . import frozen
    tok = get_tok(job["model"])
    feats_cache = {}
    for (l, t) in SUBSETS:
        df = all_data[(l, t)].reset_index(drop=True)
        enc = encode_frame(tok, df, "span", 128)
        X = frozen.extract(tok, df, enc, MODEL_IDS[job["model"]])
        res = frozen.cv_frozen(df, X)
        for s, oof, per_fold in res:
            j = {"id": f"{job['model']}__frozen__{l}-{t}__s{s}", "model": job["model"], "variant": "frozen",
                 "scope": f"{l}-{t}", "seed": s}
            o2 = np.zeros((len(df), 2)); o2[:, :oof.shape[1]] = oof
            jd = Path(out_dir) / "jobs" / j["id"]; jd.mkdir(parents=True, exist_ok=True)
            write_json_atomic(jd / "job.json", {**{k: j[k] for k in ("model", "variant", "scope", "seed")}, "job": j["id"],
                              "pooled": subset_metrics(df, o2), "per_fold": per_fold, "span_fallback": enc["n_fallback"]})
            np.save(jd / "oof.npy", o2)
        log(f"frozen {job['model']} {l}-{t}: " + ", ".join(
            f"s{s} target_rho={score_frame(df, o)['mean']['target_rho']:.3f}" for s, o, _ in res))
    return True


def worker(session, g, n, out_dir):
    log = make_logger(Path(out_dir) / "logs" / f"worker{g}.log")
    all_data = D.load_all(find_data())
    hint = dict(DEFAULT_FOLD_S)
    for job in job_list(session):
        jd = Path(out_dir) / "jobs" / job["id"]
        if (jd / "job.json").exists() and job["kind"] == "ft":
            continue
        try:
            os.makedirs(Path(out_dir) / "claims", exist_ok=True)
            os.mkdir(Path(out_dir) / "claims" / job["id"])
        except FileExistsError:
            continue
        log(f"claimed {job['id']}")
        try:
            ok = run_ft_job(job, all_data, out_dir, log, hint) if job["kind"] == "ft" else run_frozen_job(job, all_data, out_dir, log)
        except Exception:
            log(f"EXCEPTION in {job['id']}:\n{traceback.format_exc()}")
            ok = True  # never take the whole session down for one arm (e.g. model id unavailable)
        if not ok:
            log("time guard hit: worker exits"); break
    log(f"worker {g} finished")


# ------------------------------------------------------------------ data discovery
def find_data():
    cands = [os.environ.get("COMPARTMENT_DATA", ""), str(D.default_data_dir())]
    cands += [str(Path(p).parent) for p in glob.glob("/kaggle/input/**/en-nn-train.tsv", recursive=True)]
    for c in cands:
        if c and all((Path(c) / f"{l}-{t}-train.tsv").exists() for l, t in SUBSETS):
            return c
    raise SystemExit("DATA NOT FOUND: set COMPARTMENT_DATA or attach a Kaggle dataset containing {en,de}-{nn,pv}-train.tsv "
                     "(the training data is login-gated and gitignored, it is not in the cloned repo)")


# ------------------------------------------------------------------ smoke gate
def smoke(out_dir, session):
    import torch
    log = make_logger(Path(out_dir) / "logs" / "smoke.log")
    import transformers, sklearn  # noqa: F401
    log(f"torch {torch.__version__} cuda={torch.cuda.is_available()} n_gpu={torch.cuda.device_count()} transformers {transformers.__version__}")
    assert torch.cuda.is_available(), "no CUDA"
    d = find_data(); allp = D.load_all(d)
    for k, df in allp.items():
        probs = D.validate(df, D.EXPECTED_ROWS[k]); assert not probs, (k, probs)
    from .spans import find_spans
    for (l, t), df in allp.items():
        cov = np.mean([find_spans(r.target, r.part1, r.part2, r.text, t, l) is not None for r in df.itertuples()])
        assert cov > 0.9, f"span coverage {l}-{t} = {cov:.3f}"
    log("data + spans OK")
    from .encoder import default_cfg, encode_frame, fit_predict
    model = "xlmr-base"
    tok = get_tok(model)
    import pandas as pd
    mini = pd.concat([allp[("en", "nn")].iloc[:12], allp[("en", "pv")].iloc[:12]], ignore_index=True)
    cfg = default_cfg(model); cfg.epochs = 1; cfg.batch = 8
    for variant in ("span", "cls"):
        enc = encode_frame(tok, mini, variant, cfg.max_len)
        idx = np.arange(len(mini))
        pred, info = fit_predict(tok, mini, enc, idx[:16], idx[16:], model, variant, cfg, 1, log)
        assert pred.shape == (8, 2) and np.isfinite(pred).all(), pred
        log(f"smoke {variant}: ok {info}")
    # output format round trip + report on a tiny fake job
    tmp = Path(out_dir) / "smoke_tmp"; job = {"id": "smoke__span__en-nn__s0", "model": "xlmr-base", "variant": "span", "scope": "en-nn", "seed": 0}
    df = allp[("en", "nn")]; oof = {0: (np.arange(len(df)), np.tile(df[["y1", "y2"]].mean().to_numpy(), (len(df), 1)))}
    finalize_job(job, df, None, oof, {}, tmp)
    A.collect(tmp)
    # model availability probes (warn only; the work loop survives a missing model)
    for m in sorted({j["model"] for j in job_list(session)}):
        try:
            get_tok(m); log(f"tokenizer ok: {m}")
        except Exception as e:
            log(f"WARN tokenizer unavailable for {m}: {str(e)[:200]} (its jobs will be skipped)")
    import shutil; shutil.rmtree(tmp, ignore_errors=True)
    log("SMOKE OK")


def report(out_dir):
    log = make_logger(Path(out_dir) / "logs" / "report.log")
    fsum_path = Path(out_dir) / "floors" / "summary.json"
    if not fsum_path.exists():
        try:
            subprocess.run([sys.executable, str(Path(__file__).resolve().parents[2] / "scripts" / "run_floors.py"),
                            "--out", str(Path(out_dir) / "floors"), "--data", find_data()], check=True, timeout=1800)
        except Exception as e:
            log(f"WARN floors failed: {e}")
    floors = json.loads(fsum_path.read_text()) if fsum_path.exists() else {}
    arms = A.collect(out_dir)
    kill = A.kill_check(arms, floors)
    rep = {"arms": A.arm_table(arms), "arm_table_context_rho": A.arm_table(arms, "context_rho"),
           "arm_table_within_rho": A.arm_table(arms, "within_rho"), "arm_table_rmse": A.arm_table(arms, "rmse"), "kill": kill}
    write_json_atomic(Path(out_dir) / "report.json", rep)
    md = A.markdown(arms, floors, kill)
    (Path(out_dir) / "REPORT.md").write_text(md + "\n")
    (Path(out_dir) / "KILL_VERDICT.txt").write_text(kill["verdict"] + "\n")
    log(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke", "work", "report"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--session", type=int, default=1)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "smoke":
        smoke(a.out, a.session)
    elif a.cmd == "work":
        worker(a.session, a.worker, a.workers, a.out)
    else:
        report(a.out)


if __name__ == "__main__":
    main()
