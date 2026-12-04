"""c2 stage driver (cycle C2, tag c2-r1).  Subcommands: smoke | prep | work | gbm | report.
  python -m compartment.c2 <cmd> --out PACK --session K [--worker G --workers N]
Work unit = one (job, fold) for fold-based arms, or one whole job (xling, frozen).  Units are claimed dynamically by the
GPU workers with an atomic mkdir, in seed-major order, so a cut session holds complete early seeds.  Resume-safe: a fold
is saved (atomically) as soon as it finishes and finished units are skipped.  Deadline: no unit starts unless
1.3 x its measured prior fits before HARD_STOP (harness.py); an atomic partial zip is written after every unit.

Sessions (arm ids are immutable; see cycles.md C2):
  s1  frozen_{xlmrb,mdeb,e5l,labse} (span-pooled last-4 + ridge, all 4 sets, PV bug fixed);
      ft_mdeb_span multilingual (3 seeds) + per-language (3 seeds; appendix backbone row)
  s2  pd_pooled (TRANSDUCTIVE), pd_nopool on xlmr-large multilingual, 3 seeds each
  s3  nn_sep (two models: modifier-only, head-only), nn_joint (one model, both outputs), both on EN+DE NN only;
      pv_bimulti (EN+DE PV only).  xlmr-large, 3 seeds.  (per-language and all-4 multilingual exist from C1)
  s4  xling_en2de, xling_de2en: train on all rows of one language (NN+PV), predict the other; xlmr-large, 3 seeds
  s5  qlora_qwen7b multilingual (3 seeds) on the GPUs + gbm_lex / gbm_ctx (LightGBM, 5 seeds) on the CPU
  s6  xlmr-large span multilingual seeds 7, 99 (-> 5 seeds with C1); rerun of seed 42 (run-to-run noise);
      span_len256 (max_len 256 instead of 128), 3 seeds
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np

from . import cv, data as D, harness as Hn
from .stage import SUBSETS, find_data, finalize_job, fold_ids, get_tok, make_logger, write_json_atomic

SEEDS = cv.SEEDS
EXTRA_SEEDS = (7, 99)
SCOPES = {"multi": SUBSETS, "nn-multi": [("en", "nn"), ("de", "nn")], "pv-multi": [("en", "pv"), ("de", "pv")],
          "en2de": SUBSETS, "de2en": SUBSETS, **{f"{l}-{t}": [(l, t)] for l, t in SUBSETS}}
FROZEN = {"frozen_xlmrb": "xlmr-base", "frozen_mdeb": "mdeberta", "frozen_e5l": "e5-large", "frozen_labse": "labse"}
CLASSICAL_ENCODER = "labse"
# Prior seconds per unit on one T4 (C1 measured: xlmr-large multi fold 480-506 s, en-nn 165-211, pv 73-80;
# xlmr-base multi 172).  Others are scaled guesses; measured values replace them within the session.
DEFAULT_UNIT_S = {
    "ft|xlmr-large|span_len256|multi": 650, "ft|xlmr-large|span|multi": 520, "ft|xlmr-large|nn_joint": 360,
    "ft|xlmr-large|pv_bimulti": 170, "nnsep|xlmr-large": 720, "pd|xlmr-large": 600, "xling|xlmr-large": 420,
    "ft|mdeberta|ft_mdeb_span|multi": 340, "ft|mdeberta|ft_mdeb_span|en-nn": 130, "ft|mdeberta|ft_mdeb_span|de-nn": 130,
    "ft|mdeberta|ft_mdeb_span|en-pv": 70, "ft|mdeberta|ft_mdeb_span|de-pv": 70, "frozen|": 1200,
    "llm|": 2700, "gbm|": 240,
}


# ------------------------------------------------------------------ job and unit lists (pure)
def _job(kind, model, variant, scope, seed, **kw):
    j = {"kind": kind, "model": model, "variant": variant, "scope": scope, "seed": seed, **kw}
    j["id"] = f"{model}__{variant}__{scope}__s{seed}" + (f"__{kw['run']}" if kw.get("run") else "")
    return j


def job_list(session: int):
    J = []
    if session == 1:
        for arm, m in FROZEN.items():
            j = {"kind": "frozen", "model": m, "variant": arm, "scope": "perlang", "seed": 0, "id": f"{m}__{arm}"}
            J.append(j)
        for seed in SEEDS:
            J.append(_job("ft", "mdeberta", "ft_mdeb_span", "multi", seed))
            for l, t in SUBSETS:
                J.append(_job("ft", "mdeberta", "ft_mdeb_span", f"{l}-{t}", seed))
    elif session == 2:
        for seed in SEEDS:
            for arm in ("pd_pooled", "pd_nopool"):
                J.append(_job("pd", "xlmr-large", arm, "multi", seed))
    elif session == 3:
        for seed in SEEDS:
            J.append(_job("nnsep", "xlmr-large", "nn_sep", "nn-multi", seed))
            J.append(_job("ft", "xlmr-large", "nn_joint", "nn-multi", seed))
            J.append(_job("ft", "xlmr-large", "pv_bimulti", "pv-multi", seed))
    elif session == 4:
        for seed in SEEDS:
            J.append(_job("xling", "xlmr-large", "xling_en2de", "en2de", seed))
            J.append(_job("xling", "xlmr-large", "xling_de2en", "de2en", seed))
    elif session == 5:
        for seed in SEEDS:
            J.append(_job("llm", "qwen7b", "qlora_qwen7b", "multi", seed))
    elif session == 6:
        for seed in EXTRA_SEEDS:
            J.append(_job("ft", "xlmr-large", "span", "multi", seed))
        J.append(_job("ft", "xlmr-large", "span", "multi", 42, run="rerun1"))
        for seed in SEEDS:
            J.append(_job("ft", "xlmr-large", "span_len256", "multi", seed, max_len=256))
    else:
        raise SystemExit(f"c2 has sessions 1-6, got {session}")
    return J


def is_fold_job(job) -> bool:
    return job["kind"] in ("ft", "pd", "nnsep", "llm")


def unit_list(session: int):
    """(job, fold) units in seed-major job order; fold None = whole-job unit."""
    U = []
    for j in job_list(session):
        if is_fold_job(j):
            U += [(j, f) for f in range(cv.K)]
        else:
            U.append((j, None))
    return U


def unit_id(job, fold) -> str:
    return job["id"] + ("" if fold is None else f"__f{fold}")


def timing_key(job) -> str:
    k = job["kind"]
    if k == "ft":
        return f"ft|{job['model']}|{job['variant']}|{job['scope']}"
    return f"{k}|{job['model']}|{job['variant']}"


def unit_prior(timing: Hn.Timing, job) -> float:
    key = timing_key(job)
    m = timing.measured(key)
    if m:
        return max(m)
    best = None
    for k, v in DEFAULT_UNIT_S.items():
        if key.startswith(k) and (best is None or len(k) > len(best[0])):
            best = (k, v)
    return float(best[1]) if best else 1800.0


def scope_frame(all_data, scope):
    import pandas as pd
    return pd.concat([all_data[s] for s in SCOPES[scope]], ignore_index=True)


def cfg_for(job):
    from .encoder import default_cfg
    cfg = default_cfg(job["model"])
    if job.get("max_len"):
        cfg.max_len = int(job["max_len"])
    return cfg


# ------------------------------------------------------------------ io
def save_npz_atomic(path, **arrays):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fh:
        np.savez(fh, **arrays)
    os.replace(tmp, path)


def job_dir(out_dir, job):
    return Path(out_dir) / "jobs" / job["id"]


def try_finalize(job, df, out_dir, log):
    """Finalize a fold job once all K folds exist (idempotent; a lock dir avoids two workers doing it at once).
    A job restricted to a fold subset (`folds`, C3 fold redo) is never finalized in-session (merged at ingest)."""
    jd = job_dir(out_dir, job)
    if (jd / "job.json").exists():
        return True
    if job.get("folds") is not None:
        return False
    fps = [jd / f"fold{f}.npz" for f in range(int(job.get("k", cv.K)))]
    if not all(p.exists() for p in fps):
        return False
    try:
        os.mkdir(jd / "finalize.lock")
    except FileExistsError:
        return False
    try:
        oof_by_fold, infos = {}, {}
        prior = np.full((len(df), 2), np.nan); dev = np.full((len(df), 2), np.nan); has_pd = False
        for f, p in enumerate(fps):
            z = np.load(p, allow_pickle=False)
            oof_by_fold[f] = (z["idx"], z["pred"]); infos[f] = json.loads(str(z["info"]))
            if "prior" in z.files:
                prior[z["idx"]] = z["prior"]; dev[z["idx"]] = z["dev"]; has_pd = True
        if has_pd:
            np.save(jd / "oof_prior.npy", prior); np.save(jd / "oof_dev.npy", dev)
        extra = {"kind": job["kind"], "cfg": infos[0].get("cfg"), "run": job.get("run"), "arm": job.get("arm"),
                 "retries": {f: i.get("retry", 0) for f, i in infos.items()},
                 "transductive": job["variant"] == "pd_pooled", "span_fallback": infos[0].get("span_fallback")}
        finalize_job(job, df, None, oof_by_fold, infos, out_dir, extra)
        log(f"job {job['id']} complete")
        return True
    finally:
        try:
            os.rmdir(jd / "finalize.lock")
        except OSError:
            pass


# ------------------------------------------------------------------ unit runners
class Ctx:
    def __init__(self, out_dir, log):
        self.out, self.log = out_dir, log
        self.all_data = D.load_all(find_data())
        self.enc_cache = {}

    def enc(self, tok, model, scope, variant_kind, max_len, fallback="first"):
        k = (model, scope, variant_kind, max_len)
        if k not in self.enc_cache:
            from .encoder import encode_frame
            self.enc_cache = {kk: v for kk, v in self.enc_cache.items() if kk[0] == model}  # keep memory small
            self.enc_cache[k] = encode_frame(tok, scope_frame(self.all_data, scope), variant_kind, max_len, fallback)
        return self.enc_cache[k]


def run_fold_unit(job, fold, ctx: Ctx):
    """Train on the other folds, predict fold `fold`, save fold npz.  Raises on failure."""
    from dataclasses import asdict
    jd = job_dir(ctx.out, job); jd.mkdir(parents=True, exist_ok=True)
    df = scope_frame(ctx.all_data, job["scope"])
    folds = fold_ids(df, job["seed"])
    tr, te = np.where(folds != fold)[0], np.where(folds == fold)[0]
    s = job["seed"] * 10 + fold
    arrays = {}
    if job["kind"] == "llm":
        from .llm import LLM_IDS, LLMCfg, fit_predict_llm
        cfg = LLMCfg()
        tok = get_llm_tok(job["model"])
        enc = ctx.enc(tok, job["model"], job["scope"], "span", cfg.max_len, "last")
        pred, info = fit_predict_llm(tok, df, enc, tr, te, LLM_IDS[job["model"]], cfg, s, ctx.log)
    else:
        from .encoder import fit_predict
        cfg = cfg_for(job)
        tok = get_tok(job["model"])
        enc = ctx.enc(tok, job["model"], job["scope"], "span", cfg.max_len)
        if job["kind"] == "pd":
            from .pd import fit_predict_pd
            pred, info, prior, dev = fit_predict_pd(tok, df, enc, tr, te, job["model"], job["variant"], cfg, s, ctx.log)
            arrays = {"prior": prior, "dev": dev}
        elif job["kind"] == "nnsep":
            p1, i1 = fit_predict(tok, df, enc, tr, te, job["model"], "span", cfg, s, ctx.log, loss_cols=(1, 0))
            p2, i2 = fit_predict(tok, df, enc, tr, te, job["model"], "span", cfg, s, ctx.log, loss_cols=(0, 1))
            pred = np.stack([p1[:, 0], p2[:, 1]], 1)
            info = {"train_s": i1["train_s"] + i2["train_s"], "pred_sd": float(pred[:, 0].std()),
                    "collapsed": bool(min(pred[:, 0].std(), pred[:, 1].std()) < 0.02)}
        else:
            pred, info = fit_predict(tok, df, enc, tr, te, job["model"], "span", cfg, s, ctx.log)
    info["cfg"] = asdict(cfg); info["span_fallback"] = int(enc["n_fallback"])
    save_npz_atomic(jd / f"fold{fold}.npz", idx=te, pred=pred, info=json.dumps(info, default=float), **arrays)
    ctx.log(f"{job['id']} fold {fold}: pred_sd={info['pred_sd']:.3f}{' COLLAPSED' if info['collapsed'] else ''}")
    try_finalize(job, df, ctx.out, ctx.log)


def run_xling_unit(job, ctx: Ctx):
    from dataclasses import asdict
    from .encoder import fit_predict
    df = scope_frame(ctx.all_data, "multi")
    src, tgt = ("en", "de") if job["scope"] == "en2de" else ("de", "en")
    tr = np.where(df["lang"] == src)[0]; te = np.where(df["lang"] == tgt)[0]
    cfg = cfg_for(job); tok = get_tok(job["model"])
    enc = ctx.enc(tok, job["model"], "multi", "span", cfg.max_len)
    pred, info = fit_predict(tok, df, enc, tr, te, job["model"], "span", cfg, job["seed"] * 10, ctx.log)
    dft = df.iloc[te].reset_index(drop=True)
    info["cfg"] = asdict(cfg)
    finalize_job(job, dft, None, {0: (np.arange(len(dft)), pred)}, {0: info}, ctx.out,
                 {"kind": "xling", "train_lang": src, "test_lang": tgt, "cfg": asdict(cfg),
                  "note": "one model per seed on ALL source-language rows; pooled over all target-language rows"})


def run_frozen_unit(job, ctx: Ctx):
    from .encoder import MODEL_IDS, encode_frame
    from . import frozen
    from .stage import subset_metrics
    tok = get_tok(job["model"])
    for (l, t) in SUBSETS:
        df = ctx.all_data[(l, t)].reset_index(drop=True)
        enc = encode_frame(tok, df, "span", 128)
        X = frozen.extract(tok, df, enc, MODEL_IDS[job["model"]])
        for s, oof, per_fold in frozen.cv_frozen(df, X):
            j = {"id": f"{job['model']}__{job['variant']}__{l}-{t}__s{s}", "model": job["model"], "variant": job["variant"],
                 "scope": f"{l}-{t}", "seed": s}
            o2 = np.zeros((len(df), 2)); o2[:, :oof.shape[1]] = oof
            finalize_job(j, df, None, {0: (np.arange(len(df)), o2)}, {}, ctx.out,
                         {"kind": "frozen", "span_fallback": enc["n_fallback"], "per_fold_ridge": per_fold})
        ctx.log(f"frozen {job['variant']} {l}-{t} done")
    (job_dir(ctx.out, job)).mkdir(parents=True, exist_ok=True)
    write_json_atomic(job_dir(ctx.out, job) / "DONE.json", {"job": job["id"], "unit_marker": True})


def unit_done(job, fold, out_dir) -> bool:
    jd = job_dir(out_dir, job)
    if (jd / "job.json").exists() or (jd / "DONE.json").exists():
        return True
    return fold is not None and (jd / f"fold{fold}.npz").exists()


_LLM_TOK = {}
def get_llm_tok(model):
    from transformers import AutoTokenizer
    from .llm import LLM_IDS
    if model not in _LLM_TOK:
        tok = AutoTokenizer.from_pretrained(LLM_IDS[model], use_fast=True)
        assert tok.is_fast, "LLM tokenizer must be fast (offsets)"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "right"
        _LLM_TOK[model] = tok
    return _LLM_TOK[model]


# ------------------------------------------------------------------ worker
def worker(session, g, out_dir):
    log = make_logger(Path(out_dir) / "logs" / f"worker{g}.log")
    ctx = Ctx(out_dir, log)
    timing = Hn.Timing(out_dir, str(g))
    for job, fold in unit_list(session):
        uid = unit_id(job, fold)
        if unit_done(job, fold, out_dir):
            continue
        if fold is not None and (job_dir(out_dir, job) / "FAILED.txt").exists():
            continue  # one failed fold fails the job: do not burn time on its other folds
        prior = unit_prior(timing, job)
        if not Hn.can_start(prior):
            log(f"DEADLINE skip {uid}: prior {prior:.0f}s x {Hn.EST_FACTOR} > {Hn.seconds_left():.0f}s left to HARD_STOP")
            continue
        try:
            (Path(out_dir) / "claims").mkdir(exist_ok=True)
            os.mkdir(Path(out_dir) / "claims" / uid)
        except FileExistsError:
            continue
        Hn.heartbeat(log, f"START {uid} (prior {prior:.0f}s)")
        t0 = time.time(); ok = True
        try:
            if job["kind"] == "xling":
                run_xling_unit(job, ctx)
            elif job["kind"] == "frozen":
                run_frozen_unit(job, ctx)
            else:
                run_fold_unit(job, fold, ctx)
        except Exception as e:  # noqa: BLE001  one failed unit never takes the session down
            ok = False
            oom = "out of memory" in str(e).lower()
            log(f"FAILED {uid}: {'OOM' if oom else type(e).__name__}: {str(e)[:300]}")
            jd = job_dir(out_dir, job); jd.mkdir(parents=True, exist_ok=True)
            (jd / "FAILED.txt").write_text(f"{uid}\n{traceback.format_exc()}")
        _free_cuda()
        dt = time.time() - t0
        timing.record(timing_key(job), dt, ok)
        Hn.heartbeat(log, f"END {uid} {'ok' if ok else 'FAILED'} in {dt:.0f}s")
        Hn.write_partial(out_dir, log)
    log(f"worker {g} finished")


def _free_cuda():
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


# ------------------------------------------------------------------ s5 CPU arm: classical features + LightGBM
def feats_cache_path():
    return Path(os.environ.get("C2_CACHE", "/kaggle/temp/c2cache")) / "classical_feats.npz"


def prep(out_dir, session):
    """GPU 0, before the workers start: frozen LaBSE type/context features for the classical row (cached outside PACK)."""
    log = make_logger(Path(out_dir) / "logs" / "prep.log")
    if session != 5:
        return
    from . import classical
    from .encoder import MODEL_IDS
    p = feats_cache_path(); p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        log("classical features cached"); return
    all_data = D.load_all(find_data())
    df = scope_frame(all_data, "multi")
    t0 = time.time()
    emb = classical.extract_encoder_features(get_tok(CLASSICAL_ENCODER), df, MODEL_IDS[CLASSICAL_ENCODER])
    tmp = p.with_name(p.name + ".tmp.npz")
    np.savez(tmp, **emb); os.replace(tmp, p)
    log(f"classical features {', '.join(f'{k}{v.shape}' for k, v in emb.items())} in {time.time() - t0:.0f}s")


def gbm(out_dir, seeds=None, n_jobs=2):
    """CPU background process (session 5): gbm_lex / gbm_ctx x 4 sets x 5 seeds, one job per (arm, set, seed)."""
    from . import classical
    log = make_logger(Path(out_dir) / "logs" / "gbm.log")
    timing = Hn.Timing(out_dir, "gbm")
    all_data = D.load_all(find_data())
    multi = scope_frame(all_data, "multi")
    z = np.load(feats_cache_path())
    emb_all = {k: z[k] for k in z.files}
    freqs_all, have_wf = classical.word_freqs(multi)
    if not have_wf:
        log("WARN wordfreq not installed: frequency features are zeros (logged in job.json)")
    off = 0; parts = {}
    for s in SUBSETS:
        n = len(all_data[s]); parts[s] = np.arange(off, off + n); off += n
    for seed in (seeds or classical.GBM_SEEDS):
        for arm in classical.ARMS:
            for (l, t) in SUBSETS:
                job = _job("gbm", "gbm", arm, f"{l}-{t}", seed)
                if (job_dir(out_dir, job) / "job.json").exists():
                    continue
                prior = timing.prior("gbm", default=DEFAULT_UNIT_S["gbm|"])
                if not Hn.can_start(prior):
                    log(f"DEADLINE skip {job['id']}"); continue
                t0 = time.time(); ok = True
                try:
                    df = all_data[(l, t)].reset_index(drop=True)
                    rows = parts[(l, t)]
                    emb = {k: v[rows] for k, v in emb_all.items()}
                    folds = cv.group_folds(df["target"].to_numpy(), cv.K, seed)
                    oof, infos, learner = classical.cv_gbm(df, emb, arm, seed, folds, freqs_all[rows], n_jobs)
                    finalize_job(job, df, None, {0: (np.arange(len(df)), oof)}, {}, out_dir,
                                 {"kind": "gbm", "learner": learner, "wordfreq": have_wf, "fold_info": infos,
                                  "encoder": CLASSICAL_ENCODER})
                    if learner != "lightgbm":
                        log(f"WARN {job['id']}: LightGBM unavailable, used {learner}")
                except Exception:  # noqa: BLE001
                    ok = False
                    log(f"FAILED {job['id']}:\n{traceback.format_exc()}")
                dt = time.time() - t0; timing.record("gbm", dt, ok)
                Hn.heartbeat(log, f"END {job['id']} {'ok' if ok else 'FAILED'} in {dt:.0f}s")
                Hn.write_partial(out_dir, log)
    log("gbm finished")


# ------------------------------------------------------------------ smoke gate (fails fast, one fit per backbone/family)
def smoke(out_dir, session):
    import pandas as pd
    import torch
    import transformers
    log = make_logger(Path(out_dir) / "logs" / "smoke.log")
    log(f"torch {torch.__version__} cuda={torch.cuda.is_available()} n_gpu={torch.cuda.device_count()} "
        f"transformers {transformers.__version__}; HARD_STOP in {Hn.seconds_left() / 3600:.2f} h")
    assert torch.cuda.is_available(), "no CUDA"
    assert Hn.seconds_left() > 3600, "HARD_STOP is less than 1 h away at smoke time: BUDGET_HOURS/SESSION_T0 wrong?"
    allp = D.load_all(find_data())
    for k, df in allp.items():
        probs = D.validate(df, D.EXPECTED_ROWS[k]); assert not probs, (k, probs)
    log("data OK; no gated model is used in c2 (HF token not needed after the data download)")
    # harness self-test: atomic zip in a scratch out dir
    zt = Path(out_dir) / "smoke_tmp"; zt.mkdir(parents=True, exist_ok=True)
    (zt / "a.json").write_text("{}")
    z = Hn.write_zip(zt, zt / "zout", "t.zip"); assert z.exists()
    mini = pd.concat([allp[s].iloc[:12] for s in SUBSETS], ignore_index=True)
    tr, te = np.arange(0, len(mini), 2), np.arange(1, len(mini), 2)
    fams = {(j["kind"], j["model"], j.get("max_len")) for j in job_list(session)}
    from .encoder import encode_frame, fit_predict
    for kind, model, max_len in sorted(fams, key=str):
        t0 = time.time()
        if kind == "frozen":
            from . import frozen
            from .encoder import MODEL_IDS
            tok = get_tok(model)
            pv = allp[("de", "pv")].iloc[:60].reset_index(drop=True)
            enc = encode_frame(tok, pv, "span", 128)
            X = frozen.extract(tok, pv, enc, MODEL_IDS[model])
            res = frozen.cv_frozen(pv, X, seeds=(42,), k=3)
            assert res[0][1].shape == (60, 1) and np.isfinite(res[0][1]).all()
        elif kind == "llm":
            from .llm import LLM_IDS, LLMCfg, fit_predict_llm
            tok = get_llm_tok(model)
            cfg = LLMCfg()
            enc = encode_frame(tok, mini, "span", cfg.max_len, "last")
            assert enc["n_fallback"] <= len(mini) // 4, f"LLM span fallback {enc['n_fallback']}/{len(mini)}"
            big = np.argsort([-len(x) for x in enc["input_ids"]])[:cfg.micro_batch * cfg.accum * 2]  # longest rows
            pred, info = fit_predict_llm(tok, mini, enc, np.sort(big), te[:8], LLM_IDS[model], cfg, 1, log, max_steps=2)
            assert np.isfinite(pred).all()
            log(f"smoke llm {model}: {info['tok_per_s']:.0f} tok/s (2 steps, warm-up incl.), peak {info['peak_gb']:.1f} GB, "
                f"load {info['load_s']:.0f}s")
        else:
            from .encoder import default_cfg
            tok = get_tok(model)
            cfg = default_cfg(model); cfg.batch = 8
            if max_len:
                cfg.max_len = max_len
            enc = encode_frame(tok, mini, "span", cfg.max_len)
            if kind == "pd":
                from .pd import fit_predict_pd
                for mode in ("pd_pooled", "pd_nopool"):
                    pred, info, prior, dev = fit_predict_pd(tok, mini, enc, tr, te, model, mode, cfg, 1, log, max_steps=2)
                    assert pred.shape == (len(te), 2) and np.isfinite(pred).all() and np.allclose(pred, prior + dev)
            elif kind == "nnsep":
                nnm = mini[mini["task"] == "nn"].reset_index(drop=True)
                e2 = encode_frame(tok, nnm, "span", cfg.max_len); ii = np.arange(len(nnm))
                for lc in ((1, 0), (0, 1)):
                    pred, _ = fit_predict(tok, nnm, e2, ii[::2], ii[1::2], model, "span", cfg, 1, log, loss_cols=lc, max_steps=2)
                    assert np.isfinite(pred).all()
            else:  # ft and xling share fit_predict (xling = a different row split only)
                pred, _ = fit_predict(tok, mini, enc, tr, te, model, "span", cfg, 1, log, max_steps=2)
                assert pred.shape == (len(te), 2) and np.isfinite(pred).all()
        log(f"smoke {kind} {model} max_len={max_len}: OK in {time.time() - t0:.0f}s")
        _free_cuda()
    if session == 5:
        from . import classical
        from .encoder import MODEL_IDS
        pv = allp[("en", "pv")].iloc[:80].reset_index(drop=True)
        emb = classical.extract_encoder_features(get_tok(CLASSICAL_ENCODER), pv, MODEL_IDS[CLASSICAL_ENCODER])
        fr, have = classical.word_freqs(pv)
        folds = cv.group_folds(pv["target"].to_numpy(), 3, 42)
        for arm in classical.ARMS:
            oof, _, learner = classical.cv_gbm(pv, emb, arm, 42, folds, fr)
            assert np.isfinite(oof).all()
        log(f"smoke classical OK (learner {learner}, wordfreq {have})")
        _free_cuda()
    import shutil; shutil.rmtree(zt, ignore_errors=True)
    log("SMOKE OK")


# ------------------------------------------------------------------ report
def report(out_dir, session):
    from . import compare as C
    log = make_logger(Path(out_dir) / "logs" / "report.log")
    jd = Path(out_dir) / "jobs"
    if jd.exists():  # finalize fold jobs whose last fold landed but whose finalize was cut
        all_data = D.load_all(find_data())
        for j in job_list(session):
            if is_fold_job(j) and job_dir(out_dir, j).exists():
                try_finalize(j, scope_frame(all_data, j["scope"]), out_dir, log)
    gold = C.load_gold(find_data())
    runs = C.load_runs([out_dir], gold)
    pairs = {2: [("xlmr-large__pd_pooled__multi", "xlmr-large__pd_nopool__multi")],
             3: [("xlmr-large__nn_sep__nn-multi", "xlmr-large__nn_joint__nn-multi")],
             1: [("mdeberta__ft_mdeb_span__multi", "mdeberta__ft_mdeb_span__perlang")],
             5: [("gbm__gbm_ctx__perlang", "gbm__gbm_lex__perlang")],
             6: [("xlmr-large__span_len256__multi", "xlmr-large__span__multi")]}.get(session, [])
    rep = C.full_report(runs, pairs, n_boot=1000)
    status = {"failed_units": sorted(str(p.parent.name) for p in jd.glob("*/FAILED.txt")) if jd.exists() else [],
              "deadline_skips": _count(Path(out_dir) / "logs", "DEADLINE skip"),
              "expected_jobs": [j["id"] for j in job_list(session)],
              "done_jobs": sorted(p.parent.name for p in jd.glob("*/job.json")) if jd.exists() else []}
    rep["status"] = status
    write_json_atomic(Path(out_dir) / "report.json", rep)
    md = C.markdown(rep) + f"\n\nfailed: {status['failed_units']}\ndeadline skips: {status['deadline_skips']}\n"
    (Path(out_dir) / "REPORT.md").write_text(md)
    log(md)


def _count(d, pat):
    n = 0
    for p in Path(d).glob("*.log") if Path(d).exists() else []:
        n += p.read_text(errors="ignore").count(pat)
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke", "prep", "work", "gbm", "report"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--session", type=int, default=1)
    ap.add_argument("--worker", type=int, default=0)
    a = ap.parse_args()
    {"smoke": lambda: smoke(a.out, a.session), "prep": lambda: prep(a.out, a.session),
     "work": lambda: worker(a.session, a.worker, a.out), "gbm": lambda: gbm(a.out),
     "report": lambda: report(a.out, a.session)}[a.cmd]()


if __name__ == "__main__":
    main()
