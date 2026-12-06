"""c4 stage driver (cycle C4, tag c4-r1).  Subcommands: models | smoke | prep | gbm | work | report.
  python -m compartment.c4 <cmd> --out PACK --session K [--worker G]
Same unit machinery as c3 (dynamic claims in list order, resume-safe fold npz, sanity check + one retry, deadline
guard, partial zip after every unit, end-to-end self-smoke first).  New unit kinds: whole-job `xling` and
`frozen_llm` units, `nnsep` (two checked fits per fold), input variants `cls` (target [SEP] context) and
`mdeb_span_noctx` (the target string alone), fine-tuned e5-large / LaBSE, and (s2) the CPU gbm seeds.
Registered in PROTOCOL.md (2026-12-06) before any C4 result: H4 (8-seed ensemble), H5 (context vs noctx on PV).

Sessions (arm ids immutable; cycles.md C4):
  s1 mdeberta span multi s314/555/1234 (H4 member); mdeberta per-language s314/555/1234 (H3 on 8 seeds, Table 3);
     mdeberta pd_pooled multi 5 seeds (Table 2)
  s2 xlmr-large span multi s314/555/1234 (H4 member); gbm_lex/gbm_ctx s314/555/1234 on the CPU (ens + gbm, 8 seeds)
  s3 mdeberta nn_sep, nn_joint (EN+DE NN), pv_bimulti (EN+DE PV), xling_en2de, xling_de2en; 5 seeds (Table 3)
  s4 mdeb_span_noctx multi 8 seeds (H5); mdeberta cls multi 5 seeds (Table 4, paired with the 5-seed reference)
  s5 fine-tuned span multi on e5-large and LaBSE, 3 seeds each (Table 4)
  s6 frozen Qwen2.5-7B and Llama-3.1-8B (4-bit) + ridge (row 7 / Fig. 2); xlmr-large cls multi 3 seeds (Table 4)
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np

from . import c2, c3, cv, data as D, harness as Hn, sanity as S
from .stage import SUBSETS, find_data, finalize_job, fold_ids, get_tok, make_logger, write_json_atomic

SEEDS = cv.SEEDS                        # 42, 123, 2024
SEEDS5 = tuple(SEEDS) + (7, 99)
NEW = (314, 555, 1234)
SEEDS8 = SEEDS5 + NEW
N_SESSIONS = 6
MDEB = "ft_mdeb_span"                   # C2/C3 variant id of the reference arm (seeds join it)
NOCTX = "mdeb_span_noctx"
FROZEN_LLM = {"qwen7b": "frozen_qwen7b", "llama8b": "frozen_llama8b"}
GBM_SEEDS = NEW
CLASSICAL_ENCODER = c2.CLASSICAL_ENCODER   # labse
N_GPU = 2
SETUP_H = 0.6                           # pip + data + prefetch (LLM weights in s6) + self-smoke, measured C3 0.2-0.4 h
MAX_PLANNED_WALL_H = 8.5                # orchestrator rule for this round
# Prior seconds per unit on one T4.  Measured in C2/C3 (timing/*.jsonl): mdeberta multi fold 258-278, pd_nopool
# 315-381, xlmr-large multi 551-615, xlmr-large nn_joint 338-348, pv_bimulti 151-154, nn_sep 677-702, xling 309-324,
# frozen encoder pass + ridge (4 sets) 651-687.  mdeberta Table-3 arms scaled by the mdeberta/xlmr-large ratio (0.45);
# cls and noctx are guesses (noctx inputs are 3-8 tokens); measured values replace them within the session.
DEFAULT_UNIT_S = {
    "ft|mdeberta|ft_mdeb_span|multi": 300, "ft|mdeberta|ft_mdeb_span|en-nn": 110, "ft|mdeberta|ft_mdeb_span|de-nn": 110,
    "ft|mdeberta|ft_mdeb_span|en-pv": 55, "ft|mdeberta|ft_mdeb_span|de-pv": 55, "pd|mdeberta|pd_pooled": 420, "ft|xlmr-large|span|multi": 650,
    "nnsep|mdeberta|nn_sep": 420, "ft|mdeberta|nn_joint": 220, "ft|mdeberta|pv_bimulti": 110, "xling|mdeberta": 260,
    "ft|mdeberta|mdeb_span_noctx": 220, "ft|mdeberta|cls": 330, "ft|e5-large|span": 700, "ft|labse|span": 280,
    "ft|xlmr-large|cls": 700, "frozen_llm|": 3600,
}


# ------------------------------------------------------------------ job and unit lists (pure)
def _job(kind, model, variant, scope, seed, **kw):
    return c2._job(kind, model, variant, scope, seed, **kw)


def _frozen_llm_job(model):
    return {"kind": "frozen_llm", "model": model, "variant": FROZEN_LLM[model], "scope": "perlang", "seed": 0,
            "id": f"{model}__{FROZEN_LLM[model]}"}


def job_list(session: int):
    J = []
    if session == 1:
        for seed in NEW:
            J.append(_job("ft", "mdeberta", MDEB, "multi", seed))
        for seed in NEW:
            for l, t in SUBSETS:
                J.append(_job("ft", "mdeberta", MDEB, f"{l}-{t}", seed))
        for seed in SEEDS5:
            J.append(_job("pd", "mdeberta", "pd_pooled", "multi", seed))
    elif session == 2:
        for seed in NEW:
            J.append(_job("ft", "xlmr-large", "span", "multi", seed))
    elif session == 3:
        for seed in SEEDS5:
            J.append(_job("nnsep", "mdeberta", "nn_sep", "nn-multi", seed))
            J.append(_job("ft", "mdeberta", "nn_joint", "nn-multi", seed))
            J.append(_job("ft", "mdeberta", "pv_bimulti", "pv-multi", seed))
            J.append(_job("xling", "mdeberta", "xling_en2de", "en2de", seed))
            J.append(_job("xling", "mdeberta", "xling_de2en", "de2en", seed))
    elif session == 4:
        for seed in SEEDS8:
            J.append(_job("ft", "mdeberta", NOCTX, "multi", seed))
        for seed in SEEDS5:
            J.append(_job("ft", "mdeberta", "cls", "multi", seed))
    elif session == 5:
        for seed in SEEDS:
            J.append(_job("ft", "e5-large", "span", "multi", seed))
            J.append(_job("ft", "labse", "span", "multi", seed))
    elif session == 6:
        J.append(_frozen_llm_job("qwen7b"))
        J.append(_job("ft", "xlmr-large", "cls", "multi", SEEDS[0]))
        J.append(_frozen_llm_job("llama8b"))
        for seed in SEEDS[1:]:
            J.append(_job("ft", "xlmr-large", "cls", "multi", seed))
    else:
        raise SystemExit(f"c4 has sessions 1-{N_SESSIONS}, got {session}")
    return J


WHOLE = ("xling", "frozen_llm")


def unit_list(session: int):
    """(job, fold) units in job order; fold None = a whole-job unit (xling, frozen_llm)."""
    return [u for j in job_list(session) for u in ([(j, None)] if j["kind"] in WHOLE else [(j, f) for f in range(cv.K)])]


def gbm_job_ids(session: int):
    if session != 2:
        return []
    from . import classical
    return [f"gbm__{arm}__{l}-{t}__s{seed}" for seed in GBM_SEEDS for arm in classical.ARMS for l, t in SUBSETS]


def expected_job_ids(session: int):
    out = []
    for j in job_list(session):
        if j["kind"] == "frozen_llm":
            out += [f"{j['model']}__{j['variant']}__{l}-{t}__s{s}" for l, t in SUBSETS for s in SEEDS]
        else:
            out.append(j["id"])
    return out + gbm_job_ids(session)


def timing_key(job) -> str:
    if job["kind"] == "ft":
        return f"ft|{job['model']}|{job['variant']}|{job['scope']}"
    return f"{job['kind']}|{job['model']}|{job['variant']}"


def default_prior(job) -> float:
    key, best = timing_key(job), None
    for k, v in DEFAULT_UNIT_S.items():
        if key.startswith(k) and (best is None or len(k) > len(best[0])):
            best = (k, v)
    return float(best[1]) if best else 1800.0


def unit_prior(timing: Hn.Timing, job) -> float:
    m = timing.measured(timing_key(job))
    return max(m) if m else default_prior(job)


def planned_wall_h(session: int) -> float:
    """Planned session wall from the priors: setup + self-smoke + unit sum over the GPUs (+ gbm prep on GPU 0)."""
    gpu_s = sum(default_prior(j) for j, _ in unit_list(session))
    if session == 2:
        gpu_s += 900   # LaBSE feature prep for the gbm arms (C2: about 10 min)
    return SETUP_H + gpu_s / N_GPU / 3600.0


def gpu_hours(session: int) -> float:
    return sum(default_prior(j) for j, _ in unit_list(session)) / 3600.0


def session_models(session: int) -> list[str]:
    from .encoder import MODEL_IDS
    from .llm import LLM_IDS
    ids = set()
    for j in job_list(session):
        ids.add(LLM_IDS[j["model"]] if j["kind"] == "frozen_llm" else MODEL_IDS[j["model"]])
    if session == 2:
        ids.add(MODEL_IDS[CLASSICAL_ENCODER])
    return sorted(ids)


def family(job) -> tuple:
    return (job["kind"], job["model"], job["variant"])


# ------------------------------------------------------------------ inputs and fits
def input_kind(job) -> str:
    return "cls" if job["variant"] == "cls" else ("noctx" if job["variant"] == NOCTX else "span")


def model_frame(job, df):
    """noctx: the context is replaced by the target string (span pooling over the whole target; 100% span coverage on
    the training data, checked 2026-12-06); predictions are then constant within a target by construction."""
    return df.assign(text=df["target"].astype(str)) if input_kind(job) == "noctx" else df


def encode(tok, df, job, max_len):
    from .encoder import encode_frame
    return encode_frame(tok, model_frame(job, df), "cls" if input_kind(job) == "cls" else "span", max_len, "first")


def cfg_for(job, pad_to=0):
    from .encoder import default_cfg
    cfg = default_cfg(job["model"]); cfg.pad_to = pad_to
    return cfg


def make_fit(job, df, enc, tok, tr, te, log, max_steps=None, pad_to=0):
    """-> (fit(seed) -> (pred, info[, prior, dev]), sanity family, cfg).  `df` is the scope frame (gold columns)."""
    from . import encoder as Enc
    cfg = cfg_for(job, pad_to)
    if job["kind"] == "pd":
        from .pd import fit_predict_pd
        return (lambda s: fit_predict_pd(tok, df, enc, tr, te, job["model"], job["variant"], cfg, s, log,
                                         max_steps=max_steps)), "pd", cfg
    variant = "cls" if input_kind(job) == "cls" else "span"
    if job["kind"] == "nnsep":
        def fit(s):
            p1, i1 = Enc.fit_predict(tok, df, enc, tr, te, job["model"], variant, cfg, s, log, loss_cols=(1, 0),
                                     max_steps=max_steps)
            p2, i2 = Enc.fit_predict(tok, df, enc, tr, te, job["model"], variant, cfg, s, log, loss_cols=(0, 1),
                                     max_steps=max_steps)
            pred = np.stack([p1[:, 0], p2[:, 1]], 1)
            sd = float(min(pred[:, 0].std(), pred[:, 1].std()))
            return pred, {"train_s": i1["train_s"] + i2["train_s"], "pred_sd": sd, "collapsed": sd < 0.02,
                          "final_loss": max(i1["final_loss"], i2["final_loss"]),
                          "final_loss_mod": i1["final_loss"], "final_loss_head": i2["final_loss"],
                          "steps": min(i1["steps"], i2["steps"])}
        return fit, "nnsep", cfg
    fam = "xling" if job["kind"] == "xling" else "ft"
    return (lambda s: Enc.fit_predict(tok, df, enc, tr, te, job["model"], variant, cfg, s, log, max_steps=max_steps)), \
        fam, cfg


# hooks (monkeypatched in the CPU tests with a tiny BERT)
def get_llm_tok(model):
    return c2.get_llm_tok(model)


def load_llm(model):
    from .frozen_llm import load_4bit
    from .llm import LLM_IDS
    return load_4bit(LLM_IDS[model])


def encoder_backbone(model):
    return None   # production: classical.extract_encoder_features loads the model itself


class Ctx:
    def __init__(self, out_dir, log, all_data=None):
        self.out, self.log = out_dir, log
        self.all_data = all_data if all_data is not None else D.load_all(find_data())
        self.cache = {}

    def frame(self, job):
        return c2.scope_frame(self.all_data, "multi" if job["kind"] == "xling" else job["scope"])

    def enc(self, tok, job, df, max_len):
        k = (job["model"], input_kind(job), job["scope"] if job["kind"] != "xling" else "multi", max_len)
        if k not in self.cache:
            self.cache = {kk: v for kk, v in self.cache.items() if kk[0] == job["model"]}
            self.cache[k] = encode(tok, df, job, max_len)
        return self.cache[k]


# ------------------------------------------------------------------ unit runners
def run_fold_unit(job, fold, ctx: Ctx):
    from dataclasses import asdict
    jd = c2.job_dir(ctx.out, job); jd.mkdir(parents=True, exist_ok=True)
    df = ctx.frame(job)
    folds = fold_ids(df, job["seed"])
    tr, te = np.where(folds != fold)[0], np.where(folds == fold)[0]
    tok = get_tok(job["model"])
    cfg0 = cfg_for(job)
    enc = ctx.enc(tok, job, df, cfg0.max_len)
    fit, fam, cfg = make_fit(job, df, enc, tok, tr, te, ctx.log)
    res = S.fit_checked(fit, job["seed"] * 10 + fold, fam, ctx.log)
    pred, info = res[0], res[1]
    arrays = {"prior": res[2], "dev": res[3]} if len(res) == 4 else {}
    info["cfg"] = asdict(cfg); info["span_fallback"] = int(enc["n_fallback"]); info["input"] = input_kind(job)
    c2.save_npz_atomic(jd / f"fold{fold}.npz", idx=te, pred=pred, info=json.dumps(info, default=float), **arrays)
    ctx.log(f"{job['id']} fold {fold}: final_loss={info.get('final_loss', float('nan')):.3f} "
            f"pred_sd={info['pred_sd']:.3f} retry={info['retry']} sanity={info['sanity']}")
    c2.try_finalize(job, df, ctx.out, ctx.log)


def run_xling_unit(job, ctx: Ctx, max_steps=None, pad_to=0, rows=None, save_as=None):
    """Train on ALL rows of the source language (NN+PV), predict every row of the other language (one model/seed).
    Smoke: rows = a small frame, max_steps = 2, save_as = the smoke job (ids only; the model is always job's)."""
    from dataclasses import asdict
    df = ctx.frame(job) if rows is None else rows
    src, tgt = ("en", "de") if job["scope"] == "en2de" else ("de", "en")
    tr = np.where(df["lang"] == src)[0]; te = np.where(df["lang"] == tgt)[0]
    tok = get_tok(job["model"])
    cfg0 = cfg_for(job)
    enc = ctx.enc(tok, job, df, cfg0.max_len) if rows is None else encode(tok, df, job, cfg0.max_len)
    if max_steps:
        tr = tr[np.argsort([-len(enc["input_ids"][i]) for i in tr], kind="stable")]
    fit, fam, cfg = make_fit(job, df, enc, tok, tr, te, ctx.log, max_steps=max_steps, pad_to=pad_to)
    res = S.fit_checked(fit, job["seed"] * 10, fam, ctx.log, smoke=bool(max_steps))
    pred, info = res[0], res[1]
    dft = df.iloc[te].reset_index(drop=True)
    info["cfg"] = asdict(cfg)
    finalize_job(save_as or job, dft, None, {0: (np.arange(len(dft)), pred)}, {0: info}, ctx.out,
                 {"kind": "xling", "train_lang": src, "test_lang": tgt, "cfg": asdict(cfg), "retries": {0: info["retry"]},
                  "note": "one model per seed on ALL source-language rows; pooled over all target-language rows"})
    return info


def run_frozen_llm_unit(job, ctx: Ctx, seeds=SEEDS, k=cv.K, frames=None, pad_to=0, out=None, min_sd=0.02, save_as=None):
    """One 4-bit model load, one encoding pass per set, then ridge per set x fold seed (jobs per (set, seed)).
    Smoke: frames = small per-set frames, seeds (1,), k 2, save_as = the smoke job (ids only)."""
    from . import frozen
    from .frozen_llm import ALPHAS, check_preds, extract
    from .llm import LLMCfg
    out = out or ctx.out
    ids = save_as or job
    tok = get_llm_tok(job["model"])
    max_len = LLMCfg().max_len
    frames = frames or {(l, t): ctx.all_data[(l, t)].reset_index(drop=True) for l, t in SUBSETS}
    t0 = time.time()
    model = load_llm(job["model"])
    load_s = time.time() - t0
    X, fb = {}, {}
    try:
        for (l, t), df in frames.items():
            enc = encode_llm(tok, df, max_len)
            fb[(l, t)] = int(enc["n_fallback"])
            if fb[(l, t)] > len(df) // 4:
                raise RuntimeError(f"LLM span fallback {fb[(l, t)]}/{len(df)} on {l}-{t}")
            X[(l, t)] = extract(model, tok, enc, pad_to=pad_to)
    finally:
        del model
        c2._free_cuda()
    enc_s = time.time() - t0
    ctx.log(f"{ids['id']}: load {load_s:.0f}s, features {', '.join(f'{k[0]}-{k[1]}{v.shape}' for k, v in X.items())} "
            f"in {enc_s:.0f}s")
    for (l, t), df in frames.items():
        for s, oof, per_fold in frozen.cv_frozen(df, X[(l, t)], seeds=seeds, k=k, alphas=ALPHAS):
            check_preds(oof, min_sd)
            j = {"id": f"{ids['model']}__{ids['variant']}__{l}-{t}__s{s}", "model": ids["model"],
                 "variant": ids["variant"], "scope": f"{l}-{t}", "seed": s}
            o2 = np.zeros((len(df), 2)); o2[:, :oof.shape[1]] = oof
            finalize_job(j, df, None, {0: (np.arange(len(df)), o2)}, {}, out,
                         {"kind": "frozen_llm", "span_fallback": fb[(l, t)], "per_fold_ridge": per_fold,
                          "alphas": list(ALPHAS), "layers": "mean of last 4 hidden states", "quant": "nf4 4-bit fp16",
                          "load_s": load_s, "encode_s": enc_s})
        ctx.log(f"{ids['id']} {l}-{t} ridge done")
    c2.job_dir(out, ids).mkdir(parents=True, exist_ok=True)
    write_json_atomic(c2.job_dir(out, ids) / "DONE.json", {"job": ids["id"], "unit_marker": True,
                                                            "load_s": load_s, "encode_s": enc_s})


def encode_llm(tok, df, max_len):
    from .encoder import encode_frame
    return encode_frame(tok, df, "span", max_len, "last")


def unit_done(job, fold, out_dir) -> bool:
    jd = c2.job_dir(out_dir, job)
    if (jd / "job.json").exists() or (jd / "DONE.json").exists():
        return True
    return fold is not None and (jd / f"fold{fold}.npz").exists()


# ------------------------------------------------------------------ worker
def worker(session, g, out_dir):
    log = make_logger(Path(out_dir) / "logs" / f"worker{g}.log")
    ctx = Ctx(out_dir, log)
    timing = Hn.Timing(out_dir, str(g))
    for job, fold in unit_list(session):
        uid = c2.unit_id(job, fold)
        if unit_done(job, fold, out_dir):
            continue
        jd = c2.job_dir(out_dir, job)
        if (jd / "FAILED.txt").exists() or (jd / "FAILED_TRAINING.txt").exists():
            continue  # one failed fold fails the job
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
            elif job["kind"] == "frozen_llm":
                run_frozen_llm_unit(job, ctx)
            else:
                run_fold_unit(job, fold, ctx)
        except S.TrainingFailed as e:
            ok = False
            log(f"FAILED_TRAINING {uid}: {e}")
            jd.mkdir(parents=True, exist_ok=True)
            (jd / "FAILED_TRAINING.txt").write_text(f"{uid}\n{e}\n")
        except Exception as e:  # noqa: BLE001  one failed unit never takes the session down (report -> exit 5)
            ok = False
            oom = "out of memory" in str(e).lower()
            log(f"FAILED {uid}: {'OOM' if oom else type(e).__name__}: {str(e)[:300]}")
            jd.mkdir(parents=True, exist_ok=True)
            (jd / "FAILED.txt").write_text(f"{uid}\n{traceback.format_exc()}")
        c2._free_cuda()
        dt = time.time() - t0
        timing.record(timing_key(job), dt, ok)
        Hn.heartbeat(log, f"END {uid} {'ok' if ok else 'FAILED'} in {dt:.0f}s")
        Hn.write_partial(out_dir, log)
    log(f"worker {g} finished")


# ------------------------------------------------------------------ s2: gbm seeds (LaBSE features on GPU 0, LightGBM on CPU)
def require_wordfreq():
    from . import classical
    import pandas as pd
    _, have = classical.word_freqs(pd.DataFrame({"target": ["house"], "part1": ["ho"], "part2": ["use"], "lang": ["en"]}))
    if not have:
        raise SystemExit("FATAL: wordfreq not importable (gbm features would silently be zeros)")


def prep(out_dir, session):
    log = make_logger(Path(out_dir) / "logs" / "prep.log")
    if session != 2:
        return
    from . import classical
    from .encoder import MODEL_IDS
    p = c2.feats_cache_path(); p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        log("classical features cached"); return
    df = c2.scope_frame(D.load_all(find_data()), "multi")
    t0 = time.time()
    emb = classical.extract_encoder_features(get_tok(CLASSICAL_ENCODER), df, MODEL_IDS[CLASSICAL_ENCODER],
                                             backbone=encoder_backbone(CLASSICAL_ENCODER))
    for k, v in emb.items():
        if not np.isfinite(v).all():
            raise SystemExit(f"FATAL: non-finite classical feature {k}")
    tmp = p.with_name(p.name + ".tmp.npz")
    np.savez(tmp, **emb); os.replace(tmp, p)
    log(f"classical features {', '.join(f'{k}{v.shape}' for k, v in emb.items())} in {time.time() - t0:.0f}s")


def gbm(out_dir, session):
    if session != 2:
        return
    require_wordfreq()
    c2.gbm(out_dir, seeds=GBM_SEEDS)


# ------------------------------------------------------------------ end-to-end self-smoke
def smoke(out_dir, session, all_data=None, log=None, n_targets=6, max_steps=2, pad=True):
    """Every family of this session, end to end, on a tiny target subset: load -> 2 optimizer steps IN TRAIN MODE at
    the real micro-batch, every batch padded to the real max_len, longest rows first -> predict -> sanity -> finalize
    -> real scorer (compare.load_runs + full_report incl. bootstrap) -> partial zip read back.  SystemExit on any FAIL."""
    log = log or make_logger(Path(out_dir) / "logs" / "smoke.log")
    import torch
    import transformers
    from . import compare as C
    cpu_test = os.environ.get("C4_SMOKE_CPU") == "1"
    log(f"torch {torch.__version__} cuda={torch.cuda.is_available()} transformers {transformers.__version__}; "
        f"HARD_STOP in {Hn.seconds_left() / 3600:.2f} h")
    if not torch.cuda.is_available() and not cpu_test:
        raise SystemExit("SMOKE FAIL env: no CUDA")
    if Hn.seconds_left() < 3600 and not cpu_test:
        raise SystemExit("SMOKE FAIL env: HARD_STOP is less than 1 h away at smoke time")
    all_data = all_data if all_data is not None else D.load_all(find_data())
    if not cpu_test:
        for k, df in all_data.items():
            probs = D.validate(df, D.EXPECTED_ROWS[k])
            if probs:
                raise SystemExit(f"SMOKE FAIL data {k}: {probs}")
    sdir = Path(out_dir) / "smoke_run"
    ctx = Ctx(str(sdir), log, all_data)
    results, fams, need = {}, {}, set()
    for j in job_list(session):
        fams.setdefault(family(j), j)
    try:
        S.fit_checked(lambda s: (None, {"final_loss": 9.0, "pred_sd": 1.0}), 1, "ft", log)
        results["sanity_retry"] = "FAIL (no TrainingFailed)"
    except S.TrainingFailed:
        results["sanity_retry"] = "PASS"
    for fam, j in sorted(fams.items(), key=lambda kv: str(kv[0])):
        name = "|".join(fam); t0 = time.time()
        sj = {k: v for k, v in j.items() if k not in ("run", "folds")}
        sj.update(model="smoke_" + j["model"], seed=1)
        try:
            if j["kind"] == "frozen_llm":
                frames = {s: c3.smoke_frame(all_data, f"{s[0]}-{s[1]}", n_targets).reset_index(drop=True) for s in SUBSETS}
                sj["id"] = f"smoke_{j['model']}__{j['variant']}"
                from .llm import LLMCfg
                run_frozen_llm_unit(j, ctx, seeds=(1,), k=2, frames=frames, pad_to=LLMCfg().max_len if pad else 0,
                                    out=str(sdir), min_sd=0.0, save_as=sj)
                need.add(f"smoke_{j['model']}__{j['variant']}__perlang")
            elif j["kind"] == "xling":
                sj["id"] = f"smoke_{j['model']}__{j['variant']}__{j['scope']}__s1"
                df = c3.smoke_frame(all_data, "multi", n_targets)
                info = run_xling_unit(j, ctx, max_steps=max_steps, pad_to=cfg_for(j).max_len if pad else 0, rows=df,
                                      save_as=sj)
                assert info.get("steps", max_steps) >= 1, "no optimizer step ran"
                need.add(f"smoke_{j['model']}__{j['variant']}__{j['scope']}")
            else:
                _smoke_fold_job(j, sj, all_data, ctx, sdir, log, n_targets, max_steps, pad, name)
                need.add(smoke_arm(sj))
            results[name] = "PASS"
            log(f"smoke {name}: OK in {time.time() - t0:.0f}s")
        except Exception as e:  # noqa: BLE001
            results[name] = f"FAIL {type(e).__name__}: {str(e)[:300]}"
            log(traceback.format_exc())
        c2._free_cuda()
    if session == 2:
        t0 = time.time()
        try:
            _smoke_gbm(all_data, sdir, log, n_targets)
            need.add("gbm__gbm_ctx__perlang"); need.add("gbm__gbm_lex__perlang")
            results["gbm|labse+lightgbm|wordfreq"] = "PASS"
            log(f"smoke gbm: OK in {time.time() - t0:.0f}s")
        except Exception as e:  # noqa: BLE001
            results["gbm|labse+lightgbm|wordfreq"] = f"FAIL {type(e).__name__}: {str(e)[:300]}"
            log(traceback.format_exc())
        c2._free_cuda()
    try:
        if cpu_test:
            import pandas as pd
            gold = pd.concat(all_data.values(), ignore_index=True)[["lang", "task", "context_id", "target", "y1", "y2"]]
        else:
            gold = C.load_gold(find_data())
        runs = C.load_runs([sdir], gold, log)
        failed = any(v.startswith("FAIL") for k, v in results.items() if k != "sanity_retry")
        missing = sorted(a for a in need if a not in runs)
        assert not missing or failed, f"scored arms missing: {missing}"
        arms = sorted(runs)
        if arms:
            rep = C.full_report(runs, [(arms[0], arms[-1])], n_boot=20)
            for a in arms:
                if "avg4" not in rep["tables"][a] and not a.endswith(("__nn-multi", "__pv-multi", "__en2de", "__de2en")):
                    raise AssertionError(f"{a}: no avg4 score")
                if not any(s in rep["tables"][a] for s in C.SUBS):
                    raise AssertionError(f"{a}: no per-set score")
        z = Hn.write_partial(out_dir, log)
        assert z is not None and z.exists(), "partial zip not written"
        import zipfile
        names = zipfile.ZipFile(z).namelist()
        assert any(n.startswith("smoke_run/jobs/") and n.endswith("job.json") for n in names) or not arms, \
            "partial zip lacks the smoke results"
        results["scoring+zip"] = "PASS"
    except Exception as e:  # noqa: BLE001
        results["scoring+zip"] = f"FAIL {type(e).__name__}: {str(e)[:300]}"
        log(traceback.format_exc())
    for k, v in results.items():
        log(f"SMOKE {'PASS' if v == 'PASS' else 'FAIL'} {k}" + ("" if v == "PASS" else f": {v}"))
    write_json_atomic(Path(out_dir) / "smoke.json", results)
    bad = [k for k, v in results.items() if v != "PASS"]
    if bad:
        raise SystemExit(f"SMOKE FAILED: {bad}")
    log("SMOKE OK")
    return results


def smoke_arm(sj):
    from .compare import arm_key
    return arm_key({"model": sj["model"], "variant": sj["variant"], "scope": sj["scope"]})


def _smoke_fold_job(j, sj, all_data, ctx, sdir, log, n_targets, max_steps, pad, name):
    sj["id"] = f"smoke_{j['model']}__{j['variant']}__{j['scope']}__s1"
    df = c3.smoke_frame(all_data, j["scope"], n_targets)
    folds = fold_ids(df, 1, 2)
    tok = get_tok(j["model"])
    cfg0 = cfg_for(j)
    enc = encode(tok, df, j, cfg0.max_len)
    if input_kind(j) == "noctx":
        assert enc["n_fallback"] == 0, f"noctx span fallback {enc['n_fallback']}"
    oof, infos = {}, {}
    for f in (0, 1):
        tr = np.where(folds != f)[0]; te = np.where(folds == f)[0]
        tr = tr[np.argsort([-len(enc["input_ids"][i]) for i in tr], kind="stable")]   # longest rows first
        fit, fam_s, cfg = make_fit(j, df, enc, tok, tr, te, log, max_steps=max_steps, pad_to=cfg0.max_len if pad else 0)
        res = S.fit_checked(fit, 1 + f, fam_s, log, smoke=True)
        pred, info = res[0], res[1]
        assert pred.shape == (len(te), 2) and np.isfinite(pred).all(), "bad prediction shape/values"
        if len(res) == 4:
            assert np.allclose(pred, res[2] + res[3]), "PD pred != prior + dev"
        assert info.get("steps", max_steps) >= 1, "no optimizer step ran"
        oof[f] = (te, pred); infos[f] = info
    finalize_job(sj, df, None, oof, infos, sdir, {"kind": "smoke", "family": name})


def _smoke_gbm(all_data, sdir, log, n_targets):
    from . import classical
    from .encoder import MODEL_IDS
    require_wordfreq()
    df = c3.smoke_frame(all_data, "multi", n_targets)
    emb_all = classical.extract_encoder_features(get_tok(CLASSICAL_ENCODER), df, MODEL_IDS[CLASSICAL_ENCODER],
                                                 backbone=encoder_backbone(CLASSICAL_ENCODER))
    freqs_all, have = classical.word_freqs(df)
    assert have, "wordfreq missing"
    for (l, t) in SUBSETS:
        rows = np.where((df["lang"] == l) & (df["task"] == t))[0]
        sub = df.iloc[rows].reset_index(drop=True)
        emb = {k: v[rows] for k, v in emb_all.items()}
        folds = cv.group_folds(sub["target"].to_numpy(), 2, 1)
        for arm in classical.ARMS:
            oof, infos, learner = classical.cv_gbm(sub, emb, arm, 1, folds, freqs_all[rows])
            assert np.isfinite(oof).all(), "gbm non-finite"
            if learner != "lightgbm" and os.environ.get("C4_SMOKE_CPU") != "1":
                raise AssertionError(f"LightGBM unavailable (learner {learner})")
            finalize_job({"id": f"gbm__{arm}__{l}-{t}__s1", "model": "gbm", "variant": arm, "scope": f"{l}-{t}",
                          "seed": 1}, sub, None, {0: (np.arange(len(sub)), oof)}, {}, sdir, {"kind": "smoke"})


# ------------------------------------------------------------------ report
def report(out_dir, session):
    from . import compare as C
    log = make_logger(Path(out_dir) / "logs" / "report.log")
    jd = Path(out_dir) / "jobs"
    all_data = D.load_all(find_data())
    if jd.exists():
        for j in job_list(session):
            if j["kind"] not in WHOLE and c2.job_dir(out_dir, j).exists():
                c2.try_finalize(j, c2.scope_frame(all_data, j["scope"]), out_dir, log)
    gold = C.load_gold(find_data())
    runs = C.load_runs([jd.parent], gold) if jd.exists() else {}
    runs = {k: v for k, v in runs.items() if not k.startswith("smoke_")}
    pairs = {3: [("mdeberta__nn_sep__nn-multi", "mdeberta__nn_joint__nn-multi")],
             5: [("e5-large__span__multi", "labse__span__multi")],
             6: [("qwen7b__frozen_qwen7b__perlang", "llama8b__frozen_llama8b__perlang")]}.get(session, [])
    rep = C.full_report(runs, pairs, n_boot=1000)
    expected = expected_job_ids(session)
    done = sorted(p.parent.name for p in jd.glob("*/job.json")) if jd.exists() else []
    status = {"failed_units": sorted(p.parent.name for p in jd.glob("*/FAILED.txt")) if jd.exists() else [],
              "failed_training": sorted(p.parent.name for p in jd.glob("*/FAILED_TRAINING.txt")) if jd.exists() else [],
              "retried_folds": c3._retries(jd), "deadline_skips": c2._count(Path(out_dir) / "logs", "DEADLINE skip"),
              "gbm_failed": c2._count(Path(out_dir) / "logs", "FAILED gbm__"),
              "expected_jobs": expected, "done_jobs": done, "fold_redo_done": [],
              "missing_jobs": [e for e in expected if e not in done]}
    rep["status"] = status
    write_json_atomic(Path(out_dir) / "report.json", rep)
    md = C.markdown(rep) + "\n\n" + "\n".join(f"{k}: {v}" for k, v in status.items() if k not in ("expected_jobs", "done_jobs"))
    (Path(out_dir) / "REPORT.md").write_text(md + "\n")
    log(md)
    return status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["models", "plan", "smoke", "prep", "gbm", "work", "report"])
    ap.add_argument("--out", default=".")
    ap.add_argument("--session", type=int, default=1)
    ap.add_argument("--worker", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "models":
        print(" ".join(session_models(a.session)))
    elif a.cmd == "plan":
        for s in range(1, N_SESSIONS + 1):
            print(f"s{s}: {len(unit_list(s))} units, {gpu_hours(s):.2f} GPU-h unit sum, planned wall {planned_wall_h(s):.2f} h")
    elif a.cmd == "smoke":
        smoke(a.out, a.session)
    elif a.cmd == "prep":
        prep(a.out, a.session)
    elif a.cmd == "gbm":
        gbm(a.out, a.session)
    elif a.cmd == "work":
        worker(a.session, a.worker, a.out)
    else:
        st = report(a.out, a.session)
        if not st["done_jobs"]:
            raise SystemExit("REPORT: no job completed in this session")


if __name__ == "__main__":
    main()
