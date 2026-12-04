"""c3 stage driver (cycle C3, tag c3-r1).  Subcommands: models | smoke | work | report.
  python -m compartment.c3 <cmd> --out PACK --session K [--worker G]
Same unit machinery as c2 (dynamic claims, seed-major, resume-safe fold npz, deadline guard, partial zip after every
unit).  New in C3:
  * training sanity per fit (sanity.py): final train loss threshold + prediction SD + PD deviation SD; one retry with
    seed + 1000; a second failure writes FAILED_TRAINING.txt (never a result) and the unit counts as failed;
  * every session starts with an END-TO-END SELF-SMOKE of its own families (orchestrator 2026-12-04: no separate r0):
    model load -> 2 optimizer steps IN TRAIN MODE at the real micro-batch, every batch padded to the real max_len ->
    predict -> finalize -> score with the real scorer (compare.load_runs/full_report incl. bootstrap) -> partial zip
    read back.  Prints one `SMOKE PASS|FAIL <family>` line per family and exits non-zero on any FAIL.
  * `compdist` arm (mdeb_compdist), fixed QLoRA heads (qlora_*_ln, Qwen-7B and gated Llama-3.1-8B), fold-redo jobs.

Sessions (arm ids immutable; cycles.md C3):
  s1 mdeberta span multi seeds 7, 99 + rerun of 42; mdeberta per-language (4 sets) seeds 7, 99; pd_pooled
     xlmr-large s2024 fold 2 redo (collapse fix)
  s2 mdeberta pd_nopool multi 42/123/2024; mdeb_compdist multi 42/123/2024
  s3 xlmr-large per-language (4 sets) seeds 7, 99; xlmr-base span multi + per-language seeds 7, 99
  s4 qlora_qwen7b_ln multi 42, 123
  s5 qlora_qwen7b_ln multi 2024; qlora_llama8b_ln multi 42
  s6 qlora_llama8b_ln multi 123, 2024
  s7 mdeb_compdist and mdeberta pd_nopool seeds 7, 99 (5 seeds if either becomes a candidate)
"""
from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np

from . import c2, cv, data as D, harness as Hn, sanity as S
from .stage import SUBSETS, find_data, finalize_job, fold_ids, get_tok, make_logger, write_json_atomic

SEEDS = cv.SEEDS
EXTRA = (7, 99)
PERLANG = [f"{l}-{t}" for l, t in SUBSETS]
N_SESSIONS = 7
MDEB = "ft_mdeb_span"   # the C2 variant id of mdeberta span fine-tuning (same arm, so seeds 7/99 join C2's 42/123/2024)
# Prior seconds per unit on one T4.  Measured in C2 (mdeberta multi 258-278, per-lang NN 90-95, PV 41-43; xlmr-large
# multi 551-615, PD 599-630; Qwen 1 epoch 1132-1361) and C1 (xlmr-large per-lang NN 165-211, PV 73-80); others scaled.
DEFAULT_UNIT_S = {
    "ft|mdeberta|ft_mdeb_span|multi": 300, "ft|mdeberta|ft_mdeb_span|en-nn": 110, "ft|mdeberta|ft_mdeb_span|de-nn": 110,
    "ft|mdeberta|ft_mdeb_span|en-pv": 55, "ft|mdeberta|ft_mdeb_span|de-pv": 55,
    "ft|xlmr-large|span|en-nn": 230, "ft|xlmr-large|span|de-nn": 230, "ft|xlmr-large|span|en-pv": 95,
    "ft|xlmr-large|span|de-pv": 95, "ft|xlmr-base|span|multi": 200, "ft|xlmr-base|span|en": 100,
    "ft|xlmr-base|span|de": 100, "compdist|mdeberta": 380, "pd|mdeberta": 330, "pd|xlmr-large": 650,
    "llm|qwen7b": 2500, "llm|llama8b": 2800,
}
LLM_LOAD_S = 240  # smoke budget per LLM load (download is done in setup)


# ------------------------------------------------------------------ job and unit lists (pure)
def _job(kind, model, variant, scope, seed, **kw):
    return c2._job(kind, model, variant, scope, seed, **kw)


def job_list(session: int):
    J = []
    if session == 1:
        for seed in EXTRA:
            J.append(_job("ft", "mdeberta", MDEB, "multi", seed))
        J.append(_job("ft", "mdeberta", MDEB, "multi", 42, run="rerun1"))
        J.append(_job("pd", "xlmr-large", "pd_pooled", "multi", 2024, run="redo_f2", folds=[2]))
        for seed in EXTRA:
            for sc in PERLANG:
                J.append(_job("ft", "mdeberta", MDEB, sc, seed))
    elif session == 2:
        for seed in SEEDS:
            J.append(_job("pd", "mdeberta", "pd_nopool", "multi", seed))
            J.append(_job("compdist", "mdeberta", "mdeb_compdist", "multi", seed))
    elif session == 3:
        for seed in EXTRA:
            for sc in PERLANG:
                J.append(_job("ft", "xlmr-large", "span", sc, seed))
            J.append(_job("ft", "xlmr-base", "span", "multi", seed))
            for sc in PERLANG:
                J.append(_job("ft", "xlmr-base", "span", sc, seed))
    elif session == 4:
        for seed in (42, 123):
            J.append(_job("llm", "qwen7b", "qlora_qwen7b_ln", "multi", seed))
    elif session == 5:
        J.append(_job("llm", "qwen7b", "qlora_qwen7b_ln", "multi", 2024))
        J.append(_job("llm", "llama8b", "qlora_llama8b_ln", "multi", 42))
    elif session == 6:
        for seed in (123, 2024):
            J.append(_job("llm", "llama8b", "qlora_llama8b_ln", "multi", seed))
    elif session == 7:
        for seed in EXTRA:
            J.append(_job("compdist", "mdeberta", "mdeb_compdist", "multi", seed))
            J.append(_job("pd", "mdeberta", "pd_nopool", "multi", seed))
    else:
        raise SystemExit(f"c3 has sessions 1-{N_SESSIONS}, got {session}")
    return J


def job_folds(job):
    return list(job["folds"]) if job.get("folds") is not None else list(range(int(job.get("k", cv.K))))


def unit_list(session: int):
    return [(j, f) for j in job_list(session) for f in job_folds(j)]


def timing_key(job) -> str:
    k = job["kind"]
    if k == "ft":
        return f"ft|{job['model']}|{job['variant']}|{job['scope']}"
    return f"{k}|{job['model']}|{job['variant']}"


def unit_prior(timing: Hn.Timing, job) -> float:
    m = timing.measured(timing_key(job))
    if m:
        return max(m)
    key, best = timing_key(job), None
    for k, v in DEFAULT_UNIT_S.items():
        if key.startswith(k) and (best is None or len(k) > len(best[0])):
            best = (k, v)
    return float(best[1]) if best else 1800.0


def session_models(session: int) -> list[str]:
    """Full HF ids every job of the session needs (prefetched in setup; gated ones with the bot token)."""
    from .encoder import MODEL_IDS
    from .llm import LLM_IDS
    ids = set()
    for j in job_list(session):
        ids.add(LLM_IDS[j["model"]] if j["kind"] == "llm" else MODEL_IDS[j["model"]])
    return sorted(ids)


def family(job) -> tuple:
    return (job["kind"], job["model"], job["variant"] if job["kind"] in ("pd", "llm", "compdist") else "span")


# ------------------------------------------------------------------ fits
def make_fit(job, df, enc, tok, tr, te, log, max_steps=None, pad_to=0):
    """-> (fit(seed) -> (pred, info[, prior, dev]), sanity family, cfg)."""
    if job["kind"] == "llm":
        from .llm import LLM_IDS, fixed_cfg, fit_predict_llm
        cfg = fixed_cfg(); cfg.pad_to = pad_to
        return (lambda s: fit_predict_llm(tok, df, enc, tr, te, LLM_IDS[job["model"]], cfg, s, log, max_steps=max_steps)), "llm", cfg
    from .encoder import default_cfg, fit_predict
    cfg = default_cfg(job["model"]); cfg.pad_to = pad_to
    if job.get("max_len"):
        cfg.max_len = int(job["max_len"])
    if job["kind"] == "pd":
        from .pd import fit_predict_pd
        return (lambda s: fit_predict_pd(tok, df, enc, tr, te, job["model"], job["variant"], cfg, s, log, max_steps=max_steps)), "pd", cfg
    variant = "compdist" if job["kind"] == "compdist" else "span"
    return (lambda s: fit_predict(tok, df, enc, tr, te, job["model"], variant, cfg, s, log, max_steps=max_steps)), \
        ("compdist" if variant == "compdist" else "ft"), cfg


def get_any_tok(job):
    return c2.get_llm_tok(job["model"]) if job["kind"] == "llm" else get_tok(job["model"])


def encode(tok, df, job, max_len):
    from .encoder import encode_frame
    return encode_frame(tok, df, "span", max_len, "last" if job["kind"] == "llm" else "first",
                        with_types=job["kind"] == "compdist")


class Ctx:
    def __init__(self, out_dir, log, all_data=None):
        self.out, self.log = out_dir, log
        self.all_data = all_data if all_data is not None else D.load_all(find_data())
        self.cache = {}

    def frame(self, job):
        return c2.scope_frame(self.all_data, job["scope"])

    def enc(self, tok, job, df, max_len):
        k = (job["model"], job["kind"] == "compdist", job["scope"], max_len)
        if k not in self.cache:
            self.cache = {kk: v for kk, v in self.cache.items() if kk[0] == job["model"]}
            self.cache[k] = encode(tok, df, job, max_len)
        return self.cache[k]


def run_fold_unit(job, fold, ctx: Ctx):
    from dataclasses import asdict
    jd = c2.job_dir(ctx.out, job); jd.mkdir(parents=True, exist_ok=True)
    df = ctx.frame(job)
    folds = fold_ids(df, job["seed"], int(job.get("k", cv.K)))
    tr, te = np.where(folds != fold)[0], np.where(folds == fold)[0]
    tok = get_any_tok(job)
    _, _, cfg0 = make_fit(job, df, None, tok, tr, te, ctx.log)
    enc = ctx.enc(tok, job, df, cfg0.max_len)
    fit, fam, cfg = make_fit(job, df, enc, tok, tr, te, ctx.log)
    res = S.fit_checked(fit, job["seed"] * 10 + fold, fam, ctx.log)
    pred, info = res[0], res[1]
    arrays = {"prior": res[2], "dev": res[3]} if len(res) == 4 else {}
    info["cfg"] = asdict(cfg); info["span_fallback"] = int(enc["n_fallback"])
    c2.save_npz_atomic(jd / f"fold{fold}.npz", idx=te, pred=pred, info=json.dumps(info, default=float), **arrays)
    ctx.log(f"{job['id']} fold {fold}: final_loss={info.get('final_loss', float('nan')):.3f} "
            f"pred_sd={info['pred_sd']:.3f} retry={info['retry']} sanity={info['sanity']}")
    c2.try_finalize(job, df, ctx.out, ctx.log)


def unit_done(job, fold, out_dir) -> bool:
    jd = c2.job_dir(out_dir, job)
    return (jd / "job.json").exists() or (jd / f"fold{fold}.npz").exists()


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
            run_fold_unit(job, fold, ctx)
        except S.TrainingFailed as e:
            ok = False
            log(f"FAILED_TRAINING {uid}: {e}")
            jd.mkdir(parents=True, exist_ok=True)
            (jd / "FAILED_TRAINING.txt").write_text(f"{uid}\n{e}\n")
        except Exception as e:  # noqa: BLE001  one failed unit never takes the session down (report flags it)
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


# ------------------------------------------------------------------ end-to-end self-smoke
def smoke_frame(all_data, scope, n_targets=6):
    import pandas as pd
    parts = []
    for s in c2.SCOPES[scope]:
        d = all_data[s]
        keep = sorted(d["target"].unique())[:n_targets]
        parts.append(d[d["target"].isin(keep)])
    return pd.concat(parts, ignore_index=True)


def smoke(out_dir, session, all_data=None, log=None, n_targets=6, max_steps=2, pad=True):
    """Exit non-zero (raise SystemExit) if any family of this session fails any step."""
    log = log or make_logger(Path(out_dir) / "logs" / "smoke.log")
    import torch
    import transformers
    from . import compare as C
    log(f"torch {torch.__version__} cuda={torch.cuda.is_available()} transformers {transformers.__version__}; "
        f"HARD_STOP in {Hn.seconds_left() / 3600:.2f} h")
    if torch.cuda.is_available() is False and os.environ.get("C3_SMOKE_CPU") != "1":
        raise SystemExit("SMOKE FAIL env: no CUDA")
    if Hn.seconds_left() < 3600 and os.environ.get("C3_SMOKE_CPU") != "1":
        raise SystemExit("SMOKE FAIL env: HARD_STOP is less than 1 h away at smoke time")
    all_data = all_data if all_data is not None else D.load_all(find_data())
    if os.environ.get("C3_SMOKE_CPU") != "1":
        for k, df in all_data.items():
            probs = D.validate(df, D.EXPECTED_ROWS[k])
            if probs:
                raise SystemExit(f"SMOKE FAIL data {k}: {probs}")
    sdir = Path(out_dir) / "smoke_run"
    ctx = Ctx(str(sdir), log, all_data)
    results, fams = {}, {}
    for j in job_list(session):
        fams.setdefault(family(j), j)
    # the sanity/retry path itself (pure): a check that always fails must end in TrainingFailed after one retry
    try:
        S.fit_checked(lambda s: (None, {"final_loss": 9.0, "pred_sd": 1.0}), 1, "ft", log)
        results["sanity_retry"] = "FAIL (no TrainingFailed)"
    except S.TrainingFailed:
        results["sanity_retry"] = "PASS"
    for fam, j in sorted(fams.items(), key=lambda kv: str(kv[0])):
        name = "|".join(fam); t0 = time.time()
        try:
            sj = dict(j, id=f"smoke_{j['model']}__{j['variant']}__multi__s1", seed=1, k=2, scope="multi",
                      run=None, folds=None, model="smoke_" + j["model"])
            sj.pop("run"); sj.pop("folds")
            df = smoke_frame(all_data, "multi", n_targets)
            folds = fold_ids(df, 1, 2)
            real = dict(j, scope="multi")
            tok = get_any_tok(real)
            _, _, cfg0 = make_fit(real, df, None, tok, None, None, log)
            enc = encode(tok, df, real, cfg0.max_len)
            if real["kind"] == "llm":
                assert enc["n_fallback"] <= len(df) // 4, f"LLM span fallback {enc['n_fallback']}/{len(df)}"
            oof, infos = {}, {}
            for f in (0, 1):
                tr = np.where(folds != f)[0]; te = np.where(folds == f)[0]
                tr = tr[np.argsort([-len(enc["input_ids"][i]) for i in tr], kind="stable")]  # longest rows first
                fit, fam_s, cfg = make_fit(real, df, enc, tok, tr, te, log, max_steps=max_steps,
                                           pad_to=cfg0.max_len if pad else 0)
                res = S.fit_checked(fit, 1 + f, fam_s, log, smoke=True)
                pred, info = res[0], res[1]
                assert pred.shape == (len(te), 2) and np.isfinite(pred).all(), "bad prediction shape/values"
                if len(res) == 4:
                    assert np.allclose(pred, res[2] + res[3]), "PD pred != prior + dev"
                assert info.get("steps", max_steps) >= 1, "no optimizer step ran"
                oof[f] = (te, pred); infos[f] = info
            finalize_job(sj, df, None, oof, infos, sdir, {"kind": "smoke", "family": name})
            if real["kind"] == "llm":
                log(f"smoke {name}: peak {infos[0].get('peak_gb', 0):.1f} GB, {infos[0].get('tok_per_s', 0):.0f} tok/s, "
                    f"load {infos[0].get('load_s', 0):.0f}s")
            results[name] = "PASS"
            log(f"smoke {name}: OK in {time.time() - t0:.0f}s (loss {[round(i.get('final_loss', 0), 3) for i in infos.values()]})")
        except Exception as e:  # noqa: BLE001
            results[name] = f"FAIL {type(e).__name__}: {str(e)[:300]}"
            log(traceback.format_exc())
        c2._free_cuda()
    # scoring with the real scorer + bootstrap on the smoke jobs, then a partial zip that must contain them
    try:
        gold = C.load_gold(find_data()) if os.environ.get("C3_SMOKE_CPU") != "1" else \
            __import__("pandas").concat(all_data.values(), ignore_index=True)[["lang", "task", "context_id", "target", "y1", "y2"]]
        runs = C.load_runs([sdir], gold, log)
        arms = sorted(runs)
        need = {f"smoke_{j['model']}__{j['variant']}__multi" for j in fams.values()}
        missing = [a for a in need if a not in runs and not any(results.get("|".join(f), "").startswith("FAIL")
                                                                  for f, jj in fams.items() if f"smoke_{jj['model']}__{jj['variant']}__multi" == a)]
        assert not missing, f"scored arms missing: {missing}"
        if arms:
            rep = C.full_report(runs, [(arms[0], arms[-1])], n_boot=20)
            for a in arms:
                if "avg4" not in rep["tables"][a]:
                    raise AssertionError(f"{a}: no avg4 score")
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


# ------------------------------------------------------------------ report
def report(out_dir, session):
    from . import compare as C
    log = make_logger(Path(out_dir) / "logs" / "report.log")
    jd = Path(out_dir) / "jobs"
    all_data = D.load_all(find_data())
    if jd.exists():
        for j in job_list(session):
            if c2.job_dir(out_dir, j).exists():
                c2.try_finalize(j, c2.scope_frame(all_data, j["scope"]), out_dir, log)
    gold = C.load_gold(find_data())
    runs = C.load_runs([jd.parent], gold) if jd.exists() else {}
    runs = {k: v for k, v in runs.items() if not k.startswith("smoke_")}
    pairs = {2: [("mdeberta__mdeb_compdist__multi", "mdeberta__pd_nopool__multi")],
             3: [("xlmr-base__span__multi", "xlmr-base__span__perlang")]}.get(session, [])
    rep = C.full_report(runs, pairs, n_boot=1000)
    expected = [j["id"] for j in job_list(session)]
    done = sorted(p.parent.name for p in jd.glob("*/job.json")) if jd.exists() else []
    redo = [j["id"] for j in job_list(session) if j.get("folds") is not None
            and all((c2.job_dir(out_dir, j) / f"fold{f}.npz").exists() for f in j["folds"])]
    status = {"failed_units": sorted(p.parent.name for p in jd.glob("*/FAILED.txt")) if jd.exists() else [],
              "failed_training": sorted(p.parent.name for p in jd.glob("*/FAILED_TRAINING.txt")) if jd.exists() else [],
              "retried_folds": _retries(jd), "deadline_skips": c2._count(Path(out_dir) / "logs", "DEADLINE skip"),
              "expected_jobs": expected, "done_jobs": done, "fold_redo_done": redo,
              "missing_jobs": [e for e in expected if e not in done and e not in redo]}
    rep["status"] = status
    write_json_atomic(Path(out_dir) / "report.json", rep)
    md = C.markdown(rep) + "\n\n" + "\n".join(f"{k}: {v}" for k, v in status.items() if k not in ("expected_jobs", "done_jobs"))
    (Path(out_dir) / "REPORT.md").write_text(md + "\n")
    log(md)
    return status


def _retries(jd):
    out = []
    if not jd.exists():
        return out
    for p in jd.glob("*/fold*.npz"):
        try:
            info = json.loads(str(np.load(p, allow_pickle=False)["info"]))
            if info.get("retry"):
                out.append(f"{p.parent.name}/{p.stem}")
        except Exception:  # noqa: BLE001
            pass
    return sorted(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["models", "smoke", "work", "report"])
    ap.add_argument("--out", default=".")
    ap.add_argument("--session", type=int, default=1)
    ap.add_argument("--worker", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "models":
        print(" ".join(session_models(a.session)))
    elif a.cmd == "smoke":
        smoke(a.out, a.session)
    elif a.cmd == "work":
        worker(a.session, a.worker, a.out)
    else:
        st = report(a.out, a.session)
        # no "done" exit when nothing ran: a session with no completed job (and no fold redo) exits non-zero
        if not st["done_jobs"] and not st["fold_redo_done"]:
            raise SystemExit("REPORT: no job completed in this session")


if __name__ == "__main__":
    main()
