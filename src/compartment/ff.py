"""Final fit, pre-test stage `ff_r1` (tag ff-r1; GPU, 1 session).  Subcommands:
  python -m compartment.ff models | plan | trial --dest D | bases --out PACK | smoke --out PACK | work --out PACK --worker G
                         | report --out PACK
Frozen system (PROTOCOL.md 2026-12-12 entry, before any final-fit result): `ens_mdeb_xlmrl` = mdeberta-v3-base span
multi + xlm-roberta-large span multi, the C2-C4 recipes unchanged (encoder.default_cfg), each fitted on ALL training
rows of the four sets (9,825 contexts) with the 8 pre-registered seeds 42/123/2024/7/99/314/555/1234 (16 fits; H4 in
the running c4-r1 only decides which members the test stage uses, so both are fitted now).  Per fit:
  train (sanity rule + one retry, seed + 1000) -> in-sample pred SD check -> save the trainable state in fp16
  (everything except the frozen word embeddings; the base checkpoint at the recorded revision supplies them)
  -> reload into a fresh model and re-predict the probe rows (trial set, else 32 training rows): max |diff| <= 0.05
  -> upload to the private HF repo (hfio, separate online process), verify file list + sizes -> DONE marker.
Report: trial predictions for both candidate systems (official files, no header, zipped at the root, validated
against the trial ids; official metrics on the 20 trial rows = format check only), MANIFEST.json + trial_preds.json +
the trial inputs uploaded to the repo for the test stage (`fftest.py`); exit 5 on a missing fit or a missing trial.
Weights never enter the result zip (harness excludes .safetensors; they live in $FF_WEIGHTS outside $WORK).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

from . import data as D, harness as Hn, sanity as S
from .stage import SUBSETS, find_data, get_tok, make_logger, write_json_atomic

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs" / "ff_final_system.json"
MEMBERS = ("xlmr-large", "mdeberta")
SEEDS8 = (42, 123, 2024, 7, 99, 314, 555, 1234)
VARIANT = "span"
SYSTEMS = {"ens_mdeb_xlmrl": ("mdeberta", "xlmr-large"), "mdeberta": ("mdeberta",)}
MIN_SEEDS = 5            # a member with fewer healthy seeds is dropped (PROTOCOL fallback)
RELOAD_TOL = 0.05        # max |pred(reloaded fp16 state) - pred(in-memory model)| on the probe rows, rating units
CLIP = (0.0, 5.0)
N_GPU = 2
SETUP_H = 0.6
MAX_PLANNED_WALL_H = 8.5
# Prior seconds per full fit on one T4: CV fold unit (C2-C4 measured, 80% of the rows: mdeberta multi 258-278 s,
# xlmr-large multi 551-615 s) x 1.25 for 100% of the rows, + in-sample prediction, reload check and upload.
DEFAULT_UNIT_S = {"mdeberta": 470, "xlmr-large": 1050}
TRIAL_SETS = (("en", "nn"), ("en", "pv"))
TRIAL_DRIVE_ID = "1COCLTxYPc-tBFhjVyaQfc7dn-o-1AfFO"   # Codabench 17971 Data page, public trial link (2 x 10 EN rows)
OFFICIAL_TEST_ROWS = {("en", "nn"): 908, ("en", "pv"): 414, ("de", "nn"): 833, ("de", "pv"): 400}   # Data page


def uid(model, seed) -> str:
    return f"{model}__{VARIANT}__s{seed}"


def unit_list():
    """Seed-major, xlmr-large first within a seed (longer unit), so a cut session holds complete early seeds."""
    return [(m, s) for s in SEEDS8 for m in MEMBERS]


def gpu_hours() -> float:
    return sum(DEFAULT_UNIT_S[m] for m, _ in unit_list()) / 3600.0


def planned_wall_h() -> float:
    return SETUP_H + gpu_hours() / N_GPU


def model_ids():
    from .encoder import MODEL_IDS
    return [MODEL_IDS[m] for m in MEMBERS]


def weights_root() -> Path:
    return Path(os.environ.get("FF_WEIGHTS", "/kaggle/temp/ffweights"))


def trial_dir() -> Path:
    return Path(os.environ.get("FF_TRIAL", "/kaggle/temp/fftrial"))


# ------------------------------------------------------------------ config (system switch, decided at the c4-r1 ingest)
def load_config(path=None) -> dict:
    c = json.loads(Path(path or os.environ.get("FF_CONFIG", CONFIG)).read_text())
    if c["system"] not in tuple(SYSTEMS) + ("pending",):
        raise ValueError(f"config: unknown system {c['system']}")
    return c


def system_ready(c: dict) -> list[str]:
    """Problems that forbid a TEST submission with this config (empty = ready)."""
    bad = []
    if c["system"] == "pending" or c.get("h4") not in ("supported", "not_supported"):
        bad.append("system/H4 still pending: run scripts/ff_weights.py at the c4-r1 ingest and commit the config")
    if c["system"] == "ens_mdeb_xlmrl" and c.get("h4") != "supported":
        bad.append("ensemble chosen but H4 is not 'supported'")
    if c["system"] == "mdeberta" and c.get("h4") == "supported":
        bad.append("H4 supported but the system is mdeberta (PROTOCOL: supported -> ens_mdeb_xlmrl)")
    if c["system"] == "ens_mdeb_xlmrl":
        w = c.get("weights") or {}
        for l, t in SUBSETS:
            v = w.get(f"{l}-{t}")
            if not v or len(v) != 2 or abs(sum(v) - 1) > 1e-6 or min(v) < 0:
                bad.append(f"weights for {l}-{t} missing/invalid: {v}")
    return bad


def combine(per_model: dict, system: str, weights: dict | None, min_seeds: int = MIN_SEEDS, sets=None, log=print):
    """per_model {model: {seed: {(l,t): (n,2)}}} -> ({(l,t): (n,2) clipped to [0,5]}, info).
    Seed mean inside a member, then the per-set weights [w_mdeberta, w_xlmr-large] (ensemble).  Pre-registered
    fallbacks: xlmr-large with < min_seeds seeds -> mdeberta alone; mdeberta with < min_seeds -> error."""
    info = {"requested": system, "system": system, "fallback": None, "weights_pending": False}
    seeds = {m: sorted(per_model.get(m, {})) for m in SYSTEMS[system]}
    if len(seeds.get("mdeberta", [])) < min_seeds:
        raise RuntimeError(f"mdeberta has {len(seeds.get('mdeberta', []))} < {min_seeds} seeds: no submission possible")
    if system == "ens_mdeb_xlmrl" and len(seeds["xlmr-large"]) < min_seeds:
        info.update(system="mdeberta", fallback=f"xlmr-large has {len(seeds['xlmr-large'])} < {min_seeds} seeds")
        log(f"FALLBACK: {info['fallback']} -> mdeberta alone")
        system = "mdeberta"
    info["seeds"] = {m: sorted(per_model[m]) for m in SYSTEMS[system]}
    any_m = SYSTEMS[system][0]
    sets = sets or sorted(next(iter(per_model[any_m].values())))
    mean = {m: {k: np.mean([np.asarray(per_model[m][s][k], float) for s in per_model[m]], 0) for k in sets}
            for m in SYSTEMS[system]}
    out, used = {}, {}
    for k in sets:
        if system == "mdeberta":
            P = mean["mdeberta"][k]; used[f"{k[0]}-{k[1]}"] = [1.0, 0.0]
        else:
            w = (weights or {}).get(f"{k[0]}-{k[1]}")
            if not w:
                w = [0.5, 0.5]; info["weights_pending"] = True
            P = w[0] * mean["mdeberta"][k] + w[1] * mean["xlmr-large"][k]; used[f"{k[0]}-{k[1]}"] = [float(x) for x in w]
        out[k] = np.clip(P, *CLIP)
    info["weights"] = used
    return out, info


# ------------------------------------------------------------------ trial input (public; HF copies first, Drive last)
def _extract_trial(blob: bytes, dest: Path) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    if blob[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            for n in z.namelist():
                base = Path(n).name
                if base.endswith("-trial.tsv") and not n.startswith("__MACOSX"):
                    (dest / base).write_bytes(z.read(n)); out.append(dest / base)
    elif blob.lstrip()[:15].lower().startswith(b"contextid"):
        task = "nn" if b"Compound" in blob.split(b"\n", 1)[0] else "pv"
        p = dest / f"en-{task}-trial.tsv"; p.write_bytes(blob); out.append(p)
    return out


def fetch_trial(dest, log=print) -> dict:
    """-> {(l,t): unified frame} for en-nn / en-pv trial.  Sources in order: the final-fit repo `trial/`, the private
    data repo `trial/`, the public Google Drive link of the Data page.  Raises SystemExit when none works."""
    from . import hfio
    dest = Path(dest)
    if not all((dest / f"{l}-{t}-trial.tsv").exists() for l, t in TRIAL_SETS):
        for repo, rtype in ((hfio.REPO, "model"), (hfio.DATA_REPO, "dataset")):
            try:
                from huggingface_hub import snapshot_download
                snapshot_download(repo_id=repo, repo_type=rtype, token=hfio.token(), local_dir=str(dest / "_hf"),
                                  allow_patterns=["trial/*-trial.tsv"])
                for p in (dest / "_hf" / "trial").glob("*-trial.tsv"):
                    shutil.copy(p, dest / p.name)
            except BaseException as e:  # noqa: BLE001 (SystemExit from hfio.token too)
                log(f"trial: {repo} not usable ({type(e).__name__}: {str(e)[:120]})")
            if all((dest / f"{l}-{t}-trial.tsv").exists() for l, t in TRIAL_SETS):
                log(f"trial: from {repo}"); break
    if not all((dest / f"{l}-{t}-trial.tsv").exists() for l, t in TRIAL_SETS):
        url = f"https://drive.usercontent.google.com/download?id={TRIAL_DRIVE_ID}&export=download&confirm=t"
        for i in range(3):
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    got = _extract_trial(r.read(), dest)
                log(f"trial: Google Drive -> {[p.name for p in got]}")
                break
            except Exception as e:  # noqa: BLE001
                log(f"trial: Google Drive attempt {i + 1} failed: {type(e).__name__}: {str(e)[:120]}")
                time.sleep(5)
    missing = [f"{l}-{t}" for l, t in TRIAL_SETS if not (dest / f"{l}-{t}-trial.tsv").exists()]
    if missing:
        raise SystemExit(f"TRIAL NOT FOUND: {missing} (put en-nn-trial.tsv / en-pv-trial.tsv under trial/ in {hfio.DATA_REPO})")
    frames = {(l, t): D.read_input(dest / f"{l}-{t}-trial.tsv", l, t) for l, t in TRIAL_SETS}
    for k, df in frames.items():
        if len(df) == 0:
            raise SystemExit(f"TRIAL {k}: empty")
    return frames


def try_trial(log=print):
    d = trial_dir()
    if all((d / f"{l}-{t}-trial.tsv").exists() for l, t in TRIAL_SETS):
        return {(l, t): D.read_input(d / f"{l}-{t}-trial.tsv", l, t) for l, t in TRIAL_SETS}
    log("WARN trial input not available in this session (setup could not fetch it)")
    return None


# ------------------------------------------------------------------ base checkpoints pinned by revision
def resolve_bases(out_dir, log=print) -> dict:
    """Download every base model at its current `main` (this also writes refs/main, which the OFFLINE training loads
    resolve) and record the snapshot's commit hash (base_revisions.json); the test stage loads exactly that commit."""
    from huggingface_hub import list_repo_files, snapshot_download
    from .prefetch import patterns
    revs = {}
    for mid in model_ids():
        p = snapshot_download(mid, allow_patterns=patterns(list_repo_files(mid)), ignore_patterns=["original/*"])
        revs[mid] = Path(p).name
        if len(revs[mid]) != 40:
            raise SystemExit(f"base {mid}: unexpected snapshot path {p}")
        log(f"base {mid} @ {revs[mid]}")
    write_json_atomic(Path(out_dir) / "base_revisions.json", revs)
    return revs


def base_revisions(out_dir) -> dict:
    p = Path(out_dir) / "base_revisions.json"
    return json.loads(p.read_text()) if p.exists() else {}


# ------------------------------------------------------------------ frames, prediction, reload
def multi_frame(frames: dict):
    import pandas as pd
    keys = [k for k in SUBSETS if k in frames]
    df = pd.concat([frames[k] for k in keys], ignore_index=True)
    return df, keys


def split_preds(df, keys, P) -> dict:
    out = {}
    for k in keys:
        ix = np.where((df["lang"] == k[0]) & (df["task"] == k[1]))[0]
        out[k] = P[ix]
    return out


def predict_frames(model, tok, frames: dict, cfg, norm, device=None) -> dict:
    from .encoder import encode_frame, predict_rows
    df, keys = multi_frame(frames)
    enc = encode_frame(tok, df, "span", cfg.max_len, "first")
    P = predict_rows(model, tok, df, enc, np.arange(len(df)), norm, cfg, device)
    return split_preds(df, keys, P)


def probe_frames(all_data, trial):
    if trial is not None:
        return trial, "trial"
    out = {}
    for k in SUBSETS[:2]:
        d = all_data[k]
        out[k] = d.iloc[np.argsort(-d["text"].str.len().to_numpy(), kind="stable")[:16]].reset_index(drop=True)
    return out, "train"


def max_diff(a: dict, b: dict) -> float:
    return float(max(np.abs(np.asarray(a[k], float) - np.asarray(b[k], float)).max() for k in a))


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def upload_dir(local, dest, log=print):
    """hfio in its own ONLINE process (the workers run with HF_HUB_OFFLINE=1); raises on failure."""
    env = {k: v for k, v in os.environ.items() if k not in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
    r = subprocess.run([sys.executable, "-m", "compartment.hfio", "upload", "--local", str(local), "--dest", dest],
                       env=env, capture_output=True, text=True, timeout=3600)
    for line in (r.stdout + r.stderr).splitlines()[-6:]:
        log(f"  hfio| {line}")
    if r.returncode != 0:
        raise RuntimeError(f"upload of {dest} failed (rc {r.returncode})")


# hooks (monkeypatched in the CPU tests)
def base_path(model, out_dir=None):
    from .encoder import MODEL_IDS
    return MODEL_IDS[model]


def upload(local, dest, log=print):
    return upload_dir(local, dest, log)


# ------------------------------------------------------------------ one full fit
class Ctx:
    def __init__(self, out_dir, log, all_data=None, trial="auto"):
        self.out, self.log = Path(out_dir), log
        self.all_data = all_data if all_data is not None else D.load_all(find_data())
        self.train, _ = multi_frame(self.all_data)
        self.trial = try_trial(log) if trial == "auto" else trial
        self.probe, self.probe_source = probe_frames(self.all_data, self.trial)
        self.enc_cache = {}

    def enc(self, model, tok, max_len):
        if model not in self.enc_cache:   # one encoding per member tokenizer (two members: small)
            from .encoder import encode_frame
            self.enc_cache[model] = encode_frame(tok, self.train, "span", max_len, "first")
        return self.enc_cache[model]


def fit_unit(model, seed, ctx: Ctx, max_steps=None, pad_to=0, rows=None, dest_prefix="models", smoke=False):
    """Full fit of one member/seed on ALL training rows (or `rows` in the smoke), save + reload check + upload.
    Returns the DONE record.  Raises S.TrainingFailed / RuntimeError on failure."""
    import torch
    from . import encoder as Enc
    log = ctx.log
    u = uid(model, seed)
    tok = get_tok(model)
    cfg = Enc.default_cfg(model); cfg.pad_to = pad_to
    if rows is None:
        df, enc = ctx.train, ctx.enc(model, tok, cfg.max_len)
        idx = np.arange(len(df))
    else:
        df = rows
        enc = Enc.encode_frame(tok, df, "span", cfg.max_len, "first")
        idx = np.argsort([-len(x) for x in enc["input_ids"]], kind="stable")   # longest rows first
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"{u}: {len(df)} rows, span_fallback {enc['n_fallback']}, cfg lr {cfg.lr} epochs {cfg.epochs} batch {cfg.batch}")

    def fit(s):
        m, norm, info = Enc.train_model(tok, df, enc, idx, model, "span", cfg, s, log, device=device, max_steps=max_steps)
        p = Enc.predict_rows(m, tok, df, enc, np.arange(len(df)), norm, cfg, device)
        info["pred_sd"] = float(p[:, 0].std())
        info["collapsed"] = info["pred_sd"] < S.PRED_SD_MIN
        m.to("cpu")
        if device == "cuda":
            torch.cuda.empty_cache()
        return p, info, (m, norm)

    t0 = time.time()
    p_in, info, (m, norm) = S.fit_checked(fit, seed, "ft", log, smoke=smoke)
    info["init_seed"] = seed + S.RETRY_OFFSET * info["retry"]
    from .metrics import score_frame
    insample = {f"{l}-{t}": score_frame(df.iloc[ix], p_in[ix] if t == "nn" else p_in[ix, :1])["mean"]["target_rho"]
                for (l, t), sub in df.groupby(["lang", "task"]).groups.items() for ix in [np.asarray(list(sub))]}
    wdir = weights_root() / ("smoke" if smoke else "models") / u
    if wdir.exists():
        shutil.rmtree(wdir)
    wdir.mkdir(parents=True)
    n_params = Enc.save_trainable(m, wdir / "trainable.safetensors")
    m.to(device)
    probe_mem = predict_frames(m, tok, ctx.probe, cfg, norm, device)
    del m
    if device == "cuda":
        torch.cuda.empty_cache()
    m2 = Enc.load_trainable(base_path(model, ctx.out), wdir / "trainable.safetensors", "span", cfg).to(device)
    probe_rel = predict_frames(m2, tok, ctx.probe, cfg, norm, device)
    del m2
    if device == "cuda":
        torch.cuda.empty_cache()
    diff = max_diff(probe_mem, probe_rel)
    log(f"{u}: reload check max |diff| {diff:.4f} on {sum(len(v) for v in ctx.probe.values())} probe rows")
    if not diff <= RELOAD_TOL:
        raise RuntimeError(f"{u}: reloaded fp16 state differs from the trained model by {diff:.4f} > {RELOAD_TOL}")
    from .encoder import MODEL_IDS
    meta = {"uid": u, "model": model, "base": MODEL_IDS[model], "base_revision": base_revisions(ctx.out).get(MODEL_IDS[model]),
            "variant": VARIANT, "seed": seed, "init_seed": info["init_seed"], "retry": info["retry"],
            "sanity": info["sanity"], "final_loss": info["final_loss"], "pred_sd_insample": info["pred_sd"],
            "insample_target_rho": insample, "steps": info["steps"], "train_s": info["train_s"],
            "rows": int(len(df)), "cfg": {**cfg.__dict__}, "norm": norm, "n_params_saved": int(n_params),
            "dtype": "fp16 (cast to fp32 at load)", "frozen_from_base": "word_embeddings",
            "safetensors_sha256": sha256(wdir / "trainable.safetensors"),
            "size_bytes": (wdir / "trainable.safetensors").stat().st_size, "sha": os.environ.get("CI_SHA", "unknown"),
            "probe_source": ctx.probe_source, "reload_max_diff": diff,
            "probe_ids": {f"{l}-{t}": ctx.probe[(l, t)]["context_id"].astype(str).tolist() for l, t in ctx.probe},
            "probe_preds": {f"{l}-{t}": np.asarray(v).round(6).tolist() for (l, t), v in probe_mem.items()}}
    write_json_atomic(wdir / "meta.json", meta)
    dest = f"{dest_prefix}/{u}"
    upload(wdir, dest, log)
    jd = ctx.out / "jobs" / u
    jd.mkdir(parents=True, exist_ok=True)
    np.savez(jd / "probe.npz", **{f"{l}-{t}": v for (l, t), v in probe_mem.items()})
    rec = {**{k: v for k, v in meta.items() if k not in ("probe_preds", "probe_ids")}, "uploaded": dest,
           "unit_s": time.time() - t0}
    write_json_atomic(jd / "DONE.json", rec)
    shutil.rmtree(wdir, ignore_errors=True)   # verified on the hub; keep /kaggle/temp small
    return rec


# ------------------------------------------------------------------ worker
def unit_prior(timing: Hn.Timing, model) -> float:
    m = timing.measured(f"ff|{model}")
    return max(m) if m else float(DEFAULT_UNIT_S[model])


def worker(g, out_dir, ctx=None):
    log = make_logger(Path(out_dir) / "logs" / f"worker{g}.log")
    ctx = ctx or Ctx(out_dir, log)
    ctx.log = log
    timing = Hn.Timing(out_dir, str(g))
    for model, seed in unit_list():
        u = uid(model, seed)
        jd = Path(out_dir) / "jobs" / u
        if (jd / "DONE.json").exists() or (jd / "FAILED.txt").exists() or (jd / "FAILED_TRAINING.txt").exists():
            continue
        prior = unit_prior(timing, model)
        if not Hn.can_start(prior):
            log(f"DEADLINE skip {u}: prior {prior:.0f}s x {Hn.EST_FACTOR} > {Hn.seconds_left():.0f}s left to HARD_STOP")
            continue
        try:
            (Path(out_dir) / "claims").mkdir(exist_ok=True)
            os.mkdir(Path(out_dir) / "claims" / u)
        except FileExistsError:
            continue
        Hn.heartbeat(log, f"START {u} (prior {prior:.0f}s)")
        t0 = time.time(); ok = True
        try:
            fit_unit(model, seed, ctx)
        except S.TrainingFailed as e:
            ok = False
            log(f"FAILED_TRAINING {u}: {e}")
            jd.mkdir(parents=True, exist_ok=True); (jd / "FAILED_TRAINING.txt").write_text(f"{u}\n{e}\n")
        except Exception as e:  # noqa: BLE001
            ok = False
            log(f"FAILED {u}: {type(e).__name__}: {str(e)[:300]}")
            jd.mkdir(parents=True, exist_ok=True); (jd / "FAILED.txt").write_text(f"{u}\n{traceback.format_exc()}")
        _free()
        dt = time.time() - t0
        timing.record(f"ff|{model}", dt, ok)
        Hn.heartbeat(log, f"END {u} {'ok' if ok else 'FAILED'} in {dt:.0f}s")
        Hn.write_partial(out_dir, log)
    log(f"worker {g} finished")


def _free():
    try:
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


# ------------------------------------------------------------------ self-smoke (real path, tiny steps)
def smoke(out_dir, all_data=None, log=None, n_rows=48, max_steps=2, pad=True, hf_smoke=None):
    """Every real path once: data check; trial input present (FAIL if not); per member: 2 optimizer steps IN TRAIN
    MODE at the real micro-batch on the LONGEST rows padded to the real max_len -> in-sample predict -> fp16 save ->
    reload into a fresh base model -> probe re-predict within RELOAD_TOL -> upload to the repo under smoke/ (verified,
    then deleted); HF upload of a tiny file; official writer + validator + zip on the trial ids; official metric;
    partial zip read back.  SystemExit on any FAIL."""
    log = log or make_logger(Path(out_dir) / "logs" / "smoke.log")
    import torch
    cpu_test = os.environ.get("FF_SMOKE_CPU") == "1"
    log(f"torch {torch.__version__} cuda={torch.cuda.is_available()}; HARD_STOP in {Hn.seconds_left() / 3600:.2f} h")
    res = {}
    if not torch.cuda.is_available() and not cpu_test:
        raise SystemExit("SMOKE FAIL env: no CUDA")
    all_data = all_data if all_data is not None else D.load_all(find_data())
    if not cpu_test:
        for k, df in all_data.items():
            probs = D.validate(df, D.EXPECTED_ROWS[k])
            if probs:
                raise SystemExit(f"SMOKE FAIL data {k}: {probs}")
    trial = try_trial(log)
    res["trial_input"] = "PASS" if trial is not None else "FAIL trial input missing (setup could not fetch it)"
    sdir = Path(out_dir) / "smoke_run"
    ctx = Ctx(sdir, log, all_data, trial)
    import shutil as _sh
    if (Path(out_dir) / "base_revisions.json").exists():
        sdir.mkdir(parents=True, exist_ok=True)
        _sh.copy(Path(out_dir) / "base_revisions.json", sdir / "base_revisions.json")
    tag = f"{os.environ.get('CI_SHA', 'local')[:8]}-{int(time.time())}"
    for model in MEMBERS:
        t0 = time.time()
        try:
            train, _ = multi_frame(all_data)
            L = train["text"].str.len().to_numpy()
            rows = train.iloc[np.argsort(-L, kind="stable")[:n_rows]].reset_index(drop=True)
            rows = rows if rows["task"].nunique() == 2 else _both_tasks(train, rows)
            from .encoder import default_cfg
            rec = fit_unit(model, 1, ctx, max_steps=max_steps, pad_to=default_cfg(model).max_len if pad else 0,
                           rows=rows, dest_prefix=f"smoke/{tag}", smoke=True)
            assert rec["steps"] >= 1, "no optimizer step ran"
            res[f"fit|{model}"] = "PASS"
            log(f"smoke {model}: OK in {time.time() - t0:.0f}s (reload diff {rec['reload_max_diff']:.4f})")
        except Exception as e:  # noqa: BLE001
            res[f"fit|{model}"] = f"FAIL {type(e).__name__}: {str(e)[:300]}"
            log(traceback.format_exc())
        _free()
    try:
        (hf_smoke or _hf_smoke)(tag, log)
        res["hf_upload"] = "PASS"
    except Exception as e:  # noqa: BLE001
        res["hf_upload"] = f"FAIL {type(e).__name__}: {str(e)[:300]}"
    try:
        frames = trial if trial is not None else ctx.probe
        per = {m: {1: dict(np.load(sdir / "jobs" / uid(m, 1) / "probe.npz"))} for m in MEMBERS
               if (sdir / "jobs" / uid(m, 1) / "probe.npz").exists()}
        per = {m: {1: {tuple(k.split("-")): v for k, v in d[1].items()}} for m, d in per.items()}
        assert set(per) == set(MEMBERS), f"probe predictions missing for {set(MEMBERS) - set(per)}"
        P, _ = combine(per, "ens_mdeb_xlmrl", None, min_seeds=1, sets=sorted(frames))
        from . import official, submission as SUB
        n = SUB.write_system(frames, P, sdir / "submission" / "smoke", sdir / "submission" / "smoke.zip")
        assert sum(n.values()) == sum(len(f) for f in frames.values())
        first = (sdir / "submission" / "smoke" / D.pred_filename(*sorted(frames)[0])).read_text().splitlines()[0]
        assert not first.lower().startswith("contextid"), "header row written"
        if trial is not None:
            sc = official.score_sets(frames, P)
            assert np.isfinite(sc["mean"]["rmse"]), "official scorer failed"
        res["writer+validator+official"] = "PASS"
    except Exception as e:  # noqa: BLE001
        res["writer+validator+official"] = f"FAIL {type(e).__name__}: {str(e)[:300]}"
        log(traceback.format_exc())
    try:
        z = Hn.write_partial(out_dir, log)
        assert z is not None and z.exists(), "partial zip not written"
        names = zipfile.ZipFile(z).namelist()
        assert any(n.endswith("-pred.tsv") for n in names), "partial zip lacks the prediction files"
        assert not any(n.endswith(".safetensors") for n in names), "weights inside the result zip"
        res["partial_zip"] = "PASS"
    except Exception as e:  # noqa: BLE001
        res["partial_zip"] = f"FAIL {type(e).__name__}: {str(e)[:300]}"
    for k, v in res.items():
        log(f"SMOKE {'PASS' if v == 'PASS' else 'FAIL'} {k}" + ("" if v == "PASS" else f": {v}"))
    write_json_atomic(Path(out_dir) / "smoke.json", res)
    bad = [k for k, v in res.items() if v != "PASS"]
    if bad:
        raise SystemExit(f"SMOKE FAILED: {bad}")
    log("SMOKE OK")
    return res


def _both_tasks(train, rows):
    import pandas as pd
    other = train[~train["task"].isin(rows["task"].unique())]
    return pd.concat([rows.iloc[: len(rows) // 2], other.iloc[np.argsort(-other["text"].str.len().to_numpy())[: len(rows) // 2]]],
                     ignore_index=True)


def _hf_smoke(tag, log):
    env = {k: v for k, v in os.environ.items() if k not in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}
    r = subprocess.run([sys.executable, "-m", "compartment.hfio", "smoke", "--tag", tag], env=env, capture_output=True,
                       text=True, timeout=900)
    for line in (r.stdout + r.stderr).splitlines()[-5:]:
        log(f"  hfio| {line}")
    if r.returncode != 0:
        raise RuntimeError(f"hfio smoke rc {r.returncode}")
    # hfio smoke deletes smoke/<tag>/, which also removes the two smoke fits uploaded there by fit_unit


# ------------------------------------------------------------------ report
def collect_probe(out_dir) -> dict:
    """{model: {seed: {(l,t): (n,2)}}} from jobs/*/probe.npz of the DONE units."""
    per = {}
    for p in sorted((Path(out_dir) / "jobs").glob("*/DONE.json")):
        r = json.loads(p.read_text())
        z = np.load(p.parent / "probe.npz")
        per.setdefault(r["model"], {})[r["seed"]] = {tuple(k.split("-")): z[k] for k in z.files}
    return per


def report(out_dir, log=None, upload_fn=None, config=None):
    from . import official, submission as SUB
    log = log or make_logger(Path(out_dir) / "logs" / "report.log")
    out = Path(out_dir)
    cfg = config or load_config()
    expected = [uid(m, s) for m, s in unit_list()]
    done = sorted(p.parent.name for p in (out / "jobs").glob("*/DONE.json")) if (out / "jobs").exists() else []
    st = {"expected": expected, "done": done, "missing": [u for u in expected if u not in done],
          "failed": sorted(p.parent.name for p in (out / "jobs").glob("*/FAILED*.txt")) if (out / "jobs").exists() else [],
          "deadline_skips": sum(p.read_text().count("DEADLINE skip") for p in (out / "logs").glob("worker*.log"))
          if (out / "logs").exists() else 0}
    trial = try_trial(log)
    lines = ["# ff-r1 report", "", f"fits done {len(done)}/{len(expected)}; missing {st['missing']}; failed {st['failed']}"]
    recs = [json.loads((out / "jobs" / u / "DONE.json").read_text()) for u in done]
    for r in recs:
        lines.append(f"- {r['uid']}: loss {r['final_loss']:.3f} retry {r['retry']} reload diff {r['reload_max_diff']:.4f} "
                     f"size {r['size_bytes'] / 1e6:.0f} MB in-sample target_rho {json.dumps(r['insample_target_rho'])}")
    st["trial"] = "missing"
    upfn = upload_fn or upload
    stage_dir = weights_root() / "report_upload"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    (stage_dir / "trial").mkdir(parents=True)
    if trial is not None:
        per = {m: {s: {k: v for k, v in d.items() if k in trial} for s, d in by.items()}
               for m, by in collect_probe(out).items()}
        st["trial"] = {}
        ids_json = SUB.frames_ids(trial)
        (out / "submission").mkdir(parents=True, exist_ok=True)
        write_json_atomic(out / "submission" / "trial_ids.json", ids_json)
        for system in SYSTEMS:
            try:
                P, info = combine(per, system, cfg.get("weights"), min_seeds=min(MIN_SEEDS, cfg.get("min_seeds", MIN_SEEDS)),
                                  sets=sorted(trial), log=log)
                n = SUB.write_system(trial, P, out / "submission" / "trial" / system, out / "submission" / f"trial_{system}.zip")
                sc = official.score_sets(trial, P)
                st["trial"][system] = {"rows": n, "info": info, "official": sc}
                lines += ["", f"## trial, system {system} (format check only: 2 targets x 10 rows per file; not a score)",
                          f"info {json.dumps(info)}", official.fmt(sc)]
            except Exception as e:  # noqa: BLE001
                st["trial"][system] = f"FAILED {type(e).__name__}: {e}"
                log(traceback.format_exc())
        for (l, t) in TRIAL_SETS:
            shutil.copy(trial_dir() / f"{l}-{t}-trial.tsv", stage_dir / "trial" / f"{l}-{t}-trial.tsv")
    manifest = {"repo_layout": "models/<uid>/{trainable.safetensors, meta.json}; trial/*-trial.tsv; MANIFEST.json",
                "system_config_at_fit": cfg, "sha": os.environ.get("CI_SHA", "unknown"),
                "base_revisions": base_revisions(out), "members": list(MEMBERS), "seeds": list(SEEDS8),
                "models": {r["uid"]: {k: r[k] for k in ("model", "seed", "init_seed", "retry", "base", "base_revision",
                                                        "safetensors_sha256", "size_bytes", "final_loss", "uploaded",
                                                        "reload_max_diff", "probe_source")} for r in recs},
                "written": time.strftime("%Y-%m-%dT%H:%MZ", time.gmtime())}
    write_json_atomic(stage_dir / "MANIFEST.json", manifest)
    write_json_atomic(out / "MANIFEST.json", manifest)
    try:
        if not any((stage_dir / "trial").iterdir()):
            (stage_dir / "trial").rmdir()
        upfn(stage_dir, "", log)
        st["manifest_uploaded"] = True
    except Exception as e:  # noqa: BLE001
        st["manifest_uploaded"] = f"FAILED {e}"
        log(traceback.format_exc())
    ok = (not st["missing"] and not st["failed"] and st["manifest_uploaded"] is True and isinstance(st["trial"], dict)
          and all(isinstance(v, dict) for v in st["trial"].values()))
    st["complete"] = ok
    lines += ["", f"COMPLETENESS: {'OK' if ok else 'INCOMPLETE'} (trial {'ok' if isinstance(st['trial'], dict) else st['trial']}, "
              f"manifest {st['manifest_uploaded']})"]
    write_json_atomic(out / "report.json", st)
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    log("\n".join(lines))
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["models", "plan", "trial", "bases", "smoke", "work", "report"])
    ap.add_argument("--out", default="."); ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--dest", default=None)
    a = ap.parse_args()
    if a.cmd == "models":
        print(" ".join(model_ids()))
    elif a.cmd == "plan":
        print(f"ff_r1: {len(unit_list())} full fits, {gpu_hours():.2f} GPU-h unit sum, planned wall {planned_wall_h():.2f} h")
    elif a.cmd == "trial":
        fr = fetch_trial(a.dest or trial_dir())
        print("trial rows:", {f"{l}-{t}": len(v) for (l, t), v in fr.items()})
    elif a.cmd == "bases":
        resolve_bases(a.out)
    elif a.cmd == "smoke":
        smoke(a.out)
    elif a.cmd == "work":
        worker(a.worker, a.out)
    else:
        st = report(a.out)
        if not st["complete"]:
            raise SystemExit(5)


if __name__ == "__main__":
    main()
