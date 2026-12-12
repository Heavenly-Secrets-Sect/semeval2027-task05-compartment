"""Final fit, TEST-TIME stage `ff_test` (CPU session, `accelerator: none`; a GPU is used if present).  No training.
  python -m compartment.fftest smoke|predict|report --out PACK --phase test|trial
Inputs
  test : the four released files, read by data.find_inputs from $COMPARTMENT_TEST (run_kaggle.sh downloads the
         private dataset kietnt0603/semeval2027-task05-compartment-data, folder `test/`, which the OWNER fills on
         release day; see STATUS.md "Test day").  All four sets are required.
  trial: en-nn / en-pv trial (ff.fetch_trial: final-fit repo, data repo, then the public Drive link).  CPU fallback
         for the practice upload if ff-r1 did not produce it.
System: configs/ff_final_system.json, decided at the c4-r1 ingest (scripts/ff_weights.py).  test refuses a pending
config; trial writes both candidate systems.
Per model (MANIFEST.json of the final-fit repo; members of the system x the seeds that were fitted): download the
fp16 trainable state, base checkpoint at the recorded revision, load_trainable, predict every input row, save
preds/<phase>/<uid>.npz (resume-safe), delete the local weights.  Report: seed mean per member, per-set weights,
clip [0,5], official files (no header) + zip at the root, validated against the input ids; official metrics when
gold exists (trial).  Self-smoke first: one mdeberta model re-predicts the ff-r1 probe rows (max |diff| <= 0.05 vs
the GPU predictions recorded in its meta.json), writer + validator + zip on the real input ids, partial zip.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
import traceback
from pathlib import Path

import numpy as np

from . import data as D, ff, harness as Hn
from .stage import SUBSETS, make_logger, write_json_atomic

CPU_TOL = 0.05


def model_root() -> Path:
    return Path(os.environ.get("FF_WEIGHTS", "/kaggle/temp/ffweights")) / "dl"


# ------------------------------------------------------------------ inputs, manifest, model loading (hooks for tests)
def load_inputs(phase: str, log=print) -> dict:
    if phase == "trial":
        return ff.fetch_trial(ff.trial_dir(), log)
    d = os.environ.get("COMPARTMENT_TEST")
    if not d or not Path(d).exists():
        raise SystemExit("TEST INPUT NOT FOUND: set COMPARTMENT_TEST (run_kaggle.sh downloads test/ of the data repo)")
    files = D.find_inputs(d)
    missing = [f"{l}-{t}" for l, t in SUBSETS if (l, t) not in files]
    if missing:
        raise SystemExit(f"TEST INPUT: sets missing {missing}; found {[str(p) for p in files.values()]}")
    frames = {k: D.read_input(files[k], *k) for k in SUBSETS}
    for k, df in frames.items():
        if len(df) != ff.OFFICIAL_TEST_ROWS[k]:
            log(f"WARN {k[0]}-{k[1]}: {len(df)} rows, the Data page says {ff.OFFICIAL_TEST_ROWS[k]} (the input file wins)")
        log(f"input {k[0]}-{k[1]}: {files[k].name} {len(df)} rows, {df['target'].nunique()} targets")
    return frames


def fetch_manifest(dest) -> dict:
    from . import hfio
    hfio.fetch(dest, ["MANIFEST.json"])
    return json.loads((Path(dest) / "MANIFEST.json").read_text())


def fetch_model(u, dest) -> Path:
    from . import hfio
    hfio.fetch(dest, [f"models/{u}/*"])
    return Path(dest) / "models" / u


def base_path(base_id, revision):
    from huggingface_hub import snapshot_download
    from .prefetch import patterns
    from huggingface_hub import list_repo_files
    files = list_repo_files(base_id, revision=revision)
    return snapshot_download(base_id, revision=revision, allow_patterns=patterns(files), ignore_patterns=["original/*"])


def get_tok(path_or_id):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path_or_id, use_fast=True)
    if not getattr(tok, "is_fast", False):
        raise RuntimeError("no fast tokenizer")
    return tok


def load_model(mdir: Path):
    """-> (model, tok, cfg, meta) from a downloaded models/<uid>/ dir."""
    from . import encoder as Enc
    meta = json.loads((mdir / "meta.json").read_text())
    if meta.get("safetensors_sha256") and ff.sha256(mdir / "trainable.safetensors") != meta["safetensors_sha256"]:
        raise RuntimeError(f"{meta['uid']}: sha256 mismatch")
    bp = base_path(meta["base"], meta.get("base_revision"))
    cfg = Enc.TrainCfg(**{k: v for k, v in meta["cfg"].items() if k in Enc.TrainCfg.__dataclass_fields__})
    cfg.pad_to = 0
    model = Enc.load_trainable(bp, mdir / "trainable.safetensors", meta.get("variant", "span"), cfg)
    return model, get_tok(bp), cfg, meta


def device():
    import torch
    if torch.cuda.is_available():
        return "cuda"
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    return "cpu"


def needed_models(manifest: dict, systems) -> list[str]:
    """mdeberta FIRST: it is the required member (fewer than MIN_SEEDS = no submission) and the fallback system, so a
    session cut short by the deadline still leaves a submittable mdeberta prediction set."""
    order = ("mdeberta", "xlmr-large")
    members = sorted({m for s in systems for m in ff.SYSTEMS[s]}, key=order.index)
    by = manifest["models"]
    return [u for m in members for s in ff.SEEDS8 for u in [ff.uid(m, s)] if u in by]


def systems_for(phase: str, cfg: dict) -> list[str]:
    if phase == "test":
        bad = ff.system_ready(cfg)
        if bad:
            raise SystemExit("CONFIG NOT READY for a test submission: " + "; ".join(bad))
        return [cfg["system"]]
    return list(ff.SYSTEMS)


# ------------------------------------------------------------------ smoke
def smoke(out_dir, phase, log=None):
    log = log or make_logger(Path(out_dir) / "logs" / "smoke.log")
    res = {}
    cfg = ff.load_config()
    try:
        systems = systems_for(phase, cfg)
        res["config"] = "PASS"
    except SystemExit as e:
        res["config"] = f"FAIL {e}"; systems = []
    frames = None
    try:
        frames = load_inputs(phase, log)
        res["inputs"] = "PASS"
    except BaseException as e:  # noqa: BLE001
        res["inputs"] = f"FAIL {type(e).__name__}: {str(e)[:300]}"
    manifest = None
    try:
        manifest = fetch_manifest(model_root())
        need = needed_models(manifest, systems or list(ff.SYSTEMS))
        assert need, "no model of the system in MANIFEST.json"
        res["manifest"] = "PASS"
        log(f"manifest: {len(manifest['models'])} models; needed {len(need)}")
    except BaseException as e:  # noqa: BLE001
        res["manifest"] = f"FAIL {type(e).__name__}: {str(e)[:300]}"
    try:
        assert manifest is not None, "no manifest"
        u = next(u for u in needed_models(manifest, ["mdeberta"]))
        mdir = fetch_model(u, model_root())
        t0 = time.time()
        model, tok, mcfg, meta = load_model(mdir)
        dev = device(); model.to(dev)
        if meta["probe_source"] == "trial":
            probe = ff.fetch_trial(ff.trial_dir(), log)
        else:
            from .stage import find_data
            all_data = D.load_all(find_data())
            probe = {tuple(k.split("-")): all_data[tuple(k.split("-"))].set_index("context_id").loc[ids].reset_index()
                     for k, ids in meta["probe_ids"].items()}
        probe = {k: probe[k] for k in (tuple(s.split("-")) for s in meta["probe_ids"])}
        for k, ids in meta["probe_ids"].items():
            assert probe[tuple(k.split("-"))]["context_id"].astype(str).tolist() == ids, f"probe ids differ for {k}"
        P = ff.predict_frames(model, tok, probe, mcfg, meta["norm"], dev)
        ref = {tuple(k.split("-")): np.asarray(v) for k, v in meta["probe_preds"].items()}
        diff = ff.max_diff(ref, P)
        log(f"smoke {u} on {dev}: max |diff| vs ff-r1 GPU predictions {diff:.4f} ({time.time() - t0:.0f}s)")
        assert diff <= CPU_TOL, f"{u}: {diff:.4f} > {CPU_TOL}"
        del model
        res["model_reproduces_ff_r1"] = "PASS"
    except BaseException as e:  # noqa: BLE001
        res["model_reproduces_ff_r1"] = f"FAIL {type(e).__name__}: {str(e)[:300]}"
        log(traceback.format_exc())
    try:
        assert frames is not None, "no inputs"
        from . import submission as SUB
        dummy = {k: np.full((len(df), 2), 2.5) for k, df in frames.items()}
        sdir = Path(out_dir) / "smoke_run"
        n = SUB.write_system(frames, dummy, sdir / "files", sdir / "smoke.zip")
        assert n == {f"{l}-{t}": len(df) for (l, t), df in frames.items()}
        res["writer+validator"] = "PASS"
    except BaseException as e:  # noqa: BLE001
        res["writer+validator"] = f"FAIL {type(e).__name__}: {str(e)[:300]}"
    z = Hn.write_partial(out_dir, log)
    res["partial_zip"] = "PASS" if z is not None and z.exists() else "FAIL partial zip"
    for k, v in res.items():
        log(f"SMOKE {'PASS' if v == 'PASS' else 'FAIL'} {k}" + ("" if v == "PASS" else f": {v}"))
    write_json_atomic(Path(out_dir) / "smoke.json", res)
    bad = [k for k, v in res.items() if v != "PASS"]
    if bad:
        raise SystemExit(f"SMOKE FAILED: {bad}")
    log("SMOKE OK")
    return res


# ------------------------------------------------------------------ predict
def pred_path(out_dir, phase, u) -> Path:
    return Path(out_dir) / "preds" / phase / f"{u}.npz"


def predict(out_dir, phase, log=None):
    log = log or make_logger(Path(out_dir) / "logs" / "predict.log")
    cfg = ff.load_config()
    systems = systems_for(phase, cfg)
    frames = load_inputs(phase, log)
    (Path(out_dir) / "submission").mkdir(parents=True, exist_ok=True)
    write_json_atomic(Path(out_dir) / "submission" / f"{phase}_ids.json",
                      {f"{l}-{t}": df["context_id"].astype(str).tolist() for (l, t), df in frames.items()})
    manifest = fetch_manifest(model_root())
    dev = device()
    for u in needed_models(manifest, systems):
        p = pred_path(out_dir, phase, u)
        if p.exists():
            continue
        t0 = time.time()
        try:
            mdir = fetch_model(u, model_root())
            model, tok, mcfg, meta = load_model(mdir)
            model.to(dev)
            P = ff.predict_frames(model, tok, frames, mcfg, meta["norm"], dev)
            del model
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_name(p.name + ".tmp.npz")
            np.savez(tmp, **{f"{l}-{t}": v for (l, t), v in P.items()})
            os.replace(tmp, p)
            log(f"{u}: predicted {sum(len(v) for v in P.values())} rows on {dev} in {time.time() - t0:.0f}s")
        except Exception as e:  # noqa: BLE001
            log(f"FAILED {u}: {type(e).__name__}: {str(e)[:300]}")
            (Path(out_dir) / "failed").mkdir(exist_ok=True)
            (Path(out_dir) / "failed" / f"{u}.txt").write_text(traceback.format_exc())
        finally:
            shutil.rmtree(model_root() / "models" / u, ignore_errors=True)
            ff._free()
        Hn.write_partial(out_dir, log)


# ------------------------------------------------------------------ report
def report(out_dir, phase, log=None):
    from . import official, submission as SUB
    log = log or make_logger(Path(out_dir) / "logs" / "report.log")
    out = Path(out_dir)
    cfg = ff.load_config()
    systems = systems_for(phase, cfg)
    frames = load_inputs(phase, log)
    manifest = json.loads((model_root() / "MANIFEST.json").read_text())
    need = needed_models(manifest, systems)
    per = {}
    for u in need:
        p = pred_path(out, phase, u)
        if p.exists():
            z = np.load(p)
            m = manifest["models"][u]
            per.setdefault(m["model"], {})[m["seed"]] = {tuple(k.split("-")): z[k] for k in z.files}
    st = {"phase": phase, "systems": systems, "needed": need,
          "missing": [u for u in need if not pred_path(out, phase, u).exists()], "results": {}}
    lines = [f"# ff_test report ({phase})", "", f"models predicted {len(need) - len(st['missing'])}/{len(need)}; "
             f"missing {st['missing']}"]
    for system in systems:
        try:
            P, info = ff.combine(per, system, cfg.get("weights"), cfg.get("min_seeds", ff.MIN_SEEDS), sets=sorted(frames), log=log)
            if phase == "test" and info["weights_pending"]:
                raise RuntimeError("ensemble weights pending")
            zp = out / "submission" / f"{phase}_{system}.zip"
            n = SUB.write_system(frames, P, out / "submission" / phase / system, zp)
            sc = official.score_sets(frames, P)
            st["results"][system] = {"rows": n, "info": info, "zip": str(zp.relative_to(out)), "official": sc}
            lines += ["", f"## {phase} {system}: {zp.name} {n}", f"info {json.dumps(info)}"]
            if sc:
                lines.append(official.fmt(sc))
        except Exception as e:  # noqa: BLE001
            st["results"][system] = f"FAILED {type(e).__name__}: {e}"
            log(traceback.format_exc())
    ok = all(isinstance(v, dict) for v in st["results"].values()) and not st["missing"]
    st["complete"] = ok
    lines += ["", f"COMPLETENESS: {'OK' if ok else 'INCOMPLETE'}"]
    write_json_atomic(out / "report.json", st)
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    log("\n".join(lines))
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["smoke", "predict", "report"])
    ap.add_argument("--out", default="."); ap.add_argument("--phase", default=os.environ.get("PHASE", "test"),
                                                           choices=["test", "trial"])
    a = ap.parse_args()
    if a.cmd == "smoke":
        smoke(a.out, a.phase)
    elif a.cmd == "predict":
        predict(a.out, a.phase)
    else:
        st = report(a.out, a.phase)
        if not st["complete"]:
            raise SystemExit(5)


if __name__ == "__main__":
    main()
