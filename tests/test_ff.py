"""Final fit: official submission writer/validator/zip (no header), test-input reader, official metric, system switch +
fallbacks, fp16 trainable-state round trip, and the whole ff_r1 -> ff_test chain end to end on a tiny random BERT
(CPU; the HF repo is a local directory), plus the local packaging and ingest scripts."""
import copy
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compartment import data as D, ff, harness as Hn, official as O, submission as SUB  # noqa: E402
from test_core import synth  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- writer / validator / zip
def test_write_pred_tsv_official_format(tmp_path):
    nn = synth("nn", "en", 2, 2)
    D.write_pred_tsv(nn, np.array([[1, 2], [3, 4], [0.5, 1e-7], [5, 4.25]], float), tmp_path / "en-nn-pred.tsv")
    lines = (tmp_path / "en-nn-pred.tsv").read_text().split("\n")
    assert lines[-1] == "" and len(lines) == 5                       # 4 rows, trailing newline, NO header
    assert lines[0] == f"{nn.context_id[0]}\t1.000000\t2.000000"
    assert not lines[0].startswith("ContextID")
    pv = synth("pv", "de", 2, 3)
    D.write_pred_tsv(pv, np.c_[np.arange(6.0), np.full(6, np.nan)], tmp_path / "de-pv-pred.tsv")   # PV: column 0 only
    assert (tmp_path / "de-pv-pred.tsv").read_text().split("\n")[1] == f"{pv.context_id[1]}\t1.000000"
    assert SUB.validate_file(tmp_path / "de-pv-pred.tsv", pv.context_id.tolist()) == pv.context_id.tolist()
    with pytest.raises(ValueError):
        D.write_pred_tsv(nn, np.ones((3, 2)), tmp_path / "x.tsv")      # row count
    with pytest.raises(ValueError):
        D.write_pred_tsv(nn, np.full((4, 2), np.inf), tmp_path / "x.tsv")
    with pytest.raises(ValueError):
        D.pred_filename("fr", "nn")


@pytest.mark.parametrize("text,err", [
    ("ContextID\tModAvg\tHeadAvg\n1\t1\t2\n", "header"),
    ("1\t1\n", "fields"),
    ("1\t1\tx\n", "not a number"),
    ("1\t1\tnan\n", "non-finite"),
    ("1\t1\t2\n1\t1\t2\n", "duplicated"),
    ("1\t1\t2\r\n", "CR"),
])
def test_validator_rejects(text, err):
    with pytest.raises(ValueError, match=err):
        SUB.parse_lines(text, "nn", "en-nn-pred.tsv")


def test_zip_layout_and_ids(tmp_path):
    frames = {("en", "nn"): synth("nn", "en", 3, 2), ("en", "pv"): synth("pv", "en", 2, 2)}
    preds = {k: np.ones((len(v), 2)) for k, v in frames.items()}
    n = SUB.write_system(frames, preds, tmp_path / "f", tmp_path / "s.zip")
    assert n == {"en-nn": 6, "en-pv": 4}
    assert sorted(zipfile.ZipFile(tmp_path / "s.zip").namelist()) == ["en-nn-pred.tsv", "en-pv-pred.tsv"]   # root only
    ids = SUB.frames_ids(frames)
    bad = dict(ids); bad["en-pv"] = ids["en-pv"][:-1] + ["999"]
    with pytest.raises(ValueError, match="ids differ"):
        SUB.validate_zip(tmp_path / "s.zip", bad)
    with pytest.raises(ValueError, match="missing"):
        SUB.validate_zip(tmp_path / "s.zip", {**ids, "de-nn": ["1"]}, require_all=True)
    with zipfile.ZipFile(tmp_path / "bad.zip", "w") as z:
        z.writestr("sub/en-nn-pred.tsv", "1\t1\t1\n")
    with pytest.raises(ValueError, match="root"):
        SUB.validate_zip(tmp_path / "bad.zip")
    with zipfile.ZipFile(tmp_path / "bad2.zip", "w") as z:
        z.writestr("en-nn-predictions.tsv", "1\t1\t1\n")
    with pytest.raises(ValueError, match="file name"):
        SUB.validate_zip(tmp_path / "bad2.zip")


def test_read_input_without_gold_and_find_inputs(tmp_path):
    (tmp_path / "t").mkdir()
    (tmp_path / "t" / "de-pv-test.tsv").write_text("ContextID\tParticleVerb\tBase\tParticle\tContext\n"
                                                   "7\tabhauen\thauen\tab\tdann &quot;ab&quot;gehauen\n")
    (tmp_path / "t" / "de-pv-train.tsv").write_text("x\n")
    (tmp_path / "t" / "en-nn-pred.tsv").write_text("x\n")
    f = D.find_inputs(tmp_path / "t")
    assert list(f) == [("de", "pv")]
    df = D.read_input(f[("de", "pv")], "de", "pv")
    assert df.loc[0, "text"] == 'dann "ab"gehauen' and np.isnan(df.loc[0, "y1"]) and df.loc[0, "context_id"] == "7"
    (tmp_path / "t" / "de-pv-eval.tsv").write_text("ContextID\n")
    with pytest.raises(ValueError, match="two input files"):
        D.find_inputs(tmp_path / "t")


# ---------------------------------------------------------------- official metric, combine, config
def test_official_metric():
    df = synth("nn", "en", 6, 4, seed=3)
    P = df[["y1", "y2"]].to_numpy()
    r = O.score_sets({("en", "nn"): df}, {("en", "nn"): P})
    assert set(r) == {"en-nn-mod", "en-nn-head", "mean"} and r["mean"]["n_combos"] == 2
    assert r["en-nn-mod"]["spearman"] == pytest.approx(1.0) and r["en-nn-mod"]["rmse"] == pytest.approx(0.0)
    assert r["en-nn-mod"]["ctxvar_rho"] == pytest.approx(1.0)
    const = O.score_sets({("en", "nn"): df}, {("en", "nn"): np.ones_like(P)})
    assert const["mean"]["spearman"] == 0.0
    test = df.assign(y1=np.nan, y2=np.nan)
    assert O.score_sets({("en", "nn"): test}, {("en", "nn"): P}) == {}


def _per(models, seeds, sets, val):
    return {m: {s: {k: np.full((3, 2), val[m]) for k in sets} for s in seeds} for m in models}


def test_combine_weights_fallback_clip():
    sets = [("en", "nn"), ("de", "pv")]
    per = _per(ff.MEMBERS, ff.SEEDS8, sets, {"mdeberta": 1.0, "xlmr-large": 3.0})
    P, info = ff.combine(per, "ens_mdeb_xlmrl", {"en-nn": [0.25, 0.75], "de-pv": [1.0, 0.0]}, sets=sets)
    assert np.allclose(P[("en", "nn")], 2.5) and np.allclose(P[("de", "pv")], 1.0) and not info["weights_pending"]
    P, info = ff.combine(per, "ens_mdeb_xlmrl", None, sets=sets)
    assert np.allclose(P[("en", "nn")], 2.0) and info["weights_pending"]
    per["xlmr-large"] = {s: per["xlmr-large"][s] for s in ff.SEEDS8[:4]}        # 4 < 5 seeds -> mdeberta alone
    P, info = ff.combine(per, "ens_mdeb_xlmrl", {"en-nn": [0.5, 0.5], "de-pv": [0.5, 0.5]}, sets=sets, log=lambda *_: None)
    assert info["system"] == "mdeberta" and info["fallback"] and np.allclose(P[("en", "nn")], 1.0)
    per["mdeberta"] = {s: per["mdeberta"][s] for s in ff.SEEDS8[:4]}
    with pytest.raises(RuntimeError):
        ff.combine(per, "mdeberta", None, sets=sets)
    big = _per(["mdeberta"], ff.SEEDS8, sets, {"mdeberta": 7.0})
    assert ff.combine(big, "mdeberta", None, sets=sets)[0][("en", "nn")].max() == 5.0   # clipped to [0, 5]


def test_committed_config_and_switch(tmp_path):
    c = ff.load_config()
    assert c["system"] == "pending" and ff.system_ready(c)                       # decided at the c4-r1 ingest
    assert c["seeds"] == list(ff.SEEDS8) and c["min_seeds"] == ff.MIN_SEEDS and c["hf_repo"] == "kietnt0603/semeval2027-task05-finalfit"
    w = {f"{l}-{t}": [0.6, 0.4] for l, t in ff.SUBSETS}
    assert ff.system_ready({**c, "system": "ens_mdeb_xlmrl", "h4": "supported", "weights": w}) == []
    assert ff.system_ready({**c, "system": "mdeberta", "h4": "not_supported"}) == []
    assert ff.system_ready({**c, "system": "ens_mdeb_xlmrl", "h4": "not_supported", "weights": w})
    assert ff.system_ready({**c, "system": "ens_mdeb_xlmrl", "h4": "supported", "weights": {**w, "de-pv": [0.7, 0.4]}})


def test_plan_manifests_and_harness(tmp_path):
    assert len(ff.unit_list()) == 16 and len(set(ff.unit_list())) == 16
    assert ff.planned_wall_h() <= ff.MAX_PLANNED_WALL_H
    run = (ROOT / "run_kaggle.sh").read_text()
    assert "ff_r1)" in run and "ff_test)" in run and "--stage \"$EST\"" in run and "pip install -U" not in run
    assert 'rm -f "$FF_TOKEN_FILE"' in run
    yml = (ROOT / "kaggle-run.yml").read_text()
    assert "STAGE=ff_r1" in yml and 'secrets: ["HF_TOKEN"]' in yml and "accelerator: gpu" in yml and "sessions: 1" in yml
    t = (ROOT / "configs" / "kaggle-run.ff_test.yml").read_text()
    assert "STAGE=ff_test PHASE=test" in t and "accelerator: none" in t and "notebook: compartment-fftest" in t
    p = tmp_path / "pack"; (p / "submission").mkdir(parents=True)
    (p / "submission" / "en-nn-pred.tsv").write_text("1\t1\t1\n"); (p / "x-train.tsv").write_text("secret")
    (p / "w.safetensors").write_text("w")
    names = zipfile.ZipFile(Hn.write_zip(p, tmp_path, "r.zip")).namelist()
    assert names == ["submission/en-nn-pred.tsv"]                               # task text and weights never zipped
    from compartment import envcheck
    assert "torch" not in envcheck.expected("fftest") and envcheck.expected("ff") == envcheck.EXPECTED_C4


# ---------------------------------------------------------------- tiny-model paths (CPU)
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("safetensors")
from tests_helpers import tiny_tok_and_model  # noqa: E402
from compartment import encoder as Enc  # noqa: E402


def test_trainable_roundtrip_and_fit_predict_unchanged(tmp_path, monkeypatch):
    tok, bb = tiny_tok_and_model(tmp_path)
    monkeypatch.setattr(Enc, "load_backbone_fp32", lambda name: copy.deepcopy(bb).float())
    df = pd.concat([synth("nn", "en", 6, 3), synth("pv", "en", 6, 3)], ignore_index=True)
    enc = Enc.encode_frame(tok, df, "span", 32)
    cfg = Enc.TrainCfg(epochs=1, batch=8, max_len=32)
    tr, te = np.arange(20), np.arange(20, len(df))
    p1, i1 = Enc.fit_predict(tok, df, enc, tr, te, "x", "span", cfg, 5, log=lambda *_: None, device="cpu")
    m, norm, _ = Enc.train_model(tok, df, enc, tr, "x", "span", cfg, 5, log=lambda *_: None, device="cpu")
    p2 = Enc.predict_rows(m, tok, df, enc, te, norm, cfg, "cpu")
    assert np.allclose(p1, p2, atol=1e-6)                       # the refactor keeps fit_predict's numerics
    n = Enc.save_trainable(m, tmp_path / "t.safetensors")
    from safetensors.torch import load_file
    keys = set(load_file(str(tmp_path / "t.safetensors")))
    assert n > 0 and not any("word_embeddings" in k for k in keys) and any(k.startswith("head_nn") for k in keys)
    m2 = Enc.load_trainable("x", tmp_path / "t.safetensors", "span", cfg)
    p3 = Enc.predict_rows(m2, tok, df, enc, te, json.loads(json.dumps(norm)), cfg, "cpu")
    assert np.abs(p3 - p2).max() < ff.RELOAD_TOL
    other = tiny_tok_and_model(tmp_path)[1]
    other.encoder.layer[0].attention.self.query = torch.nn.Linear(16, 8)      # different architecture -> refuse
    monkeypatch.setattr(Enc, "load_backbone_fp32", lambda name: copy.deepcopy(other).float())
    with pytest.raises(RuntimeError):
        Enc.load_trainable("x", tmp_path / "t.safetensors", "span", cfg)


def _trial_tsvs(d):
    d.mkdir(parents=True, exist_ok=True)
    for t in ("nn", "pv"):
        df = synth(t, "en", 2, 5, seed=11)
        df["context_id"] = [str(9001 + i + (100 if t == "pv" else 0)) for i in range(len(df))]
        if t == "nn":
            raw = pd.DataFrame({"ContextID": df.context_id, "Compound": df.target, "Mod": df.part1, "Head": df.part2,
                                "ModAvg": df.y1, "ModStd": 1.0, "HeadAvg": df.y2, "HeadStd": 1.0, "Context": df.text})
        else:
            raw = pd.DataFrame({"ContextID": df.context_id, "ParticleVerb": df.target, "Base": df.part1,
                                "Particle": df.part2, "Avg": df.y1, "Std": 1.0, "Context": df.text})
        raw.to_csv(d / f"en-{t}-trial.tsv", sep="\t", index=False)


def _test_tsvs(d):
    d.mkdir(parents=True, exist_ok=True)
    for i, (l, t) in enumerate(ff.SUBSETS):
        df = synth(t, l, 3, 3, seed=20 + i)
        cols = {"ContextID": df.context_id, ("Compound" if t == "nn" else "ParticleVerb"): df.target,
                ("Mod" if t == "nn" else "Base"): df.part1, ("Head" if t == "nn" else "Particle"): df.part2, "Context": df.text}
        pd.DataFrame(cols).to_csv(d / f"{l}-{t}-test.tsv", sep="\t", index=False)


@pytest.fixture
def ffenv(tmp_path, monkeypatch):
    from test_c3 import _write_tsvs
    from compartment import fftest
    data = tmp_path / "data"; data.mkdir(); _write_tsvs(data)
    repo = tmp_path / "hfrepo"; repo.mkdir()
    for k, v in {"COMPARTMENT_DATA": str(data), "CI_OUTPUT_DIR": str(tmp_path / "out"), "STAGE": "ff_r1", "SESSION_ID": "1",
                 "SESSION_T0": str(__import__("time").time()), "BUDGET_HOURS": "11.5",
                 "FF_WEIGHTS": str(tmp_path / "w"), "FF_TRIAL": str(tmp_path / "trial"), "FF_SMOKE_CPU": "1"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv("HARD_STOP", raising=False)
    from compartment import sanity
    monkeypatch.setitem(sanity.LOSS_MAX, "ft", 5.0)     # a 1-layer random BERT never reaches the real loss threshold
    _trial_tsvs(tmp_path / "trial")
    tok, bb = tiny_tok_and_model(tmp_path)
    monkeypatch.setattr(ff, "get_tok", lambda m: tok)
    monkeypatch.setattr(Enc, "load_backbone_fp32", lambda name: copy.deepcopy(bb).float())
    uploads = []

    def fake_upload(local, dest, log=print):
        uploads.append(dest)
        shutil.copytree(local, repo / dest if dest else repo, dirs_exist_ok=True)
    monkeypatch.setattr(ff, "upload", fake_upload)
    monkeypatch.setattr(fftest, "get_tok", lambda p: tok)
    monkeypatch.setattr(fftest, "base_path", lambda base, rev: base)

    def fetch_manifest(dest):
        Path(dest).mkdir(parents=True, exist_ok=True); shutil.copy(repo / "MANIFEST.json", Path(dest) / "MANIFEST.json")
        return json.loads((repo / "MANIFEST.json").read_text())

    def fetch_model(u, dest):
        shutil.copytree(repo / "models" / u, Path(dest) / "models" / u, dirs_exist_ok=True)
        return Path(dest) / "models" / u
    monkeypatch.setattr(fftest, "fetch_manifest", fetch_manifest)
    monkeypatch.setattr(fftest, "fetch_model", fetch_model)
    return {"tmp": tmp_path, "repo": repo, "uploads": uploads, "tok": tok}


def test_ff_chain_end_to_end(ffenv, monkeypatch):
    """ff_r1 self-smoke -> 16 full fits (2 workers) -> report (trial files for both systems, MANIFEST) -> local packaging
    -> ff_test smoke/predict/report for the trial (pending config) and the test (decided config) -> packaging."""
    from compartment import fftest
    tmp = ffenv["tmp"]; pack = tmp / "pack"
    res = ff.smoke(str(pack), log=lambda *_: None, hf_smoke=lambda tag, log: None)
    assert all(v == "PASS" for v in res.values()), res
    assert (tmp / "out" / "ff_r1_s1_partial.zip").exists()
    assert all(u.startswith("smoke/") for u in ffenv["uploads"])
    ctx = ff.Ctx(str(pack), lambda *_: None)
    ff.worker(0, str(pack), ctx)
    ff.worker(1, str(pack), ctx)                                   # nothing left to claim
    st = ff.report(str(pack), log=lambda *_: None, upload_fn=ff.upload)
    assert st["complete"], st
    assert sorted(st["done"]) == sorted(ff.uid(m, s) for m, s in ff.unit_list())
    for system in ff.SYSTEMS:
        assert st["trial"][system]["rows"] == {"en-nn": 10, "en-pv": 10}
        assert np.isfinite(st["trial"][system]["official"]["mean"]["spearman"])
    repo = ffenv["repo"]
    man = json.loads((repo / "MANIFEST.json").read_text())
    assert len(man["models"]) == 16 and (repo / "trial" / "en-pv-trial.tsv").exists()
    meta = json.loads((repo / "models" / ff.uid("mdeberta", 42) / "meta.json").read_text())
    assert meta["rows"] == 240 and meta["reload_max_diff"] <= ff.RELOAD_TOL and meta["probe_source"] == "trial"
    assert not list((tmp / "w").rglob("*.safetensors")) or all("report_upload" in str(p) for p in (tmp / "w").rglob("*.safetensors"))
    # the session result zip (as run_kaggle.sh writes it) -> local packaging script
    z = Hn.write_zip(pack, tmp / "inbox", "ff_r1_s1.zip")
    names = zipfile.ZipFile(z).namelist()
    assert "submission/trial/ens_mdeb_xlmrl/en-nn-pred.tsv" in names and not any(n.endswith(".safetensors") for n in names)
    r = subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "package_submission.py"), "--zip", str(z), "--phase",
                        "trial", "--out", str(tmp / "sub")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    out = tmp / "sub" / "task05_trial_ens_mdeb_xlmrl.zip"
    assert sorted(zipfile.ZipFile(out).namelist()) == ["en-nn-pred.tsv", "en-pv-pred.tsv"]
    first = zipfile.ZipFile(out).read("en-nn-pred.tsv").decode().splitlines()[0]
    assert first.startswith("9001\t") and len(first.split("\t")) == 3

    # ---- test-time stage, trial phase (config pending: both systems), CPU
    fpack = tmp / "fpack"
    monkeypatch.setenv("STAGE", "ff_test")
    fftest.smoke(str(fpack), "trial", log=lambda *_: None)
    fftest.predict(str(fpack), "trial", log=lambda *_: None)
    st2 = fftest.report(str(fpack), "trial", log=lambda *_: None)
    assert st2["complete"], st2
    a = np.loadtxt(fpack / "submission" / "trial" / "ens_mdeb_xlmrl" / "en-nn-pred.tsv", usecols=(1, 2))
    b = np.loadtxt(pack / "submission" / "trial" / "ens_mdeb_xlmrl" / "en-nn-pred.tsv", usecols=(1, 2))
    assert np.abs(a - b).max() < fftest.CPU_TOL                        # test-time path reproduces the ff_r1 numbers

    # ---- test phase refuses a pending config, then runs with a decided one
    _test_tsvs(tmp / "test")
    monkeypatch.setenv("COMPARTMENT_TEST", str(tmp / "test"))
    with pytest.raises(SystemExit, match="CONFIG NOT READY"):
        fftest.predict(str(tmp / "tpack0"), "test", log=lambda *_: None)
    cfg = ff.load_config()
    cfg.update(system="ens_mdeb_xlmrl", h4="supported", weights={f"{l}-{t}": [0.7, 0.3] for l, t in ff.SUBSETS})
    (tmp / "cfg.json").write_text(json.dumps(cfg)); monkeypatch.setenv("FF_CONFIG", str(tmp / "cfg.json"))
    tpack = tmp / "tpack"
    fftest.smoke(str(tpack), "test", log=lambda *_: None)
    fftest.predict(str(tpack), "test", log=lambda *_: None)
    st3 = fftest.report(str(tpack), "test", log=lambda *_: None)
    assert st3["complete"] and st3["systems"] == ["ens_mdeb_xlmrl"], st3
    assert st3["results"]["ens_mdeb_xlmrl"]["rows"] == {"en-nn": 9, "de-nn": 9, "en-pv": 9, "de-pv": 9}
    assert st3["results"]["ens_mdeb_xlmrl"]["info"]["weights"]["de-pv"] == [0.7, 0.3]
    zt = Hn.write_zip(tpack, tmp / "inbox", "ff_test_s1.zip")
    r = subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "package_submission.py"), "--zip", str(zt), "--phase",
                        "test", "--system", "ens_mdeb_xlmrl", "--out", str(tmp / "sub")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert sorted(zipfile.ZipFile(tmp / "sub" / "task05_test_ens_mdeb_xlmrl.zip").namelist()) == \
        ["de-nn-pred.tsv", "de-pv-pred.tsv", "en-nn-pred.tsv", "en-pv-pred.tsv"]
    # a missing model -> report incomplete (files still written from the remaining seeds)
    (tpack / "preds" / "test" / f"{ff.uid('xlmr-large', 1234)}.npz").unlink()
    st4 = fftest.report(str(tpack), "test", log=lambda *_: None)
    assert not st4["complete"] and st4["missing"] == [ff.uid("xlmr-large", 1234)]


def test_ff_smoke_fails_loudly(ffenv, monkeypatch):
    shutil.rmtree(ffenv["tmp"] / "trial")
    with pytest.raises(SystemExit, match="trial_input"):
        ff.smoke(str(ffenv["tmp"] / "pack"), log=lambda *_: None, hf_smoke=lambda tag, log: None)
    _trial_tsvs(ffenv["tmp"] / "trial")

    def boom(tag, log):
        raise RuntimeError("403 token is read-only")
    with pytest.raises(SystemExit, match="hf_upload"):
        ff.smoke(str(ffenv["tmp"] / "pack2"), log=lambda *_: None, hf_smoke=boom)


def test_ff_weights_script(tmp_path):
    """Ingest script on synthetic OOF jobs: chooses per-set weights, reports proxy + official metrics, writes the switch."""
    from test_c3 import _write_tsvs
    from compartment import c2, compare as C
    from compartment.stage import finalize_job
    data = tmp_path / "data"; data.mkdir(); _write_tsvs(data)
    multi = c2.scope_frame(D.load_all(data), "multi")
    y = multi[["y1", "y2"]].fillna(0).to_numpy()
    for s in ff.SEEDS8:
        rng = np.random.RandomState(s)
        for m, variant, noise in (("mdeberta", "ft_mdeb_span", 0.3), ("xlmr-large", "span", 2.0)):
            j = {"id": f"{m}__{variant}__multi__s{s}", "model": m, "variant": variant, "scope": "multi", "seed": s}
            finalize_job(j, multi, None, {0: (np.arange(len(multi)), y + rng.normal(0, noise, y.shape))}, {}, tmp_path / "runs")
    cfgp = tmp_path / "cfg.json"; shutil.copy(ff.CONFIG, cfgp)
    r = subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "ff_weights.py"), "--runs", str(tmp_path / "runs"),
                        "--data", str(data), "--h4", "not_supported", "--write", "--config", str(cfgp), "--out",
                        str(tmp_path / "chk")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "OFFICIAL spearman" in r.stdout and "proxy target_rho" in r.stdout
    c = json.loads(cfgp.read_text())
    assert c["system"] == "mdeberta" and c["h4"] == "not_supported" and ff.system_ready(c) == []
    assert all(w[0] >= 0.5 for w in c["weights"].values())            # the less noisy member dominates
    assert C.arm_key({"model": "mdeberta", "variant": "ft_mdeb_span", "scope": "multi"}) == "mdeberta__ft_mdeb_span__multi"
