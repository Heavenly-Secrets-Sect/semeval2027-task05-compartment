"""C2 stage: job/unit lists, priors, finalize, PD/nnsep/fp32 on a tiny random BERT, classical, compare.  CPU, seconds."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compartment import c2, classical, compare as C, cv, harness as Hn  # noqa: E402
from test_core import synth  # noqa: E402


def test_job_lists_sessions():
    total = 0
    for s in range(1, 7):
        J = c2.job_list(s)
        ids = [j["id"] for j in J]
        assert len(ids) == len(set(ids)), s
        U = c2.unit_list(s)
        assert len({c2.unit_id(j, f) for j, f in U}) == len(U)
        total += len(U)
        fold_seeds = [j["seed"] for j, f in U if f is not None]
        order = [42, 123, 2024, 7, 99]
        assert fold_seeds == sorted(fold_seeds, key=order.index) or s == 6  # seed-major (s6 is 7, 99, then 42 x2)
    with pytest.raises(SystemExit):
        c2.job_list(7)
    s1 = c2.job_list(1)
    assert {j["variant"] for j in s1 if j["kind"] == "frozen"} == set(c2.FROZEN)
    assert sum(j["kind"] == "ft" and j["scope"] == "multi" for j in s1) == 3
    s2 = c2.job_list(2)
    assert {(j["variant"], j["seed"]) for j in s2} == {(a, s) for a in ("pd_pooled", "pd_nopool") for s in cv.SEEDS}
    s6 = c2.job_list(6)
    assert [j["seed"] for j in s6 if j["variant"] == "span"] == [7, 99, 42]
    assert [j for j in s6 if j["seed"] == 42 and j["variant"] == "span"][0]["id"].endswith("__rerun1")
    assert all(j["max_len"] == 256 for j in s6 if j["variant"] == "span_len256")
    assert {j["scope"] for j in c2.job_list(4)} == {"en2de", "de2en"}


def test_unit_priors(tmp_path):
    t = Hn.Timing(tmp_path, "0")
    big = c2._job("ft", "xlmr-large", "span", "multi", 7)
    assert c2.unit_prior(t, big) == 520
    assert c2.unit_prior(t, c2._job("ft", "xlmr-large", "span_len256", "multi", 42, max_len=256)) == 650
    assert c2.unit_prior(t, c2._job("llm", "qwen7b", "qlora_qwen7b", "multi", 42)) == 2700
    t.record(c2.timing_key(big), 999.0, ok=False)
    assert c2.unit_prior(t, big) == 999.0


def test_scopes_and_folds_match_c1():
    data = {(l, t): synth(t, l, 20 if t == "nn" else 12, 4, seed=i) for i, (l, t) in enumerate(c2.SUBSETS)}
    for sc in ("multi", "nn-multi", "pv-multi", "en-pv"):
        df = c2.scope_frame(data, sc)
        f = c2.fold_ids(df, 42)
        for (l, t), sub in df.groupby(["lang", "task"]).groups.items():
            ix = np.asarray(list(sub))
            assert np.array_equal(f[ix], cv.group_folds(data[(l, t)]["target"].to_numpy(), 5, 42))


def test_try_finalize_with_pd_arrays(tmp_path):
    df = synth("nn", "en", 10, 4)
    job = c2._job("pd", "m", "pd_pooled", "en-nn", 42)
    folds = cv.group_folds(df["target"].to_numpy(), 5, 42)
    jd = c2.job_dir(tmp_path, job); jd.mkdir(parents=True)
    for f in range(4):
        te = np.where(folds == f)[0]
        c2.save_npz_atomic(jd / f"fold{f}.npz", idx=te, pred=np.ones((len(te), 2)), prior=np.ones((len(te), 2)),
                           dev=np.zeros((len(te), 2)), info=json.dumps({"pred_sd": 0.0}))
    assert not c2.try_finalize(job, df, tmp_path, print)       # fold 4 missing
    te = np.where(folds == 4)[0]
    c2.save_npz_atomic(jd / "fold4.npz", idx=te, pred=np.ones((len(te), 2)), prior=np.ones((len(te), 2)),
                       dev=np.zeros((len(te), 2)), info=json.dumps({"pred_sd": 0.0}))
    assert c2.try_finalize(job, df, tmp_path, print)
    j = json.loads((jd / "job.json").read_text())
    assert j["transductive"] and (jd / "oof_prior.npy").exists() and (jd / "rows.csv").exists()
    assert c2.unit_done(job, 0, tmp_path)


# ---------------------------------------------------------------- tiny-model training paths (CPU)
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from tests_helpers import tiny_tok_and_model  # noqa: E402
from compartment import encoder as E, pd as PD  # noqa: E402


def test_fp32_fix_half_backbone(tmp_path):
    """C1 bug: a fp16 backbone made GradScaler fail.  build_model must leave every trainable param fp32."""
    tok, bb = tiny_tok_and_model(tmp_path)
    bb = bb.half()
    m = E.build_model("tiny", "span", E.TrainCfg(), backbone=bb)
    E.assert_fp32_trainable(m)
    with pytest.raises(RuntimeError):
        E.assert_fp32_trainable(torch.nn.Linear(2, 2).half())


@pytest.mark.parametrize("mode", PD.MODES)
def test_pd_train_predict(tmp_path, mode):
    tok, bb = tiny_tok_and_model(tmp_path)
    df = pd.concat([synth("nn", "en", 8, 4), synth("pv", "en", 6, 4, seed=1)], ignore_index=True)
    enc = E.encode_frame(tok, df, "span", 64)
    tr, te = np.arange(0, 40), np.arange(40, len(df))
    cfg = E.TrainCfg(epochs=1, batch=8, fp16=False, max_len=64)
    pred, info, prior, dev = PD.fit_predict_pd(tok, df, enc, tr, te, "tiny", mode, cfg, 1, log=lambda *_: None,
                                               backbone=bb, device="cpu")
    assert pred.shape == (len(te), 2) and np.isfinite(pred).all() and np.allclose(pred, prior + dev)
    if mode == "pd_pooled":  # the prior is shared by all contexts of a target (set pooling)
        tgt = df["target"].to_numpy()[te]
        for t in set(tgt):
            assert np.ptp(prior[tgt == t, 0]) < 1e-5
    assert info["transductive"] == (mode == "pd_pooled")


def test_target_batches_whole_targets():
    groups = [np.arange(i * 10, i * 10 + n) for i, n in enumerate([3, 10, 7, 5, 9])]
    bs = PD.target_batches(groups, 16, np.random.RandomState(0), cap=8)
    seen = np.concatenate([np.concatenate(b) for b in bs])
    assert len(seen) == len(set(seen)) == 3 + 8 + 7 + 5 + 8
    for b in bs:
        for g in b:
            assert len(set(g // 10)) == 1


def test_nnsep_loss_cols_and_max_steps(tmp_path):
    tok, bb = tiny_tok_and_model(tmp_path)
    df = synth("nn", "en", 10, 4)
    enc = E.encode_frame(tok, df, "span", 64)
    cfg = E.TrainCfg(epochs=1, batch=8, fp16=False, max_len=64)
    for lc in ((1, 0), (0, 1)):
        pred, _ = E.fit_predict(tok, df, enc, np.arange(30), np.arange(30, 40), "tiny", "span", cfg, 1,
                                log=lambda *_: None, backbone=bb, device="cpu", loss_cols=lc, max_steps=2)
        assert np.isfinite(pred).all()


def test_frozen_pv_no_longer_crashes():
    from compartment import frozen
    df = synth("pv", "de", 20, 5)
    X = np.random.RandomState(0).randn(len(df), 12)
    res = frozen.cv_frozen(df, X, seeds=(42,), k=5)
    assert res[0][1].shape == (len(df), 1) and np.isfinite(res[0][1]).all()


def test_llm_length_batches():
    from compartment.llm import length_batches
    lengths = list(np.random.RandomState(0).randint(5, 100, 200))
    b = length_batches(np.arange(200), lengths, 8, np.random.RandomState(1), chunk=5)
    flat = np.concatenate(b)
    assert sorted(flat) == list(range(200)) and max(len(x) for x in b) == 8


def test_classical_gbm_fake_embeddings():
    df = synth("nn", "en", 25, 4)
    rng = np.random.RandomState(0)
    emb = {k: rng.randn(len(df), 8) for k in ("type_t", "type_p1", "type_p2", "ctx_full", "ctx_p1", "ctx_p2")}
    folds = cv.group_folds(df["target"].to_numpy(), 5, 42)
    for arm in classical.ARMS:
        oof, infos, learner = classical.cv_gbm(df, emb, arm, 42, folds, np.zeros((len(df), 3)))
        assert oof.shape == (len(df), 2) and np.isfinite(oof).all() and learner
    a, b = classical.fold_features(df, emb, np.where(folds != 0)[0], np.where(folds == 0)[0], "gbm_ctx", 42)
    a2, _ = classical.fold_features(df, emb, np.where(folds != 0)[0], np.where(folds == 0)[0], "gbm_lex", 42)
    assert a.shape[1] > a2.shape[1]


# ---------------------------------------------------------------- compare / bootstrap
def _write_job(root, model, variant, scope, seed, df, P, prior=None, run=None):
    from compartment.stage import finalize_job
    j = {"id": f"{model}__{variant}__{scope}__s{seed}" + (f"__{run}" if run else ""), "model": model, "variant": variant,
         "scope": scope, "seed": seed}
    d = Path(root) / "jobs" / j["id"]; d.mkdir(parents=True, exist_ok=True)
    if prior is not None:
        np.save(d / "oof_prior.npy", prior); np.save(d / "oof_dev.npy", P - prior)
    finalize_job(j, df, None, {0: (np.arange(len(df)), P)}, {}, root, {"run": run} if run else None)


def test_compare_tables_bootstrap_and_pd_derived(tmp_path):
    rng = np.random.RandomState(0)
    data = {(l, t): synth(t, l, 20, 4, seed=i) for i, (l, t) in enumerate(c2.SUBSETS)}
    multi = c2.scope_frame(data, "multi")
    gold = multi[["lang", "task", "context_id", "target", "y1", "y2"]]
    good = multi[["y1", "y2"]].fillna(0).to_numpy() + rng.normal(0, .3, (len(multi), 2))
    for seed in (42, 123):
        _write_job(tmp_path, "m", "good", "multi", seed, multi, good + rng.normal(0, .05, good.shape), prior=good * 0.9)
        _write_job(tmp_path, "m", "noise", "multi", seed, multi, rng.normal(3, 1, good.shape))
    _write_job(tmp_path, "m", "good", "multi", 42, multi, good, run="rerun1")
    runs = C.load_runs([tmp_path], gold)
    assert {"m__good__multi", "m__noise__multi", "m__good__multi__rerun1", "m__good__multi_lam0",
            "m__good__multi_priororacle"} <= set(runs)
    T = C.arm_tables(runs)
    assert T["m__good__multi"]["avg4"]["target_rho"]["n"] == 2
    assert T["m__good__multi"]["avg4"]["target_rho"]["mean"] > T["m__noise__multi"]["avg4"]["target_rho"]["mean"] + .3
    rep = C.full_report(runs, [("m__good__multi", "m__noise__multi"), ("m__good__multi", "m__good__multi")], n_boot=50)
    r = rep["bootstrap"]["m__good__multi vs m__noise__multi | en-nn"]
    assert r["target_rho"]["lo"] > 0 and r["n_targets"] == 20
    same = rep["bootstrap"]["m__good__multi vs m__good__multi | de-pv"]
    assert abs(same["target_rho"]["diff"]) < 1e-12 and same["target_rho"]["hi"] - same["target_rho"]["lo"] < 1e-12
    assert "paired bootstrap" in C.markdown(rep)


# ---------------------------------------------------------------- end-to-end wiring with fake fits (no model)
def _write_tsvs(d):
    from compartment import data as D
    for i, (l, t) in enumerate(c2.SUBSETS):
        df = synth(t, l, 15, 4, seed=i)
        if t == "nn":
            raw = pd.DataFrame({"ContextID": df.context_id, "Compound": df.target, "Mod": df.part1, "Head": df.part2,
                                "ModAvg": df.y1, "ModStd": 1.0, "HeadAvg": df.y2, "HeadStd": 1.0, "Context": df.text})
        else:
            raw = pd.DataFrame({"ContextID": df.context_id, "ParticleVerb": df.target, "Base": df.part1,
                                "Particle": df.part2, "Avg": df.y1, "Std": 1.0, "Context": df.text})
        raw.to_csv(Path(d) / f"{l}-{t}-train.tsv", sep="\t", index=False)
    assert len(D.load_all(d)[("en", "nn")]) == 60


@pytest.mark.parametrize("session", [2, 3, 4, 6])
def test_worker_and_report_end_to_end(tmp_path, monkeypatch, session):
    from compartment import encoder as E2, pd as PD2
    data = tmp_path / "data"; data.mkdir(); _write_tsvs(data)
    monkeypatch.setenv("COMPARTMENT_DATA", str(data))
    monkeypatch.setenv("CI_OUTPUT_DIR", str(tmp_path / "out")); monkeypatch.setenv("STAGE", "c2_r1")
    monkeypatch.setenv("SESSION_ID", str(session)); monkeypatch.delenv("HARD_STOP", raising=False)
    monkeypatch.setenv("SESSION_T0", str(__import__("time").time())); monkeypatch.setenv("BUDGET_HOURS", "9")
    tok, _ = tiny_tok_and_model(tmp_path)
    monkeypatch.setattr(c2, "get_tok", lambda m: tok)

    def fake_fit(tok, df, enc, tr, te, *a, loss_cols=(1, 1), **k):
        y = df[["y1", "y2"]].fillna(0).to_numpy()[te]
        return y + np.random.RandomState(len(te)).normal(0, .3, y.shape), {"train_s": 0.0, "pred_sd": 1.0, "collapsed": False}

    def fake_pd(tok, df, enc, tr, te, model, mode, *a, **k):
        p, i = fake_fit(tok, df, enc, tr, te)
        return p, {**i, "transductive": mode == "pd_pooled"}, p * 0.8, p * 0.2

    monkeypatch.setattr(E2, "fit_predict", fake_fit); monkeypatch.setattr(PD2, "fit_predict_pd", fake_pd)
    pack = tmp_path / "pack"
    c2.worker(session, 0, str(pack))
    for j in c2.job_list(session):
        assert (c2.job_dir(pack, j) / "job.json").exists(), j["id"]
    assert (tmp_path / "out" / f"c2_r1_s{session}_partial.zip").exists()
    c2.report(str(pack), session)
    rep = json.loads((pack / "report.json").read_text())
    assert not rep["status"]["failed_units"] and rep["tables"]
    if session == 2:
        assert "xlmr-large__pd_pooled__multi_priororacle" in rep["tables"] and rep["bootstrap"]
    if session == 4:
        assert set(rep["tables"]["xlmr-large__xling_en2de__en2de"]) == {"de-nn", "de-pv"}
    # resume: a second worker pass does nothing and the deadline guard blocks new units
    monkeypatch.setenv("HARD_STOP", "0")
    c2.worker(session, 1, str(pack))


def test_session1_frozen_and_session5_gbm_wiring(tmp_path, monkeypatch):
    from compartment import frozen
    data = tmp_path / "data"; data.mkdir(); _write_tsvs(data)
    monkeypatch.setenv("COMPARTMENT_DATA", str(data)); monkeypatch.setenv("CI_OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.delenv("HARD_STOP", raising=False)
    monkeypatch.setenv("SESSION_T0", str(__import__("time").time())); monkeypatch.setenv("BUDGET_HOURS", "9")
    tok, _ = tiny_tok_and_model(tmp_path)
    monkeypatch.setattr(c2, "get_tok", lambda m: tok)
    monkeypatch.setattr(frozen, "extract", lambda tok, df, enc, mid, **k: np.random.RandomState(0).randn(len(df), 6))
    pack = tmp_path / "pack"
    ctx = c2.Ctx(str(pack), print)
    job = [j for j in c2.job_list(1) if j["kind"] == "frozen"][0]
    c2.run_frozen_unit(job, ctx)
    assert c2.unit_done(job, None, pack)
    pv = json.loads((pack / "jobs" / f"{job['model']}__{job['variant']}__de-pv__s42" / "job.json").read_text())
    assert "de-pv" in pv["pooled"]
    # session 5 CPU arm from a fake feature cache
    monkeypatch.setenv("C2_CACHE", str(tmp_path / "cache")); (tmp_path / "cache").mkdir()
    n = len(c2.scope_frame(ctx.all_data, "multi"))
    np.savez(c2.feats_cache_path(), **{k: np.random.RandomState(1).randn(n, 8)
                                       for k in ("type_t", "type_p1", "type_p2", "ctx_full", "ctx_p1", "ctx_p2")})
    c2.gbm(str(pack), seeds=(42,), n_jobs=1)
    done = sorted(p.parent.name for p in (pack / "jobs").glob("gbm__*/job.json"))
    assert len(done) == 8 and "gbm__gbm_ctx__de-pv__s42" in done
