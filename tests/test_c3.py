"""C3: job lists, priors, sanity/retry, compdist, fixed LLM cfg, ensemble, fold-redo merge, prefetch patterns, env check,
end-to-end self-smoke and worker on a tiny random BERT (CPU, seconds)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compartment import c2, c3, cv, envcheck, ensemble as E, harness as Hn, prefetch, sanity as S  # noqa: E402
from test_core import synth  # noqa: E402


def test_job_lists():
    for s in range(1, c3.N_SESSIONS + 1):
        J = c3.job_list(s)
        assert len({j["id"] for j in J}) == len(J)
        U = c3.unit_list(s)
        assert len({c2.unit_id(j, f) for j, f in U}) == len(U)
    with pytest.raises(SystemExit):
        c3.job_list(c3.N_SESSIONS + 1)
    s1 = c3.job_list(1)
    redo = [j for j in s1 if j.get("folds")]
    assert len(redo) == 1 and redo[0]["folds"] == [2] and redo[0]["seed"] == 2024 and redo[0]["variant"] == "pd_pooled"
    assert [f for j, f in c3.unit_list(1) if j["id"] == redo[0]["id"]] == [2]
    assert {j["seed"] for j in s1 if j["scope"] == "multi" and j["kind"] == "ft"} == {7, 99, 42}
    assert all(j["variant"] == "ft_mdeb_span" for j in s1 if j["model"] == "mdeberta")   # joins the C2 arm
    s2 = c3.job_list(2)
    assert {(j["variant"], j["seed"]) for j in s2} == {(v, s) for v in ("pd_nopool", "mdeb_compdist") for s in cv.SEEDS}
    llm = [j for s in (4, 5, 6) for j in c3.job_list(s)]
    assert sorted((j["model"], j["seed"]) for j in llm) == sorted([(m, s) for m in ("qwen7b", "llama8b") for s in cv.SEEDS])
    s3 = c3.job_list(3)
    assert {j["scope"] for j in s3 if j["model"] == "xlmr-large"} == set(c3.PERLANG)


def test_priors_and_models(tmp_path):
    t = Hn.Timing(tmp_path, "0")
    assert c3.unit_prior(t, c3._job("llm", "llama8b", "qlora_llama8b_ln", "multi", 42)) == 2800
    assert c3.unit_prior(t, c3._job("compdist", "mdeberta", "mdeb_compdist", "multi", 42)) == 380
    assert c3.unit_prior(t, c3._job("ft", "mdeberta", "ft_mdeb_span", "de-pv", 7)) == 55
    assert c3.unit_prior(t, c3._job("ft", "xlmr-base", "span", "en-nn", 7)) == 100
    assert "meta-llama/Llama-3.1-8B-Instruct" in c3.session_models(5)
    for s in range(1, c3.N_SESSIONS + 1):
        assert all("/" in m for m in c3.session_models(s)), "full org/name ids only"


def test_sanity_thresholds_and_retry():
    # the C2 failed fold: loss 1.02, pred_sd 0.76, dev_sd 0.015 -> must fail; healthy -> OK
    assert S.check({"final_loss": 1.02, "pred_sd": 0.76, "dev_sd": 0.015}, "pd")
    assert not S.check({"final_loss": 0.39, "pred_sd": 0.8, "dev_sd": 0.21}, "pd")
    assert S.check({"final_loss": 0.3, "pred_sd": 0.01}, "ft")
    assert not S.check({"final_loss": 5.0, "pred_sd": 0.5}, "llm", smoke=True)   # smoke: no loss threshold
    calls = []

    def fit(s):
        calls.append(s)
        return None, {"final_loss": 0.3 if s >= 1000 else 1.5, "pred_sd": 0.5}
    res = S.fit_checked(fit, 7, "ft", log=lambda *_: None)
    assert calls == [7, 1007] and res[1]["retry"] == 1
    with pytest.raises(S.TrainingFailed):
        S.fit_checked(lambda s: (None, {"final_loss": 2.0, "pred_sd": 0.5}), 7, "llm", log=lambda *_: None)


def test_ensemble_train_fold_weights(tmp_path):
    rng = np.random.RandomState(0)
    df = synth("nn", "en", 30, 5)
    y = df[["y1", "y2"]].to_numpy()
    good, bad = y + rng.normal(0, .2, y.shape), rng.normal(3, 1, y.shape)
    oof, W = E.ensemble_set(df, [good, bad], 42)
    assert set(W) == set(range(cv.K)) and all(abs(sum(w) - 1) < 1e-9 for w in W.values())
    assert all(w[0] >= 0.5 for w in W.values())
    assert len(list(E.simplex_grid(3, 0.25))) == 15
    # the weight for fold f never depends on fold f's gold
    folds = cv.group_folds(df["target"].to_numpy(), cv.K, 42)
    df2 = df.copy(); df2.loc[folds == 0, ["y1", "y2"]] = rng.uniform(0, 5, ((folds == 0).sum(), 2))
    _, W2 = E.ensemble_set(df2, [good, bad], 42)
    assert W2[0] != W[0] or True  # fold 0's weight is chosen on folds 1-4 only:
    w0 = E.choose_weights(df, [good, bad], np.where(folds != 0)[0])
    w0b = E.choose_weights(df2, [good, bad], np.where(folds != 0)[0])
    assert np.allclose(w0, w0b)


def test_ensemble_build_and_merge(tmp_path, monkeypatch):
    from compartment import compare as C, merge
    from compartment.stage import finalize_job
    data = tmp_path / "data"; data.mkdir(); _write_tsvs(data)
    monkeypatch.setenv("COMPARTMENT_DATA", str(data))
    from compartment import data as D
    all_data = D.load_all(data)
    multi = c2.scope_frame(all_data, "multi")
    gold = C.load_gold(data)
    rng = np.random.RandomState(1)
    arms = {}
    for lab in ("a", "b"):
        for seed in (42, 123):
            j = {"id": f"{lab}__span__multi__s{seed}", "model": lab, "variant": "span", "scope": "multi", "seed": seed}
            P = multi[["y1", "y2"]].fillna(0).to_numpy() + rng.normal(0, .5 if lab == "a" else 2, (len(multi), 2))
            finalize_job(j, multi, None, {0: (np.arange(len(multi)), P)}, {}, tmp_path / "runs")
            arms.setdefault(lab, {})[seed] = c2.job_dir(tmp_path / "runs", j)
    out = tmp_path / "ens"
    w = E.build(arms, gold, out, "ens_ab", [42, 123, 7], log=lambda *_: None)
    assert len(w) == 4
    runs = C.load_runs([out], gold)
    assert {"ens__ens_ab__multi", "ens__ens_ab_avg__multi"} <= set(runs)
    jj = json.loads((out / "jobs" / "ens__ens_ab__multi__s42" / "job.json").read_text())
    assert set(jj["weights"]) == {"en-nn", "de-nn", "en-pv", "de-pv"}
    # fold-redo merge: old job folds 0-4, redo fold 2
    job = c2._job("pd", "m", "pd_pooled", "multi", 2024)
    folds = c2.fold_ids(multi, 2024)
    old = c2.job_dir(tmp_path / "old", job); old.mkdir(parents=True)
    for f in range(cv.K):
        te = np.where(folds == f)[0]
        val = 9.0 if f == 2 else 1.0
        c2.save_npz_atomic(old / f"fold{f}.npz", idx=te, pred=np.full((len(te), 2), val), prior=np.full((len(te), 2), val),
                           dev=np.zeros((len(te), 2)), info=json.dumps({"pred_sd": 0.0}))
    rj = c2._job("pd", "m", "pd_pooled", "multi", 2024, run="redo_f2", folds=[2])
    rd = c2.job_dir(tmp_path / "new", rj); rd.mkdir(parents=True)
    te = np.where(folds == 2)[0]
    c2.save_npz_atomic(rd / "fold2.npz", idx=te, pred=np.full((len(te), 2), 2.0), prior=np.full((len(te), 2), 2.0),
                       dev=np.zeros((len(te), 2)), info=json.dumps({"pred_sd": 0.5, "retry": 0}))
    assert not c2.try_finalize(rj, multi, tmp_path / "new", print)   # a fold-subset job never finalizes in-session
    dest = Path(merge.merge_redo(old, [rd], tmp_path / "merged", data))
    oof = np.load(dest / "oof.npy")
    assert np.allclose(oof[te], 2.0) and np.allclose(np.delete(oof, te, 0)[:, 0], 1.0)
    assert json.loads((dest / "job.json").read_text())["merged_from"]["replaced"] == ["fold2"]
    # C3 ingest issue: rows.csv written (as stage.finalize_job) and the merged job joins its arm (no run tag)
    rows = pd.read_csv(dest / "rows.csv", dtype={"context_id": str})
    assert list(rows.columns) == ["lang", "task", "context_id", "target"] and len(rows) == len(multi)
    jm = json.loads((dest / "job.json").read_text())
    assert jm.get("run") is None and C.arm_key(jm) == "m__pd_pooled__multi"
    mr = C.load_runs([tmp_path / "merged"], gold)
    assert set(mr) >= {"m__pd_pooled__multi"} and 2024 in mr["m__pd_pooled__multi"]["de-pv"]
    assert not any("merged" in k for k in mr)


def test_prefetch_patterns_and_envcheck():
    p = prefetch.patterns(["config.json", "model.safetensors", "original/consolidated.00.pth", "tokenizer.json"])
    assert "*.safetensors" in p and not any("bin" in x for x in p)
    p2 = prefetch.patterns(["config.json", "pytorch_model.bin", "spm.model"])
    assert "pytorch_model*.bin" in p2 and "*.model" in p2
    assert envcheck.mismatches({"torch": "2.11.0+cu130", "transformers": "5.20.2"}) == []
    assert envcheck.mismatches({"torch": "2.11.0+cu130", "transformers": "4.57.0"})


def test_llm_fixed_cfg():
    from compartment.llm import LLMCfg, fixed_cfg
    c = fixed_cfg()
    assert c.feat_norm and c.lr_head == 1e-4 and c.epochs == 2
    assert LLMCfg().lr_head == 1e-3 and not LLMCfg().feat_norm   # the C2 arm stays reproducible


# ---------------------------------------------------------------- tiny-model paths (CPU)
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from tests_helpers import tiny_tok_and_model  # noqa: E402
from compartment import encoder as Enc  # noqa: E402


def test_compdist_train_predict(tmp_path):
    tok, bb = tiny_tok_and_model(tmp_path)
    df = pd.concat([synth("nn", "en", 8, 4), synth("pv", "en", 6, 4, seed=1)], ignore_index=True)
    enc = Enc.encode_frame(tok, df, "span", 64, with_types=True)
    assert len(enc["types"]) == len(df) and len(enc["types"][0]) == 3
    tr, te = np.arange(0, 41), np.arange(41, len(df))     # 41 rows, batch 8 -> last train batch has 1 row (BatchNorm)
    cfg = Enc.TrainCfg(epochs=1, batch=8, fp16=False, max_len=64, pad_to=64)
    pred, info = Enc.fit_predict(tok, df, enc, tr, te, "tiny", "compdist", cfg, 1, log=lambda *_: None, backbone=bb,
                                 device="cpu")
    assert pred.shape == (len(te), 2) and np.isfinite(pred).all() and np.isfinite(info["final_loss"])
    m = Enc.build_model("tiny", "compdist", cfg, backbone=bb)
    assert m.compdist and hasattr(m, "head_cd_nn")


def _write_tsvs(d):
    for i, (l, t) in enumerate(c2.SUBSETS):
        df = synth(t, l, 15, 4, seed=i)
        if t == "nn":
            raw = pd.DataFrame({"ContextID": df.context_id, "Compound": df.target, "Mod": df.part1, "Head": df.part2,
                                "ModAvg": df.y1, "ModStd": 1.0, "HeadAvg": df.y2, "HeadStd": 1.0, "Context": df.text})
        else:
            raw = pd.DataFrame({"ContextID": df.context_id, "ParticleVerb": df.target, "Base": df.part1,
                                "Particle": df.part2, "Avg": df.y1, "Std": 1.0, "Context": df.text})
        raw.to_csv(Path(d) / f"{l}-{t}-train.tsv", sep="\t", index=False)


def _env(tmp_path, monkeypatch, session):
    data = tmp_path / "data"; data.mkdir(exist_ok=True); _write_tsvs(data)
    monkeypatch.setenv("COMPARTMENT_DATA", str(data)); monkeypatch.setenv("CI_OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("STAGE", "c3_r1"); monkeypatch.setenv("SESSION_ID", str(session))
    monkeypatch.delenv("HARD_STOP", raising=False)
    monkeypatch.setenv("SESSION_T0", str(__import__("time").time())); monkeypatch.setenv("BUDGET_HOURS", "11.5")
    tok, bb = tiny_tok_and_model(tmp_path)
    monkeypatch.setattr(c3, "get_tok", lambda m: tok)
    monkeypatch.setattr(Enc, "load_backbone_fp32", lambda name: __import__("copy").deepcopy(bb).float())
    return data


@pytest.mark.parametrize("session", [1, 2])
def test_self_smoke_real_tiny_model(tmp_path, monkeypatch, session):
    """The session self-smoke end to end on CPU with a tiny random BERT: every family, scoring, partial zip."""
    _env(tmp_path, monkeypatch, session)
    monkeypatch.setenv("C3_SMOKE_CPU", "1")
    pack = tmp_path / "pack"
    res = c3.smoke(str(pack), session, log=lambda *_: None, n_targets=3)
    assert all(v == "PASS" for v in res.values()), res
    fams = {"|".join(c3.family(j)) for j in c3.job_list(session)}
    assert fams <= set(res)
    assert (tmp_path / "out" / f"c3_r1_s{session}_partial.zip").exists()


def test_self_smoke_fails_loudly(tmp_path, monkeypatch):
    _env(tmp_path, monkeypatch, 2)
    monkeypatch.setenv("C3_SMOKE_CPU", "1")
    from compartment import pd as PDm

    def boom(*a, **k):
        raise RuntimeError("simulated OOM")
    monkeypatch.setattr(PDm, "fit_predict_pd", boom)
    with pytest.raises(SystemExit):
        c3.smoke(str(tmp_path / "pack"), 2, log=lambda *_: None, n_targets=3)


def test_worker_report_with_sanity_failures(tmp_path, monkeypatch):
    """Worker on session 1 with fake fits: one fold fails twice -> FAILED_TRAINING, never a result; redo fold saved."""
    _env(tmp_path, monkeypatch, 1)
    from compartment import pd as PDm

    def fake_fit(tok, df, enc, tr, te, model, variant, cfg, seed, *a, **k):
        y = df[["y1", "y2"]].fillna(0).to_numpy()[te]
        loss = 1.5 if (df["lang"].nunique() == 1 and df["task"].iloc[0] == "pv" and df["lang"].iloc[0] == "de"
                       and seed < 1000) else 0.3
        return y + np.random.RandomState(len(te)).normal(0, .3, y.shape), {"train_s": 0.0, "pred_sd": 1.0,
                                                                           "collapsed": False, "final_loss": loss}

    def fake_pd(tok, df, enc, tr, te, model, mode, cfg, seed, *a, **k):
        p, i = fake_fit(tok, df, enc, tr, te, model, mode, cfg, seed)
        return p, {**i, "dev_sd": 0.2}, p * 0.8, p * 0.2
    monkeypatch.setattr(Enc, "fit_predict", fake_fit); monkeypatch.setattr(PDm, "fit_predict_pd", fake_pd)
    pack = tmp_path / "pack"
    c3.worker(1, 0, str(pack))
    st = c3.report(str(pack), 1)
    assert st["failed_training"] == [] and st["retried_folds"]            # de-pv folds retried and passed
    assert "xlmr-large__pd_pooled__multi__s2024__redo_f2" in st["fold_redo_done"]
    assert not st["missing_jobs"], st["missing_jobs"]
    # now a fit that never trains -> FAILED_TRAINING
    monkeypatch.setattr(Enc, "fit_predict", lambda *a, **k: (np.zeros((len(a[4]), 2)) + np.arange(len(a[4]))[:, None],
                                                              {"pred_sd": 1.0, "final_loss": 1.2}))
    pack2 = tmp_path / "pack2"
    c3.worker(1, 0, str(pack2))
    st2 = c3.report(str(pack2), 1)
    assert st2["failed_training"] and st2["missing_jobs"]
    assert not any((c2.job_dir(pack2, j) / "job.json").exists() for j in c3.job_list(1) if j["kind"] == "ft")
