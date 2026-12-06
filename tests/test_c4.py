"""C4: job lists, plan (<= 8.5 h per session), seeds for H4/H5, inputs (noctx / cls), env pins, gbm ensemble member,
frozen-LLM ridge path, end-to-end self-smoke of every session and the worker/report on a tiny random BERT (CPU)."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compartment import c2, c4, cv, envcheck, ensemble as E, frozen  # noqa: E402
from test_core import synth  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def test_job_lists_and_seeds():
    for s in range(1, c4.N_SESSIONS + 1):
        J = c4.job_list(s)
        assert len({j["id"] for j in J}) == len(J)
        U = c4.unit_list(s)
        assert len({c2.unit_id(j, f) for j, f in U}) == len(U)
        assert all((f is None) == (j["kind"] in c4.WHOLE) for j, f in U)
        assert len(set(c4.expected_job_ids(s))) == len(c4.expected_job_ids(s))
    with pytest.raises(SystemExit):
        c4.job_list(c4.N_SESSIONS + 1)
    assert c4.SEEDS8 == (42, 123, 2024, 7, 99, 314, 555, 1234)
    s1 = c4.job_list(1)
    # H4 member 1: the reference arm id (C2 variant) gets the 3 new seeds; H3 per-language too; pd_pooled 5 seeds
    assert {j["seed"] for j in s1 if j["scope"] == "multi" and j["kind"] == "ft"} == set(c4.NEW)
    assert all(j["variant"] == "ft_mdeb_span" for j in s1 if j["kind"] == "ft")
    assert {(j["scope"], j["seed"]) for j in s1 if j["scope"] != "multi"} == {(f"{l}-{t}", s) for l, t in c2.SUBSETS
                                                                              for s in c4.NEW}
    assert {j["seed"] for j in s1 if j["variant"] == "pd_pooled"} == set(c4.SEEDS5)
    assert {(j["model"], j["variant"], j["seed"]) for j in c4.job_list(2)} == {("xlmr-large", "span", s) for s in c4.NEW}
    s3 = c4.job_list(3)
    assert {j["variant"] for j in s3} == {"nn_sep", "nn_joint", "pv_bimulti", "xling_en2de", "xling_de2en"}
    assert all({j["seed"] for j in s3 if j["variant"] == v} == set(c4.SEEDS5) for v in {j["variant"] for j in s3})
    s4 = c4.job_list(4)
    assert {j["seed"] for j in s4 if j["variant"] == c4.NOCTX} == set(c4.SEEDS8)        # H5 on 8 seeds
    assert {j["seed"] for j in s4 if j["variant"] == "cls"} == set(c4.SEEDS5)
    assert {(j["model"], j["seed"]) for j in c4.job_list(5)} == {(m, s) for m in ("e5-large", "labse") for s in cv.SEEDS}
    s6 = c4.job_list(6)
    assert [j["model"] for j in s6 if j["kind"] == "frozen_llm"] == ["qwen7b", "llama8b"]
    assert len(c4.expected_job_ids(6)) == 2 * 4 * 3 + 3
    assert len(c4.expected_job_ids(2)) == 3 + 2 * 4 * 3


def test_plan_models_priors(tmp_path):
    for s in range(1, c4.N_SESSIONS + 1):
        assert c4.planned_wall_h(s) <= c4.MAX_PLANNED_WALL_H, (s, c4.planned_wall_h(s))
        assert all("/" in m for m in c4.session_models(s)), "full org/name ids only"
        assert all(c4.default_prior(j) < 1800 or j["kind"] == "frozen_llm" for j, _ in c4.unit_list(s)), \
            "every unit has a measured/scaled prior"
    assert "meta-llama/Llama-3.1-8B-Instruct" in c4.session_models(6)
    assert "sentence-transformers/LaBSE" in c4.session_models(2)
    from compartment import harness as Hn
    t = Hn.Timing(tmp_path, "0")
    j = c4._job("ft", "mdeberta", "ft_mdeb_span", "de-pv", 314)
    assert c4.unit_prior(t, j) == 55
    t.record(c4.timing_key(j), 99.0)
    assert c4.unit_prior(t, j) == 99.0
    from compartment.encoder import default_cfg
    assert default_cfg("e5-large").lr == 1e-5 and default_cfg("e5-large").grad_ckpt     # large recipe
    assert default_cfg("labse").lr == 2e-5


def test_inputs_noctx_and_cls():
    df = synth("pv", "en", 5, 4)
    j = c4._job("ft", "mdeberta", c4.NOCTX, "multi", 42)
    m = c4.model_frame(j, df)
    assert (m["text"] == m["target"]).all() and (df["text"] != df["target"]).all()
    assert c4.input_kind(c4._job("ft", "mdeberta", "cls", "multi", 42)) == "cls"
    assert c4.input_kind(c4._job("ft", "mdeberta", "ft_mdeb_span", "multi", 42)) == "span"


def test_env_pins_match_requirements():
    req = dict(l.split("==") for l in (ROOT / "requirements-c4.txt").read_text().splitlines() if "==" in l and not l.startswith("#"))
    exp = envcheck.expected("c4", 1)
    dist = {"sklearn": "scikit-learn"}
    for mod, ver in exp.items():
        if mod != "torch":
            assert req[dist.get(mod, mod)] == ver, mod
    extra = dict(l.split("==") for l in (ROOT / "requirements-c4-extra.txt").read_text().splitlines()
                 if "==" in l and not l.startswith("#"))
    for s, d in envcheck.EXTRA_C4.items():
        for mod, ver in d.items():
            assert extra[mod] == ver
    assert envcheck.mismatches({"torch": "2.11.0+cu130", "transformers": "5.20.2"}) == []
    assert envcheck.mismatches({"transformers": "5.20.21", "torch": "2.11.0"})         # no prefix matching on x.y.z
    run = (ROOT / "run_kaggle.sh").read_text()
    assert "c4_r1)" in run and "envcheck --stage c4" in run and "pip install -U" not in run


def test_frozen_alphas_and_gbm_member(tmp_path):
    df = synth("pv", "en", 20, 5)
    X = np.random.RandomState(0).normal(size=(len(df), 8)) + df[["y1"]].to_numpy()
    (s, oof, _), = frozen.cv_frozen(df, X, seeds=(42,), alphas=(1.0, 10.0))
    assert oof.shape == (len(df), 1) and np.isfinite(oof).all()
    # a per-language member (list of 4 job dirs per seed) is concatenated and aligned with a multi member
    from compartment import compare as C, data as D
    from compartment.stage import finalize_job
    from test_c3 import _write_tsvs
    data = tmp_path / "data"; data.mkdir(); _write_tsvs(data)
    all_data = D.load_all(data); multi = c2.scope_frame(all_data, "multi"); gold = C.load_gold(data)
    rng = np.random.RandomState(1)
    jm = {"id": "a__span__multi__s42", "model": "a", "variant": "span", "scope": "multi", "seed": 42}
    finalize_job(jm, multi, None, {0: (np.arange(len(multi)), multi[["y1", "y2"]].fillna(0).to_numpy()
                                       + rng.normal(0, .5, (len(multi), 2)))}, {}, tmp_path / "r")
    per = []
    for l, t in reversed(c2.SUBSETS):   # order must not matter (alignment on lang, task, context_id)
        sub = all_data[(l, t)].reset_index(drop=True)
        j = {"id": f"gbm__gbm_ctx__{l}-{t}__s42", "model": "gbm", "variant": "gbm_ctx", "scope": f"{l}-{t}", "seed": 42}
        finalize_job(j, sub, None, {0: (np.arange(len(sub)), sub[["y1", "y2"]].fillna(0).to_numpy())}, {}, tmp_path / "r")
        per.append(c2.job_dir(tmp_path / "r", j))
    w = E.build({"a": {42: c2.job_dir(tmp_path / "r", jm)}, "gbm": {42: per}}, gold, tmp_path / "ens", "ens_x", [42],
                log=lambda *_: None)
    assert w == ["ens__ens_x__multi__s42", "ens__ens_x_avg__multi__s42"]
    jj = json.loads((tmp_path / "ens" / "jobs" / "ens__ens_x__multi__s42" / "job.json").read_text())
    assert all(all(wt[1] >= 0.5 for wt in jj["weights"][s].values()) for s in jj["weights"])   # the exact member wins


# ---------------------------------------------------------------- tiny-model paths (CPU)
torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
from tests_helpers import tiny_tok_and_model  # noqa: E402
from compartment import encoder as Enc  # noqa: E402


def _env(tmp_path, monkeypatch, session):
    from test_c3 import _write_tsvs
    data = tmp_path / "data"; data.mkdir(exist_ok=True); _write_tsvs(data)
    monkeypatch.setenv("COMPARTMENT_DATA", str(data)); monkeypatch.setenv("CI_OUTPUT_DIR", str(tmp_path / "out"))
    monkeypatch.setenv("STAGE", "c4_r1"); monkeypatch.setenv("SESSION_ID", str(session))
    monkeypatch.delenv("HARD_STOP", raising=False)
    monkeypatch.setenv("SESSION_T0", str(__import__("time").time())); monkeypatch.setenv("BUDGET_HOURS", "11.5")
    monkeypatch.setenv("C2_CACHE", str(tmp_path / "cache"))
    tok, bb = tiny_tok_and_model(tmp_path)
    monkeypatch.setattr(c4, "get_tok", lambda m: tok)
    monkeypatch.setattr(c4, "get_llm_tok", lambda m: tok)
    monkeypatch.setattr(c4, "load_llm", lambda m: copy.deepcopy(bb).eval())
    monkeypatch.setattr(c4, "encoder_backbone", lambda m: copy.deepcopy(bb))
    monkeypatch.setattr(Enc, "load_backbone_fp32", lambda name: copy.deepcopy(bb).float())
    from compartment import classical
    monkeypatch.setattr(classical, "word_freqs", lambda df: (np.zeros((len(df), 3)), True))
    return data


@pytest.mark.parametrize("session", [1, 2, 3, 4, 5, 6])
def test_self_smoke_every_session(tmp_path, monkeypatch, session):
    """The session self-smoke end to end (every family, real scorer + bootstrap, partial zip) on a tiny random BERT."""
    _env(tmp_path, monkeypatch, session)
    monkeypatch.setenv("C4_SMOKE_CPU", "1")
    res = c4.smoke(str(tmp_path / "pack"), session, log=lambda *_: None, n_targets=6)
    assert all(v == "PASS" for v in res.values()), res
    assert {"|".join(c4.family(j)) for j in c4.job_list(session)} <= set(res)
    assert (tmp_path / "out" / f"c4_r1_s{session}_partial.zip").exists()
    if session == 6:
        assert (tmp_path / "pack" / "smoke_run" / "jobs" / "smoke_qwen7b__frozen_qwen7b__de-pv__s1" / "rows.csv").exists()


def test_self_smoke_fails_loudly(tmp_path, monkeypatch):
    _env(tmp_path, monkeypatch, 6)
    monkeypatch.setenv("C4_SMOKE_CPU", "1")
    monkeypatch.setattr(c4, "load_llm", lambda m: (_ for _ in ()).throw(OSError("gated repo, 401")))
    with pytest.raises(SystemExit):
        c4.smoke(str(tmp_path / "pack"), 6, log=lambda *_: None, n_targets=6)


def _fake_fit(tok, df, enc, tr, te, model, variant, cfg, seed, *a, **k):
    y = df[["y1", "y2"]].fillna(0).to_numpy()[te]
    return y + np.random.RandomState(len(te)).normal(0, .3, y.shape), {"train_s": 0.0, "pred_sd": 1.0, "collapsed": False,
                                                                       "final_loss": 0.3, "steps": 5}


@pytest.mark.parametrize("session", [3, 6])
def test_worker_report_whole_units(tmp_path, monkeypatch, session):
    """Worker + report with fake fits (s3: nnsep folds + whole xling jobs) and a tiny frozen LLM (s6): every expected
    job id is produced and the completeness check is clean; a gated-model failure makes the job missing."""
    _env(tmp_path, monkeypatch, session)
    monkeypatch.setattr(Enc, "fit_predict", _fake_fit)
    pack = tmp_path / "pack"
    c4.worker(session, 0, str(pack))
    st = c4.report(str(pack), session)
    assert not st["missing_jobs"] and not st["failed_units"] and not st["failed_training"], st
    if session == 6:
        j = json.loads((pack / "jobs" / "qwen7b__frozen_qwen7b__en-pv__s2024" / "job.json").read_text())
        assert j["kind"] == "frozen_llm" and j["alphas"][-1] == 1e6
        monkeypatch.setattr(c4, "load_llm", lambda m: (_ for _ in ()).throw(OSError("gated")))
        pack2 = tmp_path / "pack2"
        c4.worker(session, 0, str(pack2))
        st2 = c4.report(str(pack2), session)
        assert st2["failed_units"] == ["llama8b__frozen_llama8b", "qwen7b__frozen_qwen7b"]
        assert len(st2["missing_jobs"]) == 24
    else:
        j = json.loads((pack / "jobs" / "mdeberta__xling_de2en__de2en__s99" / "job.json").read_text())
        assert j["test_lang"] == "en" and set(j["pooled"]) == {"en-nn", "en-pv"}
