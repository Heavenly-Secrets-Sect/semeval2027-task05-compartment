import json
import numpy as np
import pandas as pd
import pytest

from compartment import aggregate as A, cv, data as D, floors as F, metrics as M, stage as S
from compartment.spans import find_spans


def synth(task="nn", lang="en", n_targets=30, per=6, seed=0):
    rng = np.random.RandomState(seed)
    rows = []
    for t in range(n_targets):
        base = rng.uniform(1, 5)
        for c in range(per):
            y1 = float(np.clip(base + rng.normal(0, .5), 0, 5)); y2 = float(np.clip(base + rng.normal(0, .5), 0, 5))
            rows.append(dict(lang=lang, task=task, context_id=f"{lang}{task}{t}_{c}", target=f"aa{t} bb{t}",
                             part1=f"aa{t}", part2=f"bb{t}", text=f"the aa{t} bb{t} was here {c}", y1=y1,
                             y2=y2 if task == "nn" else np.nan, s1=1.0, s2=1.0))
    return pd.DataFrame(rows)


def test_loader_and_validator(tmp_path):
    (tmp_path / "en-nn-train.tsv").write_text(
        "ContextID\tCompound\tMod\tHead\tModAvg\tModStd\tHeadAvg\tHeadStd\tContext\n"
        '1\taccount book\taccount\tbook\t3.5\t1.0\t3.8\t1.0\tHe said "hi &quot; there\n'
        "2\taccount book\taccount\tbook\t9.0\t1.0\t3.8\t1.0\tx\n")
    df = D.load("en", "nn", tmp_path)
    assert df.loc[0, "text"] == 'He said "hi " there'
    probs = D.validate(df, 2)
    assert any("outside" in p for p in probs)
    assert D.validate(df.iloc[:1], 1) == []


def test_write_pred_tsv(tmp_path):
    df = synth("nn", n_targets=2, per=2)
    D.write_pred_tsv(df, np.ones((len(df), 2)), tmp_path / "p.tsv")
    lines = (tmp_path / "p.tsv").read_text().splitlines()
    assert len(lines) == len(df) and lines[0] == f"{df.context_id[0]}\t1.000000\t1.000000"   # official: NO header


@pytest.mark.parametrize("args,expect", [
    (("account book", "account", "book", "He kept his account books up.", "nn", "en"), "account books"),
    (("Abiturzeugnis", "Abitur", "Zeugnis", "der Abiturzeugnisse im Atrium", "nn", "de"), "Abiturzeugnisse"),
    (("take down", "take", "down", "I will take down your name", "pv", "en"), "take down"),
    (("abhauen", "hauen", "ab", "dann bin ich abgehauen, ohne", "pv", "de"), "abgehauen"),
])
def test_spans(args, expect):
    t, a, b, x, task, lang = args
    sp = find_spans(*args)
    assert sp is not None
    assert " ".join(x[s:e] for s, e in sp["full"]) == expect


def test_spans_separable_and_missing():
    x = "Er drückt den Abzug ab."
    sp = find_spans("abdrücken", "drücken", "ab", x, "pv", "de")
    assert [x[s:e] for s, e in sp["full"]] == ["drückt", "ab"]
    assert find_spans("foo bar", "foo", "bar", "nothing here", "nn", "en") is None


def test_group_folds_no_leak_and_balanced():
    df = synth(n_targets=47)
    for seed in cv.SEEDS:
        cv.check_no_leak(df["target"].to_numpy(), 5, seed)
    f = cv.group_folds(df["target"], 5, 42)
    nt = [df.loc[f == i, "target"].nunique() for i in range(5)]
    assert max(nt) - min(nt) <= 1
    assert not np.array_equal(f, cv.group_folds(df["target"], 5, 123))
    assert np.array_equal(f, cv.group_folds(df["target"], 5, 42))


def test_stage_folds_match_floor_folds():
    a, b = synth("nn", "en", 40), synth("pv", "de", 25)
    multi = pd.concat([a, b], ignore_index=True)
    fm = S.fold_ids(multi, 42)
    assert np.array_equal(fm[:len(a)], cv.group_folds(a["target"].to_numpy(), 5, 42))
    assert np.array_equal(fm[len(a):], cv.group_folds(b["target"].to_numpy(), 5, 42))


def test_metrics():
    df = synth(n_targets=20, per=5)
    s = M.score(df["target"], df["y1"], df["y1"])
    assert s["target_rho"] == pytest.approx(1) and s["context_rho"] == pytest.approx(1) and s["rmse"] == 0
    assert s["within_rho"] == pytest.approx(1) and s["within_r_dev"] == pytest.approx(1)
    tm = df.groupby("target")["y1"].transform("mean")
    s2 = M.score(df["target"], df["y1"], tm)  # target mean only: no within-target information
    assert s2["target_rho"] == pytest.approx(1) and s2["within_rho"] == 0.0
    s3 = M.score(df["target"], df["y1"], np.zeros(len(df)))
    assert s3["target_rho"] == 0.0


def test_floors_run_small():
    df = synth("nn", n_targets=40, per=5)
    for name in F.FLOORS:
        ps, pf, oof = F.run_floor(df, name, seeds=(42,), k=5)
        assert len(pf) == 5 and oof.shape == (1, len(df), 2)
    ps, _, _ = F.run_floor(df, "oracle_target_mean", seeds=(42,))
    assert ps[0]["mean_target_rho"] == pytest.approx(1)


def test_job_list_and_guard(monkeypatch):
    for s in (1, 2):
        J = S.job_list(s)
        ids = [j["id"] for j in J]
        assert len(ids) == len(set(ids))
        assert J[0]["kind"] == "frozen"
        seeds = [j["seed"] for j in J if j["kind"] == "ft" and j["model"] != "xlmr-large"]
        assert seeds == sorted(seeds, key=[42, 123, 2024].index)  # seed-major
    with pytest.raises(SystemExit):
        S.job_list(3)
    assert S.time_left_s(budget_h=1, t0=__import__("time").time()) < 3600


def _fake_job(tmp, model, variant, scope, seed, subs):
    import os
    d = tmp / "jobs" / S.job_id(model, variant, scope, seed); os.makedirs(d)
    blk = lambda v: {"mean": {"target_rho": v, "context_rho": v, "within_rho": 0.0, "rmse": 1.0}}
    (d / "job.json").write_text(json.dumps({"model": model, "variant": variant, "scope": scope, "seed": seed,
                                           "pooled": {k: blk(v) for k, v in subs.items()}}))


def test_kill_check(tmp_path):
    floors = {f"{l}-{t}/{n}": {"mean_target_rho": {"mean": m, "sd": 0.02}} for l in ("en", "de") for t in ("nn", "pv")
              for n, m in (("ridge_char_parts", 0.40), ("oracle_target_mean", 1.0), ("constant", 0.0))}
    for seed, bump in ((42, 0.0), (123, 0.01), (2024, 0.02)):
        _fake_job(tmp_path, "xlmr-base", "span", "multi", seed, {"en-nn": 0.7 + bump, "de-nn": 0.7 + bump, "en-pv": 0.41 + bump / 5, "de-pv": 0.41})
    k = A.kill_check(A.collect(tmp_path), floors)
    assert k["tasks"]["nn"]["beats"] and not k["tasks"]["pv"]["beats"]
    assert k["verdict"].startswith("CONTINUE for nn")
    k2 = A.kill_check(A.collect(tmp_path / "nothing"), floors)
    assert k2["verdict"] == "NO_DATA"


def test_finalize_roundtrip(tmp_path):
    df = synth("nn", n_targets=10, per=4)
    job = {"id": "x__span__en-nn__s1", "model": "x", "variant": "span", "scope": "en-nn", "seed": 1}
    S.finalize_job(job, df, None, {0: (np.arange(len(df)), df[["y1", "y2"]].to_numpy())}, {}, tmp_path)
    arms = A.collect(tmp_path)
    assert arms["x__span__perlang"]["en-nn"][1]["mean"]["target_rho"] == pytest.approx(1)
