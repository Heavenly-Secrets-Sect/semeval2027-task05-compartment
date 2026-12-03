"""Deadline and partial-zip helpers (BIG-ROUND brief harness fix).  Pure python, milliseconds."""
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compartment import harness as H  # noqa: E402


def test_hard_stop_formula(monkeypatch):
    monkeypatch.delenv("HARD_STOP", raising=False)
    assert H.hard_stop(t0=1000, budget_h=9) == 1000 + (9 - 1.25) * 3600
    monkeypatch.setenv("SESSION_T0", "500"); monkeypatch.setenv("BUDGET_HOURS", "2")
    assert H.hard_stop() == 500 + 0.75 * 3600
    monkeypatch.setenv("HARD_STOP", "1234")
    assert H.hard_stop() == 1234.0


def test_can_start_uses_factor():
    stop = 10_000.0
    assert H.can_start(100, now=stop - 131, stop=stop)        # 100 x 1.3 = 130 <= 131
    assert not H.can_start(100, now=stop - 129, stop=stop)
    assert not H.can_start(1, now=stop + 1, stop=stop)        # past the deadline nothing starts


def test_timing_prior_counts_failures_and_is_shared(tmp_path):
    a, b = H.Timing(tmp_path, "0", {"ft|": 500}), H.Timing(tmp_path, "1")
    assert a.prior("ft|xlmr-large|span|multi") == 500           # default by prefix
    assert a.prior("unknown") == 1800.0
    a.record("ft|x", 300, ok=True)
    b.record("ft|x", 700, ok=False)                              # a failed unit on the other worker counts too
    assert a.prior("ft|x") == 700 and b.prior("ft|x") == 700


def test_write_zip_atomic_filtered_and_replaces_partial(tmp_path):
    pack, out = tmp_path / "pack", tmp_path / "out"
    (pack / "jobs" / "j1").mkdir(parents=True); (pack / "claims" / "u1").mkdir(parents=True)
    (pack / "jobs" / "j1" / "job.json").write_text("{}")
    (pack / "jobs" / "j1" / "oof.npy").write_bytes(b"x" * 100)
    (pack / "jobs" / "j1" / "x.json.tmp").write_text("half")
    (pack / "en-nn-train.tsv").write_text("data must never be zipped")
    (pack / "model.safetensors").write_bytes(b"w")
    big = pack / "feats.npy"
    with open(big, "wb") as fh:
        fh.seek(H.MAX_FILE_MB * 1024 * 1024 + 10); fh.write(b"0")
    log = tmp_path / "session.log"; log.write_text("log")
    p = H.write_zip(pack, out, "c2_r1_s3_partial.zip", extra=[log])
    names = set(zipfile.ZipFile(p).namelist())
    assert names == {"jobs/j1/job.json", "jobs/j1/oof.npy", "session.log"}
    assert not [f for f in os.listdir(out) if f.endswith(".tmp")]        # temp file renamed away
    f = H.write_zip(pack, out, "c2_r1_s3.zip", remove=["c2_r1_s3_partial.zip"])
    assert f.exists() and not (out / "c2_r1_s3_partial.zip").exists()


def test_write_partial_from_env_never_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("CI_OUTPUT_DIR", str(tmp_path / "o")); monkeypatch.setenv("STAGE", "c2_r1")
    monkeypatch.setenv("SESSION_ID", "2")
    (tmp_path / "p").mkdir(); (tmp_path / "p" / "a.json").write_text("{}")
    assert H.write_partial(tmp_path / "p").name == "c2_r1_s2_partial.zip"
    monkeypatch.setenv("CI_OUTPUT_DIR", "/dev/null/impossible")
    assert H.write_partial(tmp_path / "p", log=lambda *_: None) is None


def test_cli_hardstop(tmp_path):
    env = {**os.environ, "SESSION_T0": "1000", "BUDGET_HOURS": "9", "PYTHONPATH": str(Path(H.__file__).parents[1])}
    env.pop("HARD_STOP", None)
    out = subprocess.run([sys.executable, "-m", "compartment.harness", "hardstop"], env=env, capture_output=True, text=True)
    assert int(out.stdout) == 1000 + int(7.75 * 3600)


def test_run_kaggle_sh_has_harness():
    s = (Path(__file__).resolve().parents[1] / "run_kaggle.sh").read_text()
    first = [l for l in s.splitlines() if l.strip() and not l.startswith("#")][0]
    assert "SESSION_T0" in first                                   # T0 on the first statement
    for needle in ("timeout --signal=TERM --kill-after=300", "setsid", "_partial.zip", "trap on_exit EXIT",
                   "b - 1.25", "HEARTBEAT"):
        assert needle in s, needle
    assert subprocess.run(["bash", "-n", str(Path(__file__).resolve().parents[1] / "run_kaggle.sh")]).returncode == 0
    awk = subprocess.run(["awk", "-v", "t=1000", "-v", "b=9", 'BEGIN{printf "%d", t + (b - 1.25) * 3600}'],
                         capture_output=True, text=True).stdout
    assert int(awk) == int(H.hard_stop(t0=1000, budget_h=9))
    _ = time.time()
