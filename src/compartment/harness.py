"""Session harness: absolute deadline, measured-duration priors, heartbeat, atomic partial result zips.  Pure python.

Contract (BIG-ROUND brief, learned from a session that Kaggle killed at its hard limit with no zip):
  HARD_STOP = SESSION_T0 + (BUDGET_HOURS - 1.25) h, SESSION_T0 taken at the very top of run_kaggle.sh.
  No unit may START if (measured prior x 1.3) would cross HARD_STOP; failed units count as measurements too.
  After every unit an atomic `<stage>_s<k>_partial.zip` (results and logs only) is written to $OUT, so a killed
  session still yields results.  The final `<stage>_s<k>.zip` / `_FAILED.zip` replaces it at a normal/failed exit.
CLI (used by run_kaggle.sh):
  python -m compartment.harness hardstop            -> prints HARD_STOP (epoch s) from SESSION_T0, BUDGET_HOURS
  python -m compartment.harness zip --pack D --out O --name N.zip [--extra FILE ...] [--remove R.zip]
  python -m compartment.harness left                -> seconds until HARD_STOP
"""
from __future__ import annotations

import argparse
import json
import os
import time
import zipfile
from pathlib import Path

SAFETY_H = 1.25          # HARD_STOP = budget - 1.25 h (the bot's hard limit is budget + 0.5 h)
EST_FACTOR = 1.3         # a unit starts only if prior * 1.3 fits before HARD_STOP
MAX_FILE_MB = 25         # never zip a big file (features, weights); results are small
EXCLUDE_DIRS = ("claims", "cache", "hf", "__pycache__")
EXCLUDE_SUFFIX = (".tmp", ".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".tsv")
KEEP_SUFFIX = ("-pred.tsv",)   # official prediction files (ContextID + numbers, no task text) are results


def hard_stop(t0: float | None = None, budget_h: float | None = None) -> float:
    """Absolute epoch seconds after which nothing may start.  HARD_STOP env wins if set."""
    if t0 is None and budget_h is None and os.environ.get("HARD_STOP"):
        return float(os.environ["HARD_STOP"])
    t0 = float(os.environ.get("SESSION_T0", time.time())) if t0 is None else float(t0)
    budget_h = float(os.environ.get("BUDGET_HOURS", "9")) if budget_h is None else float(budget_h)
    return t0 + (budget_h - SAFETY_H) * 3600.0


def seconds_left(now: float | None = None, stop: float | None = None) -> float:
    return (hard_stop() if stop is None else stop) - (time.time() if now is None else now)


def can_start(est_s: float, now: float | None = None, stop: float | None = None) -> bool:
    """True iff a unit with prior duration est_s, inflated by EST_FACTOR, ends before HARD_STOP."""
    return seconds_left(now, stop) >= float(est_s) * EST_FACTOR


class Timing:
    """Measured unit durations, shared by the workers of one session through per-worker jsonl files.
    prior(key) = the largest measured duration for that key (successes AND failures), else the default."""

    def __init__(self, pack: str | Path, worker: str = "0", defaults: dict | None = None):
        self.dir = Path(pack) / "timing"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f"worker{worker}.jsonl"
        self.defaults = dict(defaults or {})

    def record(self, key: str, seconds: float, ok: bool = True) -> None:
        with open(self.path, "a") as fh:
            fh.write(json.dumps({"key": key, "s": float(seconds), "ok": bool(ok), "t": time.time()}) + "\n")

    def measured(self, key: str) -> list[float]:
        out = []
        for p in self.dir.glob("worker*.jsonl"):
            for line in p.read_text().splitlines():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("key") == key:
                    out.append(float(r["s"]))
        return out

    def prior(self, key: str, default: float | None = None) -> float:
        m = self.measured(key)
        if m:
            return max(m)
        if default is not None:
            return float(default)
        for k, v in self.defaults.items():   # longest matching prefix
            if key.startswith(k):
                return float(v)
        return 1800.0


def heartbeat(log, what: str, t0_session: float | None = None, stop: float | None = None) -> str:
    t0_session = float(os.environ.get("SESSION_T0", time.time())) if t0_session is None else t0_session
    stop = hard_stop() if stop is None else stop
    now = time.time()
    line = f"HEARTBEAT {what} | elapsed {(now - t0_session) / 3600:.2f} h | to HARD_STOP {(stop - now) / 3600:.2f} h"
    log(line)
    return line


def _keep(path: Path, root: Path) -> bool:
    rel = path.relative_to(root)
    if any(part in EXCLUDE_DIRS for part in rel.parts[:-1]):
        return False
    if path.name.endswith(EXCLUDE_SUFFIX) and not path.name.endswith(KEEP_SUFFIX):
        return False
    if path.name.startswith(".") or ".tmp" in path.name:
        return False
    try:
        return path.stat().st_size <= MAX_FILE_MB * 1024 * 1024
    except OSError:
        return False


def write_zip(pack: str | Path, out_dir: str | Path, name: str, extra: list | tuple = (), remove: list | tuple = ()) -> Path:
    """Zip results/logs of `pack` (plus `extra` files at the zip root) to out_dir/name atomically: write a temp
    file in out_dir, then os.replace.  Files listed in `remove` (names in out_dir) are deleted afterwards."""
    pack, out_dir = Path(pack), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / f".{name}.{os.getpid()}.{int(time.time() * 1000)}.tmp"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        if pack.exists():
            for p in sorted(pack.rglob("*")):
                if p.is_file() and _keep(p, pack):
                    try:
                        z.write(p, p.relative_to(pack).as_posix())
                    except (OSError, ValueError):
                        pass  # a file vanished or changed while zipping: the next zip will have it
        for e in extra:
            e = Path(e)
            if e.is_file() and e.stat().st_size <= MAX_FILE_MB * 1024 * 1024:
                z.write(e, e.name)
    final = out_dir / name
    os.replace(tmp, final)
    for r in remove:
        rp = out_dir / r
        if rp.exists() and rp != final:
            rp.unlink()
    return final


def partial_name(stage: str, session) -> str:
    return f"{stage}_s{session}_partial.zip"


def write_partial(pack, log=None) -> Path | None:
    """Partial zip from env (CI_OUTPUT_DIR, STAGE, SESSION_ID); never raises."""
    try:
        out = os.environ.get("CI_OUTPUT_DIR", "/kaggle/working")
        stage, sess = os.environ.get("STAGE", "stage"), os.environ.get("SESSION_ID", "0")
        extra = [os.environ["SESSION_LOG"]] if os.environ.get("SESSION_LOG") else []
        return write_zip(pack, out, partial_name(stage, sess), extra=extra)
    except Exception as e:  # noqa: BLE001
        if log:
            log(f"WARN partial zip failed: {e}")
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["hardstop", "left", "zip"])
    ap.add_argument("--pack"); ap.add_argument("--out"); ap.add_argument("--name")
    ap.add_argument("--extra", nargs="*", default=[]); ap.add_argument("--remove", nargs="*", default=[])
    a = ap.parse_args()
    if a.cmd == "hardstop":
        print(int(hard_stop()))
    elif a.cmd == "left":
        print(int(seconds_left()))
    else:
        print(write_zip(a.pack, a.out, a.name, a.extra, a.remove))


if __name__ == "__main__":
    main()
