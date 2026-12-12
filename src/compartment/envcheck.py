"""Environment check (hardening rule 2): print the versions that matter and fail on a mismatch (exit 1).
C3 (default): torch/transformers as in c2-r1.  C4 (`--stage c4 --session K`): every package pinned to what c3-r1 ran
(pip_freeze.txt of the 7 c3-r1 sessions), plus the session's extras (s2 lightgbm/wordfreq, s6 bitsandbytes)."""
from __future__ import annotations

import importlib
import sys

EXPECTED = {"torch": "2.11.0", "transformers": "5.20.2"}   # c2-r1 session logs (smoke.log), 2026-12-03
EXPECTED_C4 = {"torch": "2.11.0", "transformers": "5.20.2", "tokenizers": "0.23.3", "huggingface_hub": "1.33.0",
               "safetensors": "0.8.0", "sentencepiece": "0.2.2", "accelerate": "1.15.0", "sklearn": "1.6.1"}
# image-only binary packages: cannot be reinstalled safely next to the image torch -> a drift is a WARNING in env.txt
# (the per-session self-smoke runs every code path on the real stack before any real work)
SOFT_C4 = {"numpy": "2.1.3", "pandas": "2.3.3", "scipy": "1.16.3"}
EXTRA_C4 = {2: {"lightgbm": "4.6.0", "wordfreq": "3.1.1"}, 6: {"bitsandbytes": "0.48.1"}}
DIST = {"sklearn": "scikit-learn"}
REPORT = ("numpy", "pandas", "scipy", "sklearn", "huggingface_hub", "tokenizers", "safetensors", "sentencepiece",
          "peft", "bitsandbytes", "accelerate")


def expected(stage: str = "c3", session: int = 0) -> dict:
    if stage == "c4":
        return {**EXPECTED_C4, **EXTRA_C4.get(session, {})}
    if stage == "ff":        # ff_r1 (GPU): exactly the c4-r1 pins (c4-r1 s2/s4/s5 ran on them, 2026-12-06)
        return dict(EXPECTED_C4)
    if stage == "fftest":    # ff_test (CPU image): pip-installed pins are hard; torch comes with the image -> soft
        return {k: v for k, v in EXPECTED_C4.items() if k != "torch"}
    return dict(EXPECTED)


def versions(mods=()):
    out = {}
    for m in tuple(dict.fromkeys(tuple(EXPECTED) + REPORT + tuple(mods))):
        try:
            ver = getattr(importlib.import_module(m), "__version__", None)
            if ver is None:   # e.g. wordfreq has no __version__: read the installed distribution's metadata
                from importlib.metadata import version
                ver = version(DIST.get(m, m))
            out[m] = ver
        except Exception as e:  # noqa: BLE001
            out[m] = f"MISSING ({type(e).__name__})"
    return out


def _match(have: str, want: str) -> bool:
    return have == want or have.startswith(want + "+") or (want.count(".") < 2 and have.startswith(want))


def mismatches(v: dict, exp: dict | None = None) -> list[str]:
    exp = EXPECTED if exp is None else exp
    return [f"{m} {v.get(m)} != {want}" for m, want in exp.items() if not _match(str(v.get(m, "")), want)]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="c3"); ap.add_argument("--session", type=int, default=0)
    a = ap.parse_args()
    exp = expected(a.stage, a.session)
    v = versions(exp)
    for k, x in v.items():
        print(f"{k}=={x}")
    bad = mismatches(v, exp)
    if a.stage in ("c4", "ff", "fftest"):
        soft_exp = {**SOFT_C4, **({"torch": EXPECTED_C4["torch"]} if a.stage == "fftest" else {})}
        soft = mismatches(versions(soft_exp), soft_exp)
        if soft:
            print("ENV WARNING (image binary packages differ from c3-r1): " + "; ".join(soft))
    if bad:
        print("ENV MISMATCH: " + "; ".join(bad), file=sys.stderr)
        sys.exit(1)
    print("ENV OK")


if __name__ == "__main__":
    main()
