"""C3 environment check (hardening rule 2): print the versions that matter and fail if torch/transformers differ from
the versions that ran c2-r1 successfully (Kaggle image defaults; nothing was upgraded).  Exit 1 on a mismatch."""
from __future__ import annotations

import importlib
import sys

EXPECTED = {"torch": "2.11.0", "transformers": "5.20.2"}   # c2-r1 session logs (smoke.log), 2026-12-03
REPORT = ("numpy", "pandas", "scipy", "sklearn", "huggingface_hub", "tokenizers", "safetensors", "sentencepiece",
          "peft", "bitsandbytes", "accelerate")


def versions():
    out = {}
    for m in tuple(EXPECTED) + REPORT:
        try:
            out[m] = getattr(importlib.import_module(m), "__version__", "?")
        except Exception as e:  # noqa: BLE001
            out[m] = f"MISSING ({type(e).__name__})"
    return out


def mismatches(v: dict) -> list[str]:
    return [f"{m} {v.get(m)} != {want}" for m, want in EXPECTED.items() if not str(v.get(m, "")).startswith(want)]


def main():
    v = versions()
    for k, x in v.items():
        print(f"{k}=={x}")
    bad = mismatches(v)
    if bad:
        print("ENV MISMATCH: " + "; ".join(bad), file=sys.stderr)
        sys.exit(1)
    print("ENV OK")


if __name__ == "__main__":
    main()
