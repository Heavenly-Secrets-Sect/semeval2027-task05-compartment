"""Download the weights/tokenizer files of the given HF repos into HF_HOME before any training (C3).  Gated repos
(Llama-3.1-8B-Instruct) use the bot-injected HF_TOKEN, which is never printed.  Exits non-zero on any failure, so a
denied licence or a 404 stops the session in setup instead of after hours of training (hardening rule 3).
Only one weight format is fetched (safetensors if the repo has it, else pytorch .bin); `original/` (Meta raw
checkpoints) is skipped."""
from __future__ import annotations

import os
import sys


def patterns(files: list[str]) -> list[str]:
    has_st = any(f.endswith(".safetensors") and not f.startswith("original/") for f in files)
    pats = ["*.json", "*.model", "*.txt", "tokenizer*", "*.tiktoken", "spm*", "sentencepiece*"]
    pats += ["*.safetensors", "*.safetensors.index.json"] if has_st else ["pytorch_model*.bin", "pytorch_model.bin.index.json"]
    return pats


def main(repos):
    from huggingface_hub import list_repo_files, snapshot_download
    tok = os.environ.get("HF_TOKEN") or None
    for r in repos:
        if "/" not in r:
            raise SystemExit(f"prefetch: not a full org/name id: {r}")
        files = list_repo_files(r, token=tok)
        p = snapshot_download(r, token=tok, allow_patterns=patterns(files), ignore_patterns=["original/*"])
        n = sum(len(fs) for _, _, fs in os.walk(p))
        print(f"prefetch OK {r}: {n} files")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("prefetch: no repos given")
    main(sys.argv[1:])
