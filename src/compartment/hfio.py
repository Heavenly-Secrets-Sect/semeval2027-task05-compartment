"""Private Hugging Face model repo for the final-fit artifacts (owner decision D2, 2026-12-12).

Repo: kietnt0603/semeval2027-task05-finalfit (repo_type model, PRIVATE; created private if missing; an existing
public repo is a FATAL error).  The token is the bot-injected HF_TOKEN (manifest `secrets: ["HF_TOKEN"]`, write
scope).  run_kaggle.sh copies it into a 0600 file outside the result dir ($FF_TOKEN_FILE) and unsets the variable
before any training; this module reads the file (or HF_TOKEN), never prints it, and is always run in its own process
with HF_HUB_OFFLINE unset (the training workers are offline).
CLI (exit non-zero on any failure):
  python -m compartment.hfio ensure                       create/check the private repo
  python -m compartment.hfio smoke --tag T                upload a tiny file, verify it is listed, delete it
  python -m compartment.hfio upload --local D --dest P    upload folder D to P/, verify every file and its size
  python -m compartment.hfio fetch --dest D [--include P ...]   download (all or matching) files into D
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

REPO = "kietnt0603/semeval2027-task05-finalfit"
DATA_REPO = "kietnt0603/semeval2027-task05-compartment-data"   # private dataset: train/ (and test/ on release day)
RETRIES = 3


def token() -> str:
    f = os.environ.get("FF_TOKEN_FILE")
    if f and Path(f).is_file():
        t = Path(f).read_text().strip()
        if t:
            return t
    t = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not t:
        raise SystemExit("hfio: no token (FF_TOKEN_FILE / HF_TOKEN)")
    return t


def _retry(fn, what):
    err = None
    for i in range(RETRIES):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            err = e
            print(f"hfio: {what} failed (attempt {i + 1}/{RETRIES}): {type(e).__name__}: {str(e)[:200]}", flush=True)
            time.sleep(5 * (i + 1))
    raise SystemExit(f"hfio: {what} FAILED: {type(err).__name__}: {str(err)[:300]}")


def api():
    from huggingface_hub import HfApi
    return HfApi(token=token())


def ensure(repo: str = REPO):
    a = api()
    _retry(lambda: a.create_repo(repo, repo_type="model", private=True, exist_ok=True), f"create_repo {repo}")
    info = _retry(lambda: a.model_info(repo), f"model_info {repo}")
    if not getattr(info, "private", False):
        raise SystemExit(f"hfio: FATAL {repo} exists and is PUBLIC; refusing to upload")
    print(f"hfio: repo {repo} OK (private)")
    return a


def remote_sizes(a, repo: str, prefix: str = "") -> dict:
    out = {}
    for e in a.list_repo_tree(repo, repo_type="model", path_in_repo=prefix or None, recursive=True):
        if hasattr(e, "size") and getattr(e, "size", None) is not None and not e.__class__.__name__.endswith("Folder"):
            out[e.path] = int(e.size)
    return out


def upload(local, dest: str, repo: str = REPO, message: str | None = None) -> dict:
    """Upload every file of `local` under `dest/`; verify each remote path exists with the local size."""
    local = Path(local)
    files = sorted(p for p in local.rglob("*") if p.is_file())
    if not files:
        raise SystemExit(f"hfio: nothing to upload in {local}")
    a = ensure(repo)
    dest = (dest or "").strip("/")
    _retry(lambda: a.upload_folder(folder_path=str(local), path_in_repo=dest, repo_id=repo, repo_type="model",
                                   commit_message=message or f"upload {dest or '/'}"), f"upload {dest or '/'}")
    sizes = _retry(lambda: remote_sizes(a, repo, dest), f"list {dest or '/'}")
    want = {remote_path(dest, p.relative_to(local).as_posix()): p.stat().st_size for p in files}
    bad = [f"{rp}: remote {sizes.get(rp)} != local {n}" for rp, n in want.items() if sizes.get(rp) != n]
    if bad:
        raise SystemExit("hfio: upload verification FAILED: " + "; ".join(bad[:5]))
    print(f"hfio: uploaded and verified {len(files)} file(s) to {repo}/{dest}")
    return want


def remote_path(dest: str, rel: str) -> str:
    return f"{dest}/{rel}" if dest else rel


def smoke(tag: str, repo: str = REPO, tmp_dir: str | None = None):
    a = ensure(repo)
    d = Path(tmp_dir or os.environ.get("TMPDIR", "/tmp")) / f"hfio_smoke_{os.getpid()}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "ping.txt").write_text(f"smoke {tag} {time.time()}\n")
    upload(d, f"smoke/{tag}", repo, f"smoke {tag}")
    _retry(lambda: a.delete_folder(f"smoke/{tag}", repo_id=repo, repo_type="model", commit_message=f"smoke {tag} cleanup"),
           "delete smoke file")
    print("hfio: smoke OK (upload + verify + delete)")


def fetch(dest, include=None, repo: str = REPO, repo_type: str = "model") -> str:
    from huggingface_hub import snapshot_download
    p = _retry(lambda: snapshot_download(repo_id=repo, repo_type=repo_type, token=token(), local_dir=str(dest),
                                         allow_patterns=include or None), f"fetch {repo} {include}")
    return str(p)


def main(argv=None):
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        raise SystemExit("hfio: HF_HUB_OFFLINE=1 in this process (run it with `env -u HF_HUB_OFFLINE`)")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["ensure", "smoke", "upload", "fetch"])
    ap.add_argument("--local"); ap.add_argument("--dest"); ap.add_argument("--tag", default="x")
    ap.add_argument("--include", nargs="*"); ap.add_argument("--repo", default=REPO)
    ap.add_argument("--repo-type", default="model")
    a = ap.parse_args(argv)
    if a.cmd == "ensure":
        ensure(a.repo)
    elif a.cmd == "smoke":
        smoke(a.tag, a.repo)
    elif a.cmd == "upload":
        upload(a.local, a.dest, a.repo)
    else:
        print(fetch(a.dest, a.include, a.repo, a.repo_type))


if __name__ == "__main__":
    sys.exit(main())
