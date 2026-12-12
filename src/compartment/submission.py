"""Official submission files: write, validate, zip.  Pure python (numpy/pandas), CPU seconds.

Format (Codabench 17971, Data page "Submission format", read 2026-12-12): ONE zip archive of text files named
`[language]-[task]-pred.tsv` (en-nn, en-pv, de-nn, de-pv; any subset allowed), NO header, one line per instance,
tab-separated: NN `ContextID<TAB>modifier<TAB>head`, PV `ContextID<TAB>prediction`.  The zip layout (root vs folder)
is not stated: we put the files at the zip root, nothing else (no folders, no __MACOSX, no dot files).
The organisers' scoring program (Starting Kit) needs a login and is not in the repo: `validate_*` check the format
above plus the ids against the input files; `official.py` reimplements the published metric definitions.
CLI:  python -m compartment.submission validate <zip> [--ids ids.json]
"""
from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import numpy as np

from . import data as D

NCOLS = {"nn": 3, "pv": 2}


def write_set(df, preds, out_dir) -> Path:
    """Write the official file for one (lang, task) frame; returns its path."""
    lang, task = df["lang"].iloc[0], df["task"].iloc[0]
    p = Path(out_dir) / D.pred_filename(lang, task)
    p.parent.mkdir(parents=True, exist_ok=True)
    D.write_pred_tsv(df, preds, p)
    return p


def parse_lines(text: str, task: str, name: str = "") -> list[str]:
    """Check one prediction file's text; returns the ContextIDs in file order.  Raises ValueError on any problem."""
    if "\r" in text:
        raise ValueError(f"{name}: CR line endings")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    if not lines:
        raise ValueError(f"{name}: empty file")
    ids = []
    for i, line in enumerate(lines, 1):
        f = line.split("\t")
        if len(f) != NCOLS[task]:
            raise ValueError(f"{name}:{i}: {len(f)} fields, expected {NCOLS[task]} ({task}): {line[:80]!r}")
        for v in f[1:]:
            try:
                x = float(v)
            except ValueError:
                raise ValueError(f"{name}:{i}: not a number {v!r}" + (" (header row?)" if i == 1 else "")) from None
            if not math.isfinite(x):
                raise ValueError(f"{name}:{i}: non-finite {v!r}")
        if not f[0].strip() or f[0] != f[0].strip():
            raise ValueError(f"{name}:{i}: bad ContextID {f[0]!r}")
        ids.append(f[0])
    if len(set(ids)) != len(ids):
        raise ValueError(f"{name}: duplicated ContextID")
    return ids


def _task_of(name: str) -> tuple[str, str]:
    stem = Path(name).name
    for l in D.LANGS:
        for t in D.TASKS:
            if stem == D.pred_filename(l, t):
                return l, t
    raise ValueError(f"unexpected file name {name!r} (expected [en|de]-[nn|pv]-pred.tsv)")


def validate_file(path, expected_ids: list[str] | None = None) -> list[str]:
    path = Path(path)
    _, task = _task_of(path.name)
    ids = parse_lines(path.read_text(encoding="utf-8"), task, path.name)
    if expected_ids is not None:
        check_ids(ids, expected_ids, path.name)
    return ids


def check_ids(ids, expected_ids, name=""):
    exp = [str(x) for x in expected_ids]
    if len(ids) != len(exp):
        raise ValueError(f"{name}: {len(ids)} rows, input has {len(exp)}")
    if set(ids) != set(exp):
        miss, extra = sorted(set(exp) - set(ids))[:3], sorted(set(ids) - set(exp))[:3]
        raise ValueError(f"{name}: ids differ from the input (missing {miss}, unexpected {extra})")


def build_zip(files, zip_path) -> Path:
    """Zip the given prediction files at the archive root (names only), deterministic order, nothing else."""
    zip_path = Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(f) for f in files)
    names = [f.name for f in files]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate file names {names}")
    for f in files:
        _task_of(f.name)
    tmp = zip_path.with_name(zip_path.name + ".tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.name)
    tmp.replace(zip_path)
    return zip_path


def validate_zip(zip_path, expected: dict | None = None, require_all: bool = False) -> dict:
    """expected: {"en-nn": [ids...], ...} (from the input files).  Returns {set: n_rows}.  Raises on any problem:
    a folder or extra member, a bad name, a header, wrong column count, non-numeric/non-finite values, ids that do
    not match the input, a set present in `expected` but missing from the zip (when require_all)."""
    out = {}
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        for n in names:
            if "/" in n or n.startswith(".") or n.startswith("__MACOSX"):
                raise ValueError(f"{zip_path}: member {n!r} is not a plain file at the root")
            l, t = _task_of(n)
            ids = parse_lines(z.read(n).decode("utf-8"), t, n)
            if expected is not None:
                key = f"{l}-{t}"
                if key not in expected:
                    raise ValueError(f"{zip_path}: {n} has no input file")
                check_ids(ids, expected[key], n)
            out[f"{l}-{t}"] = len(ids)
    if not out:
        raise ValueError(f"{zip_path}: no prediction file")
    if require_all and expected is not None:
        miss = sorted(set(expected) - set(out))
        if miss:
            raise ValueError(f"{zip_path}: sets missing from the zip: {miss}")
    return out


def frames_ids(frames: dict) -> dict:
    """{(lang, task): df} -> {"lang-task": [ContextID...]} (the ids file stored next to the predictions)."""
    return {f"{l}-{t}": df["context_id"].astype(str).tolist() for (l, t), df in frames.items()}


def write_system(frames: dict, preds: dict, out_dir, zip_path) -> dict:
    """frames {(l,t): df}, preds {(l,t): (n,2)} -> the official files in out_dir + the zip; validated against the
    input ids.  Returns {set: n_rows}."""
    files = [write_set(frames[k], np.asarray(preds[k]), out_dir) for k in sorted(frames)]
    for f, k in zip(files, sorted(frames)):
        validate_file(f, frames[k]["context_id"].astype(str).tolist())
    build_zip(files, zip_path)
    return validate_zip(zip_path, frames_ids(frames), require_all=True)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["validate"])
    ap.add_argument("zip")
    ap.add_argument("--ids", default=None, help="json {set: [ContextID...]} written by the session (input ids)")
    a = ap.parse_args()
    exp = json.loads(Path(a.ids).read_text()) if a.ids else None
    print(json.dumps(validate_zip(a.zip, exp, require_all=exp is not None)))


if __name__ == "__main__":
    main()
