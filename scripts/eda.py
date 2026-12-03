"""Seconds-fast EDA on the training TSVs.  Usage: python -I scripts/eda.py [data_dir] [--json out.json]"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compartment import data as D  # noqa: E402


def variance_decomp(df, col):
    y = df[col].to_numpy(float)
    g = df["target"]
    tot = y.var()
    tm = df.groupby("target")[col].transform("mean").to_numpy()
    within = ((y - tm) ** 2).mean()
    return {"total_var": tot, "within_var": within, "between_frac": 1 - within / tot}


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    data_dir = args[0] if args else None
    allp = D.load_all(data_dir, unescape=False)
    res = {}
    for (lang, task), raw in allp.items():
        df = raw
        r = {"rows": len(df), "problems": D.validate(df, D.EXPECTED_ROWS[(lang, task)])}
        r["targets"] = int(df["target"].nunique())
        cpt = df.groupby("target").size()
        r["ctx_per_target"] = {k: float(v) for k, v in cpt.describe().round(2).items()}
        r["targets_lt3_ctx"] = int((cpt < 3).sum())
        for c in (["y1", "y2"] if task == "nn" else ["y1"]):
            y = df[c]
            r[c] = {"mean": round(y.mean(), 3), "sd": round(y.std(), 3), "min": y.min(), "max": y.max(),
                    "q25_50_75": [round(y.quantile(q), 2) for q in (.25, .5, .75)],
                    "hist_0to5_by1": np.histogram(y, bins=[0, 1, 2, 3, 4, 5.0001])[0].tolist(),
                    **{k: round(float(v), 3) for k, v in variance_decomp(df, c).items()}}
            # std column = annotator disagreement per context
        r["mean_annotator_std"] = round(float(df["s1"].mean()), 3)
        if task == "nn":
            r["corr_mod_head_ctx"] = round(float(df["y1"].corr(df["y2"], method="spearman")), 3)
            tm = df.groupby("target")[["y1", "y2"]].mean()
            r["corr_mod_head_target"] = round(float(tm["y1"].corr(tm["y2"], method="spearman")), 3)
        dup_ctx = int(df["text"].duplicated().sum())
        dup_pair = int(df.duplicated(["target", "text"]).sum())
        r["dup_context_text"] = dup_ctx
        r["dup_target_text"] = dup_pair
        # same context text shared across different targets
        r["text_shared_by_multiple_targets"] = int((df.groupby("text")["target"].nunique() > 1).sum())
        r["rows_with_html_entity"] = int(df["text"].str.contains(r"&(?:[a-zA-Z]+|#\d+);").sum())
        ents = df["text"].str.findall(r"&(?:[a-zA-Z]+|#\d+);").explode().dropna()
        r["entities"] = ents.value_counts().head(8).to_dict()
        r["leading_trailing_ws"] = int((df["text"] != df["text"].str.strip()).sum())
        r["rows_with_double_quote"] = int(df["text"].str.contains('"').sum())
        L = df["text"].str.split().str.len()
        r["tokens"] = {"mean": round(L.mean(), 1), "p95": float(L.quantile(.95)), "max": int(L.max())}
        # does the surface target occur literally (case-insens.) in the context?
        lit = [bool(re.search(re.escape(t.lower()), x.lower())) for t, x in zip(df["target"], df["text"])]
        r["target_literal_in_context_frac"] = round(float(np.mean(lit)), 3)
        # train/valid targets that also appear as test? unknown. Targets with both parts equal?
        res[f"{lang}-{task}"] = r
    # span coverage
    from compartment.spans import find_spans
    for (lang, task), raw in allp.items():
        df = D.to_unified(D.read_raw(Path(data_dir or D.default_data_dir()) / f"{lang}-{task}-train.tsv", task), lang, task)
        cov = [find_spans(r.target, r.part1, r.part2, r.text, task, lang) is not None for r in df.itertuples()]
        res[f"{lang}-{task}"]["span_found_frac"] = round(float(np.mean(cov)), 3)
    print(json.dumps(res, indent=1, default=float))
    if "--json" in sys.argv:
        out = sys.argv[sys.argv.index("--json") + 1]
        Path(out).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
