"""Light floors (sklearn only, no downloads): constant, target-mean oracle, char n-gram ridge."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

from . import cv
from .metrics import score_frame

ALPHAS = (0.3, 1.0, 3.0, 10.0)


def ycols(df):
    return ["y1", "y2"] if df["task"].iloc[0] == "nn" else ["y1"]


def predict_constant(tr, te):
    return np.tile(tr[ycols(tr)].mean().to_numpy(), (len(te), 1))


def predict_oracle_target_mean(tr, te):
    """UPPER BOUND for any target-only system: uses the test gold target mean (never a real system)."""
    return te.groupby("target")[ycols(te)].transform("mean").to_numpy()


def _feats(tr, te, field_sets, ngram=(2, 5)):
    Xs_tr, Xs_te = [], []
    for fields in field_sets:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=ngram, lowercase=True, sublinear_tf=True, min_df=1)
        a = vec.fit_transform(tr[fields].agg(" ".join, axis=1) if isinstance(fields, list) else tr[fields])
        b = vec.transform(te[fields].agg(" ".join, axis=1) if isinstance(fields, list) else te[fields])
        Xs_tr.append(a), Xs_te.append(b)
    return hstack(Xs_tr).tocsr(), hstack(Xs_te).tocsr()


def _pick_alpha(tr, fields, seed):
    """Inner grouped 3-fold on the training targets only."""
    yc = ycols(tr)
    best, best_s = ALPHAS[1], -9
    for a in ALPHAS:
        sc = []
        for _, itr, ite in cv.splits(tr["target"].to_numpy(), 3, seed + 1):
            A, B = tr.iloc[itr], tr.iloc[ite]
            Xa, Xb = _feats(A, B, fields)
            P = Ridge(alpha=a).fit(Xa, A[yc].to_numpy()).predict(Xb)
            sc.append(score_frame(B, P)["mean"]["target_rho"])
        s = np.nanmean(sc)
        if s > best_s:
            best, best_s = a, s
    return best


def predict_ridge(tr, te, fields, seed=42, alpha=None):
    yc = ycols(tr)
    alpha = alpha or _pick_alpha(tr, fields, seed)
    Xa, Xb = _feats(tr, te, fields)
    return Ridge(alpha=alpha).fit(Xa, tr[yc].to_numpy()).predict(Xb)


FLOORS = {
    "constant": lambda tr, te, s: predict_constant(tr, te),
    "oracle_target_mean": lambda tr, te, s: predict_oracle_target_mean(tr, te),
    "ridge_char_target": lambda tr, te, s: predict_ridge(tr, te, ["target"], s),
    "ridge_char_parts": lambda tr, te, s: predict_ridge(tr, te, ["part1", "part2"], s),
}


def run_floor(df, name, seeds=cv.SEEDS, k=cv.K):
    """Returns (per_seed pooled-OOF metrics, per_fold metrics, oof array (n_seeds, n, n_out))."""
    fn = FLOORS[name]
    n_out = len(ycols(df))
    per_seed, per_fold, oofs = [], [], []
    for s in seeds:
        oof = np.full((len(df), n_out), np.nan)
        for i, itr, ite in cv.splits(df["target"].to_numpy(), k, s):
            P = np.asarray(fn(df.iloc[itr], df.iloc[ite], s)).reshape(len(ite), -1)
            oof[ite] = P
            per_fold.append({"seed": s, "fold": i, **{f"{o}_{m}": v for o, d in score_frame(df.iloc[ite], P).items()
                                                      for m, v in d.items()}})
        sc = score_frame(df, oof)
        if name == "constant":  # fold-specific constants would give a spurious pooled rank signal
            from .metrics import score as _score
            sc = score_frame(df, np.zeros_like(oof))
            for o, c in zip(("y1", "y2"), ycols(df)):
                sc[o]["rmse"] = float(np.sqrt(np.mean((df[c].to_numpy() - oof[:, ycols(df).index(c)]) ** 2)))
            sc["mean"]["rmse"] = float(np.mean([sc[o]["rmse"] for o in ("y1", "y2")[:n_out]]))
        per_seed.append({"seed": s, **{f"{o}_{m}": v for o, d in sc.items() for m, v in d.items()}})
        oofs.append(oof)
    return per_seed, per_fold, np.stack(oofs)
