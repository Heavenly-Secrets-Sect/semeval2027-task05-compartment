"""Zero-shot floor: frozen encoder features (span-pooled, mean of last 4 layers) + ridge."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from . import cv
from .metrics import score_frame

ALPHAS = (10.0, 100.0, 1000.0, 10000.0)


def extract(tok, df, enc, model_name_or_path, device=None, batch=64, backbone=None):
    """Return features (n, 3H): mean over [full | part1 | part2] span tokens, last-4-layer average."""
    import torch
    from transformers import AutoModel
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    m = backbone or AutoModel.from_pretrained(model_name_or_path)
    m = m.to(device).eval()
    if device == "cuda":
        m = m.half()
    n = len(df); feats = None
    order = np.argsort([len(x) for x in enc["input_ids"]])
    from .encoder import _collate
    with torch.no_grad():
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            b = _collate(enc, idx, tok.pad_token_id, None, None, [0] * n)
            b = {k: v.to(device) for k, v in b.items()}
            hs = m(input_ids=b["input_ids"], attention_mask=b["attention_mask"], output_hidden_states=True).hidden_states
            h = torch.stack(hs[-4:]).float().mean(0)
            outs = []
            for j in range(3):
                w = b["masks"][:, j].float()
                outs.append((h * w.unsqueeze(-1)).sum(1) / w.sum(1, keepdim=True).clamp(min=1.0))
            f = torch.cat(outs, -1).cpu().numpy()
            if feats is None:
                feats = np.zeros((n, f.shape[1]), dtype=np.float32)
            feats[idx] = f
    del m
    if device == "cuda":
        torch.cuda.empty_cache()
    return feats


def ridge_predict(Xtr, Ytr, gtr, Xte, seed, alphas=ALPHAS):
    Ytr = np.asarray(Ytr, float).reshape(len(Xtr), -1)
    sc = StandardScaler().fit(Xtr)
    A, B = sc.transform(Xtr), sc.transform(Xte)
    best, best_s = alphas[min(1, len(alphas) - 1)], -9.0
    gtr = np.asarray(gtr)
    for a in alphas:
        s_ = []
        for _, itr, ite in cv.splits(gtr, 3, seed + 1):
            P = _as2d(Ridge(alpha=a).fit(A[itr], Ytr[itr]).predict(A[ite]), len(ite))
            from .metrics import score
            s_.append(np.nanmean([score(gtr[ite], Ytr[ite, c], P[:, c])["target_rho"] for c in range(Ytr.shape[1])]))
        v = np.nanmean(s_) if len(s_) else -9
        if v > best_s:
            best, best_s = a, v
    return _as2d(Ridge(alpha=best).fit(A, Ytr).predict(B), len(Xte))


def _as2d(P, n):
    """C1 bug: with a single output column (PV) Ridge returns 1-D predictions; always return (n, n_out)."""
    return np.asarray(P, float).reshape(n, -1)


def cv_frozen(df, X, seeds=cv.SEEDS, k=cv.K, alphas=ALPHAS):
    yc = ["y1", "y2"] if df["task"].iloc[0] == "nn" else ["y1"]
    Y = df[yc].to_numpy(float)
    g = df["target"].to_numpy()
    out = []
    for s in seeds:
        oof = np.zeros_like(Y); folds = []
        for i, itr, ite in cv.splits(g, k, s):
            oof[ite] = ridge_predict(X[itr], Y[itr], g[itr], X[ite], s, alphas)
            folds.append({"fold": i, **{f"{o}_{m}": v for o, d in score_frame(df.iloc[ite], oof[ite]).items() for m, v in d.items()}})
        out.append((s, oof, folds))
    return out
