"""Classical / feature row (C2 s5, PAPER_PLAN row 2): char n-grams + distributional features + gradient boosting (CPU).

Arms (5 seeds, the grouped folds of every other row):
  gbm_lex : context-free.  char 2-5-gram TF-IDF of target / part1 / part2 -> TruncatedSVD(64) (fit on the train fold);
            lengths; word frequencies (wordfreq Zipf, if installed); type-level distributional features from a frozen
            encoder (LaBSE, last-4-layer mean over the tokens of the string encoded ALONE): cos(target, part1),
            cos(target, part2), cos(part1, part2), PCA(16) of the target vector (fit on the train fold).
  gbm_ctx : gbm_lex + in-context features from the same frozen encoder (span-pooled [full|part1|part2] of the context,
            same space as the type vectors): cos(ctx_full, type_target/part1/part2), cos(ctx_part1, type_part1),
            cos(ctx_part2, type_part2), cos(ctx_full, ctx_part1), cos(ctx_full, ctx_part2), PCA(16) of ctx_full.
Learner: LightGBM (fixed hyper-parameters, no tuning on held-out folds); falls back LOUDLY to sklearn
HistGradientBoosting if lightgbm is missing (recorded in job.json `learner`).
The encoder features are extracted once on the GPU (`extract_encoder_features`) and cached OUTSIDE the result dir.
"""
from __future__ import annotations

import numpy as np

ARMS = ("gbm_lex", "gbm_ctx")
GBM_SEEDS = (42, 123, 2024, 7, 99)
LGB_PARAMS = dict(n_estimators=600, learning_rate=0.03, num_leaves=15, min_child_samples=20, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)


def _cos(a, b):
    na = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return (a * b).sum(1) / np.maximum(na, 1e-9)


def word_freqs(df):
    """Zipf frequency of target / part1 / part2 (0 when wordfreq is not installed)."""
    try:
        from wordfreq import zipf_frequency
    except Exception:  # noqa: BLE001
        return np.zeros((len(df), 3)), False
    cache = {}
    def zf(w, lang):
        k = (w, lang)
        if k not in cache:
            try:
                cache[k] = zipf_frequency(w, lang)
            except Exception:  # noqa: BLE001
                cache[k] = 0.0
        return cache[k]
    out = np.array([[zf(r.target, r.lang), zf(r.part1, r.lang), zf(r.part2, r.lang)] for r in df.itertuples()])
    return out, True


def extract_encoder_features(tok, df, model_id, device=None, backbone=None, batch=64):
    """Per row: type vectors of target/part1/part2 (strings encoded alone) and context span vectors [full|p1|p2]."""
    import torch
    from transformers import AutoModel
    from . import frozen
    from .encoder import encode_frame
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    m = backbone or AutoModel.from_pretrained(model_id)
    m = m.to(device).eval()
    if device == "cuda":
        m = m.half()
    strings = sorted(set(df["target"]) | set(df["part1"]) | set(df["part2"]))
    vec = {}
    with torch.no_grad():
        for s in range(0, len(strings), batch):
            chunk = strings[s:s + batch]
            enc = tok(chunk, padding=True, truncation=True, max_length=32, return_tensors="pt",
                      return_special_tokens_mask=True)
            sm = enc.pop("special_tokens_mask")
            enc = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask", "token_type_ids")}
            hs = m(**enc, output_hidden_states=True).hidden_states
            h = torch.stack(hs[-4:]).float().mean(0)
            w = (enc["attention_mask"].float() * (1 - sm.to(device).float()))
            w = torch.where(w.sum(1, keepdim=True) > 0, w, enc["attention_mask"].float())
            v = ((h * w.unsqueeze(-1)).sum(1) / w.sum(1, keepdim=True).clamp(min=1)).cpu().numpy()
            for k, x in zip(chunk, v):
                vec[k] = x
    ctx_enc = encode_frame(tok, df, "span", 128)
    ctx = frozen.extract(tok, df, ctx_enc, model_id, device=device, backbone=m)
    del m
    if device == "cuda":
        torch.cuda.empty_cache()
    H = ctx.shape[1] // 3
    return {"type_t": np.stack([vec[x] for x in df["target"]]), "type_p1": np.stack([vec[x] for x in df["part1"]]),
            "type_p2": np.stack([vec[x] for x in df["part2"]]), "ctx_full": ctx[:, :H], "ctx_p1": ctx[:, H:2 * H],
            "ctx_p2": ctx[:, 2 * H:]}


def fold_features(df, emb, tr, te, arm, seed, freqs=None):
    """Feature matrices for one train/test split (all unsupervised fits on the train rows only)."""
    from scipy.sparse import hstack
    from sklearn.decomposition import PCA, TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    mats_tr, mats_te = [], []
    sp_tr, sp_te = [], []
    for col in ("target", "part1", "part2"):
        v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), lowercase=True, sublinear_tf=True, min_df=1)
        sp_tr.append(v.fit_transform(df[col].iloc[tr])); sp_te.append(v.transform(df[col].iloc[te]))
    A, B = hstack(sp_tr).tocsr(), hstack(sp_te).tocsr()
    k = int(min(64, A.shape[1] - 1, len(tr) - 1))
    svd = TruncatedSVD(n_components=max(k, 1), random_state=seed).fit(A)
    mats_tr.append(svd.transform(A)); mats_te.append(svd.transform(B))
    lens = np.stack([df["target"].str.len(), df["part1"].str.len(), df["part2"].str.len(),
                     df["target"].str.count(" ") + 1], 1).astype(float)
    mats_tr.append(lens[tr]); mats_te.append(lens[te])
    if freqs is not None:
        mats_tr.append(freqs[tr]); mats_te.append(freqs[te])
    t, p1, p2 = emb["type_t"], emb["type_p1"], emb["type_p2"]
    typ = np.stack([_cos(t, p1), _cos(t, p2), _cos(p1, p2)], 1)
    mats_tr.append(typ[tr]); mats_te.append(typ[te])
    def pca(X):
        n = int(min(16, X.shape[1], len(tr) - 1))
        p = PCA(n_components=n, random_state=seed).fit(X[tr])
        return p.transform(X[tr]), p.transform(X[te])
    a, b = pca(t); mats_tr.append(a); mats_te.append(b)
    if arm == "gbm_ctx":
        cf, c1, c2 = emb["ctx_full"], emb["ctx_p1"], emb["ctx_p2"]
        cx = np.stack([_cos(cf, t), _cos(cf, p1), _cos(cf, p2), _cos(c1, p1), _cos(c2, p2), _cos(cf, c1), _cos(cf, c2)], 1)
        mats_tr.append(cx[tr]); mats_te.append(cx[te])
        a, b = pca(cf); mats_tr.append(a); mats_te.append(b)
    return np.hstack(mats_tr).astype(np.float32), np.hstack(mats_te).astype(np.float32)


def make_learner(seed, n_jobs=2):
    try:
        import lightgbm as lgb
        return lgb.LGBMRegressor(random_state=seed, n_jobs=n_jobs, **LGB_PARAMS), "lightgbm"
    except Exception:  # noqa: BLE001
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(max_iter=600, learning_rate=0.03, max_leaf_nodes=15, random_state=seed), \
            "FALLBACK_sklearn_hgb"


def cv_gbm(df, emb, arm, seed, folds, freqs=None, n_jobs=2):
    """df: one (lang, task) subset; folds: fold id per row.  Returns oof (n,2), per-fold infos, learner name."""
    ycols = ["y1", "y2"] if df["task"].iloc[0] == "nn" else ["y1"]
    oof = np.zeros((len(df), 2)); learner = None; infos = {}
    for f in sorted(set(folds)):
        tr, te = np.where(folds != f)[0], np.where(folds == f)[0]
        Xa, Xb = fold_features(df, emb, tr, te, arm, seed, freqs)
        for c, yc in enumerate(ycols):
            m, learner = make_learner(seed, n_jobs)
            m.fit(Xa, df[yc].to_numpy()[tr])
            oof[te, c] = m.predict(Xb)
        infos[str(int(f))] = {"n_features": int(Xa.shape[1])}
    return oof, infos, learner
