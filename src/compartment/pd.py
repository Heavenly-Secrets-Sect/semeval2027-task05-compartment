"""Prior + deviation (PD) head on a span-pooled fine-tuned encoder (C2, PAPER_PLAN row 8 / Table 2).

  f_i  = span features of context i ([full | part1 | part2] mean-pooled last layer, as in encoder.py)
  pd_pooled : g_t = mean of f_i over the contexts of target t;  prior_t = P(g_t);  dev_i = D([f_i, f_i - g_t])
  pd_nopool : prior_i = P(f_i);  dev_i = D([f_i, 0])          (same heads, same batches, no set aggregation)
  prediction = prior + dev  (lambda = 1 as trained; lambda 0 / 0.5 and the prior oracle are post-hoc, compare.py)
  loss = MSE(prior, target mean gold) + MSE(dev, gold - target mean gold), z-scored per (task, output) on train.

TRANSDUCTIVE: pd_pooled pools over ALL test contexts of an (unseen) test target at prediction time, i.e. it uses
the unlabelled test inputs of other contexts.  Whether the task rules allow this is NOT verified (STATUS.md).
Training batches hold whole targets (at most CAP contexts each, resampled per epoch), so g_t is a set pool there too.
"""
from __future__ import annotations

import time

import numpy as np

from .encoder import (MODEL_IDS, TASK_ID, TrainCfg, _collate, assert_fp32_trainable, build_model, seed_all,
                      targets_matrix)

MODES = ("pd_pooled", "pd_nopool")
CAP = 12  # max contexts of one target in one training batch (the data has at most 10)


def target_batches(groups_of_rows: list[np.ndarray], batch_rows: int, rng, cap: int = CAP):
    """Pack whole targets (shuffled; each capped at `cap` random contexts) into batches of about batch_rows rows."""
    order = rng.permutation(len(groups_of_rows))
    out, cur = [], []
    for gi in order:
        rows = groups_of_rows[gi]
        if len(rows) > cap:
            rows = rng.choice(rows, cap, replace=False)
        if cur and sum(len(r) for r in cur) + len(rows) > batch_rows:
            out.append(cur); cur = []
        cur.append(np.asarray(rows))
    if cur:
        out.append(cur)
    return out


def build_pd(name_or_path, cfg: TrainCfg, mode: str, backbone=None):
    import torch
    from torch import nn
    base = build_model(name_or_path, "span", cfg, backbone=backbone)
    H3 = base.head_nn.in_features

    def mlp(i, o):
        return nn.Sequential(nn.Linear(i, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, o))

    class PD(nn.Module):
        def __init__(self):
            super().__init__()
            self.base = base
            self.mode = mode
            self.prior_nn, self.prior_pv = mlp(H3, 2), mlp(H3, 1)
            self.dev_nn, self.dev_pv = mlp(2 * H3, 2), mlp(2 * H3, 1)

        def feats(self, input_ids, attention_mask, masks):
            return self.base.drop(self.base.features(input_ids, attention_mask, masks).float())

        def heads(self, f, g, task):
            """f (B,3H) row features; g (B,3H) the pooled target vector of each row (pd_pooled) or None."""
            if self.mode == "pd_pooled":
                p_in, d_in = g, torch.cat([f, f - g], -1)
            else:
                p_in, d_in = f, torch.cat([f, torch.zeros_like(f)], -1)
            pn, dn = self.prior_nn(p_in), self.dev_nn(d_in)
            pp = torch.cat([self.prior_pv(p_in), torch.zeros_like(pn[:, :1])], -1)
            dp = torch.cat([self.dev_pv(d_in), torch.zeros_like(dn[:, :1])], -1)
            is_nn = (task == 0).unsqueeze(-1)
            return torch.where(is_nn, pn, pp), torch.where(is_nn, dn, dp)

    return PD()


def _group_mean(f, gid):
    """Mean of f rows per group id (gid: LongTensor of compact ids), broadcast back to rows."""
    import torch
    n = int(gid.max()) + 1
    s = torch.zeros(n, f.shape[1], device=f.device, dtype=f.dtype).index_add_(0, gid, f)
    c = torch.zeros(n, device=f.device, dtype=f.dtype).index_add_(0, gid, torch.ones_like(gid, dtype=f.dtype))
    return (s / c.clamp(min=1).unsqueeze(-1))[gid]


def fit_predict_pd(tok, df, enc, tr_idx, te_idx, model_name, mode, cfg: TrainCfg, seed: int, log=print,
                   backbone=None, device=None, max_steps=None):
    """Returns (pred (len(te),2), info, prior (len(te),2), dev (len(te),2)), all in rating units (dev: deviation)."""
    import torch
    assert mode in MODES, mode
    seed_all(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg.fp16 and device == "cuda"
    y, ym = targets_matrix(df)
    task_ids = df["task"].map(TASK_ID).to_numpy()
    tgt = (df["lang"] + "|" + df["task"] + "|" + df["target"]).to_numpy()
    mu, sd = {}, {}
    for t in (0, 1):
        for c in (0, 1):
            sel = tr_idx[(task_ids[tr_idx] == t) & (ym[tr_idx, c] > 0)]
            mu[t, c] = float(y[sel, c].mean()) if len(sel) else 0.0
            sd[t, c] = float(y[sel, c].std()) if len(sel) > 1 and y[sel, c].std() > 0 else 1.0
    mu_row = np.array([[mu[t, 0], mu[t, 1]] for t in task_ids]); sd_row = np.array([[sd[t, 0], sd[t, 1]] for t in task_ids])
    yz = (y - mu_row) / sd_row
    # target-mean gold (z units) over ALL training contexts of each training target (labels: train rows only)
    ybar = np.zeros_like(yz)
    tr_groups = {}
    for i in tr_idx:
        tr_groups.setdefault(tgt[i], []).append(i)
    for rows in tr_groups.values():
        ybar[rows] = yz[rows].mean(0)
    groups = [np.asarray(v) for v in tr_groups.values()]

    seed_all(seed)
    model = build_pd(MODEL_IDS.get(model_name, model_name), cfg, mode, backbone=backbone).to(device)
    assert_fp32_trainable(model)
    head_p = [p for n, p in model.named_parameters() if not n.startswith("base.enc") and p.requires_grad]
    body = [p for n, p in model.named_parameters() if n.startswith("base.enc") and p.requires_grad]
    opt = torch.optim.AdamW([{"params": body, "lr": cfg.lr}, {"params": head_p, "lr": cfg.lr_head}], weight_decay=cfg.wd)
    rng = np.random.RandomState(seed)
    n_batches = len(target_batches(groups, cfg.batch, np.random.RandomState(seed)))
    total = n_batches * cfg.epochs; wu = max(1, int(cfg.warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / wu, max(0.0, (total - s) / max(1, total - wu))))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    pad = tok.pad_token_id
    t0 = time.time(); step = 0; final_loss = float("nan")
    for ep in range(cfg.epochs):
        model.train(); tot, nb = 0.0, 0
        for bt in target_batches(groups, cfg.batch, rng):
            if max_steps is not None and step >= max_steps:
                break
            step += 1
            idx = np.concatenate(bt)
            gid = torch.tensor(np.concatenate([[k] * len(r) for k, r in enumerate(bt)]), device=device)
            b = _collate(enc, idx, pad, yz, ym, task_ids, cfg.pad_to)
            b = {k: v.to(device) for k, v in b.items()}
            yb = torch.tensor(ybar[idx], dtype=torch.float32, device=device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                f = model.feats(b["input_ids"], b["attention_mask"], b["masks"])
            f = f.float()
            g = _group_mean(f, gid) if mode == "pd_pooled" else None
            prior, dev = model.heads(f, g, b["task"])
            m = b["ymask"]
            l_prior = (((prior - yb) ** 2) * m).sum() / m.sum().clamp(min=1.0)
            l_dev = (((dev - (b["y"] - yb)) ** 2) * m).sum() / m.sum().clamp(min=1.0)
            loss = l_prior + l_dev
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            scaler.step(opt); scaler.update(); sched.step()
            if not np.isfinite(float(loss)):
                raise FloatingPointError(f"non-finite training loss at step {step}")
            tot += float(loss); nb += 1
        if nb:
            final_loss = tot / nb
        log(f"  [{mode}] epoch {ep + 1}/{cfg.epochs} train_loss {tot / max(nb, 1):.4f} t={time.time() - t0:.0f}s")
    # prediction: features for all test rows, then (pd_pooled) pool over ALL test contexts of each target
    model.eval()
    F = None
    order = np.argsort([len(enc["input_ids"][i]) for i in te_idx])
    with torch.no_grad():
        for s in range(0, len(order), 64):
            ii = te_idx[order[s:s + 64]]
            b = _collate(enc, ii, pad, None, None, task_ids)
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                f = model.feats(b["input_ids"], b["attention_mask"], b["masks"]).float()
            if F is None:
                F = torch.zeros(len(te_idx), f.shape[1], device=device)
            F[torch.as_tensor(order[s:s + 64], device=device)] = f
        _, gid_np = np.unique(tgt[te_idx], return_inverse=True)
        gid = torch.as_tensor(gid_np, device=device)
        g = _group_mean(F, gid) if mode == "pd_pooled" else None
        tt = torch.as_tensor(task_ids[te_idx], device=device)
        prior, dev = model.heads(F, g, tt)
    prior = prior.float().cpu().numpy() * sd_row[te_idx] + mu_row[te_idx]
    dev = dev.float().cpu().numpy() * sd_row[te_idx]
    pred = prior + dev
    if not np.isfinite(pred).all():
        raise FloatingPointError("non-finite predictions")
    info = {"train_s": time.time() - t0, "pred_sd": float(pred[:, 0].std()), "collapsed": bool(pred[:, 0].std() < 0.02),
            "dev_sd": float(dev[:, 0].std()), "final_loss": float(final_loss), "steps": step, "mode": mode, "transductive": mode == "pd_pooled"}
    del model, opt
    if device == "cuda":
        torch.cuda.empty_cache()
    return pred, info, prior, dev
