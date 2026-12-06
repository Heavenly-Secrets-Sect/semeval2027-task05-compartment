"""Encoder regressor with span pooling (or CLS) for ComPartMENT.  torch/transformers imported lazily
so the pure-python parts of the package (and their tests) never need them.

Variants
  span: input = context only; features = mean-pooled hidden states over the target span tokens
        [full | part1 | part2] (NN: modifier / head; PV: base / particle); falls back to part->full
        and full->CLS when the span is not found or is truncated.
  cls : input = "<target> </s></s> <context>" as a sentence pair; features = [CLS] only.  This is our
        reading of the "mention-free [CLS] variant" (the model gets no pooled mention; the target is only
        given as text).  A context-only CLS model could not know which target to rate.
Heads: per task (nn: 2 outputs modifier+head, pv: 1 output); a multilingual model shares the encoder.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .spans import find_spans, mask_char_spans

MODEL_IDS = {
    "xlmr-base": "FacebookAI/xlm-roberta-base",    # full org/name ids (hardening brief: legacy ids 404 on new hubs)
    "xlmr-large": "FacebookAI/xlm-roberta-large",
    "mdeberta": "microsoft/mdeberta-v3-base",
    "e5-large": "intfloat/multilingual-e5-large",       # frozen rows (C2), fine-tuned span row (c4 s5); no "query:" prefix
    "labse": "sentence-transformers/LaBSE",             # frozen rows + classical features (C2), fine-tuned span row (c4 s5)
}
TASK_ID = {"nn": 0, "pv": 1}
N_CD = 9  # compdist features (see Reg.cd_features)
MODEL_KEYS = ("input_ids", "attention_mask", "masks", "task", "type_ids", "type_att", "type_mask")


def model_inputs(b: dict) -> dict:
    return {k: b[k] for k in MODEL_KEYS if k in b}


@dataclass
class TrainCfg:
    epochs: int = 4
    lr: float = 2e-5
    lr_head: float = 5e-4
    batch: int = 16
    max_len: int = 128
    warmup: float = 0.1
    wd: float = 0.01
    fp16: bool = True
    grad_ckpt: bool = False
    freeze_word_emb: bool = True
    clip: float = 1.0
    pad_to: int = 0          # smoke/r0 only: pad every batch to this length (memory probe at the real max length)


LARGE = ("xlmr-large", "e5-large")   # c4: fine-tuned e5-large (XLM-R-large architecture) uses the xlmr-large recipe


def default_cfg(model: str) -> TrainCfg:
    if model in LARGE:
        return TrainCfg(epochs=3, lr=1e-5, grad_ckpt=True)
    return TrainCfg()


def load_backbone_fp32(name_or_path: str):
    """C1 bug: under transformers 5 the backbone came up in the checkpoint dtype (fp16 for mdeberta), so GradScaler
    raised 'Attempting to unscale FP16 gradients'.  Fine-tuned weights are ALWAYS fp32; fp16 only via autocast."""
    import torch
    from transformers import AutoModel
    try:
        m = AutoModel.from_pretrained(name_or_path, dtype=torch.float32)
    except TypeError:  # older transformers: torch_dtype
        m = AutoModel.from_pretrained(name_or_path, torch_dtype=torch.float32)
    return m.float()


def assert_fp32_trainable(model) -> None:
    import torch
    bad = [n for n, p in model.named_parameters() if p.requires_grad and p.dtype != torch.float32]
    if bad:
        raise RuntimeError(f"trainable parameters not fp32 (GradScaler would fail): {bad[:3]} ... ({len(bad)})")


def seed_all(seed: int) -> None:
    """Seed python, numpy and torch (CPU + all GPUs).  No deterministic-algorithm flags (about 4x slower, Task 10)."""
    import random
    import torch
    random.seed(seed); np.random.seed(seed % (2 ** 32)); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------- encoding (needs only a fast tokenizer)
def encode_frame(tok, df, variant: str, max_len: int = 128, fallback: str = "first", with_types: bool = False):
    """Return dict of lists: input_ids, attention_mask, masks (n,3,L as list of 3 lists), n_fallback.
    fallback: token used when the span is missing/truncated: "first" ([CLS], encoders) or "last" (causal LLMs)."""
    ids, att, masks, nfb = [], [], [], 0
    for r in df.itertuples():
        if variant == "cls":
            enc = tok(r.target, r.text, truncation="only_second", max_length=max_len, return_offsets_mapping=True)
            L = len(enc["input_ids"])
            m = [[0.0] * L, [0.0] * L, [0.0] * L]
        else:
            enc = tok(r.text, truncation=True, max_length=max_len, return_offsets_mapping=True)
            L = len(enc["input_ids"])
            sp = find_spans(r.target, r.part1, r.part2, r.text, r.task, r.lang)
            off = enc["offset_mapping"]
            m = [[0.0] * L, [0.0] * L, [0.0] * L]
            if sp:
                for j, key in enumerate(("full", "part1", "part2")):
                    m[j] = [float(x) for x in mask_char_spans(off, sp.get(key, []))]
            if sum(m[0]) == 0:  # span missing or truncated: CLS (or last-token) fallback
                m[0][0 if fallback == "first" else L - 1] = 1.0
                nfb += 1
            for j in (1, 2):
                if sum(m[j]) == 0:
                    m[j] = list(m[0])
        ids.append(enc["input_ids"]); att.append(enc["attention_mask"]); masks.append(m)
    out = {"input_ids": ids, "attention_mask": att, "masks": masks, "n_fallback": nfb}
    if with_types:
        out["types"] = type_encodings(tok, df)
    return out


def type_encodings(tok, df, max_len: int = 16):
    """C3 compdist: per row, the out-of-context encodings of [target, part1, part2] as (ids, content mask) pairs;
    content mask = 1 on non-special tokens (mean pooling skips CLS/SEP).  Non-transductive (strings only)."""
    cache, out = {}, []
    for r in df.itertuples():
        row = []
        for s in (r.target, r.part1, r.part2):
            s = str(s)
            if s not in cache:
                e = tok(s, truncation=True, max_length=max_len, return_special_tokens_mask=True)
                cm = [0.0 if x else 1.0 for x in e["special_tokens_mask"]]
                if sum(cm) == 0:
                    cm = [1.0] * len(cm)
                cache[s] = (list(e["input_ids"]), cm)
            row.append(cache[s])
        out.append(row)
    return out


def _collate(enc, idx, pad_id, y, ymask, task_ids, pad_to: int = 0):
    import torch
    L = max(max(len(enc["input_ids"][i]) for i in idx), int(pad_to or 0))
    B = len(idx)
    ii = torch.full((B, L), pad_id, dtype=torch.long)
    aa = torch.zeros((B, L), dtype=torch.long)
    mm = torch.zeros((B, 3, L))
    for b, i in enumerate(idx):
        n = len(enc["input_ids"][i])
        ii[b, :n] = torch.tensor(enc["input_ids"][i]); aa[b, :n] = 1
        mm[b, :, :n] = torch.tensor(enc["masks"][i])
    out = {"input_ids": ii, "attention_mask": aa, "masks": mm, "task": torch.tensor([task_ids[i] for i in idx])}
    if "types" in enc:  # (B*3, Lt): rows b*3 + {0: target, 1: part1, 2: part2}
        seqs = [enc["types"][i][j] for i in idx for j in range(3)]
        Lt = max(len(q[0]) for q in seqs)
        ti = torch.full((len(seqs), Lt), pad_id, dtype=torch.long); ta = torch.zeros((len(seqs), Lt), dtype=torch.long)
        tm = torch.zeros((len(seqs), Lt))
        for k, (q, cm) in enumerate(seqs):
            ti[k, :len(q)] = torch.tensor(q); ta[k, :len(q)] = 1; tm[k, :len(q)] = torch.tensor(cm)
        out.update(type_ids=ti, type_att=ta, type_mask=tm)
    if y is not None:
        out["y"] = torch.tensor(y[idx], dtype=torch.float32)
        out["ymask"] = torch.tensor(ymask[idx], dtype=torch.float32)
    return out


def build_model(name_or_path: str, variant: str, cfg: TrainCfg, backbone=None):
    import torch
    from torch import nn

    class Reg(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = backbone.float() if backbone is not None else load_backbone_fp32(name_or_path)
            H = self.enc.config.hidden_size
            self.k = 1 if variant == "cls" else 3
            self.drop = nn.Dropout(0.1)
            self.head_nn = nn.Linear(self.k * H, 2)
            self.head_pv = nn.Linear(self.k * H, 1)
            self.compdist = variant == "compdist"
            if self.compdist:  # C3: 9 compositional-distance cosines -> BatchNorm -> small MLP, added to the linear heads
                self.cd_norm = nn.BatchNorm1d(N_CD)
                self.head_cd_nn = nn.Sequential(nn.Linear(N_CD, 32), nn.GELU(), nn.Linear(32, 2))
                self.head_cd_pv = nn.Sequential(nn.Linear(N_CD, 32), nn.GELU(), nn.Linear(32, 1))

        def features(self, input_ids, attention_mask, masks):
            h = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            if self.k == 1:
                return h[:, 0]
            h = h.float() if h.dtype != torch.float32 else h
            outs = []
            for j in range(3):
                w = masks[:, j].to(h.dtype)
                outs.append((h * w.unsqueeze(-1)).sum(1) / w.sum(1, keepdim=True).clamp(min=1.0))
            return torch.cat(outs, -1)

        def type_vectors(self, type_ids, type_att, type_mask):
            h = self.enc(input_ids=type_ids, attention_mask=type_att).last_hidden_state.float()
            w = type_mask.float()
            v = (h * w.unsqueeze(-1)).sum(1) / w.sum(1, keepdim=True).clamp(min=1.0)
            return v.view(-1, 3, v.shape[-1])     # (B, 3, H): target, part1, part2 out of context

        def cd_features(self, f, tv):
            H = tv.shape[-1]
            c = [f[:, :H], f[:, H:2 * H], f[:, 2 * H:]]            # in-context full, part1, part2
            t = [tv[:, 0], tv[:, 1], tv[:, 2]]                      # out-of-context target, part1, part2
            cos = torch.nn.functional.cosine_similarity
            return torch.stack([cos(c[0], c[1], dim=-1), cos(c[0], c[2], dim=-1), cos(c[1], c[2], dim=-1),
                                cos(t[0], t[1], dim=-1), cos(t[0], t[2], dim=-1), cos(t[1], t[2], dim=-1),
                                cos(c[0], t[0], dim=-1), cos(c[1], t[1], dim=-1), cos(c[2], t[2], dim=-1)], -1)

        def forward(self, input_ids, attention_mask, masks, task, type_ids=None, type_att=None, type_mask=None):
            f0 = self.features(input_ids, attention_mask, masks).float()
            f = self.drop(f0)
            a = self.head_nn(f)
            pv = self.head_pv(f)
            if self.compdist:
                assert type_ids is not None, "compdist needs type_ids (encode_frame(..., with_types=True))"
                x = self.cd_features(f0, self.type_vectors(type_ids, type_att, type_mask)).float()
                if self.training and x.shape[0] < 2:  # BatchNorm cannot train on one row: use running stats
                    bn = self.cd_norm
                    cd = torch.nn.functional.batch_norm(x, bn.running_mean, bn.running_var, bn.weight, bn.bias, False)
                else:
                    cd = self.cd_norm(x)
                a = a + self.head_cd_nn(cd); pv = pv + self.head_cd_pv(cd)
            b = torch.cat([pv, torch.zeros_like(a[:, :1])], -1)
            return torch.where((task == 0).unsqueeze(-1), a, b)

    m = Reg()
    if cfg.freeze_word_emb:
        for n, p in m.enc.named_parameters():
            if "word_embeddings" in n:
                p.requires_grad = False
    if cfg.grad_ckpt:
        m.enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return m


def targets_matrix(df):
    """y (n,2) and mask (n,2); PV rows only have column 0."""
    y = np.zeros((len(df), 2)); ym = np.zeros((len(df), 2))
    y[:, 0] = df["y1"].to_numpy(); ym[:, 0] = 1
    nn = (df["task"] == "nn").to_numpy()
    y[nn, 1] = df.loc[nn, "y2"].to_numpy(); ym[nn, 1] = 1
    return y, ym


def fit_predict(tok, df, enc, tr_idx, te_idx, model_name, variant, cfg: TrainCfg, seed: int, log=print, backbone=None,
                device=None, loss_cols=(1, 1), max_steps=None):
    """Train on rows tr_idx, predict rows te_idx.  Returns (pred (len(te),2) in rating units, info dict).
    loss_cols: which outputs get a loss ((1,0) = NN modifier only, (0,1) = NN head only; PV always uses column 0
    as its only output, so a head-only model must be run on NN rows only).  max_steps: smoke gate only."""
    import torch
    from torch import nn
    seed_all(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg.fp16 and device == "cuda"
    y, ym = targets_matrix(df)
    ym = ym * np.asarray(loss_cols, float)[None, :]
    task_ids = df["task"].map(TASK_ID).to_numpy()
    # z-score per (task, column) with TRAIN stats only
    mu, sd = {}, {}
    for t in (0, 1):
        for c in (0, 1):
            sel = tr_idx[(task_ids[tr_idx] == t) & (ym[tr_idx, c] > 0)]
            mu[t, c] = float(y[sel, c].mean()) if len(sel) else 0.0
            sd[t, c] = float(y[sel, c].std()) if len(sel) > 1 and y[sel, c].std() > 0 else 1.0
    mu_row = np.array([[mu[t, 0], mu[t, 1]] for t in task_ids]); sd_row = np.array([[sd[t, 0], sd[t, 1]] for t in task_ids])
    yz = (y - mu_row) / sd_row

    seed_all(seed)  # heads are initialised right after the backbone load: seed them explicitly
    model = build_model(MODEL_IDS.get(model_name, model_name), variant, cfg, backbone=backbone).to(device)
    assert_fp32_trainable(model)
    heads = [p for n, p in model.named_parameters() if n.startswith("head") and p.requires_grad]
    body = [p for n, p in model.named_parameters() if not n.startswith("head") and p.requires_grad]
    opt = torch.optim.AdamW([{"params": body, "lr": cfg.lr}, {"params": heads, "lr": cfg.lr_head}], weight_decay=cfg.wd)
    steps_per_epoch = int(np.ceil(len(tr_idx) / cfg.batch)); total = steps_per_epoch * cfg.epochs
    wu = max(1, int(cfg.warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / wu, max(0.0, (total - s) / max(1, total - wu))))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    pad = tok.pad_token_id
    rng = np.random.RandomState(seed)
    t0 = time.time(); step = 0; final_loss = float("nan")
    for ep in range(cfg.epochs):
        model.train(); perm = rng.permutation(tr_idx); tot, nb = 0.0, 0
        for s in range(0, len(perm), cfg.batch):
            if max_steps is not None and step >= max_steps:
                break
            step += 1
            b = _collate(enc, perm[s:s + cfg.batch], pad, yz, ym, task_ids, cfg.pad_to)
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                out = model(**model_inputs(b))
            loss = (((out.float() - b["y"]) ** 2) * b["ymask"]).sum() / b["ymask"].sum().clamp(min=1.0)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            scaler.step(opt); scaler.update(); sched.step()
            if not np.isfinite(float(loss)):
                raise FloatingPointError(f"non-finite training loss at step {step}")
            tot += float(loss); nb += 1
        if nb:
            final_loss = tot / nb
        log(f"  epoch {ep + 1}/{cfg.epochs} train_loss {tot / max(nb, 1):.4f} t={time.time() - t0:.0f}s")
    model.eval(); preds = np.zeros((len(te_idx), 2))
    order = np.argsort([len(enc["input_ids"][i]) for i in te_idx])
    with torch.no_grad():
        for s in range(0, len(order), 64):
            ii = te_idx[order[s:s + 64]]
            b = _collate(enc, ii, pad, None, None, task_ids)
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                out = model(**model_inputs(b))
            preds[order[s:s + 64]] = out.float().cpu().numpy()
    preds = preds * sd_row[te_idx] + mu_row[te_idx]
    if not np.isfinite(preds).all():
        raise FloatingPointError("non-finite predictions")
    info = {"train_s": time.time() - t0, "pred_sd": float(preds[:, 0].std()), "collapsed": bool(preds[:, 0].std() < 0.02),
            "final_loss": float(final_loss), "steps": step}
    del model, opt
    if device == "cuda":
        torch.cuda.empty_cache()
    return preds, info
