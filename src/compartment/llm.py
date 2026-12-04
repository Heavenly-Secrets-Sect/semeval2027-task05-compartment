"""QLoRA LLM rating head (C2 s5, PAPER_PLAN row 7): Qwen2.5-7B-Instruct, 4-bit nf4 (fp16 compute), LoRA r16 on all
linear layers (fp32 adapters + GradScaler), regression heads on the span-pooled LAST hidden layer
([full | part1 | part2] mean over the target-span tokens, like the encoder rows; no lm_head is ever built), multilingual
multi-task scope (one model, NN head 2 outputs + PV head 1 output).  Input = the context only (as the span encoder).
Causal model: a span token sees only its left context; the fallback for a missing span is the LAST token.
Ungated model: no HF token is needed (the token is unset before any model download).
"""
from __future__ import annotations

import gc
import time
from dataclasses import dataclass

import numpy as np

from .encoder import TASK_ID, _collate, seed_all, targets_matrix

LLM_IDS = {"qwen7b": "Qwen/Qwen2.5-7B-Instruct", "qwen05b": "Qwen/Qwen2.5-0.5B-Instruct",
           "llama8b": "meta-llama/Llama-3.1-8B-Instruct"}   # llama8b is GATED: bot-injected HF_TOKEN, pre-downloaded in setup
GATED = {"llama8b"}


@dataclass
class LLMCfg:
    epochs: int = 1            # 1 epoch: measured 7B nf4 + grad-ckpt speed on a T4 is 240-350 train tok/s (Task 2 C2);
                               # contexts are short (Qwen: mean 30-48 tokens), so the per-step nf4 dequant cost dominates
    lr: float = 1e-4
    lr_head: float = 1e-3
    micro_batch: int = 16      # short rows: one micro-batch of 16 per optimizer step (amortises the dequant cost)
    accum: int = 1             # effective batch 16
    max_len: int = 128
    warmup: float = 0.05
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    clip: float = 1.0
    eval_batch: int = 32
    four_bit: bool = True
    feat_norm: bool = False    # C3 fix: LayerNorm on the pooled span features before the heads (C2 heads underfit)
    pad_to: int = 0            # smoke only: pad every batch to this length


def fixed_cfg() -> "LLMCfg":
    """C3 arms qlora_*_ln: C2 underfit fix (cycles.md C2 issue b): LayerNorm features, zero-init heads, lr_head 1e-4,
    2 epochs.  Everything else as C2."""
    return LLMCfg(epochs=2, lr_head=1e-4, feat_norm=True)


TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def length_batches(idx, lengths, bs, rng, chunk=50):
    """Shuffle, then sort by length inside chunks of `chunk` batches (less padding), then shuffle the batches."""
    idx = rng.permutation(idx)
    out = []
    for s in range(0, len(idx), bs * chunk):
        c = idx[s:s + bs * chunk]
        c = c[np.argsort([lengths[i] for i in c], kind="stable")]
        out += [c[j:j + bs] for j in range(0, len(c), bs)]
    return [out[i] for i in rng.permutation(len(out))]


def load_lora_model(model_id: str, cfg: LLMCfg, device="cuda", backbone=None):
    import torch
    from torch import nn
    if backbone is None:
        from transformers import AutoModel
        kw = {"dtype": torch.float16}
        if cfg.four_bit:
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                           bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
            kw["device_map"] = {"": torch.cuda.current_device()}
        try:
            backbone = AutoModel.from_pretrained(model_id, **kw)
        except TypeError:
            kw["torch_dtype"] = kw.pop("dtype")
            backbone = AutoModel.from_pretrained(model_id, **kw)
    for p in backbone.parameters():
        p.requires_grad_(False)
    backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(backbone, "enable_input_require_grads"):
        backbone.enable_input_require_grads()
    from peft import LoraConfig, get_peft_model
    lcfg = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
                      target_modules=[m for m in TARGET_MODULES if any(n.endswith(m) for n, _ in backbone.named_modules())]
                      or "all-linear", task_type="FEATURE_EXTRACTION")
    pm = get_peft_model(backbone, lcfg)
    for p in pm.parameters():
        if p.requires_grad:
            p.data = p.data.float()  # fp32 adapters: GradScaler refuses fp16 grads (the C1 mdeberta bug)
    H = backbone.config.hidden_size

    class LLMReg(nn.Module):
        def __init__(self):
            super().__init__()
            self.lm = pm
            self.drop = nn.Dropout(0.1)
            self.norm = nn.LayerNorm(3 * H) if cfg.feat_norm else nn.Identity()
            self.head_nn = nn.Linear(3 * H, 2)
            self.head_pv = nn.Linear(3 * H, 1)
            if cfg.feat_norm:  # z-scored targets: start every head at the train mean (bias 0), small weights
                for hd in (self.head_nn, self.head_pv):
                    nn.init.normal_(hd.weight, std=0.02 / np.sqrt(3)); nn.init.zeros_(hd.bias)

        def forward(self, input_ids, attention_mask, masks, task):
            h = self.lm(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state.float()
            outs = []
            for j in range(3):
                w = masks[:, j].float()
                outs.append((h * w.unsqueeze(-1)).sum(1) / w.sum(1, keepdim=True).clamp(min=1.0))
            f = self.drop(self.norm(torch.cat(outs, -1)))
            a = self.head_nn(f)
            b = torch.cat([self.head_pv(f), torch.zeros_like(a[:, :1])], -1)
            return torch.where((task == 0).unsqueeze(-1), a, b)

    m = LLMReg()
    m.head_nn.to(device); m.head_pv.to(device); m.norm.to(device)
    return m


def fit_predict_llm(tok, df, enc, tr_idx, te_idx, model_id, cfg: LLMCfg, seed: int, log=print, device="cuda",
                    backbone=None, max_steps=None):
    """Same contract as encoder.fit_predict: (pred (len(te),2) rating units, info)."""
    import torch
    seed_all(seed)
    use_amp = device == "cuda"
    y, ym = targets_matrix(df)
    task_ids = df["task"].map(TASK_ID).to_numpy()
    mu, sd = {}, {}
    for t in (0, 1):
        for c in (0, 1):
            sel = tr_idx[(task_ids[tr_idx] == t) & (ym[tr_idx, c] > 0)]
            mu[t, c] = float(y[sel, c].mean()) if len(sel) else 0.0
            sd[t, c] = float(y[sel, c].std()) if len(sel) > 1 and y[sel, c].std() > 0 else 1.0
    mu_row = np.array([[mu[t, 0], mu[t, 1]] for t in task_ids]); sd_row = np.array([[sd[t, 0], sd[t, 1]] for t in task_ids])
    yz = (y - mu_row) / sd_row
    t_load = time.time()
    seed_all(seed)
    model = load_lora_model(model_id, cfg, device, backbone=backbone)
    if backbone is not None:
        model.to(device)
    load_s = time.time() - t_load
    is_head = lambda n: n.startswith(("head", "norm"))  # noqa: E731
    lora = [p for n, p in model.named_parameters() if p.requires_grad and not is_head(n)]
    heads = [p for n, p in model.named_parameters() if p.requires_grad and is_head(n)]
    bad = [n for n, p in model.named_parameters() if p.requires_grad and p.dtype != torch.float32]
    assert not bad, f"non-fp32 trainable params: {bad[:3]}"
    opt = torch.optim.AdamW([{"params": lora, "lr": cfg.lr}, {"params": heads, "lr": cfg.lr_head}], weight_decay=0.0)
    lengths = [len(x) for x in enc["input_ids"]]
    rng = np.random.RandomState(seed)
    n_micro = int(np.ceil(len(tr_idx) / cfg.micro_batch))
    total = max(1, (n_micro // cfg.accum) * cfg.epochs); wu = max(1, int(cfg.warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / wu, max(0.0, (total - s) / max(1, total - wu))))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    t0 = time.time(); ntok = 0; step = 0; micro = 0; final_loss = float("nan")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for ep in range(cfg.epochs):
        model.train(); tot, nb = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for bi in length_batches(np.asarray(tr_idx), lengths, cfg.micro_batch, rng):
            if max_steps is not None and step >= max_steps:
                break
            b = _collate(enc, bi, pad, yz, ym, task_ids, cfg.pad_to)
            b = {k: v.to(device) for k, v in b.items()}
            ntok += int(b["attention_mask"].sum())
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                out = model(b["input_ids"], b["attention_mask"], b["masks"], b["task"])
            loss = (((out.float() - b["y"]) ** 2) * b["ymask"]).sum() / b["ymask"].sum().clamp(min=1.0)
            if not np.isfinite(float(loss)):
                raise FloatingPointError(f"non-finite training loss at step {step}")
            scaler.scale(loss / cfg.accum).backward()
            micro += 1; tot += float(loss.detach()); nb += 1
            if micro % cfg.accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg.clip)
                scaler.step(opt); scaler.update(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
                if step % 100 == 0:
                    log(f"  [llm] step {step}/{total} loss {tot / nb:.4f} {ntok / (time.time() - t0):.0f} tok/s")
        if nb:
            final_loss = tot / nb
        log(f"  [llm] epoch {ep + 1}/{cfg.epochs} train_loss {tot / max(nb, 1):.4f} t={time.time() - t0:.0f}s")
    train_s = time.time() - t0
    model.eval(); preds = np.zeros((len(te_idx), 2))
    order = np.argsort([lengths[i] for i in te_idx])
    with torch.no_grad():
        for s in range(0, len(order), cfg.eval_batch):
            ii = np.asarray(te_idx)[order[s:s + cfg.eval_batch]]
            b = _collate(enc, ii, pad, None, None, task_ids)
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                out = model(b["input_ids"], b["attention_mask"], b["masks"], b["task"])
            preds[order[s:s + cfg.eval_batch]] = out.float().cpu().numpy()
    preds = preds * sd_row[te_idx] + mu_row[te_idx]
    if not np.isfinite(preds).all():
        raise FloatingPointError("non-finite predictions")
    info = {"final_loss": float(final_loss), "train_s": train_s, "load_s": load_s, "tok_per_s": ntok / max(train_s, 1e-6), "opt_steps": step,
            "peak_gb": (torch.cuda.max_memory_allocated() / 1e9) if device == "cuda" else 0.0,
            "pred_sd": float(preds[:, 0].std()), "collapsed": bool(preds[:, 0].std() < 0.02)}
    del model, opt
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return preds, info
