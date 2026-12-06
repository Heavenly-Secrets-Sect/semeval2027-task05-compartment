"""Frozen decoder LLM + ridge (c4 s6, PAPER_PLAN row 7 cheap LLM point for Fig. 2): Qwen2.5-7B-Instruct and
Llama-3.1-8B-Instruct (gated, prefetched with the bot token), 4-bit nf4 (fp16 compute), NO training.  Features = the
mean of the last 4 hidden states, span-pooled over [full | part1 | part2] (like the frozen encoder rows, frozen.py);
causal model, so a missing span falls back to the LAST token.  One encoding pass per model over all four sets, then
ridge per set with the frozen rows' grouped CV (3 fold seeds), alpha grid extended for the 3x3584 / 3x4096-dim features.
torch/transformers are imported lazily (pure-python tests use a tiny BERT through the same functions).
"""
from __future__ import annotations

import numpy as np

ALPHAS = (10.0, 100.0, 1000.0, 1e4, 1e5, 1e6)
LAYERS = 4
BATCH = 32


def load_4bit(model_id: str):
    import torch
    from transformers import AutoModel, BitsAndBytesConfig
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                           bnb_4bit_use_double_quant=True)
    kw = {"dtype": torch.float16, "quantization_config": q, "device_map": {"": torch.cuda.current_device()}}
    try:
        m = AutoModel.from_pretrained(model_id, **kw)
    except TypeError:
        kw["torch_dtype"] = kw.pop("dtype")
        m = AutoModel.from_pretrained(model_id, **kw)
    return m.eval()


def extract(model, tok, enc, batch: int = BATCH, pad_to: int = 0, layers: int = LAYERS, device=None):
    """-> (n, 3H) float32 features.  Raises on non-finite features (fp16 overflow would show up here, in the smoke)."""
    import torch
    from .encoder import _collate
    if device is None:
        device = next(model.parameters()).device
    n = len(enc["input_ids"]); feats = None
    order = np.argsort([len(x) for x in enc["input_ids"]])[::-1]   # longest first: the first batch is the memory peak
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    with torch.no_grad():
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            b = _collate(enc, idx, pad, None, None, [0] * n, pad_to)
            hs = model(input_ids=b["input_ids"].to(device), attention_mask=b["attention_mask"].to(device),
                       output_hidden_states=True).hidden_states
            h = torch.stack([x.float() for x in hs[-layers:]]).mean(0)
            m = b["masks"].to(h.device)
            outs = [(h * m[:, j].unsqueeze(-1)).sum(1) / m[:, j].sum(1, keepdim=True).clamp(min=1.0) for j in range(3)]
            f = torch.cat(outs, -1).cpu().numpy()
            if feats is None:
                feats = np.zeros((n, f.shape[1]), dtype=np.float32)
            feats[idx] = f
    if not np.isfinite(feats).all():
        raise FloatingPointError(f"non-finite LLM features ({int((~np.isfinite(feats)).sum())} values)")
    return feats


def check_preds(oof: np.ndarray, min_sd: float = 0.02) -> None:
    """Prediction sanity (hardening rule 5); the self-smoke (6 targets per set) checks finiteness only (min_sd 0)."""
    if not np.isfinite(oof).all():
        raise FloatingPointError("non-finite ridge predictions")
    if float(oof[:, 0].std()) < min_sd:
        raise RuntimeError(f"ridge prediction collapsed (sd {float(oof[:, 0].std()):.4f})")
