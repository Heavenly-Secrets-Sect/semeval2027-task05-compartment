"""Tiny random BERT, CPU, no downloads: checks the span masks, pooling and a 1-epoch train/predict loop."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
from tests_helpers import tiny_tok_and_model  # noqa: E402
from compartment import encoder as E  # noqa: E402
from compartment.encoder import TrainCfg  # noqa: E402
from test_core import synth  # noqa: E402
import pandas as pd  # noqa: E402


def test_tiny_train_predict(tmp_path):
    tok, bb = tiny_tok_and_model(tmp_path)
    df = pd.concat([synth("nn", "en", 8, 4), synth("pv", "en", 6, 4, seed=1)], ignore_index=True)
    for variant in ("span", "cls"):
        enc = E.encode_frame(tok, df, variant, 64)
        if variant == "span":
            assert enc["n_fallback"] == 0
            m = np.array(enc["masks"][0])
            assert m[0].sum() >= 1 and m[1].sum() >= 1 and m[2].sum() >= 1
        tr = np.arange(0, 40); te = np.arange(40, len(df))
        cfg = TrainCfg(epochs=1, batch=8, fp16=False, max_len=64)
        pred, info = E.fit_predict(tok, df, enc, tr, te, "tiny", variant, cfg, 1, log=lambda *_: None, backbone=bb, device="cpu")
        assert pred.shape == (len(te), 2) and np.isfinite(pred).all()


def test_tiny_grad_ckpt_and_frozen(tmp_path):
    from compartment import frozen
    tok, bb = tiny_tok_and_model(tmp_path)
    df = synth("nn", "en", 12, 4)
    enc = E.encode_frame(tok, df, "span", 64)
    cfg = TrainCfg(epochs=1, batch=8, fp16=False, max_len=64, grad_ckpt=True)
    pred, _ = E.fit_predict(tok, df, enc, np.arange(32), np.arange(32, len(df)), "tiny", "span", cfg, 1,
                            log=lambda *_: None, backbone=bb, device="cpu")
    assert np.isfinite(pred).all()
    X = frozen.extract(tok, df, enc, "tiny", device="cpu", backbone=bb)
    assert X.shape == (len(df), 48) and np.isfinite(X).all()
    res = frozen.cv_frozen(df, X, seeds=(42,), k=3)
    assert res[0][1].shape == (len(df), 2)
