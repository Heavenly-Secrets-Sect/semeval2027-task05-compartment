def tiny_tok_and_model(tmp_path):
    from transformers import BertConfig, BertModel, BertTokenizerFast
    words = ["the", "was", "here"] + [f"aa{t}" for t in range(30)] + [f"bb{t}" for t in range(30)] + [str(i) for i in range(10)]
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + words
    p = tmp_path / "vocab.txt"; p.write_text("\n".join(vocab))
    tok = BertTokenizerFast(str(p), do_lower_case=True)
    cfg = BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32,
                     max_position_embeddings=128)
    return tok, BertModel(cfg)
