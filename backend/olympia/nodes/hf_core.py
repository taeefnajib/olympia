"""Hugging Face Transformers helpers (optional extra ``olympia-backend[transformers]``).

The ``_olympia_*`` functions are copied verbatim into exported scripts (``core/export_helpers.py``), so the
script embeds text exactly as Olympia does. Keep them self-contained: standard imports only, inside the body.
"""
from __future__ import annotations


def _olympia_embed(texts, model_name, revision="", pooling="mean", normalize=True, batch_size=32, max_length=256,
                   device="cpu", on_batch=None):
    """Embed each text with a Hugging Face encoder: an (n, dim) float32 array. ``pooling`` is the mean of the token
    vectors (padding masked out) or the first token's ([CLS]); ``normalize`` scales each vector to length 1."""
    import os
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    pinned = {"revision": revision} if revision else {}
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, **pinned)
        model = AutoModel.from_pretrained(model_name, **pinned)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Couldn't load the model {model_name!r}: it isn't a local folder and couldn't be downloaded "
                         f"from the Hugging Face Hub ({str(exc).splitlines()[0]})") from exc
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("Device is cuda but PyTorch sees no GPU; choose cpu or auto")
    dev = torch.device("cuda" if device == "cuda" or (device == "auto" and torch.cuda.is_available()) else "cpu")
    model.to(dev).eval()
    texts = list(texts)
    chunks = []
    for start in range(0, len(texts), batch_size):
        enc = tokenizer(texts[start:start + batch_size], padding=True, truncation=True, max_length=max_length,
                        return_tensors="pt").to(dev)
        with torch.no_grad():
            try:
                hidden = model(**enc).last_hidden_state
            except (TypeError, ValueError, AttributeError) as exc:
                raise ValueError(f"{model_name!r} isn't a text encoder Olympia can embed with (BERT, MiniLM, E5, BGE, "
                                 f"... work; encoder-decoder models like T5 don't): {exc}") from exc
            if pooling == "cls":
                vectors = hidden[:, 0]
            else:
                mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                vectors = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            if normalize:
                vectors = torch.nn.functional.normalize(vectors, dim=1)
        chunks.append(vectors.float().cpu().numpy())
        if on_batch is not None:
            on_batch(min(start + batch_size, len(texts)), len(texts))
    return np.concatenate(chunks) if chunks else np.zeros((0, model.config.hidden_size), dtype=np.float32)


def _olympia_embedding_table(df, col, model_name, revision="", pooling="mean", normalize=True, batch_size=32,
                             max_length=256, device="cpu", prefix="emb", keep_text=False, on_batch=None):
    """``df`` with one column per embedding dimension (``<prefix>_0`` ...) in place of the text column
    (or after it, with ``keep_text``). Missing texts are embedded as empty strings."""
    import pandas as pd
    if col not in df.columns:
        raise ValueError(f"Text column {col!r} isn't in the data; columns: {[str(c) for c in df.columns][:20]}")
    vectors = _olympia_embed(df[col].fillna("").astype(str).tolist(), model_name, revision, pooling, normalize,
                             batch_size, max_length, device, on_batch)
    names = [f"{prefix}_{i}" for i in range(vectors.shape[1])]
    base = df if keep_text else df.drop(columns=[col])
    clash = [n for n in names if n in base.columns]
    if clash:
        raise ValueError(f"The data already has columns named like the embeddings ({clash[:3]}); choose another prefix")
    return pd.concat([base, pd.DataFrame(vectors, columns=names, index=df.index)], axis=1)

