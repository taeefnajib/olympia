"""Fine-tuning Hugging Face transformers for text classification (optional extra ``olympia-backend[transformers]``).

``_HFTextClassifier`` is copied verbatim into exported scripts (``core/export_helpers.py``), so the script
fine-tunes exactly as Olympia does. Keep it self-contained: standard imports only, inside the methods.
"""
from __future__ import annotations

from sklearn.base import BaseEstimator, ClassifierMixin


class _HFTextClassifier(ClassifierMixin, BaseEstimator):
    """A Hugging Face transformer fine-tuned to classify text, behind a scikit-learn interface.

    ``X`` is a table; the model reads its ``text_col`` column (other columns are ignored), so it predicts from
    raw text. Training is seeded (``random_state``) without touching PyTorch's global random state. AdamW with
    a linear warmup and decay; ``fit(X, y, eval_set=(X_val, y_val))`` records the validation loss after each
    epoch and, with ``patience`` > 0, stops when it stops improving and keeps the best epoch's weights.
    """

    def __init__(self, text_col="text", model_name="distilbert/distilbert-base-uncased", revision="", epochs=3,
                 batch_size=16, learning_rate=2e-5, weight_decay=0.01, warmup_ratio=0.1, max_length=128, patience=0,
                 device="cpu", random_state=42):
        self.text_col = text_col
        self.model_name = model_name
        self.revision = revision
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_ratio = warmup_ratio
        self.max_length = max_length
        self.patience = patience
        self.device = device
        self.random_state = random_state

    def _texts(self, X):
        import pandas as pd
        X = pd.DataFrame(X)
        if self.text_col not in X.columns:
            raise ValueError(f"Text column {self.text_col!r} isn't in the features; columns: {[str(c) for c in X.columns][:20]}")
        return X[self.text_col].fillna("").astype(str).tolist()

    def _encode(self, texts, device):
        enc = self.tokenizer_(texts, padding=True, truncation=True, max_length=int(self.max_length), return_tensors="pt")
        return {k: v.to(device) for k, v in enc.items()}

    def _logits(self, model, texts, device):
        import numpy as np
        import torch
        size = max(1, int(self.batch_size))
        out = []
        model.eval()
        with torch.no_grad():
            for start in range(0, len(texts), size):
                out.append(model(**self._encode(texts[start:start + size], device)).logits.float().cpu().numpy())
        return np.concatenate(out).astype(np.float64) if out else np.zeros((0, len(self.classes_)))

    def fit(self, X, y, eval_set=None):
        import copy
        import math
        import os
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        import numpy as np
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            get_linear_schedule_with_warmup,
        )
        texts, y = self._texts(X), np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) < 2:
            raise ValueError("The target has a single class; a classifier needs at least two")
        labels = np.searchsorted(self.classes_, y)
        val = None
        if eval_set is not None:
            yv = np.asarray(eval_set[1])
            unseen = sorted(set(np.unique(yv).tolist()) - set(self.classes_.tolist()))
            if unseen:
                raise ValueError(f"The validation target has classes the training target lacks: {unseen[:5]}")
            val = (self._texts(eval_set[0]), np.searchsorted(self.classes_, yv))
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("Device is cuda but PyTorch sees no GPU; choose cpu or auto")
        device = torch.device("cuda" if self.device == "cuda" or (self.device == "auto" and torch.cuda.is_available()) else "cpu")
        pinned = {"revision": self.revision} if self.revision else {}
        on_step = getattr(self, "_on_step", None)  # set by Olympia for live logs and cancellation; never pickled
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(self.random_state))
            try:
                self.tokenizer_ = AutoTokenizer.from_pretrained(self.model_name, **pinned)
                model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_name, num_labels=len(self.classes_), id2label={i: str(c) for i, c in enumerate(self.classes_)},
                    label2id={str(c): i for i, c in enumerate(self.classes_)}, **pinned)
            except (OSError, ValueError) as exc:
                raise ValueError(f"Couldn't load the model {self.model_name!r}: it isn't a local folder and couldn't be "
                                 f"downloaded from the Hugging Face Hub ({str(exc).splitlines()[0]})") from exc
            model.to(device)
            n, size = len(texts), max(1, min(int(self.batch_size), len(texts)))
            steps = math.ceil(n / size) * int(self.epochs)
            opt = torch.optim.AdamW(model.parameters(), lr=float(self.learning_rate), weight_decay=float(self.weight_decay))
            schedule = get_linear_schedule_with_warmup(opt, int(float(self.warmup_ratio) * steps), steps)
            shuffle = torch.Generator().manual_seed(int(self.random_state))
            target = torch.as_tensor(labels, dtype=torch.long)
            best_state, best_loss, stale, step = None, math.inf, 0, 0
            self.history_, self.best_epoch_ = [], None
            for epoch in range(1, int(self.epochs) + 1):
                model.train()
                total = 0.0
                for idx in torch.randperm(n, generator=shuffle).split(size):
                    batch = idx.tolist()
                    loss = model(**self._encode([texts[i] for i in batch], device), labels=target[idx].to(device)).loss
                    loss.backward()
                    opt.step()
                    schedule.step()
                    opt.zero_grad()
                    step += 1
                    total += float(loss.detach()) * len(batch)
                    if on_step is not None and on_step({"epoch": epoch, "step": step, "steps": steps}) is False:
                        raise RuntimeError("Fine-tuning stopped: the run was cancelled")
                if not math.isfinite(total):
                    raise ValueError(f"Training diverged at epoch {epoch} (the loss became NaN or infinite): lower the learning rate")
                record = {"epoch": epoch, "train_loss": total / n}
                if val is not None:
                    logits = self._logits(model, val[0], device)
                    record["val_loss"] = float(torch.nn.functional.cross_entropy(
                        torch.from_numpy(logits), torch.as_tensor(val[1], dtype=torch.long)))
                    record["val_accuracy"] = float((logits.argmax(axis=1) == val[1]).mean())
                    if self.patience and record["val_loss"] < best_loss:
                        best_loss, best_state, stale, self.best_epoch_ = record["val_loss"], copy.deepcopy(model.state_dict()), 0, epoch
                    elif self.patience:
                        stale += 1
                self.history_.append(record)
                if on_step is not None and on_step(record) is False:
                    raise RuntimeError("Fine-tuning stopped: the run was cancelled")
                if self.patience and val is not None and stale >= self.patience:
                    break
            if best_state is not None:
                model.load_state_dict(best_state)
        self.model_ = model.cpu().eval()
        self.n_epochs_ = len(self.history_)
        return self

    def predict_proba(self, X):
        import numpy as np
        import torch
        logits = self._logits(self.model_, self._texts(X), torch.device("cpu"))
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X):
        import numpy as np
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def save_pretrained(self, folder):
        """Write the fine-tuned model and tokenizer as a Hugging Face folder (loadable with from_pretrained)."""
        self.model_.save_pretrained(folder)
        self.tokenizer_.save_pretrained(folder)
