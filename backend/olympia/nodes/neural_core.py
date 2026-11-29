"""PyTorch feed-forward networks with a scikit-learn interface (optional extra ``olympia-backend[torch]``).

``_TorchMLP`` and its two subclasses are copied verbatim into exported scripts (``core/export_helpers.py``),
so they must stay self-contained: standard imports only, done inside the methods (torch is imported only when
a network is trained or used). Being real scikit-learn estimators, every downstream node (Metrics, Confusion
Matrix, Calibration, Decision Threshold, Predict, HP Tuning, Serving, ...) works with them unchanged.
"""
from __future__ import annotations

from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin


class _TorchMLP(BaseEstimator):
    """A feed-forward neural network trained with PyTorch, behind a scikit-learn interface.

    Features are standardised with the training mean and standard deviation (``standardize``). Training is
    seeded (``random_state``) without touching PyTorch's global random state, so it is reproducible on the CPU.
    ``fit(X, y, eval_set=(X_val, y_val))`` records the validation loss each epoch; with ``patience`` > 0 it
    stops after that many epochs without improvement and keeps the best weights.
    """

    def __init__(self, hidden_layers="64,32", activation="relu", dropout=0.0, epochs=100, batch_size=64,
                 learning_rate=0.001, weight_decay=0.0, optimizer="adam", patience=0, standardize=True,
                 device="cpu", random_state=42):
        self.hidden_layers = hidden_layers
        self.activation = activation
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.optimizer = optimizer
        self.patience = patience
        self.standardize = standardize
        self.device = device
        self.random_state = random_state

    def _features(self, X, fit=False):
        import numpy as np
        import pandas as pd
        X = pd.DataFrame(X)
        bad = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
        if bad:
            raise ValueError(f"A neural network needs numeric features; encode {[str(c) for c in bad[:5]]} first "
                             "(One-Hot or Label Encoder)")
        if X.isna().any().any():
            raise ValueError(f"Features contain missing values ({[str(c) for c in X.columns[X.isna().any()]][:5]}); impute them first")
        A = X.to_numpy(dtype=np.float64)
        if fit:
            self.feature_names_in_ = np.array([str(c) for c in X.columns], dtype=object)
            self.n_features_in_ = A.shape[1]
            self.mean_ = A.mean(axis=0) if self.standardize else np.zeros(A.shape[1])
            scale = A.std(axis=0) if self.standardize else np.ones(A.shape[1])
            scale[scale == 0] = 1.0
            self.scale_ = scale
        elif A.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {A.shape[1]}")
        return ((A - self.mean_) / self.scale_).astype(np.float32)

    def _train(self, A, T, val, n_out, loss_name):
        import copy
        import math

        import torch
        layers = [s.strip() for s in str(self.hidden_layers).split(",") if s.strip()]
        if not all(s.isdigit() and int(s) > 0 for s in layers):
            raise ValueError(f"Hidden layers must be positive whole numbers separated by commas, like 64,32 (got {self.hidden_layers!r})")
        activations = {"relu": torch.nn.ReLU, "gelu": torch.nn.GELU, "tanh": torch.nn.Tanh, "leaky_relu": torch.nn.LeakyReLU}
        optimizers = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW, "sgd": torch.optim.SGD}
        if self.activation not in activations or self.optimizer not in optimizers:
            raise ValueError(f"Unknown activation {self.activation!r} or optimizer {self.optimizer!r}")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("Device is cuda but PyTorch sees no GPU; choose cpu or auto")
        use_cuda = self.device == "cuda" or (self.device == "auto" and torch.cuda.is_available())
        device = torch.device("cuda" if use_cuda else "cpu")
        on_epoch = getattr(self, "_on_epoch", None)  # set by Olympia for live logs and cancellation; never pickled
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(self.random_state))
            modules, width = [], A.shape[1]
            for size in (int(s) for s in layers):
                modules += [torch.nn.Linear(width, size), activations[self.activation]()]
                if self.dropout > 0:
                    modules.append(torch.nn.Dropout(float(self.dropout)))
                width = size
            modules.append(torch.nn.Linear(width, n_out))
            net = torch.nn.Sequential(*modules).to(device)
            extra = {"momentum": 0.9} if self.optimizer == "sgd" else {}
            opt = optimizers[self.optimizer](net.parameters(), lr=float(self.learning_rate),
                                             weight_decay=float(self.weight_decay), **extra)
            loss_fn = torch.nn.CrossEntropyLoss() if loss_name == "cross_entropy" else torch.nn.MSELoss()
            Xt, Tt = torch.from_numpy(A).to(device), torch.from_numpy(T).to(device)
            Xv, Tv = (torch.from_numpy(val[0]).to(device), torch.from_numpy(val[1]).to(device)) if val is not None else (None, None)
            order = torch.Generator().manual_seed(int(self.random_state))
            n, batch = len(A), max(1, min(int(self.batch_size), len(A)))
            best_state, best_loss, stale = None, math.inf, 0
            self.history_, self.best_epoch_ = [], None
            for epoch in range(1, int(self.epochs) + 1):
                net.train()
                total = 0.0
                for idx in torch.randperm(n, generator=order).split(batch):
                    idx = idx.to(device)
                    opt.zero_grad()
                    loss = loss_fn(net(Xt[idx]), Tt[idx])
                    loss.backward()
                    opt.step()
                    total += float(loss.detach()) * len(idx)
                if not math.isfinite(total):
                    raise ValueError(f"Training diverged at epoch {epoch} (the loss became NaN or infinite): lower the learning rate")
                record = {"epoch": epoch, "train_loss": total / n}
                if Xv is not None:
                    net.eval()
                    with torch.no_grad():
                        record["val_loss"] = float(loss_fn(net(Xv), Tv))
                    if self.patience and record["val_loss"] < best_loss:
                        best_loss, best_state, stale, self.best_epoch_ = record["val_loss"], copy.deepcopy(net.state_dict()), 0, epoch
                    elif self.patience:
                        stale += 1
                self.history_.append(record)
                if on_epoch is not None and on_epoch(record) is False:
                    raise RuntimeError("Training stopped: the run was cancelled")
                if self.patience and Xv is not None and stale >= self.patience:
                    break
            if best_state is not None:
                net.load_state_dict(best_state)
        self.module_ = net.cpu().eval()
        self.n_epochs_ = len(self.history_)
        return self

    def _forward(self, X):
        import numpy as np
        import torch
        with torch.no_grad():
            return self.module_(torch.from_numpy(self._features(X))).numpy().astype(np.float64)


class _TorchMLPClassifier(ClassifierMixin, _TorchMLP):
    """Neural network classifier (cross-entropy loss, softmax probabilities)."""

    def fit(self, X, y, eval_set=None):
        import numpy as np
        A = self._features(X, fit=True)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        if len(self.classes_) < 2:
            raise ValueError("The target has a single class; a classifier needs at least two")
        val = None
        if eval_set is not None:
            yv = np.asarray(eval_set[1])
            unseen = sorted(set(np.unique(yv).tolist()) - set(self.classes_.tolist()))
            if unseen:
                raise ValueError(f"The validation target has classes the training target lacks: {unseen[:5]}")
            val = (self._features(eval_set[0]), np.searchsorted(self.classes_, yv).astype(np.int64))
        return self._train(A, np.searchsorted(self.classes_, y).astype(np.int64), val, len(self.classes_), "cross_entropy")

    def predict_proba(self, X):
        import numpy as np
        logits = self._forward(X)
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X):
        import numpy as np
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class _TorchMLPRegressor(RegressorMixin, _TorchMLP):
    """Neural network regressor (mean squared error on a standardised target)."""

    def fit(self, X, y, eval_set=None):
        import numpy as np
        A = self._features(X, fit=True)
        y = np.asarray(y, dtype=np.float64)
        if np.isnan(y).any():
            raise ValueError("The target contains missing values; drop or impute them first")
        self.y_mean_ = float(y.mean())
        self.y_scale_ = float(y.std()) or 1.0

        def target(values):
            return ((np.asarray(values, dtype=np.float64) - self.y_mean_) / self.y_scale_).astype(np.float32).reshape(-1, 1)

        val = (self._features(eval_set[0]), target(eval_set[1])) if eval_set is not None else None
        return self._train(A, target(y), val, 1, "mse")

    def predict(self, X):
        return self._forward(X)[:, 0] * self.y_scale_ + self.y_mean_
