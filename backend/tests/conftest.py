import pytest

from olympia.config import settings


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path, monkeypatch):
    """Redirect OLYMPIA_DATA_DIR to a per-test tmp dir so tests never touch the user's
    real ~/.olympia/ directory (cache, autosave, etc.)."""
    monkeypatch.setattr(settings, "data_dir", tmp_path)


@pytest.fixture(scope="session")
def _mlflow_template_store(tmp_path_factory):
    """Creating an MLflow SQLite store runs its migrations (~20 s): do it once per session."""
    pytest.importorskip("mlflow")
    from olympia.tracking.session import ensure_experiment, mlflow_session
    root = tmp_path_factory.mktemp("mlflow-template")
    old = settings.data_dir
    settings.data_dir = root
    try:
        with mlflow_session("") as dest:
            ensure_experiment(dest, "olympia")
    finally:
        settings.data_dir = old
    return root / "mlflow" / "mlflow.db"


@pytest.fixture
def mlflow_local_store(_mlflow_template_store, isolated_data_dir):
    """A fresh, ready local MLflow store in this test's data dir (a copy of the session template)."""
    import shutil

    from olympia.tracking.session import local_db
    local_db().parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(_mlflow_template_store, local_db())


TINY_VOCAB = ["the", "a", "an", "is", "was", "this", "that", "it", "and", "but", "not", "very", "so", "movie", "film", "plot", "story", "actor", "actors", "acting", "scene", "scenes", "good", "great", "fun", "loved", "love", "brilliant", "wonderful", "best", "bad", "awful", "boring", "hated", "hate", "terrible", "worst", "dull"]


@pytest.fixture(scope="session")
def tiny_text_model(tmp_path_factory):
    """A tiny random BERT (16 dimensions) with its tokenizer, saved like a Hub model: no download in tests."""
    pytest.importorskip("transformers")
    import torch
    from transformers import BertConfig, BertModel, BertTokenizer

    root = tmp_path_factory.mktemp("tiny_text_model")
    tokenizer = BertTokenizer(vocab={w: i for i, w in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *TINY_VOCAB])})
    assert tokenizer.tokenize("the movie was great") == ["the", "movie", "was", "great"]  # the vocabulary is really used
    torch.manual_seed(0)
    model = BertModel(BertConfig(vocab_size=len(TINY_VOCAB) + 5, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                                 intermediate_size=32, max_position_embeddings=64))
    out = root / "model"
    tokenizer.save_pretrained(out)
    model.save_pretrained(out)
    return out
