# Turn tweets into fixed-size vectors with a frozen pretrained encoder (CPU only)
import os
import warnings
from pathlib import Path

# Keep download and loading progress bars out of the notebook output
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np

# Short key -> model name on the Hugging Face Hub
ENCODERS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "twitter_roberta_sentiment": "cardiffnlp/twitter-roberta-base-sentiment-latest",
    "bertweet": "vinai/bertweet-base",
    "twitter_roberta_irony": "cardiffnlp/twitter-roberta-base-irony",
}


def encoder_libraries_available():
    """Return True when PyTorch and Transformers can be imported."""

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import torch  # noqa: F401
            import transformers  # noqa: F401
    except ImportError:
        return False

    return True


def embed_texts(model_name, texts, batch_size=32, max_length=128, num_threads=4):
    """Return one mean-pooled embedding per text from a frozen encoder.

    The encoder is only used to read the text. Its weights are never updated,
    so no GPU is needed. Mean pooling averages the vectors of all tokens in a
    tweet, ignoring padding.
    """

    import torch
    from transformers import AutoModel, AutoTokenizer
    from transformers.utils import logging

    logging.set_verbosity_error()
    logging.disable_progress_bar()
    torch.set_num_threads(num_threads)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval()

    batches = []

    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            encoded = tokenizer(
                texts[start:start + batch_size],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt"
            )
            hidden = model(**encoded).last_hidden_state
            mask = encoded["attention_mask"].unsqueeze(-1).float()
            batches.append(((hidden * mask).sum(1) / mask.sum(1)).numpy())

    return np.vstack(batches).astype(np.float32)


def load_or_compute_embeddings(key, texts, cache_dir):
    """Embed `texts` with the encoder `key`, reusing a cached file if present.

    The cache file is tied to the number of texts. Delete the cache folder to
    force a fresh computation.
    """

    cache_path = Path(cache_dir) / f"{key}_{len(texts)}.npy"

    if cache_path.exists():
        return np.load(cache_path)

    embeddings = embed_texts(ENCODERS[key], texts)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, embeddings)

    return embeddings
