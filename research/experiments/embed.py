# Compute mean-pooled embeddings from a frozen pretrained encoder (CPU only).
import sys
import time

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from harness import ROOT, load_test, load_train, normalize

ENCODERS = {
    "E1": "sentence-transformers/all-MiniLM-L6-v2",
    "E2": "cardiffnlp/twitter-roberta-base-sentiment-latest",
    "E3": "vinai/bertweet-base",
    "E4": "cardiffnlp/twitter-roberta-base-irony",
}


def embed(model_name, texts, batch_size=32, max_length=128):
    torch.set_num_threads(4)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            enc = tok(texts[i:i + batch_size], padding=True, truncation=True,
                      max_length=max_length, return_tensors="pt")
            hidden = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            out.append(((hidden * mask).sum(1) / mask.sum(1)).numpy())
    return np.vstack(out).astype(np.float32)


if __name__ == "__main__":
    cache = ROOT / "research/cache"
    cache.mkdir(exist_ok=True)
    train, _, _ = load_train()
    test, _ = load_test()
    texts = [normalize(t) for t in train + test]
    for key in sys.argv[1:]:
        path = cache / f"{key}.npz"
        if path.exists():
            continue
        t0 = time.time()
        emb = embed(ENCODERS[key], texts)
        np.savez(path, train=emb[:len(train)], test=emb[len(train):])
        print(key, ENCODERS[key], emb.shape, f"{time.time() - t0:.0f}s", flush=True)
