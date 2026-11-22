# A4: fine-tuned BERTweet reference (fixed recipe from protocol addendum 4, no selection)
import sys
sys.path.insert(0, __file__.rsplit("/", 3)[0])
import json
import time

import numpy as np
import torch
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)
from transformers.utils import logging

from evalkit import ROOT, load_isarcasm, normalize

logging.set_verbosity_error()
logging.disable_progress_bar()
MODEL = "vinai/bertweet-base"
EPOCHS, BATCH, LR, MAX_LEN = 4, 16, 2e-5, 128
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

train_df, test_df = load_isarcasm()
texts = [normalize(t) for t in train_df["tweet"]]
y = train_df["sarcastic"].to_numpy().astype(int)
t_texts = [normalize(t) for t in test_df["text"]]
y_t = test_df["sarcastic"].to_numpy().astype(int)
tok = AutoTokenizer.from_pretrained(MODEL)
weights = torch.tensor(len(y) / (2 * np.bincount(y)), dtype=torch.float32, device=device)

path = ROOT / "reports/extended/finetune_reference.json"
results = json.loads(path.read_text()) if path.exists() else {}
for seed in (42, 43, 44):
    if str(seed) in results:
        continue
    torch.manual_seed(seed); np.random.seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * int(np.ceil(len(texts) / BATCH))
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    rng = np.random.default_rng(seed)
    start = time.time()
    model.train()
    for _ in range(EPOCHS):
        order = rng.permutation(len(texts))
        for i in range(0, len(order), BATCH):
            idx = order[i:i + BATCH]
            enc = tok([texts[j] for j in idx], padding=True, truncation=True,
                      max_length=MAX_LEN, return_tensors="pt").to(device)
            loss = loss_fn(model(**enc).logits, torch.tensor(y[idx], device=device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
    train_seconds = time.time() - start
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(t_texts), 64):
            enc = tok(t_texts[i:i + 64], padding=True, truncation=True,
                      max_length=MAX_LEN, return_tensors="pt").to(device)
            probs.append(torch.softmax(model(**enc).logits, -1)[:, 1].cpu().numpy())
    p = np.concatenate(probs); pred = (p >= 0.5).astype(int)
    results[str(seed)] = {
        "device": str(device), "train_seconds": round(train_seconds, 1),
        "test_f1": f1_score(y_t, pred, zero_division=0), "test_precision": precision_score(y_t, pred, zero_division=0),
        "test_recall": recall_score(y_t, pred), "test_auc": roc_auc_score(y_t, p),
    }
    path.write_text(json.dumps(results, indent=1))
    print(seed, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in results[str(seed)].items()}, flush=True)
    del model, opt
    if device.type == "mps":
        torch.mps.empty_cache()
f1 = [r["test_f1"] for r in results.values()]; auc = [r["test_auc"] for r in results.values()]
print(f"mean test F1 {np.mean(f1):.4f} (min {min(f1):.4f}, max {max(f1):.4f}); mean AUC {np.mean(auc):.4f}; "
      f"mean train time {np.mean([r['train_seconds'] for r in results.values()]):.0f} s on {device}")
