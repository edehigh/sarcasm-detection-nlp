# Round 5: frozen encoder embeddings (H9) and fusion with the lexical model (H10)
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

from harness import ROOT, SEED, load_train
from round4 import f1_at

texts, y, _ = load_train()
splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED).split(texts, y))
lex = np.load(ROOT / "research/results/round3_scores.npz", allow_pickle=True)["splits"]
lex_prob = [1 / (1 + np.exp(-d["val"])) for d in lex]


def stats(y_true, p):
    pred = p >= 0.5
    tpr, fpr = pred[y_true == 1].mean(), pred[y_true == 0].mean()
    return [roc_auc_score(y_true, p), f1_at(tpr, fpr, 0.25), f1_at(tpr, fpr, 0.143)]


res, probs = {}, {}
res["lexical (word+char+style)"] = [stats(y[va], lex_prob[k]) for k, (_, va) in enumerate(splits)]
for key in ["E1", "E2", "E3", "E4"]:
    X = np.load(ROOT / f"research/cache/{key}.npz")["train"]
    for C in [0.01, 0.1, 1.0]:
        rows, ps = [], []
        for tr, va in splits:
            sc = StandardScaler().fit(X[tr])
            m = LogisticRegression(C=C, max_iter=10000, class_weight="balanced", random_state=SEED)
            m.fit(sc.transform(X[tr]), y[tr])
            p = m.predict_proba(sc.transform(X[va]))[:, 1]
            rows.append(stats(y[va], p)); ps.append(p)
        res[f"{key} C={C}"] = rows; probs[f"{key} C={C}"] = ps

single = {k: np.mean(v, 0)[0] for k, v in res.items() if k[0] == "E"}
best = {}
for key in ["E1", "E2", "E3", "E4"]:
    best[key] = max((k for k in single if k.startswith(key)), key=single.get)
    res[f"fusion lexical + {best[key]}"] = [
        stats(y[va], (lex_prob[k] + probs[best[key]][k]) / 2) for k, (_, va) in enumerate(splits)]

(ROOT / "research/results/round5.json").write_text(json.dumps(res, indent=1))
base = np.array(res["lexical (word+char+style)"])[:, 0]
print(f"{'config':<34}{'AUC':>8}{'dAUC':>9}{'wins':>7}{'F1@.25':>8}{'F1@.143':>9}")
for k, v in res.items():
    a = np.array(v); m = a.mean(0)
    print(f"{k:<34}{m[0]:>8.4f}{(a[:,0]-base).mean():>+9.4f}{int((a[:,0]>base).sum()):>4}/15{m[1]:>8.4f}{m[2]:>9.4f}")
