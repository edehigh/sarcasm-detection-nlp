# Round 4: ratio-free comparison. ROC AUC, plus F1 at the 0.5 threshold converted
# analytically from the training class ratio (0.25) to other ratios.
import json
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from harness import ROOT, SEED, Pipeline, load_train

N = {"normalize": True}
CFGS = {
    "B0 word tfidf (raw text)": {},
    "B1 word tfidf": N,
    "B1 +vader (earlier proposal)": {**N, "vader": True},
    "B1 +style": {**N, "style": True},
    "B1 +char(1,4)": {**N, "char": (1, 4)},
    "word+char(1,4)+style": {**N, "char": (1, 4), "style": True},
    "word+char(1,4)+style+vader": {**N, "char": (1, 4), "style": True, "vader": True},
    "B1 +rephrase neg": {**N, "rephrase_neg": True},
    "B1 +pair lexicon": {**N, "lexicon": True},
}


def f1_at(tpr, fpr, pi):
    """F1 of a fixed decision rule when the positive class share is `pi`."""
    return 2 * pi * tpr / (pi * tpr + (1 - pi) * fpr + pi)


def evaluate(cfg, texts, y, reph):
    out = []
    sub = lambda s, i: [s[j] for j in i]
    for tr, va in RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED).split(texts, y):
        m = Pipeline(cfg).fit(sub(texts, tr), y[tr], sub(reph, tr))
        p = m.predict_proba(sub(texts, va))
        pred = p >= 0.5
        tpr, fpr = pred[y[va] == 1].mean(), pred[y[va] == 0].mean()
        out.append([roc_auc_score(y[va], p), f1_at(tpr, fpr, 0.25), f1_at(tpr, fpr, 0.143), tpr, fpr])
    return np.array(out)


if __name__ == "__main__":
    texts, y, reph = load_train()
    path = ROOT / "research/results/round4.json"
    res = json.loads(path.read_text()) if path.exists() else {}
    for name, cfg in CFGS.items():
        if name not in res:
            res[name] = evaluate(cfg, texts, y, reph).round(6).tolist()
            path.write_text(json.dumps(res, indent=1))
    base = np.array(res["B1 word tfidf"])
    print(f"{'config':<32}{'AUC':>8}{'dAUC':>9}{'wins':>7}{'F1@.25':>8}{'F1@.143':>9}{'TPR':>7}{'FPR':>7}")
    for name in CFGS:
        a = np.array(res[name]); m = a.mean(0)
        print(f"{name:<32}{m[0]:>8.4f}{(a[:,0]-base[:,0]).mean():>+9.4f}{int((a[:,0]>base[:,0]).sum()):>4}/15{m[1]:>8.4f}{m[2]:>9.4f}{m[3]:>7.3f}{m[4]:>7.3f}")
