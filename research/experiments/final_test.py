# Single test-set evaluation of the configurations locked in protocol addendum 3.
import json
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from harness import ROOT, SEED, Pipeline, best_threshold, load_test, load_train
from round4 import f1_at

texts, y, reph = load_train()
test_texts, y_test = load_test()
sub = lambda s, i: [s[j] for j in i]
CV = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED).split(texts, y))
OOF = list(StratifiedKFold(5, shuffle=True, random_state=SEED + 1).split(texts, y))

LEXICAL = {"B0": {}, "B1": {"normalize": True},
           "LEX": {"normalize": True, "char": (1, 4), "style": True}}
ENCODER_C = {"E1": 0.01, "E2": 0.003, "E3": 0.001, "E4": 0.003,
             "E2p": 0.003, "E3p": 0.003}   # E2p/E3p: heads used inside P and P+
EMB = {k: np.load(ROOT / f"research/cache/{k[:2]}.npz") for k in ENCODER_C}


def member(name):
    """Return (CV held-out probabilities, out-of-fold train probs, test probs)."""
    if name in LEXICAL:
        def fit_predict(tr, targets):
            m = Pipeline(LEXICAL[name]).fit(sub(texts, tr), y[tr], sub(reph, tr))
            return [m.predict_proba(t) for t in targets]
        get = lambda idx: sub(texts, idx)
        test_in = test_texts
    else:
        Xtr, Xte = EMB[name]["train"], EMB[name]["test"]
        def fit_predict(tr, targets):
            sc = StandardScaler().fit(Xtr[tr])
            m = LogisticRegression(C=ENCODER_C[name], max_iter=10000,
                                   class_weight="balanced", random_state=SEED)
            m.fit(sc.transform(Xtr[tr]), y[tr])
            return [m.predict_proba(sc.transform(t))[:, 1] for t in targets]
        get = lambda idx: Xtr[idx]
        test_in = Xte
    cv = [fit_predict(tr, [get(va)])[0] for tr, va in CV]
    oof = np.zeros(len(y))
    for tr, va in OOF:
        oof[va] = fit_predict(tr, [get(va)])[0]
    test = fit_predict(np.arange(len(y)), [test_in])[0]
    return cv, oof, test


CONFIGS = {
    "B0 word TF-IDF (raw text)": ["B0"],
    "B1 word TF-IDF (normalized)": ["B1"],
    "LEX word + char + style": ["LEX"],
    "E1 MiniLM (general)": ["E1"],
    "E2 Twitter RoBERTa sentiment": ["E2"],
    "E3 BERTweet": ["E3"],
    "E4 Twitter RoBERTa irony": ["E4"],
    "LEX + E3 fusion": ["LEX", "E3"],
    "P  proposed (E2 + E3)": ["E2p", "E3p"],
    "P+ (E2 + E3 + E4)": ["E2p", "E3p", "E4"],
}

cache = {}
rows, test_probs = {}, {}
for name, members in CONFIGS.items():
    for m in members:
        if m not in cache:
            cache[m] = member(m)
    cv = [np.mean([cache[m][0][k] for m in members], 0) for k in range(len(CV))]
    oof = np.mean([cache[m][1] for m in members], 0)
    test = np.mean([cache[m][2] for m in members], 0)
    test_probs[name] = test
    cvs = []
    for k, (_, va) in enumerate(CV):
        pred = cv[k] >= 0.5
        tpr, fpr = pred[y[va] == 1].mean(), pred[y[va] == 0].mean()
        cvs.append([roc_auc_score(y[va], cv[k]), f1_at(tpr, fpr, 0.25), f1_at(tpr, fpr, 0.143)])
    cvs = np.mean(cvs, 0)
    thr = best_threshold(y, oof)
    p05, pt = (test >= 0.5).astype(int), (test >= thr).astype(int)
    rows[name] = {
        "cv_auc": cvs[0], "cv_f1": cvs[1], "cv_f1_at_test_ratio": cvs[2],
        "test_auc": roc_auc_score(y_test, test),
        "test_f1": f1_score(y_test, p05), "test_p": precision_score(y_test, p05),
        "test_r": recall_score(y_test, p05), "test_macro_f1": f1_score(y_test, p05, average="macro"),
        "tuned_threshold": thr, "test_f1_tuned": f1_score(y_test, pt),
        "test_p_tuned": precision_score(y_test, pt), "test_r_tuned": recall_score(y_test, pt),
    }

# Paired bootstrap for F1 differences on the test set
rng = np.random.default_rng(SEED)
boot = {}
idx = rng.integers(0, len(y_test), size=(10000, len(y_test)))
def boot_f1(p):
    pred = (p >= 0.5).astype(int)
    tp = (pred[idx] & y_test[idx]).sum(1); fp = (pred[idx] & (1 - y_test[idx])).sum(1)
    fn = ((1 - pred[idx]) & y_test[idx]).sum(1)
    return 2 * tp / np.maximum(2 * tp + fp + fn, 1)
P = "P  proposed (E2 + E3)"
fP = boot_f1(test_probs[P])
boot["P"] = [float(np.percentile(fP, 2.5)), float(np.percentile(fP, 97.5))]
for other in ["B0 word TF-IDF (raw text)", "LEX word + char + style", "E3 BERTweet"]:
    d = fP - boot_f1(test_probs[other])
    boot[f"P minus {other}"] = [float(d.mean()), float(np.percentile(d, 2.5)),
                                float(np.percentile(d, 97.5)), float((d <= 0).mean())]

out = ROOT / "research/results"
(out / "final_test.json").write_text(json.dumps({"rows": rows, "bootstrap": boot}, indent=1))
np.savez(out / "final_test_probs.npz", y_test=y_test, **{k.split()[0].replace("+", "plus"): v for k, v in test_probs.items() if k != "LEX + E3 fusion"})
print(f"{'model':<30}{'cvAUC':>7}{'cvF1':>7}{'cvF1@.143':>10}{'tAUC':>7}{'tF1':>7}{'tP':>7}{'tR':>7}{'thr':>6}{'tF1tun':>8}")
for n, r in rows.items():
    print(f"{n:<30}{r['cv_auc']:>7.4f}{r['cv_f1']:>7.4f}{r['cv_f1_at_test_ratio']:>10.4f}{r['test_auc']:>7.4f}{r['test_f1']:>7.4f}{r['test_p']:>7.4f}{r['test_r']:>7.4f}{r['tuned_threshold']:>6.2f}{r['test_f1_tuned']:>8.4f}")
for k, v in boot.items():
    print(k, [round(x, 4) for x in v])
