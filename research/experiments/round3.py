# Round 3: does a shift-aware threshold beat a threshold tuned at the training ratio?
import json
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

from harness import ROOT, SEED, Pipeline, load_train
from shift import adjust, em_prior, fit_calibrator, weighted_f1_threshold

FINAL = {"normalize": True, "char": (1, 4), "style": True}
RATIOS = [0.05, 0.10, 0.143, 0.25, 0.40]
cache = ROOT / "research/results/round3_scores.npz"

texts, y, reph = load_train()
sub = lambda seq, idx: [seq[i] for i in idx]


def raw(model, t):
    return model.model_.decision_function(model._features(t))


if cache.exists():
    data = np.load(cache, allow_pickle=True)["splits"]
else:
    data = []
    for tr, va in RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED).split(texts, y):
        ttr, ytr, rtr = sub(texts, tr), y[tr], sub(reph, tr)
        oof = np.zeros(len(tr))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED + 1).split(ttr, ytr):
            m = Pipeline(FINAL).fit(sub(ttr, a), ytr[a], sub(rtr, a))
            oof[b] = raw(m, sub(ttr, b))
        m = Pipeline(FINAL).fit(ttr, ytr, rtr)
        data.append({"oof": oof, "ytr": ytr, "val": raw(m, sub(texts, va)), "yva": y[va]})
    np.savez(cache, splits=np.array(data, dtype=object))

rng = np.random.default_rng(SEED)
rows = []
aucs = []
for k, d in enumerate(data):
    cal = fit_calibrator(d["oof"], d["ytr"])
    p_oof, p_val = cal(d["oof"]), cal(d["val"])
    pi_tr = d["ytr"].mean()
    aucs.append(roc_auc_score(d["yva"], d["val"]))
    t_train = weighted_f1_threshold(p_oof, d["ytr"], pi_tr, pi_tr)
    pos, neg = np.where(d["yva"] == 1)[0], np.where(d["yva"] == 0)[0]
    for ratio in RATIOS:
        for draw in range(5):
            if ratio <= len(pos) / (len(pos) + len(neg)) + 1e-9:
                n_pos = max(2, int(round(ratio / (1 - ratio) * len(neg))))
                idx = np.r_[rng.choice(pos, min(n_pos, len(pos)), replace=False), neg]
            else:
                n_neg = min(len(neg), int(round((1 - ratio) / ratio * len(pos))))
                idx = np.r_[pos, rng.choice(neg, n_neg, replace=False)]
            yt, pt = d["yva"][idx], p_val[idx]
            pi_hat = em_prior(pt, pi_tr)
            f = lambda t: f1_score(yt, (pt >= t).astype(int), zero_division=0)
            rows.append({
                "split": k, "ratio": ratio, "true": float(yt.mean()), "pi_hat": pi_hat,
                "fixed05_balanced": f1_score(yt, (d["val"][idx] >= 0).astype(int), zero_division=0),
                "train_ratio_thr": f(t_train),
                "shift_aware": f(weighted_f1_threshold(p_oof, d["ytr"], pi_tr, pi_hat)),
                "oracle_ratio": f(weighted_f1_threshold(p_oof, d["ytr"], pi_tr, float(yt.mean()))),
            })

(ROOT / "research/results/round3.json").write_text(json.dumps(rows, indent=1))
import pandas as pd
df = pd.DataFrame(rows)
print("mean ROC AUC on held-out folds:", round(float(np.mean(aucs)), 4))
print(df.groupby("ratio")[["pi_hat", "fixed05_balanced", "train_ratio_thr", "shift_aware", "oracle_ratio"]].mean().round(4))
per = df.groupby(["ratio", "split"])[["train_ratio_thr", "shift_aware", "fixed05_balanced"]].mean().reset_index()
for r in RATIOS:
    q = per[per.ratio == r]
    print(r, "shift_aware > train_ratio_thr in", int((q.shift_aware > q.train_ratio_thr).sum()), "/15;",
          "> fixed05 in", int((q.shift_aware > q.fixed05_balanced).sum()), "/15;  pi_hat sd",
          round(float(df[df.ratio == r].pi_hat.std()), 3))
