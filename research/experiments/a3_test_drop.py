# A3 (POST-HOC, uses test labels): why does encoder ranking quality drop on the test set?
import sys
sys.path.insert(0, __file__.rsplit("/", 3)[0])
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from evalkit import ROOT, SEED, base_outputs, combine, load_isarcasm, normalize, splits
from src.class_ratio import detection_rates
from src.encoder_features import load_or_compute_embeddings
from src.models import make_logistic_regression

out = ROOT / "reports/extended"
train_df, test_df = load_isarcasm()
texts, y = train_df["tweet"].tolist(), train_df["sarcastic"].to_numpy().astype(int)
t_texts, y_t = test_df["text"].tolist(), test_df["sarcastic"].to_numpy().astype(int)
base = base_outputs(["LEX", "E2", "E3b"], texts, y, t_texts, "isarcasm")
cv_splits, _ = splits(y)
models = {"LEX": combine(base, ["LEX"]), "P": combine(base, ["E2", "E3b"])}

length = lambda ts: np.array([len(normalize(t)) for t in ts])
len_tr, len_te = length(texts), length(t_texts)

rows = []
for name, m in models.items():
    held = np.zeros((3, len(y)))
    for k, (_, b) in enumerate(cv_splits):
        held[k // 5, b] = m["cv"][k]
    cv_p = held.mean(0)
    tpr_cv = float((held[:, y == 1] >= 0.5).mean()); fpr_cv = float((held[:, y == 0] >= 0.5).mean())
    tpr_te, fpr_te = detection_rates(y_t, m["test"] >= 0.5)
    # ranking quality inside tweets of similar length (quartile bins of the test lengths)
    bins = np.quantile(len_te, [0.25, 0.5, 0.75])
    grp = np.digitize(len_te, bins)
    within = [roc_auc_score(y_t[grp == g], m["test"][grp == g]) for g in range(4)]
    rows.append({
        "Model": name,
        "CV_TPR": tpr_cv, "Test_TPR": tpr_te, "CV_FPR": fpr_cv, "Test_FPR": fpr_te,
        "CV_AUC": float(np.mean([roc_auc_score(y, held[r]) for r in range(3)])),
        "Test_AUC": roc_auc_score(y_t, m["test"]),
        "Test_AUC_within_length_quartiles": float(np.mean(within)),
        "Score_length_corr_train": spearmanr(cv_p, len_tr)[0],
        "Score_length_corr_test": spearmanr(m["test"], len_te)[0],
        "Mean_score_sarcastic_train": cv_p[y == 1].mean(), "Mean_score_sarcastic_test": m["test"][y_t == 1].mean(),
        "Mean_score_non_sarcastic_train": cv_p[y == 0].mean(), "Mean_score_non_sarcastic_test": m["test"][y_t == 0].mean(),
    })
table = pd.DataFrame(rows).set_index("Model")
table.round(4).T.to_csv(out / "test_drop_analysis.csv")
print(table.round(4).T.to_string())

print("\nTweet length (characters after normalization)")
length_rows = []
for label, name in ((1, "sarcastic"), (0, "non-sarcastic")):
    length_rows.append({"Class": name, "Train_mean": len_tr[y == label].mean(), "Test_mean": len_te[y_t == label].mean()})
length_rows.append({"Class": "AUC of length alone", "Train_mean": roc_auc_score(y, len_tr), "Test_mean": roc_auc_score(y_t, len_te)})
print(pd.DataFrame(length_rows).round(4).to_string(index=False))
pd.DataFrame(length_rows).round(4).to_csv(out / "test_drop_length.csv", index=False)

# How different are test tweets from training tweets, per class? (train-vs-test classifier)
emb = load_or_compute_embeddings("bertweet", [normalize(t) for t in texts + t_texts], ROOT / "research/cache/isarcasm")
e_tr, e_te = emb[:len(texts)], emb[len(texts):]
sep_rows = []
for label, name in ((1, "sarcastic"), (0, "non-sarcastic")):
    X = np.vstack([e_tr[y == label], e_te[y_t == label]])
    d = np.r_[np.zeros((y == label).sum()), np.ones((y_t == label).sum())].astype(int)
    clf = make_pipeline(StandardScaler(), make_logistic_regression(class_weight="balanced", C=0.003))
    p = cross_val_predict(clf, X, d, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), method="predict_proba")[:, 1]
    L = np.r_[len_tr[y == label], len_te[y_t == label]]
    sep_rows.append({"Class": name, "Train_vs_test_AUC_embeddings": roc_auc_score(d, p),
                     "Train_vs_test_AUC_length_only": max(roc_auc_score(d, L), 1 - roc_auc_score(d, L))})
sep = pd.DataFrame(sep_rows)
sep.round(4).to_csv(out / "test_drop_train_vs_test.csv", index=False)
print("\nCan a classifier tell training tweets from test tweets? (0.5 = no, 1.0 = perfectly)")
print(sep.round(4).to_string(index=False))
