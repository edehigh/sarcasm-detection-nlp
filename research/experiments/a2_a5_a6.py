# A2 results by sarcasm type, A5 learning curve, A6 Subtask C (protocol addendum 4)
import sys
sys.path.insert(0, __file__.rsplit("/", 3)[0])
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from evalkit import (ROOT, SEED, embeddings, encoder_predict, lexical_predict,
                     load_isarcasm, splits)

out = ROOT / "reports/extended"
out.mkdir(parents=True, exist_ok=True)
train_df, test_df = load_isarcasm()
texts = np.array(train_df["tweet"].tolist(), dtype=object)
y = train_df["sarcastic"].to_numpy().astype(int)
reph = np.array(train_df["rephrase"].fillna("").tolist(), dtype=object)
pairs_c = pd.read_csv(ROOT / "data/external/task_C_En_test.csv")
c_texts = pairs_c["text_0"].tolist() + pairs_c["text_1"].tolist()
has_pair = (y == 1) & (np.char.strip(reph.astype(str)) != "")

# One embedding call per encoder: training tweets, rephrases, Subtask C texts
extra = list(reph[has_pair]) + c_texts
emb = {}
for key in ("twitter_roberta_sentiment", "bertweet"):
    v = embeddings(key, list(texts) + extra, "isarcasm_plus")
    n, m = len(texts), int(has_pair.sum())
    reph_vec = np.zeros((n, v.shape[1]), dtype=np.float32)
    reph_vec[has_pair] = v[n:n + m]
    emb[key] = {"train": v[:n], "reph": reph_vec, "c": v[n + m:]}

LEX = lexical_predict("LEX")
HEADS = {"E2": "twitter_roberta_sentiment", "E3": "bertweet", "E3b": "bertweet"}


def predict_all(fit_idx, targets):
    """targets: dict name -> (texts, {encoder key: vectors}). Returns LEX, E3, P probs."""
    res = {name: {} for name in targets}
    lex = [LEX(texts[fit_idx], y[fit_idx], t[0]) for t in targets.values()]
    head = {}
    for h, key in HEADS.items():
        pred = encoder_predict(h)
        head[h] = [pred(emb[key]["train"][fit_idx], y[fit_idx], t[1][key]) for t in targets.values()]
    for i, name in enumerate(targets):
        res[name] = {"LEX": lex[i], "E3": head["E3"][i], "P": (head["E2"][i] + head["E3b"][i]) / 2}
    return res


cv_splits, _ = splits(y)
vec = lambda part, idx: {k: emb[k][part][idx] for k in emb}

# ---------------------------------------------------------------- A2 and A6 (CV part)
TYPES = ["sarcasm", "irony", "satire", "understatement", "overstatement", "rhetorical_question"]
held = {m: np.zeros((3, len(y))) for m in ("LEX", "P")}
pair_acc = {m: [] for m in ("LEX", "E3", "P")}
for k, (a, b) in enumerate(cv_splits):
    bp = b[has_pair[b]]
    r = predict_all(a, {"val": (texts[b], vec("train", b)), "reph": (reph[bp], vec("reph", bp))})
    for m in held:
        held[m][k // 5, b] = r["val"][m]
    pos_in_b = np.where(has_pair[b])[0]
    for m in pair_acc:
        pair_acc[m].append(float((r["val"][m][pos_in_b] > r["reph"][m]).mean()))

rows = []
neg = y == 0
for t in ["all sarcastic"] + TYPES:
    mask = (y == 1) if t == "all sarcastic" else (train_df[t].fillna(0).to_numpy() == 1)
    row = {"Type": t, "Tweets": int(mask.sum())}
    for m in held:
        row[f"{m}_recall"] = float((held[m][:, mask] >= 0.5).mean())
        idx = mask | neg
        row[f"{m}_AUC_vs_non_sarcastic"] = float(np.mean(
            [roc_auc_score(y[idx] * mask[idx], held[m][r_, idx]) for r_ in range(3)]))
    rows.append(row)
by_type = pd.DataFrame(rows).set_index("Type")
by_type["Recall_gain"] = by_type["P_recall"] - by_type["LEX_recall"]
by_type.round(4).to_csv(out / "results_by_sarcasm_type.csv")
pd.set_option("display.width", 250)
print("A2 results by sarcasm type (cross-validation held-out predictions)")
print(by_type.round(4).to_string())
fpr = {m: float((held[m][:, neg] >= 0.5).mean()) for m in held}
print("false positive rate on non-sarcastic tweets:", {m: round(v, 4) for m, v in fpr.items()})

# ---------------------------------------------------------------- A6 official test
full = np.arange(len(y))
r = predict_all(full, {"c": (np.array(c_texts, dtype=object), {k: emb[k]["c"] for k in emb})})
n_pairs = len(pairs_c)
gold = pairs_c["sarcastic_id"].to_numpy()
c_rows = []
for m in ("LEX", "E3", "P"):
    p0, p1 = r["c"][m][:n_pairs], r["c"][m][n_pairs:]
    pred = (p1 > p0).astype(int)
    c_rows.append({"Model": m, "CV_pair_accuracy": np.mean(pair_acc[m]),
                   "Test_accuracy": float((pred == gold).mean()), "Test_pairs": n_pairs})
subtask_c = pd.DataFrame(c_rows).set_index("Model")
subtask_c.round(4).to_csv(out / "subtask_c.csv")
print("\nA6 Subtask C (pick the sarcastic text of a pair)")
print(subtask_c.round(4).to_string())

# ---------------------------------------------------------------- A5 learning curve
curve = []
for frac in (0.10, 0.25, 0.50, 0.75, 1.00):
    aucs = {m: [] for m in ("LEX", "E3", "P")}
    for k, (a, b) in enumerate(cv_splits):
        sub = a if frac == 1.0 else train_test_split(
            a, train_size=frac, stratify=y[a], random_state=SEED + k)[0]
        r = predict_all(sub, {"val": (texts[b], vec("train", b))})
        for m in aucs:
            aucs[m].append(roc_auc_score(y[b], r["val"][m]))
    curve.append({"Fraction": frac, "Training_tweets": int(round(frac * len(cv_splits[0][0]))),
                  **{f"{m}_AUC": np.mean(v) for m, v in aucs.items()},
                  "P_better_than_LEX_in_15": int((np.array(aucs["P"]) > np.array(aucs["LEX"])).sum())})
curve = pd.DataFrame(curve).set_index("Fraction")
curve.round(4).to_csv(out / "learning_curve.csv")
print("\nA5 learning curve (cross-validation ROC AUC)")
print(curve.round(4).to_string())
