# Shared evaluation code for the additions in protocol addendum 4.
# Same models and settings as notebook 06; works on any binary tweet data set.
import csv

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from harness import ROOT, SEED, Pipeline, best_threshold, normalize
from src.class_ratio import detection_rates, f1_at_class_ratio
from src.encoder_features import load_or_compute_embeddings
from src.models import make_logistic_regression

LEXICAL = {
    "B0": {},
    "B1": {"normalize": True},
    "B1+VADER": {"normalize": True, "vader": True},
    "LEX": {"normalize": True, "char": (1, 4), "style": True},
}
ENCODER_HEADS = {
    "E1": ("minilm", 0.01),
    "E2": ("twitter_roberta_sentiment", 0.003),
    "E3": ("bertweet", 0.001),
    "E3b": ("bertweet", 0.003),
    "E4": ("twitter_roberta_irony", 0.003),
}


def load_isarcasm():
    df = pd.read_csv(ROOT / "data/raw/train.En.csv")
    df = df[df["tweet"].fillna("").str.strip() != ""].reset_index(drop=True)
    test = pd.read_csv(ROOT / "data/raw/task_A_En_test.csv")
    return df, test


def load_irony2018():
    read = lambda name: pd.read_csv(
        ROOT / "data/external" / name, sep="\t", quoting=csv.QUOTE_NONE)
    train = read("SemEval2018-T3-train-taskA_emoji.txt")
    test = read("SemEval2018-T3_gold_test_taskA_emoji.txt")
    return (train["Tweet text"].tolist(), train["Label"].to_numpy().astype(int),
            test["Tweet text"].tolist(), test["Label"].to_numpy().astype(int))


def embeddings(key, texts, tag):
    """Frozen-encoder embeddings of normalized texts, cached per data set."""
    return load_or_compute_embeddings(
        key, [normalize(t) for t in texts], ROOT / "research/cache" / tag)


def lexical_predict(name):
    def predict(fit_texts, fit_y, eval_texts):
        model = Pipeline(LEXICAL[name]).fit(list(fit_texts), fit_y, [""] * len(fit_texts))
        return model.predict_proba(list(eval_texts))
    return predict


def encoder_predict(name):
    C = ENCODER_HEADS[name][1]

    def predict(fit_x, fit_y, eval_x):
        scaler = StandardScaler().fit(fit_x)
        model = make_logistic_regression(class_weight="balanced", C=C)
        model.fit(scaler.transform(fit_x), fit_y)
        return model.predict_proba(scaler.transform(eval_x))[:, 1]
    return predict


def splits(y):
    cv = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
              .split(np.zeros(len(y)), y))
    oof = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 1)
               .split(np.zeros(len(y)), y))
    return cv, oof


def base_outputs(names, train_texts, y, test_texts, tag):
    """CV, out-of-fold and test probabilities for each base model."""
    cv_splits, oof_splits = splits(y)
    out = {}
    for name in names:
        if name in LEXICAL:
            train_in = np.array(train_texts, dtype=object)
            test_in = np.array(test_texts, dtype=object)
            predict = lexical_predict(name)
        else:
            vectors = embeddings(ENCODER_HEADS[name][0], list(train_texts) + list(test_texts), tag)
            train_in, test_in = vectors[:len(train_texts)], vectors[len(train_texts):]
            predict = encoder_predict(name)
        cv = [predict(train_in[a], y[a], train_in[b]) for a, b in cv_splits]
        oof = np.zeros(len(y))
        for a, b in oof_splits:
            oof[b] = predict(train_in[a], y[a], train_in[b])
        test = predict(train_in, y, test_in)
        out[name] = {"cv": cv, "oof": oof, "test": test}
    return out


def combine(base, members):
    return {
        "cv": [np.mean([base[m]["cv"][k] for m in members], axis=0)
               for k in range(len(base[members[0]]["cv"]))],
        "oof": np.mean([base[m]["oof"] for m in members], axis=0),
        "test": np.mean([base[m]["test"] for m in members], axis=0),
    }


def summarize(models, base, y, y_test):
    """One row per model: CV AUC/F1, converted F1, test metrics, tuned threshold."""
    cv_splits, _ = splits(y)
    test_share = y_test.mean()
    rows, per_split = [], {}
    for name, members in models.items():
        out = combine(base, members)
        detail = []
        for (_, b), p in zip(cv_splits, out["cv"]):
            tpr, fpr = detection_rates(y[b], p >= 0.5)
            detail.append([roc_auc_score(y[b], p),
                           f1_at_class_ratio(tpr, fpr, y[b].mean()),
                           f1_at_class_ratio(tpr, fpr, test_share), tpr, fpr])
        detail = np.array(detail)
        per_split[name] = detail
        threshold = best_threshold(y, out["oof"])
        pred, tuned = out["test"] >= 0.5, out["test"] >= threshold
        tpr_t, fpr_t = detection_rates(y_test, pred)
        rows.append({
            "Model": name,
            "CV_AUC": detail[:, 0].mean(), "CV_F1": detail[:, 1].mean(),
            "CV_F1_at_test_share": detail[:, 2].mean(),
            "CV_TPR": detail[:, 3].mean(), "CV_FPR": detail[:, 4].mean(),
            "Test_AUC": roc_auc_score(y_test, out["test"]),
            "Test_F1": f1_score(y_test, pred), "Test_P": precision_score(y_test, pred),
            "Test_R": recall_score(y_test, pred), "Test_TPR": tpr_t, "Test_FPR": fpr_t,
            "Test_Acc": float((pred == y_test).mean()),
            "Tuned_threshold": threshold, "Test_F1_tuned": f1_score(y_test, tuned),
        })
    return pd.DataFrame(rows).set_index("Model"), per_split
