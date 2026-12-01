# Models and cross-validation helpers shared by notebooks 06 and 08
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from src.class_ratio import detection_rates, f1_at_class_ratio
from src.features import build_feature_matrix, combine_features
from src.models import RANDOM_STATE, make_logistic_regression
from src.sentiment_features import (
    extract_localized_sentiment,
    extract_whole_text_sentiment,
    get_vader_analyzer
)
from src.style_features import extract_style_features

# Lexical models: word TF-IDF, optionally with character n-grams, style counts
# or VADER scores. "normalized" means URLs, mentions and '#' are removed first.
LEXICAL_MODELS = {
    "B0": {"normalized": False, "char": False, "style": False, "vader": False},
    "B1": {"normalized": True, "char": False, "style": False, "vader": False},
    "B1+VADER": {"normalized": True, "char": False, "style": False, "vader": True},
    "LEX": {"normalized": True, "char": True, "style": True, "vader": False},
}

# Encoder heads: encoder key and the regularization strength C of the
# Logistic Regression trained on its embeddings (chosen by cross-validation)
ENCODER_HEADS = {
    "E1": ("minilm", 0.01),
    "E2": ("twitter_roberta_sentiment", 0.003),
    "E3": ("bertweet", 0.001),
    "E3b": ("bertweet", 0.003),
    "E4": ("twitter_roberta_irony", 0.003),
}

_VADER = None


def vader_features(text):
    """Return the four whole-tweet VADER scores and the two localized features."""

    global _VADER
    if _VADER is None:
        _VADER = get_vader_analyzer()

    return list(extract_whole_text_sentiment(text, _VADER)) + list(
        extract_localized_sentiment(text, _VADER)
    )


def lexical_probabilities(settings, fit_texts, fit_labels, eval_texts):
    """Train one lexical model and return sarcasm probabilities for eval_texts."""

    word_vectorizer = TfidfVectorizer()
    train_blocks = [word_vectorizer.fit_transform(fit_texts)]
    eval_blocks = [word_vectorizer.transform(eval_texts)]

    if settings["char"]:
        # Character n-grams capture spelling and punctuation style
        char_vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(1, 4), sublinear_tf=True,
            min_df=2, lowercase=False
        )
        train_blocks.append(char_vectorizer.fit_transform(fit_texts))
        eval_blocks.append(char_vectorizer.transform(eval_texts))

    # Dense features: log-scaled style counts and/or VADER scores,
    # standardized together using the training data only
    train_dense, eval_dense = [], []
    if settings["style"]:
        train_dense.append(np.log1p(build_feature_matrix(fit_texts, extract_style_features)))
        eval_dense.append(np.log1p(build_feature_matrix(eval_texts, extract_style_features)))
    if settings["vader"]:
        train_dense.append(build_feature_matrix(fit_texts, vader_features))
        eval_dense.append(build_feature_matrix(eval_texts, vader_features))

    if train_dense:
        scaler = StandardScaler()
        train_blocks.append(scaler.fit_transform(np.hstack(train_dense)))
        eval_blocks.append(scaler.transform(np.hstack(eval_dense)))

    X_fit = combine_features(train_blocks[0], *train_blocks[1:])
    X_eval = combine_features(eval_blocks[0], *eval_blocks[1:])

    model = make_logistic_regression(class_weight="balanced")
    model.fit(X_fit, fit_labels)

    return model.predict_proba(X_eval)[:, 1]


def encoder_probabilities(C, fit_vectors, fit_labels, eval_vectors):
    """Train one Logistic Regression on embeddings and return probabilities."""

    scaler = StandardScaler().fit(fit_vectors)

    model = make_logistic_regression(class_weight="balanced", C=C)
    model.fit(scaler.transform(fit_vectors), fit_labels)

    return model.predict_proba(scaler.transform(eval_vectors))[:, 1]


def make_splits(labels):
    """Return the 15 cross-validation splits and the 5 out-of-fold splits."""

    placeholder = np.zeros(len(labels))
    cv_splits = list(
        RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)
        .split(placeholder, labels)
    )
    oof_splits = list(
        StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE + 1)
        .split(placeholder, labels)
    )
    return cv_splits, oof_splits


def base_model_outputs(name, data, embeddings, cv_splits, oof_splits):
    """Return cross-validation, out-of-fold and test probabilities for one base model.

    `data` holds "raw_train", "norm_train", "raw_test", "norm_test" (lists of
    texts) and "y_train" (labels). `embeddings` maps an encoder key to a pair
    (training vectors, test vectors).
    """

    y_train = data["y_train"]

    if name in LEXICAL_MODELS:
        settings = LEXICAL_MODELS[name]
        prefix = "norm" if settings["normalized"] else "raw"
        train_source, test_source = data[f"{prefix}_train"], data[f"{prefix}_test"]
        pick = lambda index: [train_source[i] for i in index]
        predict = lambda fit_index, eval_data: lexical_probabilities(
            settings, pick(fit_index), y_train[fit_index], eval_data
        )
    else:
        key, C = ENCODER_HEADS[name]
        train_source, test_source = embeddings[key]
        pick = lambda index: train_source[index]
        predict = lambda fit_index, eval_data: encoder_probabilities(
            C, pick(fit_index), y_train[fit_index], eval_data
        )

    cv = [predict(fit_index, pick(eval_index)) for fit_index, eval_index in cv_splits]

    oof = np.zeros(len(y_train))
    for fit_index, eval_index in oof_splits:
        oof[eval_index] = predict(fit_index, pick(eval_index))

    test = predict(np.arange(len(y_train)), test_source)

    return {"cv": cv, "oof": oof, "test": test}


def combine_outputs(base_outputs, members):
    """Average the probabilities of several base models."""

    n_splits = len(base_outputs[members[0]]["cv"])
    return {
        "cv": [
            np.mean([base_outputs[m]["cv"][k] for m in members], axis=0)
            for k in range(n_splits)
        ],
        "oof": np.mean([base_outputs[m]["oof"] for m in members], axis=0),
        "test": np.mean([base_outputs[m]["test"] for m in members], axis=0),
    }


def cross_validation_summary(cv_probabilities, cv_splits, y_train, test_ratio):
    """Per split: AUC, F1, and F1 converted to the test share of sarcastic tweets."""

    rows = []

    for (_, eval_index), probabilities in zip(cv_splits, cv_probabilities):
        labels = y_train[eval_index]
        tpr, fpr = detection_rates(labels, probabilities >= 0.5)
        rows.append([
            roc_auc_score(labels, probabilities),
            f1_at_class_ratio(tpr, fpr, labels.mean()),
            f1_at_class_ratio(tpr, fpr, test_ratio),
        ])

    return np.array(rows)
