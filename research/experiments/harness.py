# Cross-validation harness for the research experiments on this branch.
# Everything fitted from data is fitted inside the training part of each split.
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.sentiment_features import (  # noqa: E402
    extract_localized_sentiment, extract_whole_text_sentiment, get_vader_analyzer)

_ANALYZER = None


def vader_features(text):
    """Whole-text VADER scores plus the localized contrast features."""
    global _ANALYZER
    if _ANALYZER is None:
        _ANALYZER = get_vader_analyzer()
    return list(extract_whole_text_sentiment(text, _ANALYZER)) + list(
        extract_localized_sentiment(text, _ANALYZER))
SEED = 42

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
SPACE_RE = re.compile(r"\s+")
APOS = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "`": "'", "“": '"', "”": '"'})
TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\w\s]")
EMOJI_RE = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF]"
)
INTERJECTIONS = {
    "lol", "lmao", "haha", "hahaha", "wow", "yay", "oh", "ugh", "yeah", "sure",
    "totally", "clearly", "obviously", "apparently", "thanks", "great", "nice",
    "love", "cool", "amazing", "fun", "glad", "shocking", "shocked", "surely",
}
INTENSIFIERS = {"very", "really", "so", "extremely", "totally", "absolutely",
                "completely", "literally", "such", "definitely"}
NEGATIONS = {"not", "no", "never", "none", "nobody", "nothing", "neither",
             "nor", "cannot"}


def normalize(text):
    """Make a tweet look like the test inputs: no URLs, mentions or '#'."""
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = text.replace("#", " ")
    return SPACE_RE.sub(" ", text).strip()


def tokens(text):
    return TOKEN_RE.findall(text.lower().translate(APOS))


def style_features(text):
    """Surface style counts. Counts are log-scaled and standardized later."""
    toks = tokens(text)
    words = [t for t in toks if t[0].isalnum()]
    raw_words = re.findall(r"[A-Za-z']+", text)
    caps = sum(1 for w in raw_words if len(w) >= 2 and w.isupper())
    return [
        len(words),
        caps,
        len(re.findall(r"(\w)\1{2,}", text)),
        text.count("!"),
        text.count("?"),
        len(re.findall(r"[!?]{2,}", text)),
        len(re.findall(r"\.{2,}|…", text)),
        len(re.findall(r"[\"“”]", text)),
        len(EMOJI_RE.findall(text)),
        sum(1 for w in words if w in INTERJECTIONS),
        sum(1 for w in words if w in INTENSIFIERS),
        sum(1 for w in words if w in NEGATIONS or w.endswith("n't")),
        sum(1 for w in raw_words if w[:1].isupper()),
        sum(c.isdigit() for c in text),
    ]


def load_train():
    df = pd.read_csv(ROOT / "data/raw/train.En.csv")
    df = df[df["tweet"].fillna("").str.strip() != ""].reset_index(drop=True)
    return (
        df["tweet"].tolist(),
        df["sarcastic"].astype(int).to_numpy(),
        df["rephrase"].fillna("").tolist(),
    )


def load_test():
    df = pd.read_csv(ROOT / "data/raw/task_A_En_test.csv")
    return df["text"].tolist(), df["sarcastic"].astype(int).to_numpy()


# ---------------------------------------------------------------- lexicon
def build_pair_lexicon(pairs, alpha=1.0, min_count=2):
    """Paired log-odds: positive = word kept only in the sarcastic version."""
    only_s, only_r = Counter(), Counter()
    for s, r in pairs:
        ts, tr = set(tokens(s)), set(tokens(r))
        only_s.update(ts - tr)
        only_r.update(tr - ts)
    lex = {}
    for w in set(only_s) | set(only_r):
        a, b = only_s[w], only_r[w]
        if a + b >= min_count:
            lex[w] = math.log((a + alpha) / (b + alpha))
    return lex


def lexicon_features(text, lex):
    scores = [lex[t] for t in tokens(text) if t in lex]
    if not scores:
        return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    arr = np.array(scores)
    return [arr.sum(), arr.mean(), arr.max(), arr.min(),
            float((arr > 1.0).sum()), float((arr < -1.0).sum())]


# ------------------------------------------------------------------ model
class Pipeline:
    """One configurable lightweight sarcasm classifier."""

    def __init__(self, cfg):
        self.cfg = dict(
            normalize=False, word=(1, 1), char=None, rephrase_neg=False,
            lexicon=False, style=False, nbsvm=False, threshold="fixed",
            C=1.0, class_weight="balanced", sublinear=False, min_df=1,
            rephrase_weight=1.0, vader=False,
        )
        self.cfg.update(cfg)
        self.threshold_ = 0.5

    def _prep(self, texts):
        return [normalize(t) for t in texts] if self.cfg["normalize"] else list(texts)

    # dense blocks -------------------------------------------------------
    def _dense(self, texts, lex_rows=None):
        blocks = []
        if self.cfg["style"]:
            blocks.append(np.log1p(np.array([style_features(t) for t in texts], float)))
        if self.cfg["vader"]:
            blocks.append(np.array([vader_features(t) for t in texts], float))
        if self.cfg["lexicon"]:
            if lex_rows is None:
                lex_rows = np.array([lexicon_features(t, self.lex_) for t in texts])
            blocks.append(lex_rows)
        return np.hstack(blocks) if blocks else None

    def _sparse(self, texts, fit):
        mats = []
        for name in ("word", "char"):
            vec = getattr(self, name + "_vec_", None)
            if vec is None:
                continue
            mats.append(vec.fit_transform(texts) if fit else vec.transform(texts))
        return mats

    def fit(self, texts, y, rephrases):
        c = self.cfg
        texts = self._prep(texts)
        rephrases = self._prep(rephrases)
        y = np.asarray(y)
        pair_idx = [i for i in range(len(texts)) if y[i] == 1 and rephrases[i].strip()]

        all_texts, all_y = list(texts), list(y)
        weights = [1.0] * len(texts)
        owner = list(range(len(texts)))
        if c["rephrase_neg"]:
            for i in pair_idx:
                all_texts.append(rephrases[i])
                all_y.append(0)
                weights.append(c["rephrase_weight"])
                owner.append(i)
        all_y = np.array(all_y)
        owner = np.array(owner)

        self.word_vec_ = self.char_vec_ = None
        if c["word"]:
            self.word_vec_ = TfidfVectorizer(
                ngram_range=c["word"], sublinear_tf=c["sublinear"], min_df=c["min_df"])
        if c["char"]:
            self.char_vec_ = TfidfVectorizer(
                analyzer="char_wb", ngram_range=c["char"], sublinear_tf=True,
                min_df=2, lowercase=False)

        lex_rows = None
        if c["lexicon"]:
            # Cross-fit so a tweet is never scored by a lexicon built from itself
            lex_rows = np.zeros((len(all_texts), 6))
            inner = StratifiedKFold(5, shuffle=True, random_state=SEED)
            for fit_idx, score_idx in inner.split(texts, y):
                fit_set = set(fit_idx)
                lex = build_pair_lexicon(
                    [(texts[i], rephrases[i]) for i in pair_idx if i in fit_set])
                held = set(score_idx)
                for row in np.where([o in held for o in owner])[0]:
                    lex_rows[row] = lexicon_features(all_texts[row], lex)
            self.lex_ = build_pair_lexicon([(texts[i], rephrases[i]) for i in pair_idx])

        mats = self._sparse(all_texts, fit=True)
        if c["nbsvm"]:
            cv = CountVectorizer(ngram_range=(1, 2), binary=True, min_df=2)
            Xb = cv.fit_transform(all_texts)
            p = 1 + Xb[all_y == 1].sum(0)
            q = 1 + Xb[all_y == 0].sum(0)
            r = np.asarray(np.log((p / p.sum()) / (q / q.sum()))).ravel()
            self.nb_ = (cv, r)
            mats.append(Xb.multiply(r).tocsr())
        dense = self._dense(all_texts, lex_rows)
        if dense is not None:
            self.scaler_ = StandardScaler().fit(dense)
            mats.append(csr_matrix(self.scaler_.transform(dense)))
        X = hstack(mats, format="csr")

        self.model_ = LogisticRegression(
            C=c["C"], max_iter=10000, tol=1e-8, random_state=SEED,
            class_weight=c["class_weight"])
        self.model_.fit(X, all_y, sample_weight=np.array(weights))
        return self

    def _features(self, texts):
        texts = self._prep(texts)
        mats = self._sparse(texts, fit=False)
        if self.cfg["nbsvm"]:
            cv, r = self.nb_
            mats.append(cv.transform(texts).multiply(r).tocsr())
        dense = self._dense(texts)
        if dense is not None:
            mats.append(csr_matrix(self.scaler_.transform(dense)))
        return hstack(mats, format="csr")

    def predict_proba(self, texts):
        return self.model_.predict_proba(self._features(texts))[:, 1]

    def predict(self, texts):
        return (self.predict_proba(texts) >= self.threshold_).astype(int)


def best_threshold(y, p):
    grid = np.arange(0.20, 0.801, 0.01)
    scores = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def fit_with_threshold(cfg, texts, y, rephrases):
    """Fit a pipeline; optionally pick the threshold from out-of-fold predictions."""
    y = np.asarray(y)
    model = Pipeline(cfg)
    if model.cfg["threshold"] == "oof":
        oof = np.zeros(len(texts))
        inner = StratifiedKFold(5, shuffle=True, random_state=SEED + 1)
        for a, b in inner.split(texts, y):
            m = Pipeline(cfg).fit([texts[i] for i in a], y[a], [rephrases[i] for i in a])
            oof[b] = m.predict_proba([texts[i] for i in b])
        model.fit(texts, y, rephrases)
        model.threshold_ = best_threshold(y, oof)
    else:
        model.fit(texts, y, rephrases)
    return model


def cross_validate(cfg):
    texts, y, rephrases = load_train()
    splitter = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    rows = []
    for tr, va in splitter.split(texts, y):
        m = fit_with_threshold(cfg, [texts[i] for i in tr], y[tr], [rephrases[i] for i in tr])
        pred = m.predict([texts[i] for i in va])
        rows.append((f1_score(y[va], pred, zero_division=0),
                     precision_score(y[va], pred, zero_division=0),
                     recall_score(y[va], pred, zero_division=0)))
    return np.array(rows)


def run(named_cfgs, out_name, compare_to=None):
    out = ROOT / "research/results" / out_name
    results = json.loads(out.read_text()) if out.exists() else {}
    for name, cfg in named_cfgs.items():
        if name in results:
            continue
        t0 = time.time()
        rows = cross_validate(cfg)
        results[name] = {"cfg": cfg, "f1": rows[:, 0].round(6).tolist(),
                         "p": rows[:, 1].round(6).tolist(), "r": rows[:, 2].round(6).tolist(),
                         "seconds": round(time.time() - t0, 1)}
        out.write_text(json.dumps(results, indent=1))
    base = np.array(results[compare_to]["f1"]) if compare_to else None
    print(f"{'config':<34}{'F1':>8}{'P':>8}{'R':>8}{'dF1':>9}{'wins':>6}{'sec':>7}")
    for name in named_cfgs:
        r = results[name]
        f1 = np.array(r["f1"])
        d = f"{(f1 - base).mean():+.4f}" if base is not None else ""
        w = f"{int((f1 > base).sum())}/15" if base is not None else ""
        print(f"{name:<34}{f1.mean():>8.4f}{np.mean(r['p']):>8.4f}{np.mean(r['r']):>8.4f}{d:>9}{w:>6}{r['seconds']:>7}")
    sys.stdout.flush()
    return results
