# Round 2: combinations of the supported parts, against the normalized baseline B1
from harness import run

N = {"normalize": True}
cfgs = {
    "B1 normalized word tfidf": N,
    "B1 +vader (earlier proposal)": {**N, "vader": True},
    "char(1,4)+style": {**N, "char": (1, 4), "style": True},
    "style+thr": {**N, "style": True, "threshold": "oof"},
    "char(1,4)+thr": {**N, "char": (1, 4), "threshold": "oof"},
    "char(1,4)+style+thr": {**N, "char": (1, 4), "style": True, "threshold": "oof"},
    "char(1,4)+style+vader+thr": {**N, "char": (1, 4), "style": True, "vader": True, "threshold": "oof"},
    "charonly+style+thr": {**N, "word": None, "char": (1, 4), "style": True, "threshold": "oof"},
    "full C=0.3": {**N, "char": (1, 4), "style": True, "threshold": "oof", "C": 0.3},
    "full C=3": {**N, "char": (1, 4), "style": True, "threshold": "oof", "C": 3.0},
    "full C=10": {**N, "char": (1, 4), "style": True, "threshold": "oof", "C": 10.0},
    "full unweighted+thr": {**N, "char": (1, 4), "style": True, "threshold": "oof", "class_weight": None},
    "B1 +thr": {**N, "threshold": "oof"},
}
run(cfgs, "round2.json", compare_to="B1 normalized word tfidf")
