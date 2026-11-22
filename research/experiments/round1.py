# Round 1: one hypothesis at a time against the reference baseline B0
from harness import run

B0 = {}
cfgs = {
    "B0 word tfidf": B0,
    "H1 normalize": {"normalize": True},
    "H2 +char(2,5)": {"normalize": True, "char": (2, 5)},
    "H2 char(2,5) only": {"normalize": True, "word": None, "char": (2, 5)},
    "H2 +char(1,4)": {"normalize": True, "char": (1, 4)},
    "H3 +rephrase neg": {"normalize": True, "rephrase_neg": True},
    "H4 +pair lexicon": {"normalize": True, "lexicon": True},
    "H5 +style": {"normalize": True, "style": True},
    "H6 +oof threshold": {"normalize": True, "threshold": "oof"},
    "H7 +nbsvm": {"normalize": True, "nbsvm": True},
    "word(1,2)": {"normalize": True, "word": (1, 2)},
}
run(cfgs, "round1.json", compare_to="B0 word tfidf")
