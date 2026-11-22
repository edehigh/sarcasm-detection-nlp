# A1: repeat the main comparison on SemEval-2018 Task 3 Subtask A (irony), no re-tuning
import sys
sys.path.insert(0, __file__.rsplit("/", 3)[0])
import numpy as np
import pandas as pd

from evalkit import ROOT, base_outputs, load_irony2018, summarize

train, y, test, y_test = load_irony2018()
base = base_outputs(["B0", "B1", "B1+VADER", "LEX", "E1", "E2", "E3", "E3b"], train, y, test, "irony2018")
MODELS = {
    "B0 word TF-IDF (raw text)": ["B0"],
    "B1 word TF-IDF (normalized)": ["B1"],
    "B1 + VADER features": ["B1+VADER"],
    "LEX word + char + style": ["LEX"],
    "E1 MiniLM (general)": ["E1"],
    "E2 Twitter RoBERTa sentiment": ["E2"],
    "E3 BERTweet": ["E3"],
    "P proposed (E2 + E3)": ["E2", "E3b"],
}
table, per_split = summarize(MODELS, base, y, y_test)
out = ROOT / "reports/extended"
out.mkdir(parents=True, exist_ok=True)
table.round(4).to_csv(out / "second_dataset_irony2018.csv")
pd.set_option("display.width", 250)
print(f"train {len(y)} ({y.mean():.4f} ironic)  test {len(y_test)} ({y_test.mean():.4f} ironic)")
print(table[["CV_AUC", "CV_F1", "CV_F1_at_test_share", "Test_AUC", "Test_F1", "Test_P", "Test_R", "Test_Acc", "Tuned_threshold", "Test_F1_tuned"]].round(4).to_string())
auc = lambda n: per_split[n][:, 0]
pairs = [("E2 Twitter RoBERTa sentiment", "LEX word + char + style"), ("E3 BERTweet", "LEX word + char + style"),
         ("E1 MiniLM (general)", "LEX word + char + style"), ("P proposed (E2 + E3)", "E2 Twitter RoBERTa sentiment"),
         ("P proposed (E2 + E3)", "E3 BERTweet"), ("B1 + VADER features", "B1 word TF-IDF (normalized)")]
wins = []
for a, b in pairs:
    d = auc(a) - auc(b)
    wins.append({"Comparison": f"{a} minus {b}", "Mean_AUC_gain": d.mean(), "Better_in_15": int((d > 0).sum())})
    print(f"{a} minus {b}: {d.mean():+.4f}, better in {int((d > 0).sum())}/15")
pd.DataFrame(wins).round(4).to_csv(out / "second_dataset_irony2018_paired.csv", index=False)
