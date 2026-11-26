# Compute, print, save, and plot the evaluation results shared by every notebook
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)

# The five metrics reported for every model, in a fixed order
METRIC_NAMES = ["Accuracy", "Precision", "Recall", "F1_sarcastic", "Macro_F1"]

CLASS_NAMES = ["Non-sarcastic", "Sarcastic"]


def compute_metrics(y_true, y_pred):
    """Return the five project metrics for one set of predictions.

    Precision, recall, and F1_sarcastic describe the sarcastic class (label 1).
    """

    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "Recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "F1_sarcastic": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "Macro_F1": f1_score(y_true, y_pred, average="macro", zero_division=0)
    }


def confusion_counts(y_true, y_pred):
    """Return true negatives, false positives, false negatives, true positives."""

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def print_metrics(y_true, y_pred, title=None):
    """Print the five project metrics for one model and return them."""

    metrics = compute_metrics(y_true, y_pred)

    if title:
        print(title)

    for name in METRIC_NAMES:
        print(f"{name + ':':<14}{metrics[name]:.4f}")

    return metrics


def print_metrics_table(results, sort_by=None):
    """Print one row of metrics per model.

    `results` maps a model name to the dictionary from `compute_metrics`.
    Pass `sort_by="F1_sarcastic"` to rank the models by that metric.
    """

    rows = list(results.items())

    if sort_by:
        rows.sort(key=lambda item: item[1][sort_by], reverse=True)

    name_width = max(len(name) for name, _ in rows) + 2

    print(f"{'Model':<{name_width}}" + "".join(f"{m:>14}" for m in METRIC_NAMES))
    print("-" * (name_width + 14 * len(METRIC_NAMES)))

    for name, metrics in rows:
        print(
            f"{name:<{name_width}}"
            + "".join(f"{metrics[m]:>14.4f}" for m in METRIC_NAMES)
        )


def save_metrics_csv(path, results, label_columns=("Model",)):
    """Save metrics to a CSV file, with values rounded to four decimals.

    `results` maps a row label to its metrics. Use a tuple as the label when
    there is more than one label column, e.g. ("Validation", "Sliding-window").
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([*label_columns, *METRIC_NAMES])

        for label, metrics in results.items():
            labels = label if isinstance(label, tuple) else (label,)
            writer.writerow(
                [*labels, *[f"{metrics[m]:.4f}" for m in METRIC_NAMES]]
            )

    return path


def load_metrics_csv(path, label_column="Model"):
    """Load a CSV written by `save_metrics_csv` as {label: {metric: value}}."""

    with Path(path).open(newline="", encoding="utf-8") as file:
        return {
            row[label_column]: {m: float(row[m]) for m in METRIC_NAMES}
            for row in csv.DictReader(file)
        }


def plot_confusion_matrix(y_true, y_pred, title, save_path=None, ax=None):
    """Plot a confusion matrix with gold labels on the x-axis.

    scikit-learn puts gold labels on the rows, so the matrix is transposed to
    follow the project convention: x-axis gold label, y-axis predicted label.

    When `ax` is given, the matrix is drawn into that subplot and nothing is
    saved or shown, so several matrices can share one figure.
    """

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).T
    display = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_NAMES)

    standalone = ax is None
    display.plot(ax=ax, cmap="Blues", values_format="d", colorbar=standalone)

    axis = display.ax_
    axis.set_xlabel("Gold Label")
    axis.set_ylabel("Predicted Label")
    axis.set_title(title, fontsize=None if standalone else 10)

    if standalone:
        plt.tight_layout()

        if save_path is not None:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches="tight")

        plt.show()

    return cm
