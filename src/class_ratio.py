# Tools for comparing F1 scores across data sets with different class ratios
import numpy as np


def detection_rates(y_true, y_pred):
    """Return (true positive rate, false positive rate) for the sarcastic class.

    Unlike precision and F1, these two rates do not change when the share of
    sarcastic tweets in the data changes.
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    return float(y_pred[y_true == 1].mean()), float(y_pred[y_true == 0].mean())


def f1_at_class_ratio(true_positive_rate, false_positive_rate, positive_share):
    """F1 that a fixed classifier reaches when `positive_share` of the data is positive.

    Derived from precision = share * TPR / (share * TPR + (1 - share) * FPR)
    and recall = TPR.
    """

    numerator = 2 * positive_share * true_positive_rate
    denominator = (
        positive_share * true_positive_rate
        + (1 - positive_share) * false_positive_rate
        + positive_share
    )

    return numerator / denominator if denominator else 0.0


def paired_bootstrap_f1(y_true, pred_a, pred_b=None, samples=10000, seed=42):
    """Bootstrap the sarcastic-class F1 of `pred_a`, or of `pred_a - pred_b`.

    Resamples the test tweets with replacement. Returns
    (mean, lower 2.5%, upper 97.5%).
    """

    y_true = np.asarray(y_true)
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(y_true), size=(samples, len(y_true)))

    def f1(pred):
        pred = np.asarray(pred)
        tp = (pred[index] & y_true[index]).sum(1)
        fp = (pred[index] & (1 - y_true[index])).sum(1)
        fn = ((1 - pred[index]) & y_true[index]).sum(1)
        return 2 * tp / np.maximum(2 * tp + fp + fn, 1)

    values = f1(pred_a) if pred_b is None else f1(pred_a) - f1(pred_b)

    return (
        float(values.mean()),
        float(np.percentile(values, 2.5)),
        float(np.percentile(values, 97.5))
    )
