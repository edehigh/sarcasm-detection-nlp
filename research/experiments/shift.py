# Shift-aware decision rule: calibrate, estimate the target class ratio, re-tune.
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

GRID = np.arange(0.02, 0.981, 0.01)


def fit_calibrator(scores, y):
    """Sigmoid (Platt) calibration of raw classifier scores."""
    lr = LogisticRegression(C=1e6, max_iter=1000)
    lr.fit(np.asarray(scores).reshape(-1, 1), y)
    return lambda s: lr.predict_proba(np.asarray(s).reshape(-1, 1))[:, 1]


def adjust(p, pi_train, pi_target):
    """Move calibrated probabilities from the training ratio to another ratio."""
    a = pi_target / pi_train * p
    b = (1 - pi_target) / (1 - pi_train) * (1 - p)
    return a / (a + b)


def em_prior(p_target, pi_train, iterations=500, tol=1e-8):
    """Saerens et al. 2002: estimate the target class ratio without labels."""
    pi = pi_train
    for _ in range(iterations):
        new = float(adjust(p_target, pi_train, pi).mean())
        if abs(new - pi) < tol:
            break
        pi = new
    return min(max(pi, 1e-4), 1 - 1e-4)


def weighted_f1_threshold(p_oof, y, pi_train, pi_target):
    """Threshold on training-ratio probabilities that maximises F1 after
    re-weighting the out-of-fold examples to the target class ratio."""
    y = np.asarray(y)
    w = np.where(y == 1, pi_target / pi_train, (1 - pi_target) / (1 - pi_train))
    scores = [f1_score(y, (p_oof >= t).astype(int), sample_weight=w, zero_division=0)
              for t in GRID]
    return float(GRID[int(np.argmax(scores))])
