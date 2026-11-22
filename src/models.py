# Create the classifiers with one shared configuration for every experiment
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

RANDOM_STATE = 42


def make_logistic_regression(class_weight=None, C=1.0):
    """Create the Logistic Regression classifier used across the project.

    `class_weight=None` treats every training example equally.
    `class_weight="balanced"` makes errors on the rarer sarcastic class cost more.

    The strict stopping tolerance (`tol=1e-8`) makes the optimizer run until
    the solution has fully settled. With scikit-learn's default tolerance the
    optimizer stops earlier, and tweets very close to the decision boundary
    were classified differently by different scikit-learn versions. The strict
    setting makes the reported results repeatable across versions.

    `C` is the inverse regularization strength. Smaller values keep the
    weights smaller, which matters for the dense encoder embeddings.
    """

    return LogisticRegression(
        C=C,
        max_iter=10000,
        tol=1e-8,
        random_state=RANDOM_STATE,
        class_weight=class_weight
    )


def make_linear_svm(class_weight=None):
    """Create the Linear SVM classifier used across the project.

    scikit-learn's default limit of 1,000 iterations is enough for TF-IDF
    features alone (about 40 iterations are used), but not when the unscaled
    sentiment and linguistic features are added. The higher limit lets every
    configuration converge and does not change the TF-IDF-only results.
    """

    return LinearSVC(
        random_state=RANDOM_STATE,
        class_weight=class_weight,
        max_iter=10000
    )


def fit_predict(model, X_train, y_train, X_eval):
    """Train a classifier and return its predictions for the evaluation data."""

    model.fit(X_train, y_train)
    return model.predict(X_eval)
