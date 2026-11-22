# Build the feature matrices shared by every experiment notebook
import numpy as np
from scipy.sparse import csr_matrix, hstack


def build_feature_matrix(texts, extractor, *args, **kwargs):
    """Apply a per-text feature extractor to every text.

    `extractor` is any function that takes a text first and returns a list of
    numbers, for example `extract_linguistic_features`. Extra arguments such as
    the VADER analyzer are passed through unchanged.

    Returns a dense array with one row per text.
    """

    return np.array(
        [extractor(text, *args, **kwargs) for text in texts],
        dtype=float
    )


def combine_features(tfidf, *additional_features):
    """Append dense feature arrays to a sparse TF-IDF matrix.

    The result stays sparse, so the large TF-IDF matrix is never converted
    into a dense representation.
    """

    return hstack(
        [tfidf] + [csr_matrix(features) for features in additional_features],
        format="csr"
    )
