# Extract linguistic cues that may complement lexical and sentiment features
import re

NEGATIONS = {
    "not", "no", "never", "nothing", "nobody",
    "nowhere", "neither", "nor", "cannot",
    "can't", "don't", "doesn't", "didn't",
    "isn't", "aren't", "wasn't", "weren't",
    "won't", "wouldn't", "couldn't", "shouldn't"
}

INTENSIFIERS = {
    "very", "really", "extremely", "absolutely",
    "completely", "totally", "so", "too",
    "incredibly", "definitely", "literally",
    "super", "highly", "utterly"
}

# Tweets often use typographic apostrophes (don’t) instead of straight ones (don't)
APOSTROPHE_VARIANTS = str.maketrans({"’": "'", "‘": "'", "ʼ": "'", "`": "'"})

# Match words while keeping contractions such as "don't" as a single token
TOKEN_PATTERN = re.compile(r"\b\w+(?:'\w+)*\b")


def tokenize(text):
    """Lowercase a text and split it into word tokens, keeping contractions."""

    # Normalize apostrophes first so "don’t" and "don't" produce the same token
    normalized = text.lower().translate(APOSTROPHE_VARIANTS)
    return TOKEN_PATTERN.findall(normalized)


def extract_linguistic_features(text):
    """Extract punctuation, negation, and intensifier counts."""

    # Count punctuation that may signal emphasis or rhetorical questions
    exclamation_count = text.count("!")
    question_count = text.count("?")

    # Tokenize words while retaining contractions for negation detection
    tokens = tokenize(text)

    # Count negations and intensifiers as potential linguistic cues
    negation_count = sum(token in NEGATIONS for token in tokens)
    intensifier_count = sum(token in INTENSIFIERS for token in tokens)

    # Return features in a consistent order for model training
    return [
        exclamation_count,
        question_count,
        negation_count,
        intensifier_count
    ]
