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


def extract_linguistic_features(text):
    """Extract punctuation, negation, and intensifier counts."""

    # Count punctuation that may signal emphasis or rhetorical questions
    exclamation_count = text.count("!")
    question_count = text.count("?")

    # Tokenize words while retaining contractions for negation detection
    tokens = re.findall(r"\b[\w]+(?:['’][\w]+)*\b", text.lower())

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