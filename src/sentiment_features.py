# Import VADER to extract sentiment features without training a sentiment model
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer

# Conventional VADER boundaries for positive and negative compound scores
POSITIVE_THRESHOLD = 0.05
NEGATIVE_THRESHOLD = -0.05


def get_vader_analyzer():
    """Create a VADER analyzer, downloading its lexicon only if it is missing."""

    try:
        return SentimentIntensityAnalyzer()
    except LookupError:
        # The lexicon is not installed, so try to fetch it once
        nltk.download("vader_lexicon", quiet=True)

    try:
        return SentimentIntensityAnalyzer()
    except LookupError as error:
        raise RuntimeError(
            "The NLTK 'vader_lexicon' resource is not installed and could not "
            "be downloaded. Run: python -m nltk.downloader vader_lexicon"
        ) from error


def extract_whole_text_sentiment(text, analyzer):
    """Extract VADER sentiment scores from a complete text."""

    # Analyze the full text to establish a baseline without segmentation
    scores = analyzer.polarity_scores(text)

    # Return sentiment features in a fixed order for consistent model inputs
    return [
        scores["neg"],
        scores["neu"],
        scores["pos"],
        scores["compound"]
    ]


def _summarize_segment_scores(segments, analyzer):
    """Turn a list of text segments into [sentiment_range, polarity_contrast]."""

    # Obtain VADER compound scores for each segment
    scores = [
        analyzer.polarity_scores(segment)["compound"]
        for segment in segments
    ]

    # Handle empty text without producing invalid feature values
    if not scores:
        return [0.0, 0]

    # Measure the difference between strongest and weakest local sentiment
    sentiment_range = max(scores) - min(scores)

    # Detect whether positive and negative sentiment both occur
    has_positive = any(score >= POSITIVE_THRESHOLD for score in scores)
    has_negative = any(score <= NEGATIVE_THRESHOLD for score in scores)

    polarity_contrast = int(has_positive and has_negative)

    return [sentiment_range, polarity_contrast]


# Extract localized sentiment features to measure sentiment variation within a text
def extract_localized_sentiment(text, analyzer, chunk_size=4):
    """Extract sentiment range and polarity contrast from fixed-size chunks."""

    if chunk_size < 1:
        raise ValueError("Chunk size must be a positive integer.")

    # Split into nonoverlapping token chunks to examine local sentiment
    tokens = text.split()
    chunks = [
        " ".join(tokens[i:i + chunk_size])
        for i in range(0, len(tokens), chunk_size)
    ]

    return _summarize_segment_scores(chunks, analyzer)


# Extract localized sentiment features using overlapping sliding windows
def extract_sliding_window_sentiment(text, analyzer, window_size=4, stride=1):
    """Extract sentiment range and polarity contrast from sliding windows."""

    if window_size < 1 or stride < 1:
        raise ValueError("Window size and stride must be positive integers.")

    tokens = text.split()

    # Handle empty text
    if not tokens:
        return [0.0, 0]

    # Use the entire text when it contains fewer tokens than the window size
    if len(tokens) < window_size:
        windows = [text]
    else:
        windows = [
            " ".join(tokens[i:i + window_size])
            for i in range(0, len(tokens) - window_size + 1, stride)
        ]

    return _summarize_segment_scores(windows, analyzer)
