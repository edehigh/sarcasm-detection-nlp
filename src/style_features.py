# Text normalization and surface style features for tweets
import re

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
MENTION_PATTERN = re.compile(r"@\w+")
SPACE_PATTERN = re.compile(r"\s+")
WORD_PATTERN = re.compile(r"[A-Za-z']+")
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\w\s]")
APOSTROPHE_VARIANTS = str.maketrans(
    {"’": "'", "‘": "'", "ʼ": "'", "`": "'", "“": '"', "”": '"'}
)
EMOJI_PATTERN = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F000-\U0001F2FF]"
)

INTERJECTIONS = {
    "lol", "lmao", "haha", "hahaha", "wow", "yay", "oh", "ugh", "yeah", "sure",
    "totally", "clearly", "obviously", "apparently", "thanks", "great", "nice",
    "love", "cool", "amazing", "fun", "glad", "shocking", "shocked", "surely",
}
INTENSIFIERS = {
    "very", "really", "so", "extremely", "totally", "absolutely", "completely",
    "literally", "such", "definitely",
}
NEGATIONS = {
    "not", "no", "never", "none", "nobody", "nothing", "neither", "nor", "cannot",
}

STYLE_FEATURE_NAMES = [
    "word_count", "all_caps_words", "elongated_words", "exclamation_marks",
    "question_marks", "punctuation_runs", "ellipses", "quotation_marks",
    "emoji", "interjections", "intensifiers", "negations",
    "capitalized_words", "digits",
]


def normalize_tweet(text):
    """Remove URLs, @mentions and the '#' sign from a tweet.

    The official test tweets contain none of these, while the training tweets
    do. Removing them makes the training text look like the test text, so a
    model cannot rely on cues that are missing at test time.
    """

    text = URL_PATTERN.sub(" ", text)
    text = MENTION_PATTERN.sub(" ", text)
    text = text.replace("#", " ")
    return SPACE_PATTERN.sub(" ", text).strip()


def extract_style_features(text):
    """Count surface style cues in one tweet.

    Returns 14 counts in the order of `STYLE_FEATURE_NAMES`. The counts are
    raw; scale them (for example log1p, then standardize) before training.
    """

    # Lowercased tokens with straight apostrophes, used for the word lists
    normalized = text.lower().translate(APOSTROPHE_VARIANTS)
    lower_words = [
        token for token in TOKEN_PATTERN.findall(normalized) if token[0].isalnum()
    ]

    # Original-case words, used for the capitalization counts
    words = WORD_PATTERN.findall(text)

    return [
        len(lower_words),
        sum(1 for word in words if len(word) >= 2 and word.isupper()),
        len(re.findall(r"(\w)\1{2,}", text)),
        text.count("!"),
        text.count("?"),
        len(re.findall(r"[!?]{2,}", text)),
        len(re.findall(r"\.{2,}|…", text)),
        len(re.findall(r"[\"“”]", text)),
        len(EMOJI_PATTERN.findall(text)),
        sum(1 for word in lower_words if word in INTERJECTIONS),
        sum(1 for word in lower_words if word in INTENSIFIERS),
        sum(1 for word in lower_words if word in NEGATIONS or word.endswith("n't")),
        sum(1 for word in words if word[:1].isupper()),
        sum(character.isdigit() for character in text),
    ]
