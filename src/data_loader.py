import csv
from pathlib import Path


def load_dataset(file_path):
    """Load labeled texts, excluding records without usable text."""

    # Read the CSV using Python's standard library
    file_path = Path(file_path)
    records = []

    with file_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        # Validate required columns to detect incompatible dataset files early
        # Support the different text column names in the training and test datasets
        text_column = "tweet" if "tweet" in (reader.fieldnames or []) else "text"

        required_columns = {text_column, "sarcastic"}

        if not required_columns.issubset(reader.fieldnames or []):
            raise ValueError("Dataset must contain 'tweet' and 'sarcastic' columns.")

        for row in reader:
            # Exclude missing or blank texts because they cannot provide NLP features
            text = (row[text_column] or "").strip()
            if not text:
                continue

            # Validate binary labels to prevent invalid targets during model training
            label = int(row["sarcastic"])
            if label not in (0, 1):
                raise ValueError(f"Invalid sarcasm label: {label}")

            # Retain only the text and target label needed for binary classification
            records.append({"text": text, "label": label})

    return records