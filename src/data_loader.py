"""
Data Loader
-----------

Loads, validates, and cleans the IMDB sentiment dataset.

The loader guarantees that:
- Required columns exist.
- Missing and invalid rows are handled.
- Sentiment labels are normalized and validated.
- Reviews are preprocessed consistently.
- Empty reviews are removed.
- Duplicate normalized reviews are removed.
- Conflicting labels for identical normalized reviews are rejected.
"""

import pandas as pd

from src.config import DATASET_PATH
from src.preprocessing import preprocess_text
from src.utils import setup_logger


logger = setup_logger(__name__)

REQUIRED_COLUMNS = ["review", "sentiment"]
VALID_LABELS = {"positive", "negative"}


def load_dataset(filepath=DATASET_PATH) -> pd.DataFrame:
    """
    Load the IMDB dataset from a CSV file and validate it.

    Parameters
    ----------
    filepath : Path
        Path to the dataset CSV file.

    Returns
    -------
    pd.DataFrame
        Cleaned dataset containing normalized reviews and sentiment labels.
    """

    logger.info("Loading dataset...")

    if not filepath.exists():
        raise FileNotFoundError(
            f"Dataset not found:\n{filepath}"
        )

    df = pd.read_csv(filepath)

    logger.info(
        "Dataset loaded successfully. Original shape: %s",
        df.shape
    )

    return validate_dataset(df)


def validate_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate and clean the loaded dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset.

    Returns
    -------
    pd.DataFrame
        Cleaned dataset with normalized reviews.
    """

    logger.info("Starting dataset validation...")

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    # Keep only the columns required by this project.
    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = df[REQUIRED_COLUMNS].copy()

    original_count = len(df)

    # 1. Remove rows with missing required values.
    before = len(df)

    df = df.dropna(subset=REQUIRED_COLUMNS)

    logger.info(
        "Removed %d rows with missing values.",
        before - len(df)
    )

    # 2. Validate review and sentiment data types.
    valid_reviews = df["review"].apply(
        lambda value: isinstance(value, str)
    )

    invalid_reviews = (~valid_reviews).sum()

    if invalid_reviews:
        logger.warning(
            "Removed %d rows with invalid review types.",
            invalid_reviews
        )

        df = df[valid_reviews].copy()

    valid_sentiments = df["sentiment"].apply(
        lambda value: isinstance(value, str)
    )

    invalid_sentiment_types = (~valid_sentiments).sum()

    if invalid_sentiment_types:
        raise ValueError(
            f"Found {invalid_sentiment_types} rows "
            "with invalid sentiment data types."
        )

    # 3. Normalize sentiment labels.
    df["sentiment"] = (
        df["sentiment"]
        .str.strip()
        .str.lower()
    )

    invalid_labels = ~df["sentiment"].isin(VALID_LABELS)

    if invalid_labels.any():
        invalid_values = (
            df.loc[invalid_labels, "sentiment"]
            .unique()
            .tolist()
        )

        raise ValueError(
            f"Found invalid sentiment labels: {invalid_values}"
        )

    # 4. Apply the same preprocessing used by prediction.
    logger.info("Preprocessing reviews...")

    df["review"] = df["review"].apply(preprocess_text)

    # 5. Remove reviews that became empty after preprocessing.
    before = len(df)

    df = df[df["review"].str.strip().ne("")].copy()

    logger.info(
        "Removed %d empty reviews after preprocessing.",
        before - len(df)
    )

    # 6. Check whether identical normalized reviews have conflicting labels.
    conflicting_reviews = (
        df.groupby("review")["sentiment"]
        .nunique()
        .gt(1)
    )

    conflict_count = int(conflicting_reviews.sum())

    if conflict_count:
        raise ValueError(
            f"Found {conflict_count} normalized reviews "
            "with conflicting sentiment labels."
        )

    # 7. Remove duplicate normalized reviews.
    before = len(df)

    df = df.drop_duplicates(
        subset=["review"],
        keep="first"
    )

    removed_duplicates = before - len(df)

    logger.info(
        "Removed %d duplicate normalized reviews.",
        removed_duplicates
    )

    # 8. Reset index and keep a consistent column order.
    df = df[REQUIRED_COLUMNS].reset_index(drop=True)

    # 9. Log final dataset statistics.
    logger.info("=" * 45)
    logger.info("DATASET VALIDATION COMPLETED")
    logger.info("Original rows: %d", original_count)
    logger.info("Final rows: %d", len(df))
    logger.info(
        "Positive reviews: %d",
        (df["sentiment"] == "positive").sum()
    )
    logger.info(
        "Negative reviews: %d",
        (df["sentiment"] == "negative").sum()
    )
    logger.info("=" * 45)

    return df