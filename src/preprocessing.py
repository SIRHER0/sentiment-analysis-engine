"""
Text Preprocessing Module
-------------------------

Provides consistent text cleaning for sentiment analysis.

The same preprocessing function is used during training
and prediction to prevent data inconsistencies.
"""

import html
import re
import string


# Common negative contractions
NEGATION_CONTRACTIONS = {
    "can't": "can not",
    "cannot": "can not",
    "couldn't": "could not",
    "didn't": "did not",
    "doesn't": "does not",
    "don't": "do not",
    "hadn't": "had not",
    "hasn't": "has not",
    "haven't": "have not",
    "isn't": "is not",
    "mustn't": "must not",
    "needn't": "need not",
    "shouldn't": "should not",
    "wasn't": "was not",
    "weren't": "were not",
    "won't": "will not",
    "wouldn't": "would not",
    "shan't": "shall not",
}


def preprocess_text(text: str) -> str:
    """
    Clean a movie review before feature extraction.

    Parameters
    ----------
    text : str
        Original movie review.

    Returns
    -------
    str
        Normalized review text.
    """

    if not isinstance(text, str):
        return ""

    # 1. Convert HTML entities into normal characters
    text = html.unescape(text)

    # 2. Convert text to lowercase
    text = text.lower()

    # 3. Remove HTML tags
    text = re.sub(r"<[^>]+>", " ", text)

    # 4. Remove URLs
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text
    )

    # 5. Expand common negative contractions
    for contraction, expanded in NEGATION_CONTRACTIONS.items():
        text = re.sub(
            re.escape(contraction),
            expanded,
            text
        )

    # 6. Handle remaining n't contractions
    text = re.sub(
        r"\b(\w+)n't\b",
        r"\1 not",
        text
    )

    # 7. Replace punctuation with spaces
    text = text.translate(
        str.maketrans(
            string.punctuation,
            " " * len(string.punctuation)
        )
    )

    # 8. Remove numbers
    text = re.sub(r"\d+", " ", text)

    # 9. Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text