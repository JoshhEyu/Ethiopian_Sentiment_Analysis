
from pathlib import Path
import re
import html
import unicodedata

import pandas as pd


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_FILE = PROJECT_ROOT / "data" / "raw" / "comments_raw.csv"

OUTPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "comments_cleaned.csv"
)


# --------------------------------------------------
# TEXT NORMALIZATION
# --------------------------------------------------

def normalize_text(text):
    """Normalize text while preserving Ethiopian scripts."""

    if pd.isna(text):
        return ""

    text = str(text)
    text = html.unescape(text)
    text = unicodedata.normalize("NFKC", text)

    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(
        r"\b[\w.+-]+@[\w.-]+\.\w+\b",
        " ",
        text
    )

    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"#(\w+)", r"\1", text)

    # Remove punctuation but retain Unicode letters and numbers.
    text = re.sub(
        r"[^\w\s]",
        " ",
        text,
        flags=re.UNICODE
    )

    text = text.replace("_", " ")
    text = re.sub(r"\s+", " ", text).strip()

    return text.lower()


# --------------------------------------------------
# EMOJI / SYMBOL DETECTION
# --------------------------------------------------

def contains_emoji(text):
    """Detect common Unicode emoji and pictographic symbols."""

    if pd.isna(text):
        return False

    for char in str(text):
        category = unicodedata.category(char)

        if category in {"So", "Sk"}:
            return True

    return False


# --------------------------------------------------
# TOKENIZATION
# --------------------------------------------------

def tokenize_text(text):
    """Extract Unicode words and numbers."""

    return re.findall(
        r"[^\W_]+",
        text,
        flags=re.UNICODE
    )


# --------------------------------------------------
# PREPROCESSING PIPELINE
# --------------------------------------------------

def preprocess_comments():

    print("=" * 55)
    print("ETHIOPIAN SOCIAL MEDIA COMMENT PREPROCESSING")
    print("=" * 55)

    if not RAW_FILE.exists():
        raise FileNotFoundError(RAW_FILE)

    df = pd.read_csv(
        RAW_FILE,
        encoding="utf-8-sig"
    )

    if "comment_text" not in df.columns:
        raise ValueError("comment_text column is missing.")

    original_count = len(df)

    print(f"\nOriginal records: {original_count}")

    # Stage 1: Remove missing text.
    missing_count = df["comment_text"].isna().sum()

    df = df.dropna(
        subset=["comment_text"]
    ).copy()

    df["comment_text"] = df["comment_text"].astype(str)

    # Stage 2: Normalize.
    df["normalized_text"] = df["comment_text"].apply(
        normalize_text
    )

    # Identify emoji-only records before removing empty normalized text.
    df["is_emoji_only"] = (
        df["normalized_text"].eq("")
        & df["comment_text"].apply(contains_emoji)
    )

    # Preserve emoji-only comments.
    # Remove only records that become empty and contain no emoji.
    empty_mask = (
        df["normalized_text"].eq("")
        & ~df["is_emoji_only"]
    )

    empty_removed = int(empty_mask.sum())

    df = df[~empty_mask].copy()

    # Stage 3: Remove duplicate IDs only.
    duplicate_id_count = 0

    if "comment_id" in df.columns:

        has_id = (
            df["comment_id"].notna()
            & df["comment_id"].astype(str).str.strip().ne("")
        )

        duplicate_id_mask = (
            df.loc[has_id].duplicated(
                subset=["platform", "comment_id"]
            )
        )

        duplicate_id_count = int(
            duplicate_id_mask.sum()
        )

        identified = df[has_id].drop_duplicates(
            subset=["platform", "comment_id"],
            keep="first"
        )

        unidentified = df[~has_id]

        df = pd.concat(
            [identified, unidentified],
            ignore_index=True
        )

    # Do NOT remove identical text with different comment IDs.
    # They represent independent comments.

    # Stage 4: Tokenization.
    df["tokens"] = df["normalized_text"].apply(
        tokenize_text
    )

    df["token_count"] = df["tokens"].apply(len)

    # Stage 5: Language metadata.
    if "language" in df.columns:
        df["language"] = (
            df["language"]
            .fillna("unknown")
            .replace("", "unknown")
        )

    # Stage 6: Save.
    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------
    # SUMMARY
    # --------------------------------------------------

    emoji_count = int(df["is_emoji_only"].sum())

    print("\nPREPROCESSING SUMMARY")
    print("-" * 45)

    print(f"Original records: {original_count}")
    print(f"Missing text removed: {missing_count}")
    print(f"Empty non-emoji records removed: {empty_removed}")
    print(f"Duplicate IDs removed: {duplicate_id_count}")

    print(f"\nCleaned records: {len(df)}")
    print(f"Emoji-only records preserved: {emoji_count}")
    print(
        "Repeated text with different IDs: preserved"
    )

    print(
        f"Records with word tokens: "
        f"{(df['token_count'] > 0).sum()}"
    )

    print(
        f"Records without word tokens: "
        f"{(df['token_count'] == 0).sum()}"
    )

    print(f"\nOutput file: {OUTPUT_FILE}")
    print("\nPreprocessing completed successfully!")


if __name__ == "__main__":
    preprocess_comments()
