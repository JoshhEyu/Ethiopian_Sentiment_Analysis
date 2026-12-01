
from pathlib import Path

import joblib
import pandas as pd

from scipy.sparse import save_npz
from sklearn.feature_extraction.text import TfidfVectorizer


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "comments_cleaned.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "models"

MATRIX_FILE = OUTPUT_DIR / "tfidf_matrix.npz"
VECTORIZER_FILE = OUTPUT_DIR / "tfidf_vectorizer.joblib"
METADATA_FILE = OUTPUT_DIR / "tfidf_metadata.csv"


# --------------------------------------------------
# TF-IDF FEATURE EXTRACTION
# --------------------------------------------------

def extract_tfidf():

    print("=" * 55)
    print("TF-IDF FEATURE EXTRACTION")
    print("=" * 55)

    if not INPUT_FILE.exists():
        print("ERROR: Cleaned dataset not found.")
        return

    df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")

    if df.empty:
        print("\nDataset is empty.")
        print("Collect and preprocess comments first.")
        return

    if "normalized_text" not in df.columns:
        print("ERROR: normalized_text column is missing.")
        return

    # Remove missing and empty text
    df = df.dropna(subset=["normalized_text"]).copy()

    df["normalized_text"] = (
        df["normalized_text"].astype(str).str.strip()
    )

    df = df[df["normalized_text"] != ""].copy()

    if df.empty:
        print("ERROR: No usable text remains.")
        return

    # Create TF-IDF vectorizer
    vectorizer = TfidfVectorizer(
        lowercase=False,
        token_pattern=r"(?u)\b\w+\b",
        ngram_range=(1, 2),
        min_df=1,
        max_df=1.0,
        sublinear_tf=True,
        max_features=20000
    )

    try:
        tfidf_matrix = vectorizer.fit_transform(
            df["normalized_text"]
        )
    except ValueError as error:
        print(f"TF-IDF extraction failed: {error}")
        return

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save sparse feature matrix
    save_npz(MATRIX_FILE, tfidf_matrix)

    # Save fitted vectorizer
    joblib.dump(vectorizer, VECTORIZER_FILE)

    # Save row metadata to maintain alignment
    metadata_columns = [
        col for col in [
            "comment_id",
            "platform",
            "source_name",
            "post_video_id",
            "language"
        ]
        if col in df.columns
    ]

    metadata = df[metadata_columns].reset_index(drop=True)
    metadata.insert(
        0,
        "tfidf_row",
        range(len(metadata))
    )

    metadata.to_csv(
        METADATA_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # Summary
    print("\nFEATURE EXTRACTION SUMMARY")
    print("-" * 40)
    print(f"Comments processed: {tfidf_matrix.shape[0]}")
    print(f"Features generated: {tfidf_matrix.shape[1]}")
    print(f"Matrix shape: {tfidf_matrix.shape}")
    print(f"Non-zero values: {tfidf_matrix.nnz}")

    print("\nSaved files:")
    print(MATRIX_FILE)
    print(VECTORIZER_FILE)
    print(METADATA_FILE)

    print("\nTF-IDF extraction completed successfully!")


if __name__ == "__main__":
    extract_tfidf()
