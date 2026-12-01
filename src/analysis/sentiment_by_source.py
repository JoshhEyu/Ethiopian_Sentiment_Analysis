from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "annotated"
    / "sentiment_review_sample.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "tables"

SENTIMENT_ORDER = [
    "positive",
    "negative",
    "neutral",
    "mixed",
    "unclear",
]


def main():
    print("=" * 65)
    print("SENTIMENT DISTRIBUTION BY MEDIA SOURCE")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    data = pd.read_csv(INPUT_FILE)

    required_columns = {
        "comment_id",
        "source_name",
        "sentiment_manual",
        "sentiment_status",
    }

    missing = required_columns - set(data.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    reviewed = data[data["sentiment_status"] == "reviewed"].copy()

    if reviewed.empty:
        raise ValueError("No reviewed comments found.")

    if reviewed["comment_id"].duplicated().any():
        raise ValueError("Duplicate comment IDs found in reviewed sample.")

    counts = pd.crosstab(
        reviewed["source_name"],
        reviewed["sentiment_manual"],
    )

    counts = counts.reindex(columns=SENTIMENT_ORDER, fill_value=0)

    percentages = counts.div(counts.sum(axis=1), axis=0) * 100

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    counts_path = OUTPUT_DIR / "sentiment_by_source_counts.csv"
    percentages_path = OUTPUT_DIR / "sentiment_by_source_percentages.csv"

    counts.to_csv(counts_path, index=True)
    percentages.round(2).to_csv(percentages_path, index=True)

    print(f"\nReviewed comments: {len(reviewed)}")
    print(f"Sources: {reviewed['source_name'].nunique()}")

    print("\nSentiment counts by source:")
    print(counts.to_string())

    print("\nSentiment percentages by source:")
    print(percentages.round(2).to_string())

    print(f"\nSaved: {counts_path}")
    print(f"Saved: {percentages_path}")

    print("\nAnalysis completed successfully.")


if __name__ == "__main__":
    main()
