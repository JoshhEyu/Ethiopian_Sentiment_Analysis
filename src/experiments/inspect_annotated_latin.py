
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "data" / "annotated" / "language_review_sample.csv"
)


def main():

    df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")

    latin = df[df["script_group"] == "Latin script"].copy()

    print("=" * 75)
    print("MANUAL LANGUAGE REVIEW: LATIN-SCRIPT COMMENTS")
    print("=" * 75)

    print("\nTotal Latin-script comments:", len(latin))

    for language in sorted(latin["language_manual"].unique()):

        subset = latin[
            latin["language_manual"] == language
        ]

        print("\n" + "=" * 75)
        print(f"MANUAL LANGUAGE: {language.upper()}")
        print("Number of comments:", len(subset))
        print("=" * 75)

        for _, row in subset.iterrows():

            print("\nComment ID:", row["comment_id"])
            print("Source:", row["source_name"])
            print("Comment:", row["comment_text"])

            if pd.notna(row["review_notes"]):
                print("Review note:", row["review_notes"])


if __name__ == "__main__":
    main()
