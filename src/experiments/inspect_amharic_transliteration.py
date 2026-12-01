from pathlib import Path
from collections import Counter
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

FILE = ROOT / "data" / "annotated" / "language_review_sample.csv"


def main():

    df = pd.read_csv(FILE, encoding="utf-8-sig")

    subset = df[
        (df["language_manual"] == "amharic")
        & (df["script_group"] == "Latin script")
    ]

    words = []

    print("=" * 75)
    print("AMHARIC LATIN-TRANSLITERATION VOCABULARY")
    print("=" * 75)

    print("\nNumber of comments:", len(subset))

    for _, row in subset.iterrows():

        text = str(row["comment_text"])

        tokens = re.findall(
            r"[a-zA-Z]+",
            text.lower()
        )

        words.extend(tokens)

        print("\nSource:", row["source_name"])
        print("Tokens:", tokens)

    counts = Counter(words)

    print("\n" + "=" * 75)
    print("MOST FREQUENT WORDS")
    print("=" * 75)

    for word, count in counts.most_common(60):
        print(f"{word:<20} {count}")

    print("\nUnique words:", len(counts))
    print("Total tokens:", len(words))


if __name__ == "__main__":
    main()