
from pathlib import Path
import unicodedata
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "data" / "processed" / "comments_cleaned.csv"
)


def contains_script(text, script_name):
    for char in str(text):
        name = unicodedata.name(char, "")

        if script_name in name:
            return True

    return False


def classify_script(text):

    text = str(text)

    has_ethiopic = contains_script(text, "ETHIOPIC")
    has_latin = contains_script(text, "LATIN")

    if has_ethiopic and has_latin:
        return "Mixed Ethiopic and Latin"

    if has_ethiopic:
        return "Ethiopic script"

    if has_latin:
        return "Latin script"

    return "Other / symbols / numbers"


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(
        INPUT_FILE,
        encoding="utf-8-sig"
    )

    df["script_group"] = df["comment_text"].apply(
        classify_script
    )

    print("=" * 60)
    print("ETHIOPIAN COMMENT LANGUAGE DISTRIBUTION INSPECTION")
    print("=" * 60)

    print("\n1. Overall script distribution")

    print(
        df["script_group"]
        .value_counts()
        .to_string()
    )

    print("\n2. Script distribution by source")

    print(
        pd.crosstab(
            df["source_name"],
            df["script_group"]
        ).to_string()
    )

    for group in [
        "Ethiopic script",
        "Latin script",
        "Mixed Ethiopic and Latin",
        "Other / symbols / numbers"
    ]:

        subset = df[df["script_group"] == group]

        print(f"\n3. Representative examples: {group}")
        print("-" * 60)

        if subset.empty:
            print("No records found.")
            continue

        samples = subset["comment_text"].drop_duplicates().head(15)

        for index, comment in enumerate(samples, start=1):
            print(f"{index}. {comment}")

    print("\n" + "=" * 60)
    print("INSPECTION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
