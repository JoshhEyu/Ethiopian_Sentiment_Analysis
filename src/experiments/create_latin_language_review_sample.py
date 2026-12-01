
from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "comments_cleaned.csv"
EXISTING_FILE = ROOT / "data" / "annotated" / "language_review_sample.csv"
OUTPUT_FILE = ROOT / "data" / "annotated" / "latin_language_review_sample.csv"

SAMPLE_PER_SOURCE = 60
RANDOM_SEED = 42


def classify_script(text):
    text = str(text)

    has_latin = bool(re.search(r"[A-Za-z]", text))
    has_ethiopic = any(
        "\u1200" <= char <= "\u137F"
        for char in text
    )

    if has_latin and has_ethiopic:
        return "mixed_ethiopic_latin"

    if has_latin:
        return "latin_only"

    return "other"


def main():

    df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")
    existing = pd.read_csv(EXISTING_FILE, encoding="utf-8-sig")

    required = {"comment_id", "comment_text", "source_name"}

    if not required.issubset(df.columns):
        raise ValueError("Cleaned dataset is missing required columns.")

    already_reviewed = set(existing["comment_id"].astype(str))

    df["comment_id"] = df["comment_id"].astype(str)

    df = df[
        ~df["comment_id"].isin(already_reviewed)
    ].copy()

    df["script_group_review"] = df["comment_text"].apply(
        classify_script
    )

    candidates = df[
        df["script_group_review"].isin(
            ["latin_only", "mixed_ethiopic_latin"]
        )
    ].copy()

    selected = []

    for source in ["EBC", "ENA", "Fana"]:

        source_data = candidates[
            candidates["source_name"] == source
        ]

        groups = []

        for group in ["latin_only", "mixed_ethiopic_latin"]:

            subset = source_data[
                source_data["script_group_review"] == group
            ]

            groups.append(
                subset.sample(
                    n=min(len(subset), SAMPLE_PER_SOURCE // 2),
                    random_state=RANDOM_SEED
                )
            )

        source_sample = pd.concat(groups)

        remaining = SAMPLE_PER_SOURCE - len(source_sample)

        if remaining > 0:

            unused = source_data[
                ~source_data["comment_id"].isin(
                    source_sample["comment_id"]
                )
            ]

            extra = unused.sample(
                n=min(len(unused), remaining),
                random_state=RANDOM_SEED
            )

            source_sample = pd.concat(
                [source_sample, extra]
            )

        selected.append(source_sample)

    sample = pd.concat(selected).reset_index(drop=True)

    output_columns = [
        "comment_id",
        "source_name",
        "script_group_review",
        "comment_text",
    ]

    sample = sample[output_columns]

    sample["language_manual"] = ""
    sample["review_notes"] = ""

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    sample.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("=" * 65)
    print("EXPANDED LATIN LANGUAGE REVIEW SAMPLE")
    print("=" * 65)

    print("\nTotal selected:", len(sample))

    print("\nDistribution by source:")
    print(sample["source_name"].value_counts().to_string())

    print("\nDistribution by script group:")
    print(
        pd.crosstab(
            sample["source_name"],
            sample["script_group_review"],
            margins=True
        ).to_string()
    )

    print("\nMissing comment IDs:", sample["comment_id"].isna().sum())
    print("Duplicate IDs:", sample["comment_id"].duplicated().sum())

    print("\nOutput:", OUTPUT_FILE)

    print("\nOriginal datasets and annotations were not modified.")


if __name__ == "__main__":
    main()
