
from pathlib import Path
import random
import unicodedata
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT = ROOT / "data" / "processed" / "comments_cleaned.csv"
OUTPUT = ROOT / "data" / "annotated" / "language_review_sample.csv"

df = pd.read_csv(INPUT)

def classify_script(text):
    text = str(text)

    has_ethiopic = any(
        "ETHIOPIC" in unicodedata.name(char, "")
        for char in text
    )

    has_latin = any(
        "LATIN" in unicodedata.name(char, "")
        for char in text
    )

    if has_ethiopic and has_latin:
        return "Mixed Ethiopic and Latin"
    elif has_ethiopic:
        return "Ethiopic script"
    elif has_latin:
        return "Latin script"
    else:
        return "Other / symbols / numbers"


df["script_group"] = df["comment_text"].apply(classify_script)

sample_parts = []

for source in sorted(df["source_name"].dropna().unique()):
    source_df = df[df["source_name"] == source]

    for group in df["script_group"].unique():
        group_df = source_df[
            source_df["script_group"] == group
        ]

        if group_df.empty:
            continue

        sample = group_df.sample(
            n=min(15, len(group_df)),
            random_state=42
        )

        sample_parts.append(sample)

result = pd.concat(sample_parts, ignore_index=True)

result = result[
    [
        "comment_id",
        "source_name",
        "script_group",
        "comment_text"
    ]
].copy()

result["language_manual"] = ""
result["review_notes"] = ""

result.to_csv(OUTPUT, index=False, encoding="utf-8-sig")

print("=" * 60)
print("LANGUAGE REVIEW SAMPLE CREATED")
print("=" * 60)

print("Total comments selected:", len(result))
print("\nDistribution:")
print(
    result.groupby(
        ["source_name", "script_group"]
    ).size().to_string()
)

print("\nOutput:", OUTPUT)
