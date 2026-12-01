
from pathlib import Path
import pandas as pd

from preprocess_comments import normalize_text

ROOT = Path(__file__).resolve().parents[2]
RAW_FILE = ROOT / "data" / "raw" / "comments_raw.csv"

df = pd.read_csv(RAW_FILE, encoding="utf-8-sig")

print("=" * 60)
print("PREPROCESSING DIAGNOSTIC")
print("=" * 60)

print("Original records:", len(df))

# Stage 1: Missing original text
missing = df["comment_text"].isna()
print("\n1. Missing original text:", missing.sum())

df = df.dropna(subset=["comment_text"]).copy()
df["comment_text"] = df["comment_text"].astype(str)

# Stage 2: Normalize
df["normalized_text"] = df["comment_text"].apply(
    normalize_text
)

empty = df["normalized_text"].str.strip().eq("")
print("2. Empty after normalization:", empty.sum())

print("\nExamples of comments becoming empty:")
print(
    df.loc[empty, "comment_text"]
    .head(15)
    .to_string(index=False)
)

df = df[~empty].copy()

# Stage 3: Duplicate IDs
duplicate_ids = df.duplicated(
    subset=["platform", "comment_id"]
)

print("\n3. Duplicate comment IDs:", duplicate_ids.sum())

df = df.drop_duplicates(
    subset=["platform", "comment_id"]
)

# Stage 4: Identical text in same video
duplicate_text = df.duplicated(
    subset=[
        "normalized_text",
        "platform",
        "source_name",
        "post_video_id"
    ]
)

print(
    "4. Identical normalized comments "
    "within the same video:",
    duplicate_text.sum()
)

print("\nExamples of repeated comments:")
print(
    df.loc[
        duplicate_text,
        ["source_name", "post_video_id", "comment_text"]
    ].head(15).to_string(index=False)
)

print("\n" + "=" * 60)
print("DIAGNOSTIC COMPLETE")
print("=" * 60)
