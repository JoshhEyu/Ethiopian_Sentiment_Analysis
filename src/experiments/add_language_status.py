
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

path = Path("data/annotated/language_review_sample.csv")

if not path.exists():
    raise FileNotFoundError(f"File not found: {path}")

df = pd.read_csv(path)

required_columns = {
    "comment_id",
    "comment_text",
    "language_manual",
}

if not required_columns.issubset(df.columns):
    raise ValueError("Required columns are missing.")

if len(df) != 180:
    raise ValueError(f"Expected 180 rows, found {len(df)}.")

if df["comment_id"].duplicated().any():
    raise ValueError("Duplicate comment IDs found.")

# Classify the status of each language annotation.
def determine_language_status(row):
    language = str(row["language_manual"]).strip().lower()
    comment = str(row["comment_text"]).strip()

    if language == "mixed":
        return "multilingual"

    if language == "unknown":
        # Emoji-only, numbers, punctuation, or timestamps
        # have no identifiable natural-language content.
        has_letters = any(char.isalpha() for char in comment)

        if not has_letters:
            return "non_linguistic"

        return "insufficient_context"

    return "identified"


df["language_status"] = df.apply(
    determine_language_status,
    axis=1
)

# Create backup before updating the original file.
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

backup_path = path.with_name(
    f"language_review_sample_backup_{timestamp}.csv"
)

shutil.copy2(path, backup_path)

# Save updated annotations.
df.to_csv(path, index=False, encoding="utf-8-sig")

# Verify saved file.
verified = pd.read_csv(path)

print("=" * 60)
print("LANGUAGE STATUS COLUMN ADDED")
print("=" * 60)

print(f"Total rows: {len(verified)}")
print(f"Unique comment IDs: {verified['comment_id'].nunique()}")
print(f"Missing language labels: {verified['language_manual'].isna().sum()}")
print(f"Missing language statuses: {verified['language_status'].isna().sum()}")

print("\nLANGUAGE STATUS DISTRIBUTION:")
print(verified["language_status"].value_counts().to_string())

print("\nLANGUAGE LABEL BY STATUS:")
print(
    pd.crosstab(
        verified["language_manual"],
        verified["language_status"],
        margins=True
    ).to_string()
)

print("\nBACKUP CREATED:")
print(backup_path)

print("\nOriginal raw and cleaned datasets were not modified.")
print("=" * 60)
