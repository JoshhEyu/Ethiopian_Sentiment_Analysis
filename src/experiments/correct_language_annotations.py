
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# FILE PATHS
# --------------------------------------------------

path = Path("data/annotated/language_review_sample.csv")

if not path.exists():
    raise FileNotFoundError(f"File not found: {path}")

df = pd.read_csv(path)

required_columns = {
    "comment_id",
    "language_manual",
    "review_notes",
}

if not required_columns.issubset(df.columns):
    raise ValueError("Required columns are missing from the CSV.")

if len(df) != 180:
    raise ValueError(
        f"Expected 180 rows, but found {len(df)}. "
        "No changes made."
    )


# --------------------------------------------------
# MANUAL LANGUAGE CORRECTIONS
# --------------------------------------------------

corrections = {
    # Ambiguous single-word transliterations
    "UgwWqL0uFcd1bNPrxJN4AaABAg": (
        "unknown",
        "Single ambiguous word; insufficient context "
        "for reliable language identification."
    ),

    "Ugyg_pBshgm_hyAcHk54AaABAg": (
        "unknown",
        "Single ambiguous word; insufficient context "
        "for reliable language identification."
    ),

    # Arabic-language comment
    "UgyKqjRt3Avuh7azDP94AaABAg": (
        "arabic",
        "Arabic-language comment; identifiable despite "
        "the presence of emoji."
    ),

    # Amharic with acronyms or names, not substantial English
    "Ugy43vwjpDDZ-7eTDVJ4AaABAg": (
        "amharic",
        "Main language is Amharic; COP 32 is an acronym "
        "and event name."
    ),

    "Ugw1D7q51j_EfBOS4xd4AaABAg": (
        "amharic",
        "Main language is Amharic; ETV is an acronym."
    ),

    "Ugxbpi1fUGYlHzXgfdh4AaABAg": (
        "amharic",
        "Main language is Amharic; English acronyms and "
        "document references do not make it mixed."
    ),

    # Amharic combined with substantial English
    "UgxXFr7WVt76-bd9lt94AaABAg": (
        "mixed",
        "Amharic with a substantial English explanatory "
        "sentence."
    ),

    "UgxLbbTMygB-iIcrNZ54AaABAg": (
        "mixed",
        "Amharic followed by a separate English sentence."
    ),

    "UgxosBQ6WbIaaht-3Ll4AaABAg": (
        "mixed",
        "Contains meaningful English and Amharic phrases."
    ),

    "UgxTkA4SVEwpYVo4mgl4AaABAg": (
        "mixed",
        "Contains substantial English text alongside Amharic."
    ),
}


# --------------------------------------------------
# VALIDATE COMMENT IDS BEFORE CHANGING ANYTHING
# --------------------------------------------------

if df["comment_id"].duplicated().any():
    raise ValueError(
        "Duplicate comment IDs found. No changes made."
    )

available_ids = set(df["comment_id"].astype(str))
missing_ids = set(corrections) - available_ids

if missing_ids:
    raise ValueError(
        "Some correction IDs were not found. "
        "No changes made:\n" + "\n".join(sorted(missing_ids))
    )


# --------------------------------------------------
# CREATE BACKUP
# --------------------------------------------------

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

backup_path = path.with_name(
    f"language_review_sample_backup_{timestamp}.csv"
)

shutil.copy2(path, backup_path)


# --------------------------------------------------
# APPLY CORRECTIONS
# --------------------------------------------------

print("=" * 60)
print("APPLIED LANGUAGE CORRECTIONS")
print("=" * 60)

for comment_id, (new_label, new_note) in corrections.items():
    mask = df["comment_id"].astype(str) == comment_id

    old_label = df.loc[mask, "language_manual"].iloc[0]

    df.loc[mask, "language_manual"] = new_label
    df.loc[mask, "review_notes"] = new_note

    print(f"{comment_id}")
    print(f"  {old_label} -> {new_label}")


# --------------------------------------------------
# SAVE UPDATED SAMPLE
# --------------------------------------------------

df.to_csv(path, index=False, encoding="utf-8-sig")


# --------------------------------------------------
# VERIFY RESULTS
# --------------------------------------------------

verified = pd.read_csv(path)

print("\n" + "=" * 60)
print("LANGUAGE ANNOTATIONS CORRECTED")
print("=" * 60)

print(f"Total rows: {len(verified)}")
print(f"Unique comment IDs: {verified['comment_id'].nunique()}")
print(f"Missing language labels: {verified['language_manual'].isna().sum()}")

print("\nUPDATED LANGUAGE DISTRIBUTION:")
print(
    verified["language_manual"]
    .value_counts(dropna=False)
    .to_string()
)

print("\nUPDATED SCRIPT GROUP BY LANGUAGE:")
print(
    pd.crosstab(
        verified["script_group"],
        verified["language_manual"],
        margins=True
    ).to_string()
)

print("\nBackup created:")
print(backup_path)

print("\nOriginal raw and cleaned datasets were not modified.")
print("=" * 60)
