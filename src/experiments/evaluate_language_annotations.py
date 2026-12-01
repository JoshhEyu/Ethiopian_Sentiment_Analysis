
from pathlib import Path

import pandas as pd

path = Path("data/annotated/language_review_sample.csv")

if not path.exists():
    raise FileNotFoundError(f"File not found: {path}")

df = pd.read_csv(path)

required_columns = {
    "comment_id",
    "source_name",
    "script_group",
    "comment_text",
    "language_manual",
    "language_status",
}

missing_columns = required_columns - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Missing required columns: {sorted(missing_columns)}"
    )

print("=" * 65)
print("LANGUAGE ANNOTATION QUALITY EVALUATION")
print("=" * 65)

# 1. Dataset integrity
print("\n1. DATASET INTEGRITY")
print("-" * 65)

print(f"Total rows: {len(df)}")
print(f"Unique comment IDs: {df['comment_id'].nunique()}")
print(f"Duplicate IDs: {df['comment_id'].duplicated().sum()}")
print(f"Missing comment text: {df['comment_text'].isna().sum()}")
print(f"Missing language labels: {df['language_manual'].isna().sum()}")
print(f"Missing language statuses: {df['language_status'].isna().sum()}")

# 2. Language distribution by source
print("\n2. LANGUAGE DISTRIBUTION BY SOURCE")
print("-" * 65)

print(
    pd.crosstab(
        df["source_name"],
        df["language_manual"],
        margins=True
    ).to_string()
)

# 3. Language status by source
print("\n3. LANGUAGE STATUS BY SOURCE")
print("-" * 65)

print(
    pd.crosstab(
        df["source_name"],
        df["language_status"],
        margins=True
    ).to_string()
)

# 4. Language distribution by script group
print("\n4. LANGUAGE DISTRIBUTION BY SCRIPT GROUP")
print("-" * 65)

print(
    pd.crosstab(
        df["script_group"],
        df["language_manual"],
        margins=True
    ).to_string()
)

# 5. Language status by script group
print("\n5. LANGUAGE STATUS BY SCRIPT GROUP")
print("-" * 65)

print(
    pd.crosstab(
        df["script_group"],
        df["language_status"],
        margins=True
    ).to_string()
)

# 6. Annotation coverage
print("\n6. ANNOTATION COVERAGE")
print("-" * 65)

identified = df["language_status"].isin(
    ["identified", "multilingual"]
).sum()

non_linguistic = (
    df["language_status"] == "non_linguistic"
).sum()

insufficient = (
    df["language_status"] == "insufficient_context"
).sum()

print(f"Identified or multilingual: {identified} ({identified / len(df) * 100:.1f}%)")
print(f"Non-linguistic: {non_linguistic} ({non_linguistic / len(df) * 100:.1f}%)")
print(f"Insufficient context: {insufficient} ({insufficient / len(df) * 100:.1f}%)")

# 7. Check consistency between labels and statuses
print("\n7. LABEL-STATUS CONSISTENCY")
print("-" * 65)

expected_status = {
    "amharic": "identified",
    "tigrinya": "identified",
    "afaan_oromoo": "identified",
    "somali": "identified",
    "english": "identified",
    "arabic": "identified",
    "mixed": "multilingual",
    "unknown": None,
}

inconsistencies = []

for _, row in df.iterrows():
    label = str(row["language_manual"]).strip().lower()
    status = str(row["language_status"]).strip().lower()

    expected = expected_status.get(label)

    if expected is not None and status != expected:
        inconsistencies.append(
            (row["comment_id"], label, status, expected)
        )

    if label == "unknown" and status not in [
        "non_linguistic",
        "insufficient_context",
    ]:
        inconsistencies.append(
            (row["comment_id"], label, status, "non_linguistic or insufficient_context")
        )

print(f"Consistency issues found: {len(inconsistencies)}")

for item in inconsistencies:
    print(item)

# 8. Final assessment
print("\n8. FINAL ASSESSMENT")
print("-" * 65)

checks = {
    "Expected 180 rows": len(df) == 180,
    "All comment IDs unique": df["comment_id"].is_unique,
    "No missing language labels": df["language_manual"].notna().all(),
    "No missing language statuses": df["language_status"].notna().all(),
    "No label-status inconsistencies": len(inconsistencies) == 0,
}

for check, passed in checks.items():
    print(f"{'PASS' if passed else 'REVIEW'}: {check}")

print("\nNo dataset files were modified.")
print("=" * 65)
