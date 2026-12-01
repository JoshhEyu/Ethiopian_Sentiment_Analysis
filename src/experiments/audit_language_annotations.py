
import pandas as pd

INPUT_FILE = r"data\annotated\language_review_sample.csv"

df = pd.read_csv(INPUT_FILE)

# Select comments that deserve closer manual review.
mask = (
    df["language_manual"].isin(["unknown", "mixed"])
    | (
        (df["script_group"] == "Latin script")
        & (df["language_manual"] == "amharic")
    )
    | (
        (df["script_group"] == "Mixed Ethiopic and Latin")
        & df["language_manual"].isin(["amharic", "mixed"])
    )
    | (
        (df["script_group"] == "Ethiopic script")
        & (df["language_manual"] != "amharic")
    )
)

audit = df.loc[mask].copy()

print("=" * 75)
print("MANUAL LANGUAGE ANNOTATION AUDIT")
print("=" * 75)

print(f"\nTotal annotated comments: {len(df)}")
print(f"Comments selected for review: {len(audit)}")

print("\nREVIEW COUNTS BY LANGUAGE LABEL:")
print(audit["language_manual"].value_counts(dropna=False))

print("\nREVIEW COUNTS BY SCRIPT GROUP:")
print(pd.crosstab(
    audit["script_group"],
    audit["language_manual"],
    margins=True
))

print("\n" + "=" * 75)
print("COMMENTS REQUIRING REVIEW")
print("=" * 75)

for _, row in audit.iterrows():
    print("\n" + "-" * 75)
    print("Comment ID:", row["comment_id"])
    print("Source:", row["source_name"])
    print("Script group:", row["script_group"])
    print("Current label:", row["language_manual"])
    print("Review notes:", row["review_notes"])
    print("Comment:", row["comment_text"])

print("\n" + "=" * 75)
print("AUDIT COMPLETE — ORIGINAL CSV WAS NOT MODIFIED")
print("=" * 75)
