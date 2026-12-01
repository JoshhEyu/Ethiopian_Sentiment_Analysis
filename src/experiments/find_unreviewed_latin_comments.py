
import pandas as pd
import unicodedata
from pathlib import Path

CLEANED_FILE = "data/processed/comments_cleaned.csv"
OLD_SAMPLE = "data/annotated/language_review_sample.csv"
NEW_SAMPLE = "data/annotated/latin_language_review_sample.csv"
SEEN_FILE = Path("data/annotated/latin_review_seen_ids.txt")

cleaned = pd.read_csv(CLEANED_FILE).fillna("")

# Load manually reviewed IDs from both samples.
reviewed_ids = set()

for path in [OLD_SAMPLE, NEW_SAMPLE]:
    try:
        sample = pd.read_csv(path).fillna("")
        reviewed_ids.update(sample["comment_id"].astype(str))
    except FileNotFoundError:
        print(f"Warning: {path} not found")

# Load every ID already displayed in previous batches.
SEEN_FILE.parent.mkdir(parents=True, exist_ok=True)

if SEEN_FILE.exists():
    seen_ids = set(SEEN_FILE.read_text(encoding="utf-8").splitlines())
else:
    seen_ids = set()

def is_latin_only(text):
    names = [unicodedata.name(c, "") for c in str(text)]
    has_latin = any("LATIN" in name for name in names)
    has_ethiopic = any("ETHIOPIC" in name for name in names)
    return has_latin and not has_ethiopic

cleaned["latin_only"] = cleaned["comment_text"].apply(is_latin_only)

remaining = cleaned[
    cleaned["latin_only"]
    & ~cleaned["comment_id"].astype(str).isin(reviewed_ids)
    & ~cleaned["comment_id"].astype(str).isin(seen_ids)
].copy()

print("Unreviewed Latin-only comments:", len(remaining))

new_ids = []

for source in ["EBC", "ENA", "Fana"]:
    group = remaining[remaining["source_name"] == source]

    batch = group.sample(
        n=min(10, len(group)),
        random_state=48
    )

    print("\n" + "=" * 70)
    print(f"{source} — LATIN-SCRIPT REVIEW")
    print("=" * 70)

    for i, (_, row) in enumerate(batch.iterrows(), start=1):
        comment_id = str(row["comment_id"])
        new_ids.append(comment_id)

        print(f"\n{i}. Comment ID: {comment_id}")
        print("Comment:", row["comment_text"])

# Save displayed IDs automatically.
with SEEN_FILE.open("a", encoding="utf-8") as f:
    for comment_id in new_ids:
        f.write(comment_id + "\n")

print(f"\nSaved {len(new_ids)} IDs to {SEEN_FILE}")
