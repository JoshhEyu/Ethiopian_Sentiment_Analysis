
from pathlib import Path
from collections import Counter
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "data" / "processed" / "comments_cleaned.csv"

df = pd.read_csv(INPUT)

def extract_latin_words(text):
    if pd.isna(text):
        return []
    return re.findall(r"[a-zA-Z]+", str(text).lower())

print("=" * 65)
print("LATIN-SCRIPT LANGUAGE INVESTIGATION")
print("=" * 65)

for source in sorted(df["source_name"].dropna().unique()):
    source_df = df[df["source_name"] == source]

    words = []
    for comment in source_df["comment_text"]:
        words.extend(extract_latin_words(comment))

    print(f"\nSOURCE: {source}")
    print("-" * 50)
    print("Top 40 Latin words:")

    for word, count in Counter(words).most_common(40):
        print(f"{word:<20} {count}")

print("\n\nREPRESENTATIVE LATIN-SCRIPT COMMENTS")
print("=" * 65)

for source in sorted(df["source_name"].dropna().unique()):
    source_df = df[df["source_name"] == source]

    selected = source_df[
        source_df["comment_text"].astype(str).str.contains(
            r"[A-Za-z]", regex=True
        )
    ]

    print(f"\nSOURCE: {source}")
    for comment in selected["comment_text"].head(10):
        print("-", comment)

print("\nINVESTIGATION COMPLETED")
