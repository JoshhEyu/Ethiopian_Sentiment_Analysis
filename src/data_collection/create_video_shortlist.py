import json
import pandas as pd
from pathlib import Path

INPUT_FILE = Path("data/processed/expanded_video_discovery.json")
OUTPUT_FILE = Path("data/processed/video_shortlist.csv")

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    videos = json.load(file)

df = pd.DataFrame(videos)

# Remove duplicate video IDs
df = df.drop_duplicates(subset=["video_id"])

# Sort by reported comment count
df = df.sort_values(
    by="comment_count",
    ascending=False
)

# Keep the top 100 candidates
shortlist = df.head(100)

# Save shortlist
shortlist.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("=" * 55)
print("VIDEO SHORTLIST GENERATED")
print("=" * 55)

print(f"Total discovered videos: {len(videos)}")
print(f"Unique videos: {len(df)}")
print(f"Shortlisted videos: {len(shortlist)}")

print("\nShortlist by source:")
print(shortlist["source"].value_counts())

print("\nTop 10 candidate videos:")
print(
    shortlist[
        ["source", "title", "video_id", "comment_count"]
    ].head(10).to_string(index=False)
)

print(f"\nSaved to: {OUTPUT_FILE}")