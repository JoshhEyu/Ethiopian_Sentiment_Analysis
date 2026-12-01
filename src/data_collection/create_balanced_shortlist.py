
import json
import pandas as pd
from pathlib import Path

INPUT_FILE = Path("data/processed/expanded_video_discovery.json")
OUTPUT_FILE = Path("data/processed/balanced_video_shortlist.csv")

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    videos = json.load(file)

df = pd.DataFrame(videos)

df = df.drop_duplicates(subset=["video_id"])

# Sort videos within each source by reported comment count
df = df.sort_values(
    ["source", "comment_count"],
    ascending=[True, False]
)

# Select the top 50 candidates per source
balanced = (
    df.groupby("source", group_keys=False)
    .head(50)
)

balanced.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("=" * 55)
print("BALANCED VIDEO CANDIDATE LIST")
print("=" * 55)

print(f"Total candidates: {len(balanced)}")

print("\nCandidates by source:")
print(
    balanced.groupby("source")["comment_count"]
    .agg(["count", "sum", "mean"])
)

print(f"\nSaved to: {OUTPUT_FILE}")
