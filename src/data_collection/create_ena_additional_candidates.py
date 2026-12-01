
import json
import pandas as pd
from pathlib import Path

INPUT_FILE = Path(
    "data/processed/expanded_video_discovery.json"
)

USED_FILE = Path(
    "data/processed/balanced_video_shortlist.csv"
)

OUTPUT_FILE = Path(
    "data/processed/ena_additional_candidates.csv"
)

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    videos = json.load(file)

all_videos = pd.DataFrame(videos)

used_videos = pd.read_csv(USED_FILE)

# Keep ENA videos only
ena = all_videos[
    all_videos["source"] == "ENA"
].copy()

# Exclude videos already in our original shortlist
used_ids = set(
    used_videos.loc[
        used_videos["source"] == "ENA",
        "video_id"
    ].astype(str)
)

ena["video_id"] = ena["video_id"].astype(str)

additional = ena[
    ~ena["video_id"].isin(used_ids)
].copy()

# Remove duplicates and prioritize reported comment counts
additional = additional.drop_duplicates(
    subset=["video_id"]
)

additional = additional.sort_values(
    "comment_count",
    ascending=False
)

# Select the next 100 candidates
additional = additional.head(100)

additional.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

print("=" * 55)
print("ADDITIONAL ENA VIDEO CANDIDATES")
print("=" * 55)

print(f"Original ENA videos: {len(ena)}")
print(f"Already shortlisted: {len(used_ids)}")
print(f"Additional candidates: {len(additional)}")

print(
    "Reported comments available:",
    additional["comment_count"].sum()
)

print("\nTop 10 additional candidates:")

print(
    additional[
        ["title", "video_id", "comment_count"]
    ].head(10).to_string(index=False)
)

print(f"\nSaved to: {OUTPUT_FILE}")
