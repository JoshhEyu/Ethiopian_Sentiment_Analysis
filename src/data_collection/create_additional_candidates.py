
import json
import pandas as pd
from pathlib import Path

INPUT = Path(
    "data/processed/expanded_video_discovery.json"
)

USED = Path(
    "data/processed/balanced_video_shortlist.csv"
)

OUTPUT = Path(
    "data/processed/additional_candidates.csv"
)

with open(INPUT, "r", encoding="utf-8") as f:
    videos = pd.DataFrame(json.load(f))

used = pd.read_csv(USED)

used_ids = set(used["video_id"].astype(str))

videos["video_id"] = videos["video_id"].astype(str)

# Focus on EBC and Fana
candidates = videos[
    videos["source"].isin(["EBC", "Fana"])
].copy()

# Exclude previously shortlisted videos
candidates = candidates[
    ~candidates["video_id"].isin(used_ids)
]

candidates = candidates.drop_duplicates(
    subset=["video_id"]
)

# Prioritize videos with higher reported comment counts
candidates = candidates.sort_values(
    ["source", "comment_count"],
    ascending=[True, False]
)

# Select up to 100 per source
candidates = (
    candidates.groupby("source", group_keys=False)
    .head(100)
)

candidates.to_csv(
    OUTPUT,
    index=False,
    encoding="utf-8-sig"
)

print("=" * 55)
print("ADDITIONAL EBC AND FANA CANDIDATES")
print("=" * 55)

print(
    candidates.groupby("source")["comment_count"]
    .agg(["count", "sum", "mean"])
)

print("\nTop candidates:")
print(
    candidates[
        ["source", "title", "video_id", "comment_count"]
    ].head(20).to_string(index=False)
)

print(f"\nSaved to: {OUTPUT}")
