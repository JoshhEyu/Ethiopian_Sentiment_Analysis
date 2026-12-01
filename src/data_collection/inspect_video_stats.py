
import json
import csv
from pathlib import Path
from dotenv import load_dotenv
from googleapiclient.discovery import build
import os

load_dotenv()

api_key = os.getenv("YOUTUBE_API_KEY")
if not api_key:
    raise ValueError("YouTube API key not found in .env")

input_file = Path("data/processed/discovered_videos.json")
output_file = Path("data/processed/video_comment_stats.csv")

with open(input_file, encoding="utf-8") as f:
    videos = json.load(f)

youtube = build("youtube", "v3", developerKey=api_key)

rows = []

for start in range(0, len(videos), 50):
    batch = videos[start:start + 50]
    ids = ",".join(v["video_id"] for v in batch)

    response = youtube.videos().list(
        part="statistics",
        id=ids
    ).execute()

    stats = {
        item["id"]: item.get("statistics", {}).get("commentCount")
        for item in response.get("items", [])
    }

    for video in batch:
        count = stats.get(video["video_id"])
        rows.append({
            "source": video["source"],
            "video_id": video["video_id"],
            "title": video["title"],
            "comment_count": count if count is not None else "unknown"
        })

with open(output_file, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

print("\nVIDEO COMMENT STATISTICS")
print("=" * 50)

for source in ["EBC", "Fana", "ENA"]:
    selected = [r for r in rows if r["source"] == source]
    known = [int(r["comment_count"]) for r in selected
             if r["comment_count"] != "unknown"]

    print(f"\n{source}:")
    print(f"Videos checked: {len(selected)}")
    print(f"Videos with known counts: {len(known)}")
    print(f"Total reported comments: {sum(known)}")

print(f"\nSaved to: {output_file}")
