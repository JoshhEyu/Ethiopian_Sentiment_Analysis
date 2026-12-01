
import os
import json
from pathlib import Path
from dotenv import load_dotenv
from googleapiclient.discovery import build

load_dotenv()

API_KEY = os.getenv("YOUTUBE_API_KEY")

if not API_KEY:
    raise ValueError("YouTube API key not found.")

youtube = build("youtube", "v3", developerKey=API_KEY)

CHANNELS = {
    "EBC": "UCOhrz3uRCOHmK6ueUstw7_Q",
    "Fana": "UCZtXd8pSeqURf5MT2fqE51g",
    "ENA": "UCSjaw-eGJSkvcXHyTpQyT1Q",
}

MAX_VIDEOS_PER_CHANNEL = 500

all_videos = []

for source, channel_id in CHANNELS.items():

    print(f"\n{'=' * 60}")
    print(f"Discovering videos from {source}")
    print("=" * 60)

    channel_response = youtube.channels().list(
        part="contentDetails",
        id=channel_id
    ).execute()

    channel_items = channel_response.get("items", [])

    if not channel_items:
        print("Channel not found.")
        continue

    uploads_playlist = (
        channel_items[0]["contentDetails"]
        ["relatedPlaylists"]["uploads"]
    )

    next_page_token = None
    channel_videos = []

    while len(channel_videos) < MAX_VIDEOS_PER_CHANNEL:

        remaining = MAX_VIDEOS_PER_CHANNEL - len(channel_videos)

        response = youtube.playlistItems().list(
            part="snippet,contentDetails",
            playlistId=uploads_playlist,
            maxResults=min(50, remaining),
            pageToken=next_page_token
        ).execute()

        items = response.get("items", [])

        if not items:
            break

        for item in items:

            video_id = item["contentDetails"]["videoId"]

            video = {
                "source": source,
                "channel_id": channel_id,
                "video_id": video_id,
                "title": item["snippet"]["title"],
                "published_at": item["contentDetails"].get(
                    "videoPublishedAt",
                    item["snippet"]["publishedAt"]
                )
            }

            channel_videos.append(video)

        next_page_token = response.get("nextPageToken")

        if not next_page_token:
            break

    print("Videos discovered:", len(channel_videos))

    all_videos.extend(channel_videos)


# Inspect public video statistics in batches of 50
print("\nInspecting video statistics...")

for start in range(0, len(all_videos), 50):

    batch = all_videos[start:start + 50]

    ids = ",".join(v["video_id"] for v in batch)

    response = youtube.videos().list(
        part="statistics",
        id=ids
    ).execute()

    stats = {
        item["id"]: item.get("statistics", {})
        for item in response.get("items", [])
    }

    for video in batch:

        video_stats = stats.get(video["video_id"], {})

        video["comment_count"] = int(
            video_stats.get("commentCount", 0)
        )

# Sort by reported comment count
all_videos.sort(
    key=lambda x: x["comment_count"],
    reverse=True
)

output_dir = Path("data/processed")
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "expanded_video_discovery.json"

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(
        all_videos,
        f,
        ensure_ascii=False,
        indent=4
    )

# Print summary
print("\n" + "=" * 60)
print("EXPANDED VIDEO DISCOVERY RESULTS")
print("=" * 60)

for source in CHANNELS:

    selected = [
        v for v in all_videos
        if v["source"] == source
    ]

    total_comments = sum(
        v["comment_count"] for v in selected
    )

    print(f"\n{source}")
    print("Videos:", len(selected))
    print("Reported comments:", total_comments)

print("\nTOP 15 VIDEOS BY COMMENT COUNT")
print("=" * 60)

for video in all_videos[:15]:

    print(
        f"\nSource: {video['source']}"
        f"\nTitle: {video['title']}"
        f"\nVideo ID: {video['video_id']}"
        f"\nReported comments: {video['comment_count']}"
    )

print("\nSaved to:", output_file)
print("Total videos discovered:", len(all_videos))
