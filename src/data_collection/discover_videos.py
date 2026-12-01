
import os
import json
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

all_videos = []

for source, channel_id in CHANNELS.items():
    print(f"\n{'=' * 50}")
    print(f"Discovering videos from {source}")
    print("=" * 50)

    # Get the channel's uploads playlist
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

    # Retrieve the latest 10 uploaded videos
    playlist_response = youtube.playlistItems().list(
        part="snippet,contentDetails",
        playlistId=uploads_playlist,
        maxResults=10
    ).execute()

    videos = playlist_response.get("items", [])

    for item in videos:
        video_id = item["contentDetails"]["videoId"]
        title = item["snippet"]["title"]
        published_at = item["snippet"]["publishedAt"]

        video = {
            "source": source,
            "channel_id": channel_id,
            "video_id": video_id,
            "title": title,
            "published_at": published_at
        }

        all_videos.append(video)

        print(f"\nTitle: {title}")
        print(f"Video ID: {video_id}")
        print(f"Published: {published_at}")

# Save discovery results
os.makedirs("data/processed", exist_ok=True)

output_file = "data/processed/discovered_videos.json"

with open(output_file, "w", encoding="utf-8") as file:
    json.dump(all_videos, file, ensure_ascii=False, indent=4)

print("\n" + "=" * 50)
print("VIDEO DISCOVERY COMPLETED")
print("Total videos discovered:", len(all_videos))
print("Saved to:", output_file)
