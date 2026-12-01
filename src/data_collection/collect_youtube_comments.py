
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError


# ==========================================
# CONFIGURATION
# ==========================================

load_dotenv()

API_KEY = os.getenv("YOUTUBE_API_KEY")

INPUT_FILE = Path(
    "data/processed/balanced_video_shortlist.csv"
)

OUTPUT_FILE = Path(
    "data/raw/comments_raw.csv"
)

TARGET_PER_SOURCE = 1667

# Conservative request cap for this run.
# Adjust only after checking your approved quota.
MAX_API_REQUESTS = 250

COLUMNS = [
    "comment_id",
    "comment_text",
    "published_at",
    "platform",
    "source_name",
    "source_url",
    "post_video_id",
    "language",
    "collected_at",
    "collection_method",
]

METHOD = "YouTube Data API v3 - approved derived-metrics use case"


# ==========================================
# VALIDATION
# ==========================================

if not API_KEY:
    raise ValueError(
        "YOUTUBE_API_KEY not found in your .env file."
    )

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

videos = pd.read_csv(INPUT_FILE)

required = {"source", "video_id"}

if not required.issubset(videos.columns):
    raise ValueError("Shortlist is missing required columns.")

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

if OUTPUT_FILE.exists():
    existing = pd.read_csv(OUTPUT_FILE)
else:
    existing = pd.DataFrame(columns=COLUMNS)

for column in COLUMNS:
    if column not in existing.columns:
        existing[column] = ""

existing = existing[COLUMNS]

existing_ids = set(
    existing["comment_id"].dropna().astype(str)
)

# ==========================================
# YOUTUBE API
# ==========================================

youtube = build(
    "youtube",
    "v3",
    developerKey=API_KEY
)

api_requests = 0
new_comments = []

run_time = datetime.now(
    timezone.utc
).isoformat()


def save_progress():
    """Save all collected comments without losing earlier records."""

    global existing

    if new_comments:
        updated = pd.DataFrame(
            new_comments,
            columns=COLUMNS
        )

        existing = pd.concat(
            [existing, updated],
            ignore_index=True
        )

        existing = existing.drop_duplicates(
            subset=["comment_id"]
        )

        existing.to_csv(
            OUTPUT_FILE,
            index=False,
            encoding="utf-8-sig"
        )

        new_comments.clear()


def count_source(source):
    return int(
        (existing["source_name"] == source).sum()
    ) + sum(
        1 for item in new_comments
        if item["source_name"] == source
    )


# ==========================================
# COLLECTION
# ==========================================

print("=" * 65)
print("ETHIOPIAN SOCIAL MEDIA COMMENT COLLECTION")
print("=" * 65)

stop_collection = False

for source in ["EBC", "Fana", "ENA"]:

    if stop_collection:
        break

    print(f"\nCollecting from: {source}")

    source_videos = videos[
        videos["source"] == source
    ]

    for _, video in source_videos.iterrows():

        if count_source(source) >= TARGET_PER_SOURCE:
            break

        if api_requests >= MAX_API_REQUESTS:
            print("\nRequest limit reached.")
            stop_collection = True
            break

        video_id = str(video["video_id"])

        print(
            f"\nVideo: {video_id} | "
            f"Current source total: {count_source(source)}"
        )

        page_token = None

        while True:

            if count_source(source) >= TARGET_PER_SOURCE:
                break

            if api_requests >= MAX_API_REQUESTS:
                stop_collection = True
                break

            try:

                request = youtube.commentThreads().list(
                    part="snippet",
                    videoId=video_id,
                    maxResults=100,
                    textFormat="plainText",
                    order="time",
                    pageToken=page_token
                )

                response = request.execute()
                api_requests += 1

                for item in response.get("items", []):

                    snippet = item["snippet"][
                        "topLevelComment"
                    ]

                    comment_id = snippet["id"]

                    if comment_id in existing_ids:
                        continue

                    if any(
                        c["comment_id"] == comment_id
                        for c in new_comments
                    ):
                        continue

                    comment_text = snippet[
                        "snippet"
                    ].get("textDisplay", "").strip()

                    if not comment_text:
                        continue

                    new_comments.append({
                        "comment_id": comment_id,
                        "comment_text": comment_text,
                        "published_at": snippet[
                            "snippet"
                        ].get("publishedAt", ""),
                        "platform": "YouTube",
                        "source_name": source,
                        "source_url": (
                            f"https://www.youtube.com/watch?v={video_id}"
                        ),
                        "post_video_id": video_id,
                        "language": "",
                        "collected_at": run_time,
                        "collection_method": METHOD,
                    })

                save_progress()

                print(
                    f"  Collected: {count_source(source)} "
                    f"/ {TARGET_PER_SOURCE}"
                )

                page_token = response.get("nextPageToken")

                if not page_token:
                    break

                time.sleep(0.1)

            except HttpError as error:

                print(
                    f"  API error for video {video_id}: {error}"
                )

                error_text = str(error).lower()

                if (
                    "quotaexceeded" in error_text
                    or "dailylimitexceeded" in error_text
                ):
                    print("API quota exhausted. Stopping safely.")
                    stop_collection = True

                break

        if stop_collection:
            break

    save_progress()

    print(
        f"\n{source} completed: "
        f"{count_source(source)} comments"
    )


# ==========================================
# FINAL REPORT
# ==========================================

save_progress()

print("\n" + "=" * 65)
print("COLLECTION SUMMARY")
print("=" * 65)

final_data = pd.read_csv(OUTPUT_FILE)

print(f"Total unique comments: {len(final_data)}")

print("\nComments by source:")

print(
    final_data.groupby("source_name")[
        "comment_id"
    ].count()
)

print(f"\nAPI requests used: {api_requests}")

print(f"\nSaved to: {OUTPUT_FILE}")

if len(final_data) >= 5000:
    print("\nTARGET REACHED: 5,000+ actual comment records!")
else:
    print(
        f"\nRemaining to target: {5000 - len(final_data)}"
    )
