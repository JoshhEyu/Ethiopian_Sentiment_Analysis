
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

INPUT_FILE = Path("data/processed/additional_candidates.csv")
OUTPUT_FILE = Path("data/raw/comments_raw.csv")

TARGET_TOTAL = 5200
MAX_API_REQUESTS = 100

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
# VALIDATION AND EXISTING DATA
# ==========================================

if not API_KEY:
    raise ValueError("YOUTUBE_API_KEY not found in .env")

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

if not OUTPUT_FILE.exists():
    raise FileNotFoundError(
        "Existing raw comments file not found. "
        "This top-up script will not create an empty replacement."
    )

videos = pd.read_csv(INPUT_FILE)
existing = pd.read_csv(OUTPUT_FILE)

if not {"source", "video_id"}.issubset(videos.columns):
    raise ValueError("Candidate file is missing source or video_id.")

for column in COLUMNS:
    if column not in existing.columns:
        existing[column] = ""

existing = existing[COLUMNS].copy()

existing["comment_id"] = (
    existing["comment_id"].fillna("").astype(str)
)

existing_ids = set(
    existing.loc[
        existing["comment_id"] != "", "comment_id"
    ]
)

new_ids = set()
new_comments = []

run_time = datetime.now(timezone.utc).isoformat()

api_requests = 0
stop_collection = False

youtube = build(
    "youtube",
    "v3",
    developerKey=API_KEY
)


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def total_comments():
    return len(existing) + len(new_comments)


def source_count(source):
    old_count = (
        existing["source_name"].astype(str) == source
    ).sum()

    new_count = sum(
        item["source_name"] == source
        for item in new_comments
    )

    return int(old_count + new_count)


def save_progress():
    global existing

    if not new_comments:
        return

    additions = pd.DataFrame(
        new_comments,
        columns=COLUMNS
    )

    existing = pd.concat(
        [existing, additions],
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


# ==========================================
# COLLECTION
# ==========================================

print("=" * 65)
print("YOUTUBE COMMENT TOP-UP COLLECTION")
print("=" * 65)

print(f"Existing comments: {len(existing)}")
print(f"Target: {TARGET_TOTAL}")
print(f"Needed: {max(0, TARGET_TOTAL - len(existing))}")

if len(existing) >= TARGET_TOTAL:
    print("\nTarget already reached. No collection needed.")

else:

    for source in ["EBC", "Fana"]:

        if stop_collection or total_comments() >= TARGET_TOTAL:
            break

        source_videos = videos[
            videos["source"].astype(str) == source
        ].copy()

        source_videos = source_videos.sort_values(
            "comment_count",
            ascending=False
        )

        print(f"\nCollecting additional comments from {source}")

        for _, video in source_videos.iterrows():

            if total_comments() >= TARGET_TOTAL:
                break

            if api_requests >= MAX_API_REQUESTS:
                print("\nRequest safety limit reached.")
                stop_collection = True
                break

            video_id = str(video["video_id"]).strip()

            if not video_id or video_id.lower() == "nan":
                continue

            print(f"\nVideo: {video_id}")

            page_token = None

            while True:

                if total_comments() >= TARGET_TOTAL:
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

                    # Count attempts as well as successful requests.
                    api_requests += 1

                    response = request.execute()

                    for item in response.get("items", []):

                        if total_comments() >= TARGET_TOTAL:
                            break

                        snippet = item["snippet"]["topLevelComment"]

                        comment_id = str(snippet["id"])

                        if (
                            comment_id in existing_ids
                            or comment_id in new_ids
                        ):
                            continue

                        details = snippet["snippet"]

                        comment_text = (
                            details.get("textDisplay", "").strip()
                        )

                        if not comment_text:
                            continue

                        new_comments.append({
                            "comment_id": comment_id,
                            "comment_text": comment_text,
                            "published_at": details.get(
                                "publishedAt", ""
                            ),
                            "platform": "YouTube",
                            "source_name": source,
                            "source_url": (
                                "https://www.youtube.com/watch?v="
                                + video_id
                            ),
                            "post_video_id": video_id,
                            "language": "",
                            "collected_at": run_time,
                            "collection_method": METHOD,
                        })

                        new_ids.add(comment_id)

                    save_progress()

                    print(
                        f"  Total: {total_comments()} / "
                        f"{TARGET_TOTAL}"
                    )

                    if total_comments() >= TARGET_TOTAL:
                        break

                    page_token = response.get("nextPageToken")

                    if not page_token:
                        break

                    time.sleep(0.1)

                except HttpError as error:

                    print(f"  API error: {error}")

                    error_text = str(error).lower()

                    if (
                        "quotaexceeded" in error_text
                        or "dailylimitexceeded" in error_text
                    ):
                        print("Quota exhausted. Stopping safely.")
                        stop_collection = True

                    break

                except Exception as error:

                    print(f"  Unexpected error: {error}")
                    break

            if stop_collection:
                break

        save_progress()

        print(
            f"\n{source} total: {source_count(source)}"
        )


# ==========================================
# FINAL AUDIT
# ==========================================

save_progress()

final_data = pd.read_csv(OUTPUT_FILE)

print("\n" + "=" * 65)
print("TOP-UP COLLECTION SUMMARY")
print("=" * 65)

print(f"Total records: {len(final_data)}")
print(
    "Unique comment IDs: "
    f"{final_data['comment_id'].nunique()}"
)

print("\nComments by source:")
print(final_data.groupby("source_name").size())

print(f"\nAPI requests used: {api_requests}")

print(f"\nSaved to: {OUTPUT_FILE}")

if len(final_data) >= 5000:
    print("\nASSIGNMENT MINIMUM REACHED!")

if len(final_data) >= TARGET_TOTAL:
    print("BUFFER TARGET REACHED!")
else:
    print(
        f"Still needed for 5,000: "
        f"{max(0, 5000 - len(final_data))}"
    )
