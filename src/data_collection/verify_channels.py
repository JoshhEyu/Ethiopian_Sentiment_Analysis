
import os
from dotenv import load_dotenv
from googleapiclient.discovery import build

load_dotenv()

api_key = os.getenv("YOUTUBE_API_KEY")

if not api_key:
    raise ValueError("API key not found.")

youtube = build("youtube", "v3", developerKey=api_key)

channels = [
    ("EBC", "handle", "EBCworld"),
    ("Fana Media Corporation", "handle", "fanamediacorporation"),
    ("Ethiopian News Agency", "handle", "EthiopianNewsAgency"),
]

for name, lookup_type, identifier in channels:
    print(f"\nChecking: {name}")

    if lookup_type == "handle":
        request = youtube.channels().list(
            part="snippet",
            forHandle=identifier
        )
    else:
        request = youtube.channels().list(
            part="snippet",
            forUsername=identifier
        )

    response = request.execute()
    items = response.get("items", [])

    if items:
        channel = items[0]
        print("Official channel title:", channel["snippet"]["title"])
        print("Channel ID:", channel["id"])
    else:
        print("Channel not resolved. We'll investigate this source.")
