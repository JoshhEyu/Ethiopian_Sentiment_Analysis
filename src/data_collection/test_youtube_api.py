
import os
from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

# Load the API key from .env
load_dotenv()

API_KEY = os.getenv("YOUTUBE_API_KEY")

if not API_KEY:
    raise ValueError("YouTube API key not found in .env")

try:
    youtube = build("youtube", "v3", developerKey=API_KEY)

    # Test a simple read-only API request
    response = youtube.videos().list(
    part="snippet",
    chart="mostPopular",
    maxResults=1
).execute()

    print("YouTube API connection: SUCCESS")
    print("API request completed successfully.")
    print("Videos returned:", len(response.get("items", [])))

except HttpError as error:
    print("YouTube API returned an error.")
    print("HTTP status:", error.resp.status)
    print("Error details:", error.error_details)

except Exception as error:
    print("Connection test failed:", type(error).__name__)
    print(str(error))
