
from pathlib import Path
import csv

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Raw dataset destination
OUTPUT_FILE = PROJECT_ROOT / "data" / "raw" / "comments_raw.csv"

# Required dataset columns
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
    "collection_method"
]


def create_dataset_template():

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    if OUTPUT_FILE.exists():
        print("Dataset file already exists.")
        print(f"Location: {OUTPUT_FILE}")
        print("Existing data has NOT been overwritten.")
        return

    with open(
        OUTPUT_FILE,
        mode="w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=COLUMNS
        )

        writer.writeheader()

    print("=" * 50)
    print("DATASET TEMPLATE CREATED SUCCESSFULLY")
    print("=" * 50)
    print(f"Location: {OUTPUT_FILE}")
    print(f"Number of columns: {len(COLUMNS)}")
    print("\nColumns:")

    for column in COLUMNS:
        print(f"- {column}")


if __name__ == "__main__":
    create_dataset_template()
