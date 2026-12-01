# Data Collection Documentation

## 1. Project

**Project title:** Unsupervised Sentiment Analysis of Ethiopian Social Media Comments Using K-Means, K-Medoids, and Hierarchical Clustering.

This document describes the collection of public YouTube comments from three Ethiopian media channels.

## 2. Data Sources

The dataset was collected from public YouTube videos published by:

- Ethiopian Broadcasting Corporation (EBC)
- Fana Television
- Ethiopian News Agency (ENA)

The collection used the YouTube Data API v3.

| Media source | YouTube channel ID | Channel URL |
|---|---|---|
| Ethiopian Broadcasting Corporation (EBC) | UCOhrz3uRCOHmK6ueUstw7_Q | https://www.youtube.com/channel/UCOhrz3uRCOHmK6ueUstw7_Q |
| Fana Television | UCZtXd8pSeqURf5MT2fqE51g | https://www.youtube.com/channel/UCZtXd8pSeqURf5MT2fqE51g |
| Ethiopian News Agency (ENA) | UCSjaw-eGJSkvcXHyTpQyT1Q | https://www.youtube.com/channel/UCSjaw-eGJSkvcXHyTpQyT1Q |

## 3. Video Discovery

The video discovery process used the YouTube API to retrieve channel upload playlists.

The discovery script:
1. Identified the channel upload playlists using channel IDs.
2. Retrieved up to 500 uploaded videos per channel.
3. Recorded video IDs, titles, channel IDs, and publication dates.
4. Retrieved publicly reported comment counts in batches of up to 50 videos.
5. Saved discovery results in `data/processed/expanded_video_discovery.json`.

The discovery process was limited to the configured maximum of 500 videos per channel; it should not be interpreted as a complete archive of every channel upload.

## 4. Video Selection

The candidate selection script removed duplicate video IDs and sorted videos within each source by reported comment count in descending order.

The top 50 candidate videos per source were selected:

| Source | Candidate videos |
|---|---:|
| EBC | 50 |
| ENA | 50 |
| Fana Television | 50 |
| **Total** | **150** |

The shortlist was saved as `data/processed/balanced_video_shortlist.csv`.

This strategy provided an equal number of candidate videos per source. It did not guarantee equal numbers of collected comments.

## 5. Comment Collection

Comments were retrieved using the YouTube Data API v3 `commentThreads.list` endpoint.

The collection procedure:
- Requested plain-text comment content.
- Retrieved up to 100 comment threads per API page.
- Ordered results by comment publication time.
- Collected top-level comments.
- Followed pagination tokens when additional results were available.
- Skipped empty comment text.
- Used comment IDs to prevent duplicate records.
- Saved progress incrementally to preserve previously collected records.

The collection script used a target of approximately 1,667 comments per source and a configurable API request limit of 250 requests per run. Actual source totals were not equal.

The API key was loaded from a local `.env` file and was not stored in the dataset.

## 6. Final Raw Dataset

The original dataset is stored at:

`data/raw/comments_raw.csv`

Verified dataset characteristics:

| Characteristic | Result |
|---|---:|
| Total comments | 5,200 |
| Unique comment IDs | 5,200 |
| Unique videos represented | 102 |
| Number of sources | 3 |
| Missing key fields | 0 |

### Comments by source

| Source | Comments | Unique videos |
|---|---:|---:|
| EBC | 2,009 | 25 |
| ENA | 1,515 | 50 |
| Fana Television | 1,676 | 27 |
| **Total** | **5,200** | **102** |

The 150-video shortlist therefore represents the candidate pool, while 102 distinct videos are represented in the final comment dataset.

## 7. Collection and Publication Periods

All timestamps are recorded in UTC.

**Comment publication period:**
- Earliest: 2026-10-28 18:21:07 UTC
- Latest: 2026-12-01 07:04:23 UTC

**Recorded collection timestamp range:**
- Earliest: 2026-12-01 05:54:49 UTC
- Latest: 2026-12-01 06:05:01 UTC

Publication timestamps describe when comments were posted. Collection timestamps describe when the records were retrieved.

## 8. Dataset Fields

The raw dataset contains ten fields:

| Field | Description |
|---|---|
| `comment_id` | Unique YouTube comment identifier |
| `comment_text` | Original comment text |
| `published_at` | Comment publication timestamp |
| `platform` | Platform name |
| `source_name` | Media channel name |
| `source_url` | URL of the associated YouTube video |
| `post_video_id` | YouTube video identifier |
| `language` | Language field; not populated during initial collection |
| `collected_at` | Timestamp recorded during collection |
| `collection_method` | Recorded collection method |

## 9. Collection Method and Data Integrity

The collection script recorded the method as:

`YouTube Data API v3 - approved derived-metrics use case`

The original raw dataset was retained for reproducibility. Subsequent preprocessing was performed separately, with the cleaned dataset saved to `data/processed/comments_cleaned.csv`.

The raw dataset contains 5,200 unique comment IDs and has no missing values in the verified key fields.

Language identification was not completed for every comment during collection. Language review and annotation were handled separately during later analysis.

## 10. Sampling Limitations

The dataset has several limitations:

1. Only three selected YouTube media channels were included.
2. Video discovery was limited to up to 500 uploads per channel.
3. Selecting the top 50 candidate videos by reported comment count favors videos with greater visible discussion.
4. The final number of comments differs across sources.
5. The dataset represents public comments available through the API at collection time, not all comments ever posted.
6. The collection script retrieved top-level comments; it did not separately collect threaded replies.
7. The dataset is not a probability sample of all Ethiopian social media users or public opinion.
8. Language metadata was not automatically populated for all comments.

These limitations should be considered when interpreting clustering and sentiment results.

## 11. Reproducibility and File Locations

Relevant project files:

- `src/data_collection/discover_high_comment_videos.py`
- `src/data_collection/create_balanced_shortlist.py`
- `src/data_collection/collect_youtube_comments.py`
- `data/processed/expanded_video_discovery.json`
- `data/processed/balanced_video_shortlist.csv`
- `data/raw/comments_raw.csv`
- `data/processed/comments_cleaned.csv`

The API key is intentionally excluded from this documentation and should remain private in the local environment configuration.
