from pathlib import Path
import pandas as pd

# Project paths
assignments_path = Path("results/tables/cluster_assignments.csv")
raw_path = Path("data/raw/comments_raw.csv")
output_path = Path("data/annotated/sentiment_review_sample.csv")

RANDOM_STATE = 42
SAMPLE_PER_SOURCE_PER_CLUSTER = 10

# Protect existing annotation work
if output_path.exists():
    raise FileExistsError(
        f"{output_path} already exists. "
        "It will not be overwritten."
    )

print("=" * 70)
print("SENTIMENT ANNOTATION SAMPLE GENERATION")
print("=" * 70)

# Load existing data
assignments = pd.read_csv(assignments_path)
raw = pd.read_csv(raw_path)

# Join clustering assignments with original comments
df = assignments[["comment_id", "kmeans_cluster"]].merge(
    raw[["comment_id", "source_name", "comment_text"]],
    on="comment_id",
    how="inner",
    validate="one_to_one"
)

print(f"\nAvailable comments: {len(df)}")

# Select 10 comments from each source in each cluster
sampled_groups = []

for cluster in sorted(df["kmeans_cluster"].unique()):

    for source in sorted(df["source_name"].dropna().unique()):

        group = df[
            (df["kmeans_cluster"] == cluster) &
            (df["source_name"] == source)
        ]

        if len(group) < SAMPLE_PER_SOURCE_PER_CLUSTER:
            raise ValueError(
                f"Not enough comments: Cluster {cluster}, "
                f"{source} has only {len(group)} comments."
            )

        sampled = group.sample(
            n=SAMPLE_PER_SOURCE_PER_CLUSTER,
            random_state=RANDOM_STATE
        )

        sampled_groups.append(sampled)

sample = pd.concat(sampled_groups, ignore_index=True)

# Shuffle the final sample reproducibly
sample = sample.sample(
    frac=1,
    random_state=RANDOM_STATE
).reset_index(drop=True)

# Add empty manual annotation fields
sample["sentiment_manual"] = ""
sample["review_notes"] = ""
sample["sentiment_status"] = "unreviewed"

# Save only the required annotation columns
sample = sample[
    [
        "comment_id",
        "source_name",
        "kmeans_cluster",
        "comment_text",
        "sentiment_manual",
        "review_notes",
        "sentiment_status"
    ]
]

output_path.parent.mkdir(parents=True, exist_ok=True)
sample.to_csv(output_path, index=False, encoding="utf-8-sig")

print("\nSAMPLE DISTRIBUTION")
print(
    pd.crosstab(
        sample["source_name"],
        sample["kmeans_cluster"],
        margins=True
    )
)

print("\nTotal sampled comments:", len(sample))
print("Unique comment IDs:", sample["comment_id"].nunique())
print("Saved to:", output_path.resolve())

print("\nSentiment labels to use:")
print("positive, negative, neutral, mixed, unclear")

print("\nSample generation completed successfully.")
