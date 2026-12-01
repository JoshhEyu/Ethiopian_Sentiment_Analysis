import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from wordcloud import WordCloud

# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]
CLEANED_PATH = BASE_DIR / "data" / "processed" / "comments_cleaned.csv"
ASSIGNMENTS_PATH = BASE_DIR / "results" / "tables" / "cluster_assignments.csv"
OUTPUT_DIR = BASE_DIR / "results" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FONT_PATH = r"C:\Windows\Fonts\ebrima.ttf"

print("=" * 65)
print("K-MEANS CLUSTER WORD CLOUD GENERATION")
print("=" * 65)

# Load original comment text and cluster assignments
comments = pd.read_csv(CLEANED_PATH)
assignments = pd.read_csv(ASSIGNMENTS_PATH)

# Match comments with their cluster labels
data = comments[["comment_id", "comment_text"]].merge(
    assignments[["comment_id", "kmeans_cluster"]],
    on="comment_id",
    how="inner",
    validate="one_to_one"
)

if len(data) != len(assignments):
    raise ValueError("Not all clustering records matched cleaned comments.")

print(f"\nComments matched: {len(data)}")

# Create word clouds
fig, axes = plt.subplots(1, 3, figsize=(20, 8))

for cluster in sorted(data["kmeans_cluster"].unique()):
    ax = axes[int(cluster)]

    cluster_data = data[data["kmeans_cluster"] == cluster]
    text = " ".join(
        cluster_data["comment_text"].fillna("").astype(str)
    )

    wordcloud = WordCloud(
        width=1200,
        height=800,
        background_color="white",
        font_path=FONT_PATH,
        max_words=100,
        collocations=False,
        min_font_size=8
    ).generate(text)

    ax.imshow(wordcloud, interpolation="bilinear")
    ax.set_title(
        f"K-Means Cluster {cluster}\n({len(cluster_data)} comments)",
        fontsize=13
    )
    ax.axis("off")

fig.suptitle(
    "Dominant Words in K-Means Clusters",
    fontsize=17
)

plt.tight_layout()

output_path = OUTPUT_DIR / "kmeans_cluster_wordclouds.png"
plt.savefig(output_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"\nSaved: {output_path}")
print("\nWord cloud generation completed successfully.")
