import pandas as pd
import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.decomposition import TruncatedSVD

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[2]

MATRIX_PATH = BASE_DIR / "models" / "tfidf_matrix.npz"
METADATA_PATH = BASE_DIR / "models" / "tfidf_metadata.csv"
ASSIGNMENTS_PATH = BASE_DIR / "results" / "tables" / "cluster_assignments.csv"
OUTPUT_DIR = BASE_DIR / "results" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
print("=" * 65)
print("CLUSTER VISUALIZATION")
print("=" * 65)

print("\n[1/4] Loading TF-IDF matrix...")
X = sp.load_npz(MATRIX_PATH)

metadata = pd.read_csv(METADATA_PATH)
assignments = pd.read_csv(ASSIGNMENTS_PATH)

print(f"TF-IDF matrix shape: {X.shape}")
print(f"Metadata rows: {len(metadata)}")
print(f"Assignment rows: {len(assignments)}")

# --------------------------------------------------
# VERIFY ROW ALIGNMENT
# --------------------------------------------------
print("\n[2/4] Verifying comment alignment...")

if len(metadata) != X.shape[0]:
    raise ValueError("Metadata row count does not match TF-IDF matrix.")

if len(assignments) != X.shape[0]:
    raise ValueError("Assignment row count does not match TF-IDF matrix.")

if "comment_id" not in metadata.columns:
    raise ValueError("comment_id missing from TF-IDF metadata.")

if "comment_id" not in assignments.columns:
    raise ValueError("comment_id missing from cluster assignments.")

if not metadata["comment_id"].equals(assignments["comment_id"]):
    raise ValueError(
        "Comment order mismatch. Cannot safely visualize cluster assignments."
    )

print("Comment IDs and row order verified.")

# --------------------------------------------------
# REDUCE DIMENSIONS
# --------------------------------------------------
print("\n[3/4] Reducing TF-IDF features to two dimensions...")

svd = TruncatedSVD(n_components=2, random_state=42)
X_2d = svd.fit_transform(X)

explained = svd.explained_variance_ratio_.sum()

print(f"Reduced matrix shape: {X_2d.shape}")
print(f"Explained variance ratio: {explained:.4f}")
print(f"Explained variance percentage: {explained * 100:.2f}%")

# --------------------------------------------------
# VISUALIZE THREE ALGORITHMS
# --------------------------------------------------
print("\n[4/4] Creating visualizations...")

algorithms = {
    "K-Means": "kmeans_cluster",
    "K-Medoids": "kmedoids_cluster",
    "Agglomerative Hierarchical": "hierarchical_cluster"
}

fig, axes = plt.subplots(1, 3, figsize=(19, 6))

for ax, (name, column) in zip(axes, algorithms.items()):
    clusters = assignments[column].to_numpy()

    scatter = ax.scatter(
        X_2d[:, 0],
        X_2d[:, 1],
        c=clusters,
        cmap="viridis",
        s=10,
        alpha=0.65
    )

    ax.set_title(name)
    ax.set_xlabel("SVD Component 1")
    ax.set_ylabel("SVD Component 2")
    ax.grid(alpha=0.2)

    handles, labels = scatter.legend_elements()
    ax.legend(handles, labels, title="Cluster")

fig.suptitle(
    "Comparison of Text Clustering Algorithms\n"
    "2D TruncatedSVD Projection of TF-IDF Features",
    fontsize=14
)

plt.tight_layout()

figure_path = OUTPUT_DIR / "clustering_comparison_svd.png"
plt.savefig(figure_path, dpi=300, bbox_inches="tight")
plt.close()

print(f"\nSaved: {figure_path}")
print("\nVisualization completed successfully.")
