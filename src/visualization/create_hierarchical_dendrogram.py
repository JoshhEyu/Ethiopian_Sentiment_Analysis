from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_distances
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import linkage, dendrogram


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MATRIX_FILE = PROJECT_ROOT / "models" / "tfidf_matrix.npz"
METADATA_FILE = PROJECT_ROOT / "models" / "tfidf_metadata.csv"

OUTPUT_DIR = PROJECT_ROOT / "results" / "figures"
OUTPUT_FILE = OUTPUT_DIR / "hierarchical_dendrogram_sample.png"

SAMPLE_SIZE = 300
RANDOM_STATE = 42


def main():

    print("=" * 65)
    print("HIERARCHICAL CLUSTERING DENDROGRAM")
    print("=" * 65)

    X = load_npz(MATRIX_FILE)

    metadata = pd.read_csv(
        METADATA_FILE,
        encoding="utf-8-sig"
    )

    if X.shape[0] != len(metadata):
        raise ValueError("TF-IDF and metadata row counts do not match.")

    sample_size = min(SAMPLE_SIZE, X.shape[0])

    rng = np.random.default_rng(RANDOM_STATE)

    selected = np.sort(
        rng.choice(
            X.shape[0],
            size=sample_size,
            replace=False
        )
    )

    X_sample = X[selected]

    print(f"\nTotal available comments: {X.shape[0]}")
    print(f"Sample used for dendrogram: {sample_size}")

    print("\nCalculating cosine distances...")

    distances = cosine_distances(X_sample)

    condensed_distances = distances[
        np.triu_indices(sample_size, k=1)
    ]

    print("\nComputing average-linkage hierarchy...")

    hierarchy_matrix = linkage(
        condensed_distances,
        method="average"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    plt.figure(figsize=(18, 8))

    dendrogram(
        hierarchy_matrix,
        truncate_mode="lastp",
        p=30,
        show_leaf_counts=True,
        leaf_rotation=90,
        leaf_font_size=8
    )

    plt.title(
        "Hierarchical Clustering Dendrogram "
        "(300-Comment Sample)"
    )

    plt.xlabel("Merged observations or groups")
    plt.ylabel("Cosine distance")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_FILE,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nDendrogram saved successfully:")
    print(OUTPUT_FILE)

    print("\nVisualization completed.")


if __name__ == "__main__":
    main()
