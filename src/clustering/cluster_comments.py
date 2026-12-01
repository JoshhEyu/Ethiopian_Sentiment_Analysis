
from pathlib import Path
import time

import numpy as np
import pandas as pd

from scipy.sparse import load_npz

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)
from sklearn.metrics.pairwise import cosine_distances

from sklearn_extra.cluster import KMedoids


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MATRIX_FILE = PROJECT_ROOT / "models" / "tfidf_matrix.npz"
METADATA_FILE = PROJECT_ROOT / "models" / "tfidf_metadata.csv"

OUTPUT_DIR = PROJECT_ROOT / "results" / "tables"

ASSIGNMENTS_FILE = OUTPUT_DIR / "cluster_assignments.csv"
METRICS_FILE = OUTPUT_DIR / "clustering_metrics.csv"


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

N_CLUSTERS = 3
RANDOM_STATE = 42

# K-Medoids and hierarchical clustering require
# a pairwise distance matrix, which uses O(n²) memory.
MAX_COMMENTS = 5000

SILHOUETTE_SAMPLE_SIZE = 2000

# Number of dimensions used for DB and CH evaluation.
SVD_COMPONENTS = 100


# --------------------------------------------------
# EVALUATION
# --------------------------------------------------

def evaluate_clustering(
    X,
    X_reduced,
    labels,
    algorithm,
    elapsed_time
):

    unique_clusters = np.unique(labels)

    if len(unique_clusters) < 2 or len(unique_clusters) >= len(labels):
        raise ValueError(
            f"{algorithm} produced an invalid number of clusters."
        )

    sample_size = min(
        SILHOUETTE_SAMPLE_SIZE,
        len(labels)
    )

    # Silhouette score:
    # Original sparse TF-IDF using cosine distance.
    silhouette = silhouette_score(
        X,
        labels,
        metric="cosine",
        sample_size=sample_size,
        random_state=RANDOM_STATE
    )

    # Davies-Bouldin index:
    # Reduced 100-dimensional SVD representation.
    db_index = davies_bouldin_score(
        X_reduced,
        labels
    )

    # Calinski-Harabasz index:
    # Reduced 100-dimensional SVD representation.
    ch_index = calinski_harabasz_score(
        X_reduced,
        labels
    )

    return {
        "algorithm": algorithm,
        "number_of_clusters": len(unique_clusters),
        "silhouette_score": silhouette,
        "davies_bouldin_index": db_index,
        "calinski_harabasz_index": ch_index,
        "execution_time_seconds": elapsed_time
    }


# --------------------------------------------------
# MAIN CLUSTERING PIPELINE
# --------------------------------------------------

def run_clustering():

    print("=" * 60)
    print("ETHIOPIAN SOCIAL MEDIA SENTIMENT CLUSTERING")
    print("=" * 60)

    # --------------------------------------------------
    # CHECK REQUIRED FILES
    # --------------------------------------------------

    required_files = [
        MATRIX_FILE,
        METADATA_FILE
    ]

    for file in required_files:

        if not file.exists():

            print(f"\nERROR: Required file not found: {file}")
            print("Collect and preprocess comments, then run TF-IDF.")

            return

    # --------------------------------------------------
    # LOAD TF-IDF FEATURES AND METADATA
    # --------------------------------------------------

    X = load_npz(MATRIX_FILE)

    metadata = pd.read_csv(
        METADATA_FILE,
        encoding="utf-8-sig"
    )

    if X.shape[0] != len(metadata):

        print("\nERROR: TF-IDF rows and metadata rows do not match.")

        return

    if X.shape[0] < N_CLUSTERS:

        print("\nERROR: Not enough comments for clustering.")

        return

    # --------------------------------------------------
    # LIMIT DATASET SIZE
    # --------------------------------------------------

    if X.shape[0] > MAX_COMMENTS:

        print(
            f"\nDataset contains {X.shape[0]} comments."
        )

        print(
            f"Using a reproducible sample of {MAX_COMMENTS} comments."
        )

        selected = metadata.sample(
            n=MAX_COMMENTS,
            random_state=RANDOM_STATE
        ).sort_index().index.to_numpy()

        X = X[selected]

        metadata = metadata.iloc[selected].reset_index(drop=True)

    else:

        metadata = metadata.reset_index(drop=True)

    print(f"\nComments used: {X.shape[0]}")
    print(f"TF-IDF features: {X.shape[1]}")
    print(f"Required clusters: {N_CLUSTERS}")

    # --------------------------------------------------
    # REDUCE DIMENSIONS FOR EVALUATION
    # --------------------------------------------------

    print("\nReducing TF-IDF dimensions for evaluation...")

    svd = TruncatedSVD(
        n_components=SVD_COMPONENTS,
        random_state=RANDOM_STATE
    )

    X_reduced = svd.fit_transform(X)

    explained_variance = svd.explained_variance_ratio_.sum()

    print(f"Reduced dimensions: {X_reduced.shape[1]}")

    print(
        f"Explained variance ratio: {explained_variance:.4f}"
    )

    # Initialize result containers.
    results = []

    assignments = metadata.copy()

    # --------------------------------------------------
    # 1. K-MEANS
    # --------------------------------------------------

    print("\n[1/3] Running K-Means...")

    start = time.perf_counter()

    kmeans = KMeans(
        n_clusters=N_CLUSTERS,
        random_state=RANDOM_STATE,
        n_init=10
    )

    kmeans_labels = kmeans.fit_predict(X)

    kmeans_time = time.perf_counter() - start

    assignments["kmeans_cluster"] = kmeans_labels

    results.append(
        evaluate_clustering(
            X,
            X_reduced,
            kmeans_labels,
            "K-Means",
            kmeans_time
        )
    )

    print(
        f"K-Means completed in {kmeans_time:.2f} seconds."
    )

    # --------------------------------------------------
    # COMPUTE COSINE DISTANCE MATRIX
    # --------------------------------------------------

    print("\nPreparing cosine distance matrix...")

    # Float32 reduces memory usage.
    distance_matrix = cosine_distances(X).astype(np.float32)

    # Avoid tiny numerical errors on the diagonal.
    np.fill_diagonal(distance_matrix, 0.0)

    # --------------------------------------------------
    # 2. K-MEDOIDS
    # --------------------------------------------------

    print("\n[2/3] Running K-Medoids...")

    start = time.perf_counter()

    kmedoids = KMedoids(
        n_clusters=N_CLUSTERS,
        metric="precomputed",
        method="alternate",
        init="k-medoids++",
        random_state=RANDOM_STATE
    )

    kmedoids_labels = kmedoids.fit_predict(distance_matrix)

    kmedoids_time = time.perf_counter() - start

    assignments["kmedoids_cluster"] = kmedoids_labels

    results.append(
        evaluate_clustering(
            X,
            X_reduced,
            kmedoids_labels,
            "K-Medoids",
            kmedoids_time
        )
    )

    print(
        f"K-Medoids completed in {kmedoids_time:.2f} seconds."
    )

    # --------------------------------------------------
    # 3. AGGLOMERATIVE HIERARCHICAL CLUSTERING
    # --------------------------------------------------

    print(
        "\n[3/3] Running Agglomerative Hierarchical Clustering..."
    )

    start = time.perf_counter()

    hierarchical = AgglomerativeClustering(
        n_clusters=N_CLUSTERS,
        metric="precomputed",
        linkage="average"
    )

    hierarchical_labels = hierarchical.fit_predict(
        distance_matrix
    )

    hierarchical_time = time.perf_counter() - start

    assignments["hierarchical_cluster"] = hierarchical_labels

    results.append(
        evaluate_clustering(
            X,
            X_reduced,
            hierarchical_labels,
            "Agglomerative Hierarchical",
            hierarchical_time
        )
    )

    print(
        "Hierarchical clustering completed in "
        f"{hierarchical_time:.2f} seconds."
    )

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    assignments.to_csv(
        ASSIGNMENTS_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    metrics_df = pd.DataFrame(results)

    metrics_df.to_csv(
        METRICS_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    # --------------------------------------------------
    # DISPLAY RESULTS
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("CLUSTERING RESULTS")
    print("=" * 60)

    print(metrics_df.to_string(index=False))

    print("\nCLUSTER DISTRIBUTIONS")

    for column in [
        "kmeans_cluster",
        "kmedoids_cluster",
        "hierarchical_cluster"
    ]:

        print(f"\n{column}")

        print(
            assignments[column]
            .value_counts()
            .sort_index()
            .to_string()
        )

    print("\nSaved files:")
    print(ASSIGNMENTS_FILE)
    print(METRICS_FILE)

    print("\nAll three clustering algorithms completed!")


# --------------------------------------------------
# RUN SCRIPT
# --------------------------------------------------

if __name__ == "__main__":
    run_clustering()
