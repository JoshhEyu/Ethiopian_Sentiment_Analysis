from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SENTIMENT_FILE = (
    PROJECT_ROOT / "data" / "annotated"
    / "sentiment_review_sample.csv"
)

ASSIGNMENTS_FILE = (
    PROJECT_ROOT / "results" / "tables"
    / "cluster_assignments.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "results" / "tables"
    / "sentiment_validation_ari_nmi.csv"
)


def main():

    print("=" * 60)
    print("MANUAL SENTIMENT VALIDATION")
    print("=" * 60)

    sentiment = pd.read_csv(SENTIMENT_FILE)
    assignments = pd.read_csv(ASSIGNMENTS_FILE)

    required_sentiment = {
        "comment_id",
        "sentiment_manual",
        "sentiment_status"
    }

    required_assignments = {
        "comment_id",
        "kmeans_cluster",
        "kmedoids_cluster",
        "hierarchical_cluster"
    }

    if not required_sentiment.issubset(sentiment.columns):
        raise ValueError("Required sentiment columns are missing.")

    if not required_assignments.issubset(assignments.columns):
        raise ValueError("Required clustering columns are missing.")

    if sentiment["comment_id"].duplicated().any():
        raise ValueError("Duplicate IDs found in sentiment annotations.")

    if assignments["comment_id"].duplicated().any():
        raise ValueError("Duplicate IDs found in cluster assignments.")

    clear_labels = {"positive", "negative", "neutral"}

    reviewed = sentiment[
        sentiment["sentiment_manual"].isin(clear_labels)
    ].copy()

    # Use cluster labels from the official assignments file.
    reviewed = reviewed.drop(
        columns=["kmeans_cluster"],
        errors="ignore"
    )

    merged = reviewed.merge(
        assignments,
        on="comment_id",
        how="inner",
        validate="one_to_one"
    )

    if len(merged) != len(reviewed):
        raise ValueError(
            "Some manually labelled comments did not match "
            "the clustering assignments."
        )

    if len(merged) == 0:
        raise ValueError("No clear sentiment labels available.")

    algorithms = {
        "K-Means": "kmeans_cluster",
        "K-Medoids": "kmedoids_cluster",
        "Agglomerative Hierarchical": "hierarchical_cluster"
    }

    results = []

    for algorithm, cluster_column in algorithms.items():

        ari = adjusted_rand_score(
            merged["sentiment_manual"],
            merged[cluster_column]
        )

        nmi = normalized_mutual_info_score(
            merged["sentiment_manual"],
            merged[cluster_column]
        )

        results.append({
            "algorithm": algorithm,
            "annotated_comments": len(merged),
            "sentiment_classes": 3,
            "ARI": ari,
            "NMI": nmi
        })

    results_df = pd.DataFrame(results)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nTotal manually reviewed: {len(sentiment)}")
    print(f"Clear sentiment labels used: {len(merged)}")
    print(
        f"Mixed/unclear labels excluded: "
        f"{len(sentiment) - len(merged)}"
    )

    print("\nVALIDATION RESULTS")
    print("-" * 60)
    print(results_df.round(4).to_string(index=False))

    print(f"\nSaved: {OUTPUT_FILE}")
    print("\nValidation completed successfully!")


if __name__ == "__main__":
    main()
