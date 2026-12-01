
from pathlib import Path

import pandas as pd
import numpy as np
from scipy.sparse import load_npz
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_ROOT = Path(__file__).resolve().parents[2]

COMMENTS_FILE = PROJECT_ROOT / "data" / "processed" / "comments_cleaned.csv"
ASSIGNMENTS_FILE = PROJECT_ROOT / "results" / "tables" / "cluster_assignments.csv"
ANNOTATIONS_FILE = PROJECT_ROOT / "data" / "annotated" / "sentiment_review_sample.csv"
TFIDF_FILE = PROJECT_ROOT / "models" / "tfidf_matrix.npz"

OUTPUT_FILE = PROJECT_ROOT / "results" / "tables" / "kmeans_representative_comments.csv"

EXAMPLES_PER_CLUSTER = 10


def get_vector_signature(matrix, row_index):
    """Create a signature to identify identical TF-IDF vectors."""
    row = matrix.getrow(int(row_index))

    indices = tuple(row.indices.tolist())
    values = tuple(np.round(row.data, 12).tolist())

    return indices, values


def main():
    print("=" * 65)
    print("DIVERSE K-MEANS REPRESENTATIVE COMMENT SELECTION")
    print("=" * 65)

    comments = pd.read_csv(COMMENTS_FILE)
    assignments = pd.read_csv(ASSIGNMENTS_FILE)
    tfidf = load_npz(TFIDF_FILE).tocsr()

    if comments["comment_id"].duplicated().any():
        raise ValueError("Duplicate comment IDs in cleaned dataset.")

    if assignments["comment_id"].duplicated().any():
        raise ValueError("Duplicate comment IDs in cluster assignments.")

    if len(assignments) != tfidf.shape[0]:
        raise ValueError("TF-IDF matrix and cluster assignments have different row counts.")

    if not assignments["tfidf_row"].equals(
        pd.Series(range(len(assignments)), name="tfidf_row")
    ):
        raise ValueError("TF-IDF row indices are not in the expected order.")

    data = assignments.merge(
        comments[["comment_id", "comment_text"]],
        on="comment_id",
        how="left",
        validate="one_to_one",
    )

    if data["comment_text"].isna().any():
        raise ValueError("Some assignments could not be matched to comment text.")

    if len(data) != tfidf.shape[0]:
        raise ValueError("Merged comments and TF-IDF matrix row counts do not match.")

    if ANNOTATIONS_FILE.exists():
        annotations = pd.read_csv(ANNOTATIONS_FILE)
        annotations = annotations[
            ["comment_id", "sentiment_manual", "review_notes"]
        ]

        data = data.merge(
            annotations,
            on="comment_id",
            how="left",
            validate="one_to_one",
        )
    else:
        data["sentiment_manual"] = None
        data["review_notes"] = None

    selected = []

    for cluster in sorted(data["kmeans_cluster"].unique()):

        cluster_data = data[
            data["kmeans_cluster"] == cluster
        ].copy()

        row_indices = cluster_data["tfidf_row"].to_numpy()

        cluster_matrix = tfidf[row_indices]
        centroid = np.asarray(cluster_matrix.mean(axis=0))

        similarities = cosine_similarity(
            cluster_matrix,
            centroid
        ).ravel()

        cluster_data["centroid_cosine_similarity"] = similarities

        cluster_data["tfidf_nonzero_features"] = [
            tfidf.getrow(int(row_index)).nnz
            for row_index in row_indices
        ]

        ranked = cluster_data.sort_values(
            "centroid_cosine_similarity",
            ascending=False,
        )

        selected_indices = []
        seen_vectors = set()

        # First pass: prefer comments with at least two features.
        # Second pass: use one-feature or zero-feature comments
        # only when needed to fill the selection.

        for minimum_features in (2, 0):

            for _, candidate in ranked.iterrows():

                if len(selected_indices) >= EXAMPLES_PER_CLUSTER:
                    break

                feature_count = int(
                    candidate["tfidf_nonzero_features"]
                )

                if minimum_features == 2 and feature_count < 2:
                    continue

                if minimum_features == 0 and feature_count >= 2:
                    continue

                signature = get_vector_signature(
                    tfidf,
                    candidate["tfidf_row"],
                )

                if signature in seen_vectors:
                    continue

                seen_vectors.add(signature)
                selected_indices.append(candidate.name)

            if len(selected_indices) >= EXAMPLES_PER_CLUSTER:
                break

        examples = cluster_data.loc[selected_indices].copy()

        examples.insert(
            0,
            "selection_rank",
            range(1, len(examples) + 1),
        )

        examples["selection_method"] = np.where(
            examples["tfidf_nonzero_features"] >= 2,
            "multiple_features",
            "fallback_low_feature_count",
        )

        selected.append(examples)

        print(
            f"\nCluster {cluster}: "
            f"{len(cluster_data)} comments; "
            f"{len(examples)} diverse examples selected."
        )

        if len(examples) < EXAMPLES_PER_CLUSTER:
            print(
                "Warning: fewer than 10 unique TF-IDF vectors "
                "were available."
            )

        print(
            "Examples with multiple features:",
            int((examples["tfidf_nonzero_features"] >= 2).sum())
        )

        print(
            "Fallback examples:",
            int((examples["tfidf_nonzero_features"] < 2).sum())
        )

    result = pd.concat(selected, ignore_index=True)

    output_columns = [
        "kmeans_cluster",
        "selection_rank",
        "comment_id",
        "source_name",
        "post_video_id",
        "comment_text",
        "tfidf_nonzero_features",
        "centroid_cosine_similarity",
        "selection_method",
        "sentiment_manual",
        "review_notes",
    ]

    result = result[output_columns]

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    result.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 65)
    print("SELECTION SUMMARY")
    print("=" * 65)

    print(f"Total examples selected: {len(result)}")

    print(
        "Examples with manual sentiment labels:",
        result["sentiment_manual"].notna().sum()
    )

    print("\nExamples per cluster:")
    print(result.groupby("kmeans_cluster").size().to_string())

    print(f"\nSaved: {OUTPUT_FILE}")
    print("\nDiverse representative comment selection completed.")


if __name__ == "__main__":
    main()
