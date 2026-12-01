
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "tables"
    / "kmeans_representative_comments.csv"
)


def main():
    data = pd.read_csv(INPUT_FILE)

    print("REPRESENTATIVE COMMENTS - TOPIC INSPECTION")
    print("=" * 90)

    for row in data.itertuples(index=False):
        print(
            f"\nCLUSTER {row.kmeans_cluster} "
            f"| RANK {row.selection_rank} "
            f"| SOURCE {row.source_name}"
        )

        comment = str(row.comment_text).replace("\n", " ")

        print(comment[:350] + "...")

        print("-" * 90)


if __name__ == "__main__":
    main()
