
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "tables"
    / "sentiment_by_source_percentages.csv"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "figures"
    / "sentiment_distribution_by_source.png"
)

SENTIMENTS = [
    "positive",
    "negative",
    "neutral",
    "mixed",
    "unclear",
]


def main():
    print("=" * 65)
    print("SENTIMENT DISTRIBUTION BY MEDIA SOURCE")
    print("=" * 65)

    data = pd.read_csv(INPUT_FILE)

    required_columns = ["source_name"] + SENTIMENTS

    missing = set(required_columns) - set(data.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if data["source_name"].duplicated().any():
        raise ValueError("Duplicate media sources found.")

    totals = data[SENTIMENTS].sum(axis=1)

    if not totals.between(99.5, 100.5).all():
        raise ValueError("Sentiment percentages do not sum approximately to 100.")

    print("\nPercentage data:")
    print(data.to_string(index=False))

    fig, ax = plt.subplots(figsize=(11, 7))

    x_positions = range(len(data))
    bottom = [0.0] * len(data)

    for sentiment in SENTIMENTS:
        values = data[sentiment].tolist()

        bars = ax.bar(
            x_positions,
            values,
            bottom=bottom,
            label=sentiment.capitalize(),
            width=0.62,
        )

        for index, value in enumerate(values):
            if value >= 4:
                ax.text(
                    index,
                    bottom[index] + value / 2,
                    f"{value:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=9,
                )

        bottom = [
            bottom[index] + values[index]
            for index in range(len(values))
        ]

    ax.set_title(
        "Sentiment Distribution Across Ethiopian Media Sources",
        fontsize=14,
        pad=18,
    )

    ax.set_ylabel("Percentage of manually reviewed comments")
    ax.set_xlabel("Media source")

    ax.set_xticks(list(x_positions))
    ax.set_xticklabels(data["source_name"])

    ax.set_ylim(0, 105)
    ax.set_yticks(range(0, 101, 10))
    ax.set_yticklabels([f"{value}%" for value in range(0, 101, 10)])

    ax.legend(
        title="Manual sentiment",
        bbox_to_anchor=(1.02, 1),
        loc="upper left",
    )

    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    fig.text(
        0.5,
        0.015,
        "Based on 30 manually reviewed comments per source (90 comments total).",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=[0, 0.05, 0.85, 1])

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        OUTPUT_FILE,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    print("\nChart saved successfully:")
    print(OUTPUT_FILE)


if __name__ == "__main__":
    main()
