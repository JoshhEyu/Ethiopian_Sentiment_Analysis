
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "comments_cleaned.csv"

OUTPUT_FILE = (
    PROJECT_ROOT
    / "results"
    / "figures"
    / "weekly_comments_by_source.png"
)

SOURCES = ["EBC", "ENA", "Fana"]


def main():
    print("=" * 65)
    print("WEEKLY COMMENT ACTIVITY BY MEDIA SOURCE")
    print("=" * 65)

    data = pd.read_csv(INPUT_FILE)

    data["published_at"] = pd.to_datetime(
        data["published_at"],
        errors="coerce",
        utc=True,
    )

    data = data.dropna(subset=["published_at"])

    # Group publication dates into calendar weeks.
    data["week"] = (
        data["published_at"]
        .dt.tz_localize(None)
        .dt.to_period("W")
    )

    weekly = (
        data.pivot_table(
            index="week",
            columns="source_name",
            values="comment_id",
            aggfunc="count",
            fill_value=0,
        )
        .reindex(columns=SOURCES, fill_value=0)
    )

    print("\nWeekly comment counts:")
    print(weekly.to_string())

    ax = weekly.plot(
        kind="bar",
        figsize=(12, 7),
        width=0.8,
    )

    ax.set_title(
        "Weekly Comment Activity Across Ethiopian Media Sources",
        fontsize=14,
        pad=18,
    )

    ax.set_xlabel("Publication week")
    ax.set_ylabel("Number of comments")

    ax.set_xticklabels(
        [str(week) for week in weekly.index],
        rotation=25,
        ha="right",
    )

    ax.legend(title="Media source")

    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    fig = ax.get_figure()

    fig.text(
        0.5,
        0.015,
        "The final week (Nov 30–Dec 6) is incomplete; data ends Dec 1, 2026.",
        ha="center",
        fontsize=9,
    )

    fig.tight_layout(rect=[0, 0.05, 1, 1])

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
