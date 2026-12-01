from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

FILE = ROOT / "data" / "annotated" / "language_review_sample.csv"


def main():

    df = pd.read_csv(FILE, encoding="utf-8-sig")

    amharic = df[df["language_manual"] == "amharic"]

    for script in [
        "Ethiopic script",
        "Latin script",
        "Mixed Ethiopic and Latin",
        "Other / symbols / numbers",
    ]:

        subset = amharic[amharic["script_group"] == script]

        print("\n" + "=" * 75)
        print(f"{script.upper()} — {len(subset)} COMMENTS")
        print("=" * 75)

        for _, row in subset.iterrows():

            print("\nSource:", row["source_name"])
            print("Comment:", row["comment_text"])


if __name__ == "__main__":
    main()