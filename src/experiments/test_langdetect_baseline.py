
from pathlib import Path

import pandas as pd

from langdetect import detect, DetectorFactory
from langdetect.lang_detect_exception import LangDetectException


# Ensure reproducible language-detection results
DetectorFactory.seed = 0


ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    ROOT / "data" / "annotated" / "language_review_sample.csv"
)


LANGUAGE_CODES = {
    "am": "amharic",
    "en": "english",
    "ar": "arabic",
    "ti": "tigrinya",
}


def detect_language(text):

    if pd.isna(text) or not str(text).strip():
        return "detection_failed"

    try:
        code = detect(str(text))
        return LANGUAGE_CODES.get(code, code)

    except LangDetectException:
        return "detection_failed"


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE, encoding="utf-8-sig")

    df["predicted_language"] = df["comment_text"].apply(
        detect_language
    )

    print("=" * 65)
    print("LANGUAGE DETECTION BASELINE EXPERIMENT")
    print("=" * 65)

    print("\n1. Total comments:", len(df))

    print("\n2. Automatic language predictions")

    print(
        df["predicted_language"]
        .value_counts(dropna=False)
        .to_string()
    )

    print("\n3. Manual versus automatic predictions")

    print(
        pd.crosstab(
            df["language_manual"],
            df["predicted_language"],
            margins=True
        ).to_string()
    )

    print("\n4. Sample prediction disagreements")

    disagreements = df[
        df["language_manual"] != df["predicted_language"]
    ]

    print("Disagreements:", len(disagreements))

    for _, row in disagreements.head(15).iterrows():

        print("\nComment:", row["comment_text"])
        print("Manual:", row["language_manual"])
        print("Automatic:", row["predicted_language"])

    print("\n" + "=" * 65)
    print("EXPERIMENT COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
