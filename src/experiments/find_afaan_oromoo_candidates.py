import pandas as pd
import re

INPUT_FILE = "data/processed/comments_cleaned.csv"

# Common Afaan Oromoo words and expressions.
# These are search clues, not definitive language identifiers.
OROMO_CUES = [
    "magaalaa", "guddicha", "itoophiyaa", "jedhu",
    "garuu", "ummata", "mootummaa", "baayyee",
    "xuraawaa", "dhugaa", "keessan", "nagaa",
    "akkam", "maal", "ani", "ati", "nuti",
    "isaan", "nama", "qofa", "waan", "biyya",
    "oromoo", "oromia", "finfinnee", "akkuma",
    "jira", "jiru", "hin", "dha", "fi",
    "yoo", "kana", "sana", "ta'uu", "ta'e",
    "barbaada", "danda'a", "dandeettii",
    "jabaadhu", "jajjabeessa", "siif"
]

df = pd.read_csv(INPUT_FILE).fillna("")

def find_oromo_cues(text):
    text = str(text).lower()
    words = set(re.findall(r"[a-z']+", text))
    return sorted(words.intersection(OROMO_CUES))

df["oromo_cues"] = df["comment_text"].apply(find_oromo_cues)

# Require at least two matching clues to create a shortlist.
candidates = df[df["oromo_cues"].apply(len) >= 2].copy()

# Exclude the three comments already reviewed and confirmed as
# Afaan Oromoo or mixed Amharic/Afaan Oromoo.
reviewed_ids = {
    "UgwaNqdcndbV8mJLlKt4AaABAg",
    "Ugw_aRb_7e3VxfugW8N4AaABAg",
    "Ugx6rKn0pZKvObpsU5V4AaABAg",
    "Ugz_-KL1KB_Bn2eMwNt4AaABAg",
}

candidates = candidates[
    ~candidates["comment_id"].isin(reviewed_ids)
]

print("=" * 70)
print("POSSIBLE AFAAN OROMOO COMMENTS — MANUAL REVIEW REQUIRED")
print("=" * 70)
print("Candidates found:", len(candidates))

for i, (_, row) in enumerate(candidates.iterrows(), start=1):
    print(f"\nCandidate {i}")
    print("Comment ID:", row["comment_id"])
    print("Source:", row["source_name"])
    print("Possible Afaan Oromoo words:", ", ".join(row["oromo_cues"]))
    print("Comment:", row["comment_text"])