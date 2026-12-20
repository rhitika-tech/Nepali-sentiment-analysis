"""Collect and clean Google Play reviews of apps used in Nepal.

Produces:
    reviews_raw.csv    every review fetched (deduplicated by review id)
    reviews_clean.csv  filtered, labelled dataset for modelling

Run in Google Colab:
    !pip install -q google-play-scraper pandas
    %run collect_reviews.py
"""
import re
import time

import pandas as pd
from google_play_scraper import Sort, reviews

# global=True: app operates outside Nepal, so keep only reviews that
# carry a Nepal signal (Nepali text or a Nepali place name).
APPS = {
    "eSewa": {"id": "com.f1soft.esewa", "global": False},
    "Khalti": {"id": "com.khalti", "global": False},
    "Pathao": {"id": "com.pathao.user", "global": True},
    "Yango": {"id": "com.yandex.yango", "global": True},
    "inDrive": {"id": "sinet.startup.inDriver", "global": True},
}
N_PER_QUERY = 5000
LANGS = ["en", "ne"]
SORTS = {"newest": Sort.NEWEST, "relevant": Sort.MOST_RELEVANT}
SHORT_WORDS = 3  # reviews under this many words are flagged is_short

ROMAN_NE = {
    # verb endings / copulas
    "cha", "chha", "xa", "xaa", "chaina", "chhaina", "xaina", "xain",
    "ho", "hoina", "hunchha", "huncha", "hunxa", "hudaina", "hudain",
    "bhayo", "vayo", "bhaena", "vayena", "bhako", "vako", "bhayeko",
    "garnu", "garna", "garyo", "garda", "garera", "garxa", "garcha",
    "garne", "gardaina", "milena", "milxa", "dinxa", "lauxa", "janxa",
    "aauxa", "aayena", "chaldaina", "chalena", "khuldaina", "bhanxa",
    "vanxa", "rahexa", "raixa", "parxa", "paryo", "sakiyo", "sakdaina",
    # common words
    "ramro", "naramro", "bekar", "ekdam", "ekdamai", "dherai", "dherei",
    "thik", "thikai", "thikei", "sajilo", "kina", "kasari", "kaile",
    "jaile", "jahile", "sadhai", "paisa", "malai", "hamro", "mero",
    "tara", "pani", "ni", "ta", "aba", "aile", "ahile", "hijo", "din",
    "kei", "kehi", "kun", "yo", "tyo", "yesto", "kasto", "khattam",
    "faltu", "ghatiya", "bhada", "vada", "majhna", "majauxa", "bela",
    "chainey", "chaine", "chahine", "garnus", "hajur", "dai", "yar",
}
# Short or shared tokens: also common in English typos, Hindi/Urdu or
# Romanized Bengali. They count only when 2+ appear together.
WEAK_NE = {
    "ho", "ni", "ta", "yo", "din", "pani", "dai", "yar", "faltu", "paisa",
    "tara", "kun", "tyo", "kei", "mero", "aba", "bela", "kehi", "hajur",
    "ghatiya", "thik", "cha", "hunxa",
}
STRONG_NE = ROMAN_NE - WEAK_NE
HINDI_MARKERS = {
    "hai", "hain", "nahi", "nahin", "raha", "rahi", "rahe", "kyon",
    "kyu", "mein", "kya", "bahut", "accha", "acha", "diya", "liye",
    "karo", "kijiye", "hota", "hogi",
    # Romanized Urdu
    "ha", "hn", "bohat", "bohot", "kiya", "ny", "nh", "itna", "zayda",
    "skti", "huva", "gay",
}
BENGALI_ROMAN = {
    "ami", "amr", "amar", "apnar", "apnara", "apnader", "kore", "korte",
    "korse", "koren", "hoye", "gace", "geche", "ekta", "ektu", "akta",
    "baje", "valo", "bhalo", "kono", "keno", "kintu", "tader", "dey",
    "nai", "jay", "ache", "ase", "akdom", "tk", "taka",
}
HINDI_DEVANAGARI = re.compile(r"(है|हैं|नहीं|में|रहा|रही|क्यों)")
NEPAL_PLACES = re.compile(
    r"\b(?:nepal|nepali|kathmandu|ktm|pokhara|lalitpur|patan|bhaktapur|"
    r"chitwan|butwal|biratnagar|birgunj|dharan|itahari|hetauda|"
    r"nepalgunj|dhangadhi|janakpur|thamel|baneshwor|koteshwor|kalanki|"
    r"chabahil|maharajgunj|lazimpat|sundhara|ratnapark|npr)\b",
    re.IGNORECASE,
)
DEVANAGARI = re.compile(r"[\u0900-\u097F]")
BENGALI = re.compile(r"[\u0980-\u09FF]")
LATIN = re.compile(r"[A-Za-z]")
STRETCH = re.compile(r"(.)\1{2,}")


def tokens(text: str) -> set:
    """Lowercase Latin tokens with stretched letters collapsed."""
    return set(re.findall(r"[a-z]+", STRETCH.sub(r"\1\1", text.lower())))


def detect_script(text: str) -> str:
    """Classify a review's script / language family."""
    text = str(text)
    if BENGALI.search(text):
        return "bengali"
    has_dev = bool(DEVANAGARI.search(text))
    has_lat = bool(LATIN.search(text))
    toks = tokens(text)
    if has_dev and HINDI_DEVANAGARI.search(text):
        return "hindi"
    if has_dev and has_lat:
        return "mixed"
    if has_dev:
        return "devanagari"
    strong = len(toks & STRONG_NE)
    weak = len(toks & WEAK_NE)
    ne_score = strong * 2 + weak
    hi_hits = len(toks & HINDI_MARKERS)
    bn_hits = len(toks & BENGALI_ROMAN)
    if bn_hits >= 2 and bn_hits * 2 > ne_score:
        return "bengali"
    if hi_hits >= 2 and hi_hits * 2 > ne_score:
        return "hindi"
    if strong or weak >= 2:
        return "romanized_ne"
    return "english" if has_lat else "other"


def fetch(app: str, app_id: str) -> list:
    """Fetch reviews for one app across language and sort settings."""
    rows = []
    for lang in LANGS:
        for sort_name, sort in SORTS.items():
            try:
                result, _ = reviews(app_id, lang=lang, country="np",
                                    sort=sort, count=N_PER_QUERY)
            except Exception as err:  # noqa: BLE001 - log and continue
                print(f"  {app}/{lang}/{sort_name}: failed ({err})")
                continue
            print(f"  {app}/{lang}/{sort_name}: {len(result)}")
            rows += [{"app": app, "lang_param": lang, "sort": sort_name,
                      "review_id": r["reviewId"], "text": r["content"],
                      "score": r["score"], "date": r["at"],
                      "thumbs_up": r["thumbsUpCount"]} for r in result]
            time.sleep(1)
    return rows


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Filter, deduplicate and label; logs every step as a funnel."""
    df = raw.drop(columns=["script", "n_words", "is_short", "label_3",
                           "label_bin"], errors="ignore")
    funnel = [("raw (unique ids)", len(df))]

    df = df[df["text"].notna() & (df["text"].str.strip() != "")]
    funnel.append(("non-empty", len(df)))

    df["script"] = df["text"].apply(detect_script)
    df = df[~df["script"].isin(["bengali", "hindi", "other"])]
    funnel.append(("drop bengali/hindi/emoji-only", len(df)))

    global_apps = [a for a, v in APPS.items() if v["global"]]
    nepal_signal = (df["script"] != "english") | df["text"].str.contains(
        NEPAL_PLACES)
    df = df[~df["app"].isin(global_apps) | nepal_signal]
    funnel.append(("global apps: Nepal-signal only", len(df)))

    df["norm"] = df["text"].str.lower().str.replace(r"\s+", " ",
                                                    regex=True).str.strip()
    df = df.drop_duplicates("norm")
    funnel.append(("drop duplicate text", len(df)))

    # Short reviews are kept (most carry clear sentiment, e.g. "Worst
    # apps") and flagged so results can be reported for them separately.
    df["n_words"] = df["text"].str.split().str.len()
    df["is_short"] = df["n_words"] < SHORT_WORDS

    df["label_3"] = df["score"].map({1: "neg", 2: "neg", 3: "neu",
                                     4: "pos", 5: "pos"})
    df["label_bin"] = df["label_3"].map({"neg": 0, "pos": 1})

    print("\nCleaning funnel:")
    for step, n in funnel:
        print(f"  {step:<34}{n:>7}")
    return df.drop(columns="norm")


def report(df: pd.DataFrame) -> None:
    """Print the headline EDA numbers for the proposal."""
    print(f"\nClean reviews: {len(df)}")
    print("\nScript share (%):")
    print((df["script"].value_counts(normalize=True) * 100).round(1))
    print("\nReviews per app x script:")
    print(pd.crosstab(df["app"], df["script"], margins=True))
    print("\nLabel distribution (3-class):")
    print(df["label_3"].value_counts())
    nepali = df["script"].isin(["romanized_ne", "devanagari", "mixed"])
    print(f"\nNepali / code-mixed reviews: {nepali.sum()} "
          f"({nepali.mean():.1%})")
    print(f"Short reviews (< {SHORT_WORDS} words, kept and flagged): "
          f"{df['is_short'].sum()} ({df['is_short'].mean():.1%})")
    print("Target: >= 1000 Nepali/code-mixed, >= 5000 total.")


def main() -> None:
    rows = []
    for name, cfg in APPS.items():
        rows += fetch(name, cfg["id"])
    raw = pd.DataFrame(rows).drop_duplicates("review_id")
    raw.to_csv("reviews_raw.csv", index=False)
    print(f"\nSaved reviews_raw.csv ({len(raw)} rows)")

    df = clean(raw)
    df.to_csv("reviews_clean.csv", index=False)
    print("Saved reviews_clean.csv")
    report(df)


if __name__ == "__main__":
    main()
