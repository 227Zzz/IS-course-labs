"""Task1: Data preparation for the phishing email"""

import re
from functools import lru_cache
from html import unescape
from pathlib import Path

import pandas as pd
from datasets import load_dataset
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.model_selection import train_test_split

SEED = 42
DATASET = "zefang-liu/phishing-email-dataset"
CSV_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/main/Phishing_Email.csv"
LABELS = {"Safe Email": 0, "Phishing Email": 1}


def load_emails():
    """The source provides one split. 
    We create the evaluation splits ourselves."""
    local_csv = Path(__file__).parent / "local" / "Phishing_Email.csv"
    if local_csv.exists():
        raw = pd.read_csv(local_csv)
    else:
        try:
            raw = load_dataset(DATASET, split="train").to_pandas()
            
        # If load_dataset() fails, read the CSV
        except Exception as error:
            print(f"Dataset loader failed ({type(error).__name__}). Reading the source CSV.")
            raw = pd.read_csv(CSV_URL)

    data = raw[["Email Text", "Email Type"]].copy()
    data.columns = ["raw_text", "email_type"]
    data.index.name = "email_id"
    data["label"] = data["email_type"].map(LABELS)
    if data["label"].isna().any():
        raise ValueError("Check missing or unexpected values in Email Type.")
    return data


def audit_emails(raw):
    """Remove missing bodies and duplicates without changing the source IDs."""
    text = raw["raw_text"].str.strip()
    missing = text.isna()
    blank = text.eq("").fillna(False)
    valid = raw.loc[~(missing | blank)].copy()
    key = text.loc[valid.index]
    # Remove every copy of a contradictory body, even its first occurrence.
    conflict = valid.groupby(key)["label"].transform("nunique").gt(1)
    placeholder = key.str.lower().eq("empty")
    repeated = key.duplicated()
    drop = conflict | placeholder | repeated
    emails = valid.loc[~drop].copy()

    counts = pd.Series({
        "Source rows": len(raw),
        "Missing bodies": missing.sum(),
        "Whitespace-only or empty bodies": blank.sum(),
        "Repeated nonblank rows beyond the first": repeated.sum(),
        "Distinct bodies with conflicting labels": key[conflict].nunique(),
        "Rows with conflicting labels (all removed)": conflict.sum(),
        "Literal 'empty' rows outside conflicts": (placeholder & ~conflict).sum(),
        "Other duplicate rows removed": (repeated & ~conflict & ~placeholder).sum(),
        "Retained rows": len(emails),
    })
    removed = (missing.sum() + blank.sum() + conflict.sum()
               + (placeholder & ~conflict).sum()
               + (repeated & ~conflict & ~placeholder).sum())
    assert len(raw) == len(emails) + removed
    return counts, emails


def split_emails(emails, *, group_cleaned=True):
    """Stratify by label and keep identical cleaned bodies in the same split."""
    train, rest = train_test_split(
        emails, test_size=0.30, stratify=emails["label"], random_state=SEED
    )
    validation, test = train_test_split(
        rest, test_size=0.50, stratify=rest["label"], random_state=SEED
    )
    if not group_cleaned:
        return train, validation, test

    # Dropping urltoken from clean_token recovers clean_removed (checked in 1.3).
    # Grouping by clean_removed therefore covers both text versions.
    names = ("train", "validation", "test")
    assignment = pd.Series(index=emails.index, dtype="object")
    for name, frame in zip(names, (train, validation, test)):
        assignment.loc[frame.index] = name

    repeated = emails["clean_removed"].duplicated(keep=False)
    singles = emails.loc[~repeated].sample(frac=1, random_state=SEED)
    available = {}
    for email_id, label in singles["label"].items():
        key = (assignment.at[email_id], label)
        available.setdefault(key, []).append(email_id)

    # Keep each group where most of its members already are. Swap each
    # misplaced row with a singleton of the same class to preserve all counts.
    for _, group in emails.loc[repeated].groupby("clean_removed", sort=False):
        target = assignment.loc[group.index].value_counts().idxmax()
        for email_id, label in group["label"].items():
            current = assignment.at[email_id]
            if current != target:
                partner = available[(target, label)].pop()
                assignment.at[partner] = current
                assignment.at[email_id] = target

    return tuple(emails.loc[assignment == name].copy() for name in names)


# Some source emails separate punctuation with spaces, e.g. www . example . com.
# Require a dotted host in that case, so a bare "http : / /" does not count.
SPACED_PREFIX = r"(?:https?[ \t]+:[ \t]*/[ \t]*/[ \t]*|https?://[ \t]+|www[ \t]+\.[ \t]*)"
HOST = r"[a-z0-9-]+(?:[ \t]*\.[ \t]*[a-z0-9-]+)+"
PATH = r"(?:[ \t]*[/#?&=][ \t]*[a-z0-9_~%+-]+(?:\.[a-z0-9_-]+)*)*(?:[ \t]*/)?"
COMPACT_URL = r"""\b(?:https?://|www\.)[^\s<>"']+"""
URL = re.compile(rf"\b{SPACED_PREFIX}{HOST}{PATH}|{COMPACT_URL}", re.IGNORECASE)
URL_TOKEN = "urltoken"
TAG = re.compile(r"</?[a-zA-Z][^<>]*>")
PUNCTUATION = re.compile(r"[\W_]+")


def prepare_nltk():
    """Fetch only resources missing from this machine."""
    import nltk
    for name, corpus in [("stopwords", stopwords), ("wordnet", nltk.corpus.wordnet)]:
        try:
            corpus.ensure_loaded()
        except LookupError:
            nltk.download(name, quiet=True, raise_on_error=True)


@lru_cache(maxsize=1)
def english_stopwords():
    return set(stopwords.words("english"))


# Reuse results for words that occur in many emails.
lemmatize = lru_cache(maxsize=100_000)(WordNetLemmatizer().lemmatize)


def clean_versions(text, *, show_steps=False):
    """Return matching texts with URLs removed and with one marker per URL."""
    text = unescape(text).lower()
    if show_steps:
        print("Lowercase        ", text)

    # Replace addresses first so that removing a tag does not lose its href.
    marker = f" {URL_TOKEN} "
    text = URL.sub(marker, text)

    def keep_markers(tag):
        return " " + marker * tag.group().count(marker)

    text = TAG.sub(keep_markers, text)
    text = PUNCTUATION.sub(" ", text)
    words = word_tokenize(text, preserve_line=True)
    if show_steps:
        print("Tokens           ", words)

    stop_words = english_stopwords()
    words = [word for word in words if word not in stop_words]
    if show_steps:
        print("Without stopwords", words)

    lemmas = [lemmatize(word) if word != URL_TOKEN else word for word in words]
    removed = " ".join(word for word in lemmas if word != URL_TOKEN)
    marked = " ".join(lemmas)
    return removed, marked


def anonymize_people(text, nlp):
    """Replace only the spans marked PERSON. Work backwards to keep offsets valid."""
    people = [ent for ent in nlp(text).ents if ent.type == "PERSON"]
    for person in reversed(people):
        text = text[:person.start_char] + "[PERSON]" + text[person.end_char:]
    return text

