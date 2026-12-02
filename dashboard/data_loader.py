"""Loads and normalises the CSV files produced by the ML pipeline.

The dashboard never hardcodes the teammate's exact column names: it looks them
up through COLUMN_ALIASES, and cleans label spellings, so the real CSVs can be
dropped into data/dashboard/ without touching the dashboard code.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("SOCIALPULSE_DATA_DIR", ROOT / "data" / "dashboard"))
COMMENTS_FILE = "comments.csv"   # one row per analysed comment (required)
TOPICS_FILE = "topics.csv"       # one row per topic, with keywords (optional)

SENTIMENTS = ["Positive", "Neutral", "Negative"]
ASSISTANT_ORDER = ["ChatGPT", "Gemini", "Claude"]

# canonical name -> accepted column names (case-insensitive)
COLUMN_ALIASES = {
    "text": ["text", "comment", "comment_text", "body", "content", "clean_text"],
    "assistant": ["assistant", "model", "ai_assistant", "tool", "chatbot", "target"],
    "sentiment": ["sentiment", "predicted_sentiment", "sentiment_label", "sentiment_pred", "label"],
    "topic": ["topic", "topic_label", "topic_name", "predicted_topic", "topic_id"],
    "date": ["date", "created_at", "created_utc", "timestamp", "published_at", "datetime"],
    "id": ["comment_id", "id"],
    "confidence": ["confidence", "sentiment_confidence", "probability"],
    "source": ["source", "platform", "subreddit"],
}
REQUIRED = ["text", "assistant", "sentiment", "topic"]

_SENTIMENT_MAP = {
    "positive": "Positive", "pos": "Positive", "label_2": "Positive",
    "neutral": "Neutral", "neu": "Neutral", "label_1": "Neutral",
    "negative": "Negative", "neg": "Negative", "label_0": "Negative",
}


class DataError(Exception):
    """Raised with a user-readable message when the CSVs can't be used."""


def order_assistants(names) -> list[str]:
    names = list(dict.fromkeys(names))
    known = [a for a in ASSISTANT_ORDER if a in names]
    return known + sorted(n for n in names if n not in ASSISTANT_ORDER)


def _find(df: pd.DataFrame, key: str) -> str | None:
    lookup = {c.strip().lower(): c for c in df.columns}
    for alias in COLUMN_ALIASES[key]:
        if alias in lookup:
            return lookup[alias]
    return None


def _norm_assistant(v) -> str:
    s = str(v).strip().lower()
    if any(k in s for k in ("chatgpt", "gpt", "openai")):
        return "ChatGPT"
    if any(k in s for k in ("gemini", "bard")):
        return "Gemini"
    if "claude" in s:
        return "Claude"
    return str(v).strip().title()


def _norm_topic(v) -> str:
    if pd.isna(v) or str(v).strip() == "":
        return "Uncategorized"
    s = str(v).strip()
    try:  # numeric topic ids (e.g. BERTopic); -1 is the outlier bucket
        n = int(float(s))
        return "Uncategorized" if n == -1 else f"Topic {n}"
    except ValueError:
        return s


def _parse_dates(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        dt = pd.to_datetime(series, unit="s", errors="coerce")
    else:
        dt = pd.to_datetime(series, errors="coerce", utc=True).dt.tz_localize(None)
    return dt.dt.normalize()


def load_comments(path: Path) -> tuple[pd.DataFrame, list[str]]:
    if not path.exists():
        raise DataError(f"`{path.name}` was not found in `{path.parent}`.")
    raw = pd.read_csv(path)
    warnings: list[str] = []

    cols = {k: _find(raw, k) for k in COLUMN_ALIASES}
    missing = [k for k in REQUIRED if cols[k] is None]
    if missing:
        raise DataError(
            f"`{path.name}` is missing column(s) for: {', '.join(missing)}. "
            f"Found columns: {', '.join(raw.columns)}. "
            f"Accepted names are listed in `COLUMN_ALIASES` in data_loader.py."
        )

    df = pd.DataFrame({k: raw[c] for k, c in cols.items() if c is not None})
    df["text"] = df["text"].fillna("").astype(str)
    df["assistant"] = df["assistant"].map(_norm_assistant)
    df["topic"] = df["topic"].map(_norm_topic)

    sent = df["sentiment"].astype(str).str.strip().str.lower().map(_SENTIMENT_MAP)
    bad = sent.isna()
    if bad.any():
        examples = ", ".join(sorted(df.loc[bad, "sentiment"].astype(str).unique())[:5])
        warnings.append(f"{int(bad.sum())} rows dropped: unrecognised sentiment values ({examples}).")
    df["sentiment"] = sent
    df = df[~bad].copy()

    if "date" in df:
        df["date"] = _parse_dates(df["date"])
        if df["date"].isna().all():
            df = df.drop(columns="date")
            warnings.append("Date column could not be parsed; date filters are disabled.")
        elif df["date"].isna().any():
            warnings.append(f"{int(df['date'].isna().sum())} rows have unparseable dates and are hidden when a date range is applied.")
    if "id" not in df:
        df.insert(0, "id", range(1, len(df) + 1))
    if "confidence" in df:
        df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce")

    return df.reset_index(drop=True), warnings


def load_topic_keywords(path: Path) -> dict[str, str]:
    """Optional topics.csv: a topic column plus a keywords column."""
    if not path.exists():
        return {}
    t = pd.read_csv(path)
    tcol = _find(t, "topic")
    kcol = next((c for c in t.columns if c.strip().lower() in ("keywords", "top_words", "terms", "representation")), None)
    if tcol is None or kcol is None:
        return {}
    return {_norm_topic(a): str(b) for a, b in zip(t[tcol], t[kcol])}


def file_signature() -> tuple:
    """Changes whenever a CSV is replaced, so Streamlit's cache refreshes."""
    return tuple(
        (p.name, p.stat().st_mtime_ns) if p.exists() else (p.name, None)
        for p in (DATA_DIR / COMMENTS_FILE, DATA_DIR / TOPICS_FILE)
    )
