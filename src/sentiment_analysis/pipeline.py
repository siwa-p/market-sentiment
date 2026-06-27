import re
from pathlib import Path

import pandas as pd
from loguru import logger

from datetime import timedelta, timezone
from datetime import datetime as _dt

from sentiment_analysis.finbert import score as score_texts
from sentiment_analysis.sources import NewsItem
from sentiment_analysis.sources.alpaca import fetch_news
from sentiment_analysis.sources.rss import fetch_tickers
from sentiment_analysis.store import seen_article_ids, top_tickers_by_article_count

_DIRECTION: dict[str, float] = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}

_STRIP = re.compile(
    r",?\s*(Inc\.?|Corp\.?|Corporation|Ltd\.?|Limited|Co\.?|Company|plc|LLC|"
    r"Common Stock|Class [A-Z]|Ordinary Shares?|Depositary Shares?|ADS|ADR|"
    r"Units?|Rights?|Warrants?|Holdings?|Group|Technologies?|International|"
    r"Incorporated)\b.*$",
    re.IGNORECASE,
)


def load_tickers(csv_path: Path) -> tuple[list[str], dict[str, list[str]]]:
    df = pd.read_csv(csv_path)[["symbol", "name"]].dropna()
    tickers = df["symbol"].str.strip().str.upper().tolist()
    names: dict[str, list[str]] = {}
    for _, row in df.iterrows():
        symbol = row["symbol"].strip().upper()
        cleaned = _STRIP.sub("", row["name"]).strip().lower()
        if cleaned and cleaned != symbol.lower() and len(cleaned) >= 3:
            names[symbol] = [cleaned]
    return tickers, names


def _is_relevant(item: NewsItem, names: dict[str, list[str]]) -> bool:
    text = f"{item.title} {item.summary}".lower()
    ticker = item.ticker or ""
    if len(ticker) >= 3 and ticker.lower() in text:
        return True
    return any(name in text for name in names.get(ticker, []))


def _text(item: NewsItem) -> str:
    if item.summary:
        return f"{item.title}. {item.summary}"
    return item.title


def run(
    tickers: list[str],
    ticker_names: dict[str, list[str]],
    min_score: float = 0.6,
    filter_relevance: bool = True,
    rss_top_n: int = 100,
) -> pd.DataFrame:

    items: list[NewsItem] = fetch_news(tickers)

    rss_tickers = top_tickers_by_article_count(rss_top_n)
    if rss_tickers:
        cutoff = _dt.now(tz=timezone.utc) - timedelta(days=1)
        rss_items = fetch_tickers(rss_tickers, start=cutoff)
        logger.info("RSS: {} item(s) from {} ticker(s)", len(rss_items), len(rss_tickers))
        items.extend(rss_items)

    if not items:
        logger.info("No articles returned from any source")
        return pd.DataFrame()

    if filter_relevance:
        before = len(items)
        items = [i for i in items if _is_relevant(i, ticker_names)]
        logger.info("Relevance filter: {} → {} items", before, len(items))

    seen: set[tuple[str, str]] = set()
    unique: list[NewsItem] = []
    for item in items:
        key = (item.article_id or item.url, item.ticker)
        if key not in seen:
            seen.add(key)
            unique.append(item)

    candidate_ids = {i.article_id or i.url for i in unique}
    known = seen_article_ids(candidate_ids)
    before_dedup = len(unique)
    unique = [i for i in unique if (i.article_id or i.url) not in known]
    if skipped := before_dedup - len(unique):
        logger.info("Skipping {} already-scored article(s)", skipped)

    if not unique:
        logger.info("No new articles to score")
        return pd.DataFrame()

    results = score_texts([_text(i) for i in unique])

    rows = []
    for item, result in zip(unique, results):
        if result.score < min_score:
            continue
        rows.append({
            "article_id": item.article_id or item.url,
            "ticker":     item.ticker,
            "title":      item.title,
            "summary":    item.summary,
            "published":  item.published,
            "source":     item.source,
            "url":        item.url,
            "sentiment":  result.label,
            "score":      result.score,
        })

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("published", ascending=False).reset_index(drop=True)


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    df = df.copy()
    df["date"] = pd.to_datetime(df["published"]).dt.date.astype(str)
    df["weighted"] = df["sentiment"].map(_DIRECTION) * df["score"]

    return (
        df.groupby(["ticker", "date"])
        .agg(
            sentiment_score=("weighted", "mean"),
            article_count=("title", "count"),
            positive=("sentiment", lambda s: (s == "positive").sum()),
            neutral=("sentiment", lambda s: (s == "neutral").sum()),
            negative=("sentiment", lambda s: (s == "negative").sum()),
            mean_confidence=("score", "mean"),
        )
        .reset_index()
        .assign(positive_ratio=lambda d: d["positive"] / d["article_count"])
        .sort_values(["ticker", "date"], ascending=[True, False])
        .reset_index(drop=True)
    )
