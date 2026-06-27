import hashlib
import time
from datetime import datetime, timezone
from urllib.parse import urlparse

import feedparser
from loguru import logger

from sentiment_analysis.sources import NewsItem


def _article_id(url: str) -> str:
    parsed = urlparse(url)
    canonical = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
    return hashlib.sha1(canonical.encode()).hexdigest()[:16]


def fetch_ticker(symbol: str) -> list[NewsItem]:
    feed = feedparser.parse(f"https://finance.yahoo.com/rss/headline?s={symbol}")
    items = []
    for entry in feed.entries:
        t = entry.get("published_parsed") or entry.get("updated_parsed")
        items.append(NewsItem(
            title=entry.get("title", "").strip(),
            summary=entry.get("summary", "").strip(),
            published=datetime(*t[:6], tzinfo=timezone.utc) if t else datetime.now(tz=timezone.utc),
            source="Yahoo Finance",
            url=entry.get("link", ""),
            ticker=symbol,
            article_id=_article_id(entry.get("link", "")),
        ))
    return items


def fetch_tickers(
    symbols: list[str],
    start: datetime | None = None,
    sleep_s: float = 0.5,
) -> list[NewsItem]:
    items: list[NewsItem] = []
    for symbol in symbols:
        try:
            fetched = fetch_ticker(symbol)
            if start is not None:
                fetched = [i for i in fetched if i.published >= start]
            items.extend(fetched)
        except Exception as exc:
            logger.warning("RSS fetch failed for {}: {}", symbol, exc)
        time.sleep(sleep_s)
    return items
