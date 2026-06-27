import os
from datetime import datetime, timedelta, timezone

import httpx
from loguru import logger

from sentiment_analysis.sources import NewsItem

_BASE_URL = "https://data.alpaca.markets/v1beta1/news"


def _items_from_article(article: dict) -> list[NewsItem]:
    published = datetime.fromisoformat(article["created_at"].replace("Z", "+00:00"))
    return [
        NewsItem(
            title=article.get("headline", "").strip(),
            summary=article.get("summary", "").strip(),
            published=published,
            source=article.get("source", ""),
            url=article.get("url", ""),
            ticker=symbol,
            article_id=str(article["id"]),
        )
        for symbol in article.get("symbols", [])
    ]


def fetch_news(
    symbols: list[str],
    start: datetime | None = None,
    batch_size: int = 200,
) -> list[NewsItem]:
    if start is None:
        start = datetime.now(tz=timezone.utc) - timedelta(days=1)

    headers = {"APCA-API-KEY-ID": os.environ["ALPACA_API_KEY"], "APCA-API-SECRET-KEY": os.environ["ALPACA_API_SECRET"]}
    items: list[NewsItem] = []
    batches = [symbols[i:i + batch_size] for i in range(0, len(symbols), batch_size)]

    for batch_num, batch in enumerate(batches, 1):
        logger.info("Fetching Alpaca news batch {}/{} ({} symbols)", batch_num, len(batches), len(batch))
        params: dict = {
            "symbols": ",".join(batch),
            "start":   start.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "limit":   50,
            "include_content": "false",
        }
        while True:
            try:
                resp = httpx.get(_BASE_URL, headers=headers, params=params, timeout=30)
                resp.raise_for_status()
            except httpx.HTTPError as exc:
                logger.warning("Alpaca request failed for batch {}: {}", batch_num, exc)
                break
            data = resp.json()
            for article in data.get("news", []):
                items.extend(_items_from_article(article))
            next_token = data.get("next_page_token")
            if not next_token:
                break
            params["page_token"] = next_token

    logger.info("Alpaca fetch complete: {} items across {} tickers", len(items), len(symbols))
    return items
