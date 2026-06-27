from dataclasses import dataclass
from datetime import datetime


@dataclass
class NewsItem:
    title: str
    summary: str
    published: datetime
    source: str
    url: str
    ticker: str | None = None
    article_id: str | None = None
