import os
import sqlite3
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from loguru import logger

load_dotenv()

DB_PATH = Path(os.environ["SENTIMENT_DB"])

_SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
    article_id  TEXT,
    ticker      TEXT,
    date        TEXT,
    title       TEXT,
    summary     TEXT,
    sentiment   TEXT,
    score       REAL,
    url         TEXT,
    source      TEXT,
    PRIMARY KEY (article_id, ticker)
);
CREATE TABLE IF NOT EXISTS daily_sentiment (
    ticker              TEXT,
    date                TEXT,
    sentiment_score     REAL,
    article_count       INTEGER,
    positive            INTEGER,
    neutral             INTEGER,
    negative            INTEGER,
    mean_confidence     REAL,
    positive_ratio      REAL,
    sentiment_delta     REAL,
    score_3d_avg        REAL,
    article_count_delta INTEGER,
    PRIMARY KEY (ticker, date)
);
"""


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(path)


def init_db(path: Path = DB_PATH) -> None:
    with _connect(path) as conn:
        conn.executescript(_SCHEMA)



def seen_article_ids(candidates: set[str], path: Path = DB_PATH) -> set[str]:
    if not path.exists() or not candidates:
        return set()
    placeholders = ",".join("?" * len(candidates))
    with _connect(path) as conn:
        rows = conn.execute(
            f"SELECT DISTINCT article_id FROM articles WHERE article_id IN ({placeholders})",
            list(candidates),
        ).fetchall()
    return {r[0] for r in rows}


def save_articles(df: pd.DataFrame, path: Path = DB_PATH) -> None:
    if df.empty:
        return
    init_db(path)
    out = df.copy()
    out["date"] = pd.to_datetime(out["published"]).dt.date.astype(str)
    rows = out[["article_id", "ticker", "date", "title", "summary", "sentiment", "score", "url", "source"]].values.tolist()
    with _connect(path) as conn:
        conn.executemany("INSERT OR REPLACE INTO articles VALUES (?,?,?,?,?,?,?,?,?)", rows)
    logger.info("{} article(s) saved → {}", len(rows), path)


def save_history(df: pd.DataFrame, path: Path = DB_PATH) -> None:
    if df.empty:
        return
    init_db(path)
    cols = ["ticker", "date", "sentiment_score", "article_count", "positive", "neutral",
            "negative", "mean_confidence", "positive_ratio", "sentiment_delta",
            "score_3d_avg", "article_count_delta"]
    for c in cols:
        if c not in df.columns:
            df = df.copy()
            df[c] = None
    rows = df[cols].values.tolist()
    with _connect(path) as conn:
        conn.executemany("INSERT OR REPLACE INTO daily_sentiment VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    logger.info("{} daily row(s) saved → {}", len(rows), path)


def recompute_derived(tickers: list[str], path: Path = DB_PATH) -> None:
    if not tickers or not path.exists():
        return
    with _connect(path) as conn:
        for ticker in tickers:
            df = pd.read_sql_query(
                "SELECT ticker, date, sentiment_score, article_count FROM daily_sentiment WHERE ticker = ? ORDER BY date ASC",
                conn, params=[ticker],
            )
            if df.empty:
                continue
            df["sentiment_delta"] = df["sentiment_score"].diff()
            df["score_3d_avg"] = df["sentiment_score"].rolling(3, min_periods=3).mean()
            df["article_count_delta"] = df["article_count"].diff()
            out = df[["sentiment_delta", "score_3d_avg", "article_count_delta", "ticker", "date"]].copy()
            out = out.where(out.notna(), other=None)
            conn.executemany(
                "UPDATE daily_sentiment SET sentiment_delta=?, score_3d_avg=?, article_count_delta=? WHERE ticker=? AND date=?",
                out.values.tolist(),
            )
    logger.debug("recompute_derived: updated {} ticker(s)", len(tickers))


def top_tickers_by_article_count(n: int, path: Path = DB_PATH) -> list[str]:
    if not path.exists():
        return []
    with _connect(path) as conn:
        rows = conn.execute(
            "SELECT ticker FROM daily_sentiment GROUP BY ticker ORDER BY SUM(article_count) DESC LIMIT ?",
            [n],
        ).fetchall()
    return [r[0] for r in rows]
