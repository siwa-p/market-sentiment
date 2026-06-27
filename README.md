# Sentiment Analysis for Financial News

Scores financial news headlines and summaries with [FinBERT](https://huggingface.co/ProsusAI/finbert), persists daily sentiment history to SQLite. Designed to run as a headless cron job on a home server across a large ticker universe.

---

## How it works

```
tickers_nasdaq.csv (ticker universe)
        │
        ▼
Alpaca News API           ← bulk fetch for all ~7000 tickers (200 per request)
        │
Yahoo Finance RSS         ← extra pass for top 100 tickers by historical article count
        │                    skipped on first run (DB is empty); one request per ticker
        ▼
Relevance filter          ← drops articles where ticker/company name not in title+summary
        │
        ▼
FinBERT scoring           ← positive / negative / neutral + confidence (0–1)
        │
        ▼
Daily aggregation         ← weighted mean sentiment score per ticker per day
        │
        ▼
SQLite persistence        ← sentiment.db in the project root
```

**Model:** FinBERT is BERT-base (~440 MB) fine-tuned on financial text. Outputs `positive`, `negative`, or `neutral` with confidence. CPU inference ~50–150 ms per headline; GPU supported but not required.

**Sentiment score:** `direction × confidence` per article (`positive → +1`, `neutral → 0`, `negative → −1`). Daily score is the mean across all articles for that ticker — a value in `[−1, +1]`.

**Relevance filter:** Alpaca's symbol attribution is loose — one article can be tagged to dozens of tickers. The filter keeps an article for a ticker only if the ticker symbol (≥3 chars) or the company name appears in the title/summary. Company names are derived automatically from `tickers_nasdaq.csv`.

---

## Project structure

```
src/sentiment_analysis/
├── __init__.py           # CLI entry point → main()
├── finbert.py            # FinBERT model wrapper → FinBERTScorer, SentimentResult
├── pipeline.py           # Cron core → run(), aggregate(), build_ticker_names()
├── store.py              # SQLite persistence → save articles + daily_sentiment
└── sources/
    ├── __init__.py       # Shared data type → NewsItem
    ├── alpaca.py         # Alpaca News API client → fetch_news()
    └── rss.py            # Yahoo Finance RSS client → fetch_tickers()

.env                      # API credentials (not committed)
tickers_nasdaq.csv        # Full NASDAQ ticker universe with company names
sentiment.db              # SQLite database (created on first run)
sync_to_server.sh         # rsync project to Ubuntu home server
sync_from_server.sh       # rsync sentiment.db from server to local
setup_server.sh           # Install deps + register cron job on server
```

---

## Setup

**1. Install dependencies**

Requires Python 3.12+, [uv](https://github.com/astral-sh/uv).

```bash
uv sync
```

**2. Configure `.env`**

Copy `.env.example` to `.env` and fill in all values:

```
ALPACA_API_KEY=your-key-id
ALPACA_API_SECRET=your-secret-key
HF_HOME=/path/to/huggingface/cache
SENTIMENT_DB=/path/to/sentiment.db
TICKERS_CSV=/path/to/tickers_nasdaq.csv
RSS_TOP_N=100
```

Get a free Alpaca account at [alpaca.markets](https://alpaca.markets) — no trading required.

---

## Configuration

All variables are required and loaded from `.env`.

| Variable            | Description                                          |
|---------------------|------------------------------------------------------|
| `ALPACA_API_KEY`    | Alpaca API key ID                                    |
| `ALPACA_API_SECRET` | Alpaca API secret key                                |
| `HF_HOME`           | FinBERT model cache directory                        |
| `SENTIMENT_DB`      | SQLite database path                                 |
| `TICKERS_CSV`       | Path to tickers CSV (must have a `symbol` column)    |
| `RSS_TOP_N`         | Number of top tickers to fetch via Yahoo Finance RSS |

---

## Usage

### Daily pipeline (cron / production)

```bash
uv run sentiment-analysis
```

Expected log output:
```
2026-06-03 18:00:01 | INFO | Running sentiment pipeline for 7110 ticker(s)
2026-06-03 18:00:01 | INFO | Loading FinBERT on cpu
2026-06-03 18:00:02 | INFO | Fetching Alpaca news batch 1/36 (200 symbols)
...
2026-06-03 18:00:45 | INFO | Relevance filter: 1842 → 312 items
2026-06-03 18:00:45 | INFO | Skipping 0 already-scored article(s)
2026-06-03 18:02:10 | INFO | 312 article(s) saved → sentiment.db
2026-06-03 18:02:10 | INFO | 289 daily row(s) saved → sentiment.db
2026-06-03 18:02:10 | INFO | Done. 312 article(s) scored across 7110 ticker(s).
```

## Output schema

**`articles` table** (raw scored articles):

| Column       | Type   | Description                         |
|--------------|--------|-------------------------------------|
| `article_id` | TEXT   | Alpaca article ID (primary key)     |
| `ticker`     | TEXT   | Ticker symbol                       |
| `date`       | TEXT   | YYYY-MM-DD                          |
| `title`      | TEXT   | Article headline                    |
| `summary`    | TEXT   | Article summary (40% coverage on Benzinga free tier) |
| `sentiment`  | TEXT   | `positive` / `neutral` / `negative` |
| `score`      | REAL   | FinBERT confidence (0–1)            |
| `url`        | TEXT   | Article URL                         |
| `source`     | TEXT   | Publisher name                      |

**`daily_sentiment` table** (aggregated per ticker per day):

| Column            | Type  | Description                         |
|-------------------|-------|-------------------------------------|
| `ticker`          | TEXT  | Ticker symbol                       |
| `date`            | TEXT  | YYYY-MM-DD                          |
| `sentiment_score` | REAL  | Weighted mean sentiment in [−1, +1] |
| `article_count`   | INT   | Articles scored that day            |
| `positive`        | INT   | Count of positive articles          |
| `neutral`         | INT   | Count of neutral articles           |
| `negative`        | INT   | Count of negative articles          |

---

## Server deployment

**Sync to server:**
```bash
./sync_to_server.sh
```

**First-time setup on server (installs deps + registers cron job):**
```bash
ssh siwa@100.74.70.20
bash /home/siwa/sentiment-analysis/setup_server.sh
```

Cron runs Mon–Fri at 8pm server time. Logs at `/home/siwa/logs/sentiment.log`.

**Sync database back locally:**
```bash
./sync_from_server.sh
```

---

## Dependencies

| Package          | Purpose                                        |
|------------------|------------------------------------------------|
| `transformers`   | FinBERT model                                  |
| `torch`          | Inference backend                              |
| `httpx`          | Alpaca API HTTP client                         |
| `feedparser`     | RSS fetching (pre-trade sanity check)          |
| `pandas`         | DataFrames                                     |
| `loguru`         | Structured logging                             |
| `python-dotenv`  | Load `.env` credentials                        |
