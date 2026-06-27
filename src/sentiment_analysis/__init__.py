from dotenv import load_dotenv

load_dotenv()

import os  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

from loguru import logger  # noqa: E402

from sentiment_analysis.pipeline import aggregate, load_tickers, run  # noqa: E402
from sentiment_analysis.store import init_db, recompute_derived, save_articles, save_history  # noqa: E402


def main() -> None:
    init_db()
    csv_path = Path(os.environ["TICKERS_CSV"])
    tickers, ticker_names = load_tickers(csv_path)
    logger.info("Running sentiment pipeline for {} ticker(s)", len(tickers))
    articles = run(tickers, ticker_names=ticker_names, rss_top_n=int(os.environ["RSS_TOP_N"]))
    if not articles.empty:
        save_articles(articles)
        agg = aggregate(articles)
        save_history(agg)
        recompute_derived(agg["ticker"].unique().tolist())
    logger.info("Done. {} article(s) scored across {} ticker(s).", len(articles), len(tickers))
    sys.exit(0)
