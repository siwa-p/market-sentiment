import os
from dataclasses import dataclass

import torch
from loguru import logger
from transformers import pipeline

MODEL_ID = "ProsusAI/finbert"
_pipe = None


@dataclass
class SentimentResult:
    label: str
    score: float


def score(texts: list[str]) -> list[SentimentResult]:
    global _pipe
    if _pipe is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Loading FinBERT on {}", device)
        _pipe = pipeline(
            "sentiment-analysis",
            model=MODEL_ID,
            device=device,
            model_kwargs={"cache_dir": os.environ["HF_HOME"]},
        )
    raw = _pipe(texts, batch_size=16, truncation=True, max_length=512)
    return [SentimentResult(label=r["label"], score=r["score"]) for r in raw]
