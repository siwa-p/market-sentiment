import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import sqlite3
from dotenv import load_dotenv

load_dotenv()

DB_PATH = Path(os.environ["SENTIMENT_DB"])

with sqlite3.connect(DB_PATH) as conn:
    df = pd.read_sql_query("SELECT sentiment, score FROM articles", conn)

fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
colors = {"positive": "#2ecc71", "neutral": "#95a5a6", "negative": "#e74c3c"}

for ax, sentiment in zip(axes, ["positive", "neutral", "negative"]):
    subset = df[df["sentiment"] == sentiment]["score"]
    ax.hist(subset, bins=30, color=colors[sentiment], edgecolor="white", linewidth=0.5)
    ax.set_title(f"{sentiment.capitalize()} (n={len(subset)})")
    ax.set_xlabel("Confidence Score")
    ax.axvline(subset.mean(), color="black", linestyle="--", linewidth=1, label=f"mean={subset.mean():.2f}")
    ax.legend()

axes[0].set_ylabel("Article Count")
fig.suptitle("FinBERT Confidence Score Distribution by Sentiment", fontsize=13)
plt.tight_layout()

out = Path(__file__).parent / "confidence_distribution.png"
plt.savefig(out, dpi=150)
print(f"Saved → {out}")
