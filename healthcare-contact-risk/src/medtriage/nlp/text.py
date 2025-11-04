import re
from typing import List
from textblob import TextBlob

def clean_text(t: str) -> str:
    t = t.lower()
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def sentiment_polarity(t: str) -> float:
    # range [-1,1]
    return float(TextBlob(t).sentiment.polarity)

def batch_clean(xs: List[str]) -> List[str]:
    return [clean_text(x) for x in xs]

def batch_sentiment(xs: List[str]) -> List[float]:
    return [sentiment_polarity(x) for x in xs]
