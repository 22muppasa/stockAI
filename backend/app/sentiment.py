# sentiment.py
import feedparser
import pandas as pd
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# Ensure lexicon is downloaded
nltk.download('vader_lexicon', quiet=True)

def daily_sentiment(ticker: str) -> dict:
    """Scrape Google News RSS, return date→avg compound score."""
    url  = f"https://news.google.com/rss/search?q={ticker}"
    feed = feedparser.parse(url)
    sia  = SentimentIntensityAnalyzer()
    scores = []
    for entry in feed.entries:
        d    = pd.to_datetime(entry.published).date()
        comp = sia.polarity_scores(entry.title)['compound']
        scores.append((d, comp))
    df = pd.DataFrame(scores, columns=['date','sent'])
    return df.groupby('date')['sent'].mean().to_dict()
