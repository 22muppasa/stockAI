# predictor.py
import os
import re
import pickle
import yfinance as yf
import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import load_model
from keras_tuner import BayesianOptimization

from .sentiment import daily_sentiment
from .train_pipeline import train_and_tune_model  # see below

MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', '..', 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

def prepare_df(ticker: str) -> pd.DataFrame:
    """Download OHLCV, merge daily sentiment."""
    df = yf.download(ticker, start="2015-01-01", auto_adjust=False, multi_level_index=False).dropna()
    sent_map = daily_sentiment(ticker)
    df['Sentiment'] = [sent_map.get(d, 0.0) for d in df.index.date]
    return df

def get_model_and_scaler(ticker: str):
    """Load cached model+scaler or train-and-cache if missing."""
    if not re.fullmatch(r"[A-Z][A-Z0-9.-]{0,11}", ticker):
        raise ValueError("Invalid symbol")
    model_path  = os.path.join(MODEL_DIR, f"next_v2_{ticker}.keras")
    scaler_path = os.path.join(MODEL_DIR, f"next_v2_{ticker}_scaler.pkl")

    if os.path.exists(model_path) and os.path.exists(scaler_path):
        # load cached
        model  = load_model(model_path)
        scaler = pickle.load(open(scaler_path, "rb"))
    else:
        # train & tune fresh for this ticker
        df     = prepare_df(ticker)
        model, scaler = train_and_tune_model(df)  # returns (keras_model, scaler)
        # cache
        model.save(model_path)
        pickle.dump(scaler, open(scaler_path, "wb"))

    return model, scaler

def predict_next_day(ticker: str) -> float:
    """Return next-day Close prediction."""
    model, scaler = get_model_and_scaler(ticker)
    df            = prepare_df(ticker)
    last_feats    = df[["Open","High","Low","Volume","Sentiment"]].iloc[-1].values.reshape(1, -1)
    Xs            = scaler.transform(last_feats)
    return float(model.predict(Xs).flatten()[0])
