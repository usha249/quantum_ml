import numpy as np
import pandas as pd
from ta.momentum import RSIIndicator
from ta.trend import SMAIndicator
from ta.volatility import BollingerBands

def build_features(price_df: pd.DataFrame) -> pd.DataFrame:
    df = price_df.copy()
    df['Return'] = np.log(df['Close']).diff()
    df['MA_10'] = SMAIndicator(close=df['Close'], window=10).sma_indicator()
    df['MA_20'] = SMAIndicator(close=df['Close'], window=20).sma_indicator()
    df['MA_gap'] = (df['MA_10'] - df['MA_20']) / df['Close']
    df['RSI_14'] = RSIIndicator(close=df['Close'], window=14).rsi()
    bb = BollingerBands(close=df['Close'], window=20, window_dev=2)
    df['BB_high'] = (bb.bollinger_hband() - df['Close'])/df['Close']
    df['BB_low']  = (df['Close'] - bb.bollinger_lband())/df['Close']
    df['Vol_10'] = df['Return'].rolling(10).std()
    df['Mom_10'] = df['Close'].pct_change(10)
    df = df.dropna()
    return df
