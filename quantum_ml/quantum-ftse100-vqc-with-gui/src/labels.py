import numpy as np
import pandas as pd

def make_binary_labels(df: pd.DataFrame, horizon_days: int = 5) -> pd.Series:
    fut_ret = df['Close'].shift(-horizon_days) / df['Close'] - 1.0
    y = (fut_ret > 0).astype(int)
    return y.iloc[:-horizon_days]  # drop last horizon days where label is NaN
