import pandas as pd
import yfinance as yf
from .config import Config
from .utils import project_path

def download_history(ticker: str = None, start: str = None, out_csv: str = None) -> str:
    ticker = ticker or Config.TICKER
    start = start or Config.START_DATE
    out_csv = out_csv or project_path('src', 'data', 'ftse100.csv')
    df = yf.download(ticker, start=start, auto_adjust=True)
    if df.empty:
        raise RuntimeError("Downloaded dataframe is empty. Check ticker or internet connection.")
    df.index.name = 'Date'
    df.to_csv(out_csv)
    return out_csv

if __name__ == "__main__":
    path = download_history()
    print(f"Saved: {path}")
