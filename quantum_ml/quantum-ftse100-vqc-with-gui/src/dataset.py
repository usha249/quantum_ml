import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

class PreparedDataset:
    def __init__(self, X_train, y_train, X_val, y_val, X_test, y_test, pca=None, scaler=None, feature_cols=None):
        self.X_train, self.y_train = X_train, y_train
        self.X_val, self.y_val = X_val, y_val
        self.X_test, self.y_test = X_test, y_test
        self.pca = pca
        self.scaler = scaler
        self.feature_cols = feature_cols or []

def temporal_split(df: pd.DataFrame, split_date: str):
    train = df[df.index < split_date]
    test  = df[df.index >= split_date]
    return train, test

def build_dataset(df: pd.DataFrame, y: pd.Series, test_split_date: str, n_features_target: int = 6) -> PreparedDataset:
    # align X and y
    df = df.loc[y.index]
    # split
    train_df, test_df = temporal_split(df, test_split_date)
    y_train = y.loc[train_df.index]
    y_test  = y.loc[test_df.index]

    # carve validation from tail of train
    val_size = max(100, int(0.15 * len(train_df)))
    X_train = train_df.iloc[:-val_size]
    X_val   = train_df.iloc[-val_size:]
    y_train = y_train.iloc[:-val_size]
    y_val   = y_train.iloc[-0:len(X_val)] if len(y_train) == 0 else y.loc[X_val.index]

    # scale
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_val_s   = scaler.transform(X_val)
    X_test_s  = scaler.transform(test_df)

    # PCA to n_features_target
    pca = None
    if X_train_s.shape[1] > n_features_target:
        pca = PCA(n_components=n_features_target, random_state=42).fit(X_train_s)
        X_train_s = pca.transform(X_train_s)
        X_val_s   = pca.transform(X_val_s)
        X_test_s  = pca.transform(X_test_s)

    return PreparedDataset(X_train_s, y_train.values, X_val_s, y_val.values, X_test_s, y_test.values, pca=pca, scaler=scaler, feature_cols=list(df.columns))
