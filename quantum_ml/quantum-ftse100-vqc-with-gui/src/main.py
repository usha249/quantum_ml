import argparse
import json
import os
import pandas as pd
from .config import Config
from .utils import project_path
from .features import build_features
from .labels import make_binary_labels
from .dataset import build_dataset
from .train import train_all
from .evaluate import evaluate_binary
from .data_download import download_history

def cmd_download(args):
    out = download_history(args.ticker, args.start, project_path('src', 'data', 'ftse100.csv'))
    print(f"Saved data to: {out}")

def load_or_read(csv_path):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"{csv_path} not found. Run `python -m src.main download` first or use the sample file.")
    df = pd.read_csv(csv_path, parse_dates=['Date']).set_index('Date')
    return df

def cmd_featurize(args):
    csv_path = project_path('src', 'data', 'ftse100.csv')
    if not os.path.exists(csv_path):
        # fall back to sample
        csv_path = project_path('src', 'data', 'sample_ftse100.csv')
        print("Using bundled sample data (offline demo).")
    df = load_or_read(csv_path)
    X_df = build_features(df)
    y = make_binary_labels(X_df, horizon_days=args.horizon)
    X_df = X_df.loc[y.index]
    out_feat = project_path('src', 'data', 'features.parquet')
    out_lbl  = project_path('src', 'data', 'labels.parquet')
    X_df.to_parquet(out_feat)
    y.to_frame('label').to_parquet(out_lbl)
    print(f"Saved features to: {out_feat}\nSaved labels to: {out_lbl}")

def cmd_train(args):
    from .config import Config as CFG
    # load features
    feat_pq = project_path('src', 'data', 'features.parquet')
    lbl_pq  = project_path('src', 'data', 'labels.parquet')
    X = pd.read_parquet(feat_pq)
    y = pd.read_parquet(lbl_pq)['label']

    ds = build_dataset(X, y, test_split_date=CFG.TEST_SPLIT_DATE, n_features_target=CFG.N_QUBITS)
    results = train_all(ds, CFG)

    # evaluate on test
    vqc = results['models']['vqc']
    logreg = results['models']['logreg']
    rf = results['models']['rf']

    vqc_proba = vqc.predict_proba(ds.X_test)
    lg_proba = logreg.predict_proba(ds.X_test)[:,1]
    rf_proba = rf.predict_proba(ds.X_test)[:,1]

    report = {
        "test_vqc": evaluate_binary(ds.y_test, vqc_proba),
        "test_logreg": evaluate_binary(ds.y_test, lg_proba),
        "test_rf": evaluate_binary(ds.y_test, rf_proba),
        "meta": {
            "n_train": int(len(ds.X_train)),
            "n_val": int(len(ds.X_val)),
            "n_test": int(len(ds.X_test)),
            "features": ds.feature_cols,
        }
    }
    out_json = project_path('src', 'data', 'report.json')
    with open(out_json, 'w') as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"Report saved to: {out_json}")

def cmd_evaluate(args):
    rpt = project_path('src', 'data', 'report.json')
    if not os.path.exists(rpt):
        raise FileNotFoundError("No report.json found. Run training first.")
    with open(rpt) as f:
        print(f.read())

def main():
    parser = argparse.ArgumentParser(description="Quantum ML: FTSE 100 VQC")
    sub = parser.add_subparsers()

    p_dl = sub.add_parser('download', help='Download FTSE 100 data')
    p_dl.add_argument('--ticker', default=Config.TICKER)
    p_dl.add_argument('--start', default=Config.START_DATE)
    p_dl.set_defaults(func=cmd_download)

    p_feat = sub.add_parser('featurize', help='Build features & labels')
    p_feat.add_argument('--horizon', type=int, default=Config.HORIZON_DAYS)
    p_feat.set_defaults(func=cmd_featurize)

    p_train = sub.add_parser('train', help='Train quantum + baselines and evaluate on test')
    p_train.add_argument('--epochs', type=int, default=Config.EPOCHS)
    p_train.add_argument('--batch-size', type=int, default=Config.BATCH_SIZE)
    p_train.set_defaults(func=cmd_train)

    p_eval = sub.add_parser('evaluate', help='Print last report')
    p_eval.set_defaults(func=cmd_evaluate)

    p_all = sub.add_parser('all', help='Run the full pipeline')
    def run_all(args):
        try:
            cmd_download(args)
        except Exception as e:
            print(f"Download failed ({e}). Falling back to sample data.")
        cmd_featurize(args)
        cmd_train(args)
    p_all.set_defaults(func=run_all)

    args = parser.parse_args()
    if hasattr(args, 'func'):
        args.func(args)
    else:
        parser.print_help()

if __name__ == '__main__':
    main()
