# Quantum ML: FTSE 100 Index — Variational Quantum Classifier (VQC)

Classify short-term **future market direction** of the FTSE 100 using a **Variational Quantum Classifier** (PennyLane) and compare against classical baselines.

> Theme: *Quantum ML — FTSE 100 index*
>
> Timeframe: **6-month project**

---

## 📦 Project Structure

```
quantum-ftse100-vqc/
├─ README.md
├─ requirements.txt
├─ src/
│  ├─ __init__.py
│  ├─ config.py
│  ├─ data/
│  │  ├─ sample_ftse100.csv
│  ├─ data_download.py
│  ├─ features.py
│  ├─ labels.py
│  ├─ dataset.py
│  ├─ quantum_model.py
│  ├─ classical_baseline.py
│  ├─ train.py
│  ├─ evaluate.py
│  ├─ utils.py
│  └─ main.py
├─ notebooks/
│  └─ 01_explore_data.ipynb
├─ scripts/
│  ├─ fetch_data.sh
│  └─ run_training.sh
└─ Dockerfile
```

## 🚀 Quickstart

```bash
# 1) (Optional) create a virtual env
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2) Install dependencies
pip install -r requirements.txt

# 3) Download FTSE 100 data (^FTSE) and build features/labels
python -m src.main download --ticker ^FTSE --start 2010-01-01
python -m src.main featurize --horizon 5

# 4) Train quantum + baseline models
python -m src.main train --epochs 20 --batch-size 64

# 5) Evaluate
python -m src.main evaluate
```

**No internet?** A small `sample_ftse100.csv` is included so you can test the pipeline offline.

---

## 🧠 Task Definition

- **Input:** Daily OHLCV time series of FTSE 100 (^FTSE).
- **Target (binary):** Whether the **future return** over `horizon` days is **positive (`1`)** or **non‑positive (`0`)**.
- **Features:** Log returns, moving averages, volatility, RSI, momentum, and PCA-reduced signals to match quantum qubit count.

---

## 🧪 Models

- **Quantum:** Variational Quantum Classifier (PennyLane) with angle embedding + entangling layers. Number of qubits = number of embedded features (configurable).
- **Classical baselines:** Logistic Regression and Random Forest.

---

## 📊 Metrics

Accuracy, F1, ROC-AUC, precision/recall. Temporal split (train/val/test) to avoid leakage.

---

## 🗺️ 6‑Month Plan (suggested)

**Month 1 — Foundations**
- Refresh time-series basics, FTSE 100 structure
- Environment setup, pipeline skeleton, data download
- Baseline classical models working

**Month 2 — Feature Engineering**
- Add indicators (MA, RSI, volatility), normalize, temporal splits
- Robust handling of missing data, outliers

**Month 3 — Quantum Prototype**
- Implement VQC with PennyLane
- Tune qubit count via PCA feature reduction
- First training & evaluation

**Month 4 — Experiments & Tuning**
- Hyperparameter sweeps (layers, entanglement patterns, learning rate)
- Try alternative encodings (Amplitude, Angle, IQP)

**Month 5 — Robustness**
- Rolling/expanding windows, walk‑forward validation
- Transaction cost–aware evaluation (optional)

**Month 6 — Final Report & Packaging**
- Compare quantum vs classical
- Error analysis, ablations
- Prepare slides, paper-style report, and reproducible code

---

## ⚙️ Configuration

Edit `src/config.py`:
- `TICKER`, `START_DATE`
- `HORIZON_DAYS`, `TEST_SPLIT_DATE`
- `N_QUBITS`, `N_LAYERS`, `SEED`

---

## 🐳 Docker (optional)

```bash
docker build -t quantum-ftse100-vqc .
docker run --rm -it -v $(pwd):/app quantum-ftse100-vqc python -m src.main all
```

---

## 📄 License

MIT
