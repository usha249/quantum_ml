import json
from .quantum_model import VQC
from .classical_baseline import train_logreg, train_rf, evaluate_model

def train_all(ds, cfg):
    # Quantum
    vqc = VQC(n_qubits=ds.X_train.shape[1], n_layers=cfg.N_LAYERS, seed=cfg.SEED)
    hist = vqc.fit(ds.X_train, ds.y_train, ds.X_val, ds.y_val, epochs=cfg.EPOCHS, lr=cfg.LR, batch_size=cfg.BATCH_SIZE)

    # Classical
    logreg = train_logreg(ds.X_train, ds.y_train)
    rf = train_rf(ds.X_train, ds.y_train)

    results = {
        "vqc_history": hist,
        "models": {
            "vqc": vqc,
            "logreg": logreg,
            "rf": rf
        }
    }
    return results
