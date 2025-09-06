from dataclasses import dataclass

@dataclass
class Config:
    TICKER: str = "^FTSE"
    START_DATE: str = "2010-01-01"
    HORIZON_DAYS: int = 5
    TEST_SPLIT_DATE: str = "2022-01-01"  # temporal split to mimic forward testing
    SEED: int = 42

    # Quantum model
    N_QUBITS: int = 6           # set by PCA-reduced feature count
    N_LAYERS: int = 2
    LR: float = 0.02
    EPOCHS: int = 20
    BATCH_SIZE: int = 64
