from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Config:
    # --- data: PaySim (Lopez-Rojas et al.), 6,362,620 synthetic mobile-money transactions over 743 hourly steps ---
    kaggle_dataset: str = "ealaxi/paysim1"
    local_dirs: list = field(default_factory=lambda: ["/kaggle/input"])
    max_rows: int = 0                       # 0 = all rows (full dataset)
    train_frac: float = 0.70                # time-based split by step: first 70 % of transactions train,
    val_frac: float = 0.15                  # next 15 % validation, last 15 % test
    feature_sets: tuple = ("behavioural", "all")   # behavioural = no balance columns (realistic); all = with leaky balances
    seed: int = 42

    # --- directed GraphSAGE with neighbour sampling (mini-batches of transactions) ---
    hidden: int = 64
    layers: int = 2
    fanouts: tuple = (10, 5)                # sampled senders + receivers per account: top layer, bottom layer
    dropout: float = 0.2
    epochs: int = 30
    steps_per_epoch: int = 100
    batch_pos: int = 2_000                  # fraud transactions per batch (sampled with replacement)
    batch_neg: int = 30_000                 # normal transactions per batch
    lr: float = 2e-3

    # --- baselines ---
    lgbm_rounds: int = 600
    lgbm_neg_frac: float = 0.15             # negatives kept for LightGBM training (re-weighted)

    # --- fraud rings ---
    ring_min_accounts: int = 3

    # --- outputs ---
    work_dir: str = "/kaggle/working/fraud"
    hub_model_repo: str = ""                # e.g. "your-hf-user/paysim-fraud-graphsage" (needs HF_TOKEN secret)
    hub_space_repo: str = ""                # e.g. "your-hf-user/fraud-ring-detector"   (Streamlit, Docker Space)
    hf_token_secret: str = "HF_TOKEN"

    # --- checkpoints in your GCS bucket -> resume after a crash ---
    project_id: str = ""
    bucket: str = ""
    bucket_location: str = "US"
    gcs_prefix: str = "fraud-gnn"
    run_name: str = "main"
    local_store: str = ""

    def to_dict(self):
        return asdict(self)
