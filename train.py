# Trains an NMF matrix factorization model on a MovieLens dataset,
# L2-normalises the resulting factors, and saves user_factors.npy /
# item_factors.npy.
#
# Default (no args) reproduces the original behaviour exactly:
#   MovieLens 100K  ->  models/item_factors.npy, models/user_factors.npy
#
# For the scaling study:
#   python train.py --dataset ml-1m         ->  models/ml-1m/*.npy
#   python train.py --dataset ml-1m --n_factors 50
#
# MovieLens 1M uses a different on-disk format ('::'-separated ratings.dat)
# and non-contiguous movie IDs, so IDs are remapped to contiguous indices.
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42

# Per-dataset on-disk layout.
DATASETS = {
    "ml-100k": {
        "ratings_path": "data/ml-100k/u.data",
        "sep": "\t",
        "models_dir": "models",
    },
    "ml-1m": {
        "ratings_path": "data/ml-1m/ratings.dat",
        "sep": "::",
        "models_dir": "models/ml-1m",
    },
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train an NMF recommender model.")
    p.add_argument("--dataset", choices=list(DATASETS), default="ml-100k")
    p.add_argument("--n_factors", type=int, default=20,
                   help="number of latent factors (default 20)")
    return p.parse_args()


def load_ratings(cfg: dict) -> pd.DataFrame:
    """Read a MovieLens ratings file into a DataFrame with columns
    user_id, item_id, rating. The '::' separator (ml-1m) needs the python
    engine. IDs are left as-is here and remapped by the caller."""
    if not os.path.exists(cfg["ratings_path"]):
        raise SystemExit(
            f"ratings file not found: {cfg['ratings_path']}\n"
            "For ml-1m, run 'python prepare_datasets.py' first."
        )
    df = pd.read_csv(
        cfg["ratings_path"],
        sep=cfg["sep"],
        names=["user_id", "item_id", "rating", "timestamp"],
        engine="python" if len(cfg["sep"]) > 1 else "c",
        encoding="latin-1",
    )
    return df[["user_id", "item_id", "rating"]]


def main() -> None:
    args = parse_args()
    cfg = DATASETS[args.dataset]
    n_components = args.n_factors

    df = load_ratings(cfg)

    # Remap (possibly non-contiguous) IDs to contiguous 0-based indices.
    user_ids = sorted(df["user_id"].unique())
    item_ids = sorted(df["item_id"].unique())
    user_index = {uid: i for i, uid in enumerate(user_ids)}
    item_index = {iid: i for i, iid in enumerate(item_ids)}
    n_users = len(user_ids)
    n_items = len(item_ids)

    df = df.assign(
        u=df["user_id"].map(user_index),
        i=df["item_id"].map(item_index),
    )

    train_df, test_df = train_test_split(
        df, test_size=0.2, random_state=RANDOM_STATE,
    )

    print(
        f"dataset={args.dataset}  users={n_users}  items={n_items}  "
        f"ratings={len(df)}  n_factors={n_components}"
    )

    R_train = np.zeros((n_users, n_items))
    for row in train_df.itertuples():
        R_train[row.u, row.i] = row.rating

    model = NMF(
        n_components=n_components,
        init="random",
        random_state=RANDOM_STATE,
        max_iter=500,
    )
    user_factors = model.fit_transform(R_train)
    item_factors = model.components_.T  # (n_items, n_components)

    # L2-normalise rows so dot products behave as cosine similarities.
    user_norms = np.linalg.norm(user_factors, axis=1, keepdims=True)
    item_norms = np.linalg.norm(item_factors, axis=1, keepdims=True)
    user_factors = user_factors / np.where(user_norms == 0, 1, user_norms)
    item_factors = item_factors / np.where(item_norms == 0, 1, item_norms)

    models_dir = cfg["models_dir"]
    os.makedirs(models_dir, exist_ok=True)
    np.save(os.path.join(models_dir, "user_factors.npy"), user_factors)
    np.save(os.path.join(models_dir, "item_factors.npy"), item_factors)

    # Report test RMSE on the held-out 20%.
    preds = user_factors @ item_factors.T
    squared_errors = [
        (preds[row.u, row.i] - row.rating) ** 2 for row in test_df.itertuples()
    ]
    rmse = float(np.sqrt(np.mean(squared_errors)))
    print(f"Test RMSE: {rmse:.4f}")
    print(f"Saved user_factors.npy and item_factors.npy to {models_dir}/")


if __name__ == "__main__":
    main()
