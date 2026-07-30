"""
cmapss_lib.data
----------------
Copied verbatim from the Stage-1 notebook: cell 5 (loaders), cell 6 (raw file
loading), cell 7 (structural sanity assertion), cell 9 (engine-level
train/validation split), cell 11 (RUL label construction), and the labeling
function from cell 30 (horizon classification labels). The only modification
for module format is wrapping the originally inline, CFG-dependent script
bodies of cells 6, 7, and 9 into functions that take `cfg` as an explicit
argument instead of reading module-level notebook globals.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from .config import BASE_COLS


# --- Deterministic loaders ---
def load_cmapss_run(path: Path, columns=BASE_COLS) -> pd.DataFrame:
    # Load one whitespace-separated C-MAPSS run-history file with an explicit schema.
    # No header row is treated as data; no implicit dtype inference beyond float64/int64.
    df = pd.read_csv(path, sep=r"\s+", header=None, names=columns, engine="python")
    df["engine_id"] = df["engine_id"].astype(int)
    df["cycle"] = df["cycle"].astype(int)
    return df


def load_rul_file(path: Path) -> pd.Series:
    # Load the single-column RUL_FD00x.txt (one value per test engine, in file order).
    return pd.read_csv(path, sep=r"\s+", header=None, names=["RUL"], engine="python")["RUL"]


def file_hash(path: Path) -> str:
    # MD5 of a file's bytes
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def load_subset(cfg):
    """Cell 6 body, wrapped: load train/test/RUL for cfg.subset from cfg.data_dir,
    with the same FileNotFoundError guidance and md5/shape printout."""
    train_path = cfg.data_dir / f"train_{cfg.subset}.txt"
    test_path = cfg.data_dir / f"test_{cfg.subset}.txt"
    rul_path = cfg.data_dir / f"RUL_{cfg.subset}.txt"

    for p in (train_path, test_path, rul_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Expected file not found: {p}\n"
                f"Download the official C-MAPSS archive and point CFG.data_dir at the folder "
                f"containing train_FD00x.txt / test_FD00x.txt / RUL_FD00x.txt."
            )

    df_train_raw = load_cmapss_run(train_path)
    df_test_raw = load_cmapss_run(test_path)
    rul_test = load_rul_file(rul_path)

    for name, p in [("train", train_path), ("test", test_path), ("RUL", rul_path)]:
        print(f"{name:5s} {p.name:20s} md5={file_hash(p)}  rows={ {'train': df_train_raw, 'test': df_test_raw}.get(name, pd.DataFrame(rul_test)).shape[0] if name!='RUL' else len(rul_test)}")

    print("\ndf_train_raw shape:", df_train_raw.shape)
    print("df_test_raw  shape:", df_test_raw.shape)
    print("rul_test     shape:", rul_test.shape)
    return df_train_raw, df_test_raw, rul_test


def assert_test_rul_alignment(df_test_raw: pd.DataFrame, rul_test: pd.Series):
    """Cell 7 body, wrapped: structural sanity assertion (test engines <-> RUL rows)."""
    n_test_engines = df_test_raw["engine_id"].nunique()
    assert n_test_engines == len(rul_test), (
        f"Mismatch: {n_test_engines} test engines vs {len(rul_test)} RUL rows. "
        "The i-th row of RUL_FD00x.txt must correspond to the i-th engine_id in test_FD00x.txt "
        "in file order — verify before proceeding."
    )
    print(f"OK: {n_test_engines} test engines align 1:1 with {len(rul_test)} RUL_FD00x rows.")
    return n_test_engines


def engine_level_split(df_train_raw: pd.DataFrame, cfg):
    """Cell 9 body, wrapped: engine-level train/validation split, executed *before*
    any statistic downstream. Official test_FD00x.txt engines are never touched here."""
    rng = np.random.default_rng(cfg.seed)

    all_train_engines = np.sort(df_train_raw["engine_id"].unique())
    shuffled = rng.permutation(all_train_engines)

    n_val = int(np.round(len(shuffled) * cfg.val_fraction))
    val_engines = np.sort(shuffled[:n_val])
    fit_engines = np.sort(shuffled[n_val:])

    assert set(fit_engines).isdisjoint(set(val_engines)), "fit/val engine sets must be disjoint."

    split_map = pd.DataFrame({
        "engine_id": np.concatenate([fit_engines, val_engines]),
        "split": ["fit"] * len(fit_engines) + ["val"] * len(val_engines),
    })
    split_map.to_csv(cfg.artifacts_dir / f"engine_split_{cfg.subset}.csv", index=False)

    print(f"Fit engines : {len(fit_engines)}")
    print(f"Val engines : {len(val_engines)}")

    df_fit = df_train_raw[df_train_raw["engine_id"].isin(fit_engines)].copy()
    df_val = df_train_raw[df_train_raw["engine_id"].isin(val_engines)].copy()

    assert set(df_fit["engine_id"]).isdisjoint(set(df_val["engine_id"]))
    print("\nDisjointness verified: no engine_id present in both fit and val row sets.")
    return fit_engines, val_engines, df_fit, df_val


# --- RUL label construction (per split, per engine) ---
def add_rul(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    max_cycle = df.groupby("engine_id")["cycle"].transform("max")
    df["RUL"] = max_cycle - df["cycle"]
    return df


# --- horizon classification labels (from cell 30) ---
def add_horizon_labels(df: pd.DataFrame, horizons) -> pd.DataFrame:
    df = df.copy()
    for h in horizons:
        df[f"y_h{h}"] = (df["RUL"] <= h).astype(int)
    return df
