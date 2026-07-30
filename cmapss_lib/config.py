"""
cmapss_lib.config
------------------
Copied verbatim from the Stage-1 notebook (cells 3-4: "Global reproducibility
configuration" and "Column schema"). Only modification for module format: the
Config dataclass and schema constants are now importable instead of living in
notebook globals, and CFG is built via a `make_config()` factory so Stage 1 /
Stage 2 / bonus FD004 notebooks can each instantiate their own CFG for a
different `subset` without clobbering each other's artifacts/figures dirs.
"""
import json
import numpy as np
from dataclasses import dataclass, asdict
from pathlib import Path

# --- Global reproducibility configuration ---
SEED = 42
np.random.seed(SEED)


@dataclass(frozen=True)
class Config:
    subset: str = "FD001"                      # FD001 / FD002 / FD003 / FD004
    data_dir: Path = Path("./dataset")
    artifacts_dir: Path = Path("./artifacts")
    figures_dir: Path = Path("./figures")
    seed: int = SEED
    val_fraction: float = 0.20                  # fraction of train engines held out as validation
    horizons: tuple = (10, 20, 30)               # classification horizons, in cycles
    near_constant_std_threshold: float = 1e-3    # std below this on TRAIN => near-constant sensor


def make_config(subset: str = "FD001", data_dir: str = "./dataset",
                 artifacts_dir: str = "./artifacts", figures_dir: str = "./figures",
                 **overrides) -> Config:
    """Factory so each notebook (Stage 1 / Stage 2 / bonus FD004) can build its
    own CFG for a different subset while reusing the identical Config schema.
    Mirrors what cell 3 did inline (`CFG = Config()`), plus directory creation."""
    cfg = Config(subset=subset, data_dir=Path(data_dir), artifacts_dir=Path(artifacts_dir),
                 figures_dir=Path(figures_dir), **overrides)
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    cfg.figures_dir.mkdir(parents=True, exist_ok=True)
    return cfg


def print_config(cfg: Config):
    print(json.dumps({k: str(v) for k, v in asdict(cfg).items()}, indent=2))


# --- Column schema (explicit — files ship with NO header) -----
OP_SETTING_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
BASE_COLS = ["engine_id", "cycle"] + OP_SETTING_COLS + SENSOR_COLS   # 26 columns total
assert len(BASE_COLS) == 26, "Schema must match the documented 26-column C-MAPSS layout."
