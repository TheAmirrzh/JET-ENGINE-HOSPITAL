"""
Produces artifacts/engine_cache_{DATASET}.csv — raw sensor histories for VAL-split
engines only (never fit engines, never test engines), used by app.py for
the timeline plot and as the input to FeaturePipeline.transform_engine().
"""

import sys
import pandas as pd
from pathlib import Path
 
sys.path.insert(0, ".")
from cmapss_lib.config import make_config
from cmapss_lib.data import load_subset, add_rul
 
SRC = Path("artifacts")
DATASETS = ["FD001", "FD002", "FD004"]
 
for ds in DATASETS:
    cfg = make_config(subset=ds) 
    engine_split = pd.read_csv(SRC / f"engine_split_{ds}.csv")
    val_engines = engine_split.loc[engine_split["split"] == "val", "engine_id"].tolist()
 
    df_train_raw, _, _ = load_subset(cfg)
    df_val_raw = add_rul(df_train_raw[df_train_raw["engine_id"].isin(val_engines)])
 
    out_path = SRC / f"engine_cache_{ds}.csv"
    df_val_raw.to_csv(out_path, index=False)
    print(f"{ds}: wrote {out_path}  ({df_val_raw['engine_id'].nunique()} engines, {len(df_val_raw)} rows)")
 