"""
cmapss_lib.artifacts
---------------------
Copied verbatim from the Stage-1 notebook cell 78 (_model_size_kb,
_latency_ms_per_row). Adds thin save_artifact/load_artifact wrappers around
joblib so the notebooks and the future Task 8 app share one serialization
contract (Task 0's "App parity" requirement) — this is new glue code, not
copied from a notebook cell, since the original notebook called
`joblib.dump(...)` directly at each persistence cell.
"""
import io
import time
from pathlib import Path

import joblib
import numpy as np


def model_size_kb(obj):
    buf = io.BytesIO(); joblib.dump(obj, buf)
    return len(buf.getvalue()) / 1024


def latency_ms_per_row(predict_fn, X, n_repeat=3):
    times = []
    for _ in range(n_repeat):
        t0 = time.perf_counter(); predict_fn(X)
        times.append((time.perf_counter() - t0) * 1000 / len(X))
    return float(np.mean(times))


def save_artifact(obj, path: Path):
    joblib.dump(obj, path)
    print("Saved:", path)


def load_artifact(path: Path):
    return joblib.load(path)


class ArtifactStore:
    """CFG-bound convenience wrapper around save_artifact/load_artifact.
    Every Task 3-7 persist cell repeats the same
    `CFG.artifacts_dir / f"{name}_{CFG.subset}.joblib"` path construction by
    hand; this class centralizes that naming convention so a cell can write
    `store.save("task5_anomaly", payload)` instead. It calls save_artifact /
    load_artifact underneath -- same joblib.dump/joblib.load, same file
    layout, same filenames as today, so existing artifact files on disk are
    unaffected and remain loadable by the plain functions above."""

    def __init__(self, cfg):
        self.cfg = cfg

    def _path(self, name: str) -> Path:
        return self.cfg.artifacts_dir / f"{name}_{self.cfg.subset}.joblib"

    def save(self, name: str, obj):
        # Deliberately NOT save_artifact(): every notebook persist cell originally called
        # plain joblib.dump(...) with NO automatic print, and roughly half of those cells
        # already print "Saved: <path>" themselves a few lines later. Calling save_artifact
        # here would either print a line that never existed before, or duplicate the cell's
        # own print -- both are output changes. save() therefore mirrors joblib.dump's
        # original silence exactly; use save_artifact directly (not through this class) if
        # you want the auto-print behavior.
        path = self._path(name)
        joblib.dump(obj, path)
        return path

    def load(self, name: str):
        return load_artifact(self._path(name))
