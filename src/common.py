from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

FEATURES = [
    "cpu_util", "mem_util", "req_rate", "disk_io_wait",
    "gc_pause_ms", "net_retrans", "p95_latency_ms", "error_rate"
]
REG_FEATURES = [
    "cpu_util", "mem_util", "req_rate",
    "disk_io_wait", "gc_pause_ms", "net_retrans"
]
REG_TARGET = "p95_latency_ms"
CATEGORIES = [
    "normal", "cpu_saturation", "memory_leak", "network_degradation"
]

def load(name):
    return pd.read_csv(DATA / f"{name}.csv")

class Standardizer:
    def __init__(self):
        self.mean_ = None
        self.std_ = None

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        return self

    def transform(self, X):
        if self.mean_ is None:
            raise RuntimeError("Call fit before transform")
        return (np.asarray(X, dtype=float) - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)

def add_bias(X):
    X = np.asarray(X, dtype=float)
    return np.column_stack([np.ones(X.shape[0]), X])

def sigmoid(z):
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out
