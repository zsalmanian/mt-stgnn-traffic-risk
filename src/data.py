"""
data.py — PEMS04 / PEMS08 loading under the standard benchmark protocol.

Protocol (same as ASTGCN, STSGCN, Graph WaveNet, AGCRN ... so published numbers
are comparable):
    * 5-min data, chronological split 60 % / 20 % / 20 % (train / val / test)
    * input = previous 12 steps (1 h), output = next 12 steps (1 h)
    * target = traffic FLOW; metrics masked where ground truth == 0 (missing)
    * z-score normalisation with TRAIN statistics only

Auxiliary safety-relevant target (multi-task):
    high-risk congested state  y_risk[t, i] = 1  if  speed[t, i] < RHO * v_ff[i]
    v_ff[i] = 85th percentile of node i's speed over the TRAIN period.
    (RHO = 0.6 -> ~3 % positives on PEMS04; a surrogate for crash-prone
     breakdown conditions, NOT an accident record.)
"""
import os
import numpy as np
import torch
from torch.utils.data import Dataset

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("PEMS_DIR", os.path.join(ROOT, "data"))
T_IN, T_OUT, RHO = 12, 12, 0.6


def load_graph(name, n):
    import csv
    A = np.zeros((n, n), dtype=np.float32)
    path = os.path.join(DATA_DIR, name.upper(), "distance.csv")
    rows = list(csv.DictReader(open(path)))
    d = np.array([float(r["cost"]) for r in rows])
    sigma = d.std()
    for r in rows:
        i, j, c = int(r["from"]), int(r["to"]), float(r["cost"])
        w = np.exp(-(c / sigma) ** 2)            # Gaussian kernel on road distance
        A[i, j] = A[j, i] = max(A[i, j], w)
    return A


def load(name):
    raw = np.load(os.path.join(DATA_DIR, name.upper(), f"{name.lower()}.npz"))["data"]
    raw = raw.astype(np.float32)                 # (T, N, 3): flow, occupancy, speed
    T, N, _ = raw.shape
    n_tr, n_va = int(T * 0.6), int(T * 0.2)
    tod = (np.arange(T) % 288) / 288.0
    dow = ((np.arange(T) // 288) % 7) / 7.0
    v_ff = np.percentile(raw[:n_tr, :, 2], 85, axis=0)
    risk = (raw[..., 2] < RHO * v_ff[None]).astype(np.float32)
    mean = raw[:n_tr].reshape(-1, 3).mean(0)
    std = raw[:n_tr].reshape(-1, 3).std(0)
    x = (raw - mean) / std
    x = np.concatenate([x, np.broadcast_to(tod[:, None, None], (T, N, 1)),
                        np.broadcast_to(dow[:, None, None], (T, N, 1))], -1).astype(np.float32)
    splits = {"train": (0, n_tr), "val": (n_tr, n_tr + n_va), "test": (n_tr + n_va, T)}
    return dict(x=x, flow=raw[..., 0], risk=risk, splits=splits, N=N,
                flow_mean=float(mean[0]), flow_std=float(std[0]),
                A=load_graph(name, N), tod=tod, prevalence=float(risk[:n_tr].mean()))


class Windows(Dataset):
    def __init__(self, D, split):
        a, b = D["splits"][split]
        self.x, self.flow, self.risk = D["x"], D["flow"], D["risk"]
        self.idx = np.arange(a, b - T_IN - T_OUT + 1)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        t = self.idx[k]
        return (torch.from_numpy(self.x[t:t + T_IN]),                       # (12, N, 5)
                torch.from_numpy(self.flow[t + T_IN:t + T_IN + T_OUT]),     # (12, N)
                torch.from_numpy(self.risk[t + T_IN:t + T_IN + T_OUT]),     # (12, N)
                torch.from_numpy(self.risk[t + T_IN - 1]))                  # current state


def masked_metrics(pred, true):
    """pred/true numpy arrays (..., N); mask where true == 0 (missing)."""
    m = true > 0
    e = pred[m] - true[m]
    mae = np.abs(e).mean()
    rmse = np.sqrt((e ** 2).mean())
    mape = (np.abs(e) / true[m]).mean() * 100
    return mae, rmse, mape
