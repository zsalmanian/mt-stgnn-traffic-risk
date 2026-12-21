"""
onset.py — Early-warning analysis: can the model anticipate the ONSET of a
high-risk congested state?  Restricted to (detector, time) pairs that are NOT
high-risk at the last observed step; positives = becomes high-risk at horizon h.
Persistence cannot detect onsets by construction (it always predicts "no change").

usage: python src/onset.py --data pems04 --model mtstgnn
"""
import argparse, os, sys, csv
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, os.path.dirname(__file__))
from data import load, Windows
from train import build, predict, ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="pems04")
ap.add_argument("--model", default="mtstgnn")
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
torch.set_num_threads(1)
D = load(a.data)
m = build(a.model, D)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
m.load_state_dict(torch.load(os.path.join(ROOT, "models", f"{a.data}_{a.model}_s{a.seed}.pt"),
                             map_location=dev))
m.to(dev)
_, _, R, RY, CUR = predict(m, DataLoader(Windows(D, "test"), batch_size=64), D)
out = os.path.join(ROOT, "results", "onset.csv")
new = not os.path.exists(out)
w = csv.writer(open(out, "a", newline=""))
if new:
    w.writerow(["data", "model", "seed", "horizon_min", "n_candidates", "n_onsets",
                "onset_rate", "AUROC", "AUPRC"])
for h in [3, 6, 12]:
    sel = CUR == 0
    y = RY[:, h - 1][sel]
    p = R[:, h - 1][sel]
    row = [a.data, a.model, a.seed, h * 5, int(sel.sum()), int(y.sum()), f"{y.mean():.4f}",
           f"{roc_auc_score(y, p):.4f}", f"{average_precision_score(y, p):.4f}"]
    w.writerow(row)
    print(row, flush=True)
