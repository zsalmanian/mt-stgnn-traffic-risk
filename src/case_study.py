"""
case_study.py — Additional analyses for Paper 1 (inference only, uses trained models).

    python src/case_study.py            # writes results/case_study/*.csv|*.png

1. Regime-wise error: flow MAE on congested (high-risk) vs free-flow targets
2. Time-of-day error profile
3. Per-detector error distribution
4. Case example: one detector, one day — flow forecast, speed and risk probability
5. Learned adaptive graph vs road-distance graph
6. Inference latency
"""
import os, sys, json, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from data import load, Windows, T_IN, DATA_DIR
from train import build, predict, ROOT

OUT = os.path.join(ROOT, "results", "case_study")
os.makedirs(OUT, exist_ok=True)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODELS = ["mtstgnn", "single_task", "no_graph", "lstm"]
NAMES = {"mtstgnn": "MT-STGNN", "single_task": "Single-task", "no_graph": "w/o graph", "lstm": "LSTM"}
import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--tag", default="", help="model-file suffix, e.g. cs -> pems04_mtstgnn_s0_cs.pt")
_ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
_args = _ap.parse_args()
SEEDS = _args.seeds
SFX = f"_{_args.tag}" if _args.tag else ""
torch.set_num_threads(2)


def load_model(D, data, m, s):
    p = os.path.join(ROOT, "models", f"{data}_{m}_s{s}{SFX}.pt")
    if not os.path.exists(p):
        return None
    net = build(m, D)
    net.load_state_dict(torch.load(p, map_location=DEV))
    return net.to(DEV).eval()


def mae(p, y, mask):
    mask = mask & (y > 0)
    return float(np.abs(p[mask] - y[mask]).mean())


regime_rows, tod_rows, det_rows, lat_rows, graph_rows = [], [], [], [], []
for data in ["pems04", "pems08"]:
    D = load(data)
    te = Windows(D, "test")
    loader = DataLoader(te, batch_size=64)
    T, N = D["flow"].shape
    tod = (te.idx + T_IN) % 288                      # time-of-day index of the first target
    preds = {}
    for m in MODELS:
        for s in SEEDS:
            net = load_model(D, data, m, s)
            if net is None:
                continue
            P, Y, R, RY, CUR = predict(net, loader, D)
            preds[(m, s)] = (P, R)
            for h, hn in [(slice(None), "avg"), (slice(11, 12), "60min")]:
                cong = RY[:, h] > 0.5
                regime_rows.append(dict(data=data, model=m, seed=s, horizon=hn,
                                        mae_congested=mae(P[:, h], Y[:, h], cong),
                                        mae_free=mae(P[:, h], Y[:, h], ~cong),
                                        share_congested=float(cong.mean())))
            if m in ("mtstgnn", "single_task"):
                for hh in range(24):
                    sel = (tod // 12) == hh
                    tod_rows.append(dict(data=data, model=m, seed=s, hour=hh,
                                         mae=mae(P[sel], Y[sel], np.ones_like(Y[sel], bool))))
            if m == "mtstgnn" and s == 0:
                err = np.where(Y > 0, np.abs(P - Y), np.nan)
                d_mae = np.nanmean(err, axis=(0, 1))
                for i in range(N):
                    det_rows.append(dict(data=data, detector=i, mae=d_mae[i],
                                         congested_share=float(RY[:, :, i].mean())))
                # latency
                x = next(iter(loader))[0].to(DEV)
                with torch.no_grad():
                    for _ in range(5):
                        net(x)
                    if DEV.type == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.time()
                    for _ in range(20):
                        net(x)
                    if DEV.type == "cuda":
                        torch.cuda.synchronize()
                lat_rows.append(dict(data=data, device=str(DEV), batch=x.shape[0],
                                     ms_per_batch=1000 * (time.time() - t0) / 20,
                                     params=sum(p.numel() for p in net.parameters())))
                # adaptive graph vs road graph
                Aadp = net.adaptive_adjacency().detach().cpu().numpy()
                A = D["A"] > 0
                hop2 = (A.astype(int) @ A.astype(int) + A.astype(int)) > 0
                k = 5
                top = np.argsort(-Aadp, axis=1)[:, :k]
                in1 = np.mean([A[i, top[i]].mean() for i in range(N)])
                in2 = np.mean([hop2[i, top[i]].mean() for i in range(N)])
                rand2 = hop2.mean()
                flow_tr = D["flow"][D["splits"]["train"][0]:D["splits"]["train"][1]]
                C = np.corrcoef(flow_tr.T)
                c_top = np.mean([C[i, top[i]].mean() for i in range(N)])
                c_all = np.nanmean(C[~np.eye(N, dtype=bool)])
                graph_rows.append(dict(data=data, topk=k, share_top_in_road_neighbours=in1,
                                       share_top_within_2_hops=in2, share_2hop_random=rand2,
                                       corr_flow_top_neighbours=c_top, corr_flow_all_pairs=c_all,
                                       entropy_rows=float(-(Aadp * np.log(Aadp + 1e-12)).sum(1).mean()),
                                       entropy_uniform=float(np.log(N))))
                fig, ax = plt.subplots(1, 2, figsize=(9, 4))
                ax[0].imshow(A, cmap="Greys", interpolation="nearest")
                ax[0].set_title(f"{data.upper()} road-distance graph")
                ax[1].imshow(Aadp, cmap="viridis", interpolation="nearest",
                             vmax=np.percentile(Aadp, 99.5))
                ax[1].set_title("Learned adaptive graph")
                for a in ax:
                    a.set_xlabel("detector"); a.set_ylabel("detector")
                plt.tight_layout(); plt.savefig(os.path.join(OUT, f"fig_graphs_{data}.png"), dpi=200)
                plt.close()

    # ---- case example (MT-STGNN seed 0, horizon 30 min) on PEMS04
    if data == "pems04" and ("mtstgnn", 0) in preds:
        P, R = preds[("mtstgnn", 0)]
        h = 5                                              # 6th step = 30 min ahead
        tgt = te.idx + T_IN + h                            # absolute time of each target
        risk = D["risk"]
        cur = np.stack([risk[t + T_IN - 1] for t in te.idx])
        onset = (cur == 0) & (risk[tgt] == 1)
        # "clean" onsets: the detector was free-flowing for the whole previous hour
        prev_free = np.stack([risk[t:t + T_IN].max(0) == 0 for t in te.idx])
        clean = onset & prev_free
        day = (tgt // 288)
        share = risk[tgt].mean(0)
        score = pd.DataFrame(clean).groupby(day).sum()      # (days, detectors)
        score.loc[:, share > 0.15] = -1                     # skip detectors that are congested most of the time
        best_day, i = np.unravel_index(np.argmax(score.values), score.shape)
        best_day, i = int(score.index[best_day]), int(i)
        sel = day == best_day
        raw = np.load(os.path.join(DATA_DIR, "PEMS04", "pems04.npz"))["data"]
        vff = np.percentile(raw[:D["splits"]["train"][1], i, 2], 85)
        hours = (tgt[sel] % 288) / 12
        fig, ax = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
        ax[0].plot(hours, D["flow"][tgt[sel], i], color="k", lw=1, label="observed")
        ax[0].plot(hours, P[sel, h, i], color="#1f77b4", lw=1.2, label="30-min forecast")
        ax[0].set_ylabel("Flow (veh/5 min)"); ax[0].legend(fontsize=8)
        ax[1].plot(hours, raw[tgt[sel], i, 2], color="k", lw=1)
        ax[1].axhline(0.6 * vff, color="#d62728", ls="--", lw=1, label="0.6 × free-flow speed")
        ax[1].set_ylabel("Speed (mph)"); ax[1].legend(fontsize=8)
        ax[2].plot(hours, R[sel, h, i], color="#1f77b4", lw=1.2, label="predicted risk (30 min ahead)")
        ax[2].fill_between(hours, 0, risk[tgt[sel], i], color="#d62728", alpha=0.2, step="mid",
                           label="observed high-risk state")
        ax[2].set_ylabel("Probability"); ax[2].set_xlabel("Hour of day")
        ax[2].legend(fontsize=8, loc="upper left", framealpha=0.9)
        ax[0].set_title(f"PEMS04 detector {i}, test day {int(best_day)}")
        plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_case_example.png"), dpi=200)
        plt.close()
        lead = []
        for t0 in np.where(clean[sel, i])[0]:
            lead.append(float(R[sel][t0, h, i]))
        json.dump(dict(detector=i, day=int(best_day), onsets_that_day=int(onset[sel, i].sum()), clean_onsets_that_day=int(clean[sel, i].sum()),
                       high_risk_share_detector=float(share[i]),
                       mean_pred_prob_at_onsets=float(np.mean(lead)) if lead else None,
                       mean_pred_prob_free_flow=float(R[sel, h, i][risk[tgt[sel], i] == 0].mean())),
                  open(os.path.join(OUT, "case_example.json"), "w"), indent=1)

pd.DataFrame(regime_rows).to_csv(os.path.join(OUT, "regime_mae.csv"), index=False)
pd.DataFrame(tod_rows).to_csv(os.path.join(OUT, "tod_mae.csv"), index=False)
pd.DataFrame(det_rows).to_csv(os.path.join(OUT, "detector_mae.csv"), index=False)
pd.DataFrame(lat_rows).to_csv(os.path.join(OUT, "latency.csv"), index=False)
pd.DataFrame(graph_rows).to_csv(os.path.join(OUT, "adaptive_graph.csv"), index=False)

# time-of-day figure
tdf = pd.DataFrame(tod_rows)
if not tdf.empty:
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4), sharey=False)
    for ax, data in zip(axs, ["pems04", "pems08"]):
        for m, c in [("single_task", "#ff7f0e"), ("mtstgnn", "#1f77b4")]:
            g = tdf[(tdf.data == data) & (tdf.model == m)].groupby("hour").mae.mean()
            ax.plot(g.index, g.values, marker=".", color=c, label=NAMES[m])
        ax.set_title(data.upper()); ax.set_xlabel("Hour of day (first target)"); ax.grid(alpha=.3)
    axs[0].set_ylabel("Flow MAE"); axs[0].legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_tod_mae.png"), dpi=200)
r = pd.DataFrame(regime_rows)
if not r.empty:
    print(r.groupby(["data", "model", "horizon"])[["mae_congested", "mae_free", "share_congested"]]
          .agg(["mean", "std"]).round(3).to_string())
print(pd.DataFrame(graph_rows).round(3).to_string())
print(pd.DataFrame(lat_rows).round(2).to_string())
print("written to", OUT)
