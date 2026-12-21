"""
analyze.py — Paper-1 tables and figures from results/results.csv.

Published numbers (12-step average, 6:2:2 split) are listed SEPARATELY and labelled
as "reported", taken from Table 2 of DST-GTN (arXiv:2404.11996). They are NOT re-runs.
"""
import os, json, glob
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
REPORTED = {  # model: (P04 MAE, RMSE, MAPE, P08 MAE, RMSE, MAPE)
    "VAR": (23.51, 36.39, 17.85, 22.07, 31.02, 14.04),
    "STGCN": (21.76, 34.77, 13.87, 17.84, 27.12, 11.21),
    "DCRNN": (19.71, 31.43, 13.54, 15.26, 24.28, 9.96),
    "ASTGCN(r)": (22.92, 35.22, 16.56, 18.25, 28.06, 11.64),
    "Graph WaveNet": (19.36, 31.72, 13.30, 15.06, 24.86, 9.51),
    "STSGCN": (21.19, 33.65, 13.90, 17.13, 26.80, 10.96),
    "AGCRN": (19.38, 31.25, 13.40, 15.32, 24.41, 10.03),
}
NAMES = {"ha": "Historical average (+ persistence for risk)", "linear": "Linear AR (ridge)",
         "lstm": "LSTM (no graph)", "no_graph": "MT-STGNN w/o graph",
         "no_adaptive": "MT-STGNN w/o adaptive graph", "single_task": "MT-STGNN single-task",
         "mtstgnn": "MT-STGNN (proposed)"}
ORDER = list(NAMES)


def main():
    df = pd.read_csv(os.path.join(RES, "results.csv"))
    df = df[df.seed != 99]
    out = []
    for data in sorted(df.data.unique()):
        sub = df[(df.data == data)]
        out.append(f"\n### {data.upper()} — flow forecasting (test set, ours = re-run here)\n")
        out.append("| Model | MAE@15min | MAE@30min | MAE@60min | MAE avg | RMSE avg | MAPE avg (%) |")
        out.append("|---|---|---|---|---|---|---|")
        for m in ORDER:
            g = sub[sub.model == m]
            if g.empty:
                continue
            ns = g.seed.nunique()
            sd = g.groupby("horizon")[["MAE", "RMSE", "MAPE"]].std().fillna(0)
            g = g.groupby("horizon")[["MAE", "RMSE", "MAPE"]].mean()
            pm = lambda h, c: (f"{g.loc[h, c]:.2f} ± {sd.loc[h, c]:.2f}" if ns > 1
                               else f"{g.loc[h, c]:.2f}")
            out.append(f"| {NAMES[m]} (n={ns}) | {pm('3','MAE')} | {pm('6','MAE')} | "
                       f"{pm('12','MAE')} | {pm('avg','MAE')} | {pm('avg','RMSE')} | "
                       f"{pm('avg','MAPE')} |")
        k = 0 if data == "pems04" else 3
        out.append("\nReported in the literature (same protocol; DST-GTN, arXiv:2404.11996, Table 2):\n")
        out.append("| Model | MAE avg | RMSE avg | MAPE avg (%) |\n|---|---|---|---|")
        for m, v in REPORTED.items():
            out.append(f"| {m} | {v[k]:.2f} | {v[k+1]:.2f} | {v[k+2]:.2f} |")
        out.append(f"\n### {data.upper()} — high-risk congested-state prediction (test set)\n")
        out.append("| Model | AUROC@15 | AUROC@30 | AUROC@60 | AUPRC@15 | AUPRC@30 | AUPRC@60 | F1 avg |")
        out.append("|---|---|---|---|---|---|---|---|")
        for m in ORDER:
            g = sub[(sub.model == m) & sub.AUROC.notna()]
            if g.empty:
                continue
            g = g.groupby("horizon")[["AUROC", "AUPRC", "F1"]].mean()
            out.append(f"| {NAMES[m]} | {g.loc['3','AUROC']:.3f} | {g.loc['6','AUROC']:.3f} | "
                       f"{g.loc['12','AUROC']:.3f} | {g.loc['3','AUPRC']:.3f} | "
                       f"{g.loc['6','AUPRC']:.3f} | {g.loc['12','AUPRC']:.3f} | "
                       f"{g.loc['avg','F1']:.3f} |")
    out.append("\nValues are mean ± SD over training seeds when n > 1.")
    open(os.path.join(RES, "tables.md"), "w").write("\n".join(out))
    print("\n".join(out))

    # validation curves
    plt.figure(figsize=(6, 3.6))
    for f in sorted(glob.glob(os.path.join(RES, "log_pems04_*_s0.json"))):
        log = json.load(open(f))
        m = os.path.basename(f)[len("log_pems04_"):-len("_s0.json")]
        plt.plot([r["epoch"] for r in log], [r["val_mae"] for r in log], label=NAMES.get(m, m))
    plt.xlabel("Epoch"); plt.ylabel("Validation MAE (PEMS04)"); plt.grid(alpha=.3)
    plt.legend(fontsize=7); plt.tight_layout()
    plt.savefig(os.path.join(RES, "fig_val_curves.png"), dpi=200)



def fig_risk():
    df = pd.read_csv(os.path.join(RES, "results.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for ax, data in zip(axs, ["pems04", "pems08"]):
        for m, ls, c in [("ha", "--", "#7f7f7f"), ("no_graph", ":", "#ff7f0e"),
                         ("mtstgnn", "-", "#1f77b4")]:
            g = df[(df.data == data) & (df.model == m) & (df.horizon != "avg")]
            if g.empty or g.AUPRC.isna().all():
                continue
            g = g.assign(h=g.horizon.astype(int) * 5).sort_values("h")
            ax.plot(g.h, g.AUPRC, ls, marker="o", color=c,
                    label="Persistence" if m == "ha" else NAMES[m])
        ax.set_title(data.upper()); ax.set_xlabel("Horizon (min)"); ax.grid(alpha=.3)
    axs[0].set_ylabel("AUPRC, high-risk state"); axs[0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(RES, "fig_risk_auprc.png"), dpi=200)


if __name__ == "__main__":
    main()
    fig_risk()
