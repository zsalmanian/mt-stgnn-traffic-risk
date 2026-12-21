"""Summarise sensitivity runs (results/results_<tag>.csv) -> results/sensitivity.md"""
import os, glob
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
base = pd.read_csv(os.path.join(R, "results.csv")); base["tag"] = "default (lambda=0.3, rho=0.6)"
frames = [base[(base.data == "pems08") & base.model.isin(["mtstgnn", "single_task", "ha"])]]
for f in sorted(glob.glob(os.path.join(R, "results_*.csv"))):
    tag = os.path.basename(f)[8:-4]
    if tag == "smoke":
        continue
    d = pd.read_csv(f); d["tag"] = tag; frames.append(d)
d = pd.concat(frames); d["horizon"] = d.horizon.astype(str)
rows = []
for (tag, m), g in d.groupby(["tag", "model"]):
    a = g[g.horizon == "avg"]; h12 = g[g.horizon == "12"]
    rows.append(dict(setting=tag, model=m, n=a.seed.nunique(),
                     MAE=f"{a.MAE.mean():.2f} ± {a.MAE.std():.2f}" if len(a) > 1 else f"{a.MAE.mean():.2f}",
                     RMSE=round(a.RMSE.mean(), 2),
                     AUPRC_60=round(h12.AUPRC.mean(), 3) if h12.AUPRC.notna().any() else None,
                     AUROC_60=round(h12.AUROC.mean(), 3) if h12.AUROC.notna().any() else None))
t = pd.DataFrame(rows)
md = ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
md += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in t.itertuples(index=False)]
open(os.path.join(R, "sensitivity.md"), "w").write("\n".join(md))
print(t.to_string(index=False))
