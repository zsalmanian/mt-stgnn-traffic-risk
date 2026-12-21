
### PEMS04 — flow forecasting (test set, ours = re-run here)

| Model | MAE@15min | MAE@30min | MAE@60min | MAE avg | RMSE avg | MAPE avg (%) |
|---|---|---|---|---|---|---|
| Historical average (+ persistence for risk) (n=1) | 26.39 | 26.39 | 26.39 | 26.39 | 42.20 | 16.75 |
| Linear AR (ridge) (n=1) | 22.54 | 27.45 | 38.27 | 28.45 | 43.53 | 23.27 |
| LSTM (no graph) (n=3) | 19.88 ± 0.03 | 21.96 ± 0.05 | 26.12 ± 0.07 | 22.22 ± 0.04 | 35.21 ± 0.07 | 15.17 ± 0.02 |
| MT-STGNN w/o graph (n=3) | 19.92 ± 0.02 | 22.11 ± 0.05 | 26.14 ± 0.07 | 22.30 ± 0.04 | 35.37 ± 0.05 | 15.26 ± 0.06 |
| MT-STGNN w/o adaptive graph (n=3) | 19.76 ± 0.01 | 21.75 ± 0.01 | 25.37 ± 0.02 | 21.90 ± 0.01 | 34.63 ± 0.01 | 15.14 ± 0.02 |
| MT-STGNN single-task (n=3) | 19.72 ± 0.03 | 21.74 ± 0.07 | 25.70 ± 0.12 | 21.99 ± 0.07 | 34.66 ± 0.07 | 15.14 ± 0.04 |
| MT-STGNN (proposed) (n=3) | 19.58 ± 0.01 | 21.37 ± 0.02 | 24.90 ± 0.04 | 21.58 ± 0.01 | 33.98 ± 0.03 | 15.05 ± 0.08 |

Reported in the literature (same protocol; DST-GTN, arXiv:2404.11996, Table 2):

| Model | MAE avg | RMSE avg | MAPE avg (%) |
|---|---|---|---|
| VAR | 23.51 | 36.39 | 17.85 |
| STGCN | 21.76 | 34.77 | 13.87 |
| DCRNN | 19.71 | 31.43 | 13.54 |
| ASTGCN(r) | 22.92 | 35.22 | 16.56 |
| Graph WaveNet | 19.36 | 31.72 | 13.30 |
| STSGCN | 21.19 | 33.65 | 13.90 |
| AGCRN | 19.38 | 31.25 | 13.40 |

### PEMS04 — high-risk congested-state prediction (test set)

| Model | AUROC@15 | AUROC@30 | AUROC@60 | AUPRC@15 | AUPRC@30 | AUPRC@60 | F1 avg |
|---|---|---|---|---|---|---|---|
| Historical average (+ persistence for risk) | 0.908 | 0.854 | 0.774 | 0.681 | 0.524 | 0.332 | 0.716 |
| LSTM (no graph) | 0.992 | 0.982 | 0.966 | 0.893 | 0.790 | 0.651 | 0.745 |
| MT-STGNN w/o graph | 0.992 | 0.982 | 0.966 | 0.895 | 0.791 | 0.647 | 0.746 |
| MT-STGNN w/o adaptive graph | 0.992 | 0.983 | 0.969 | 0.897 | 0.803 | 0.679 | 0.756 |
| MT-STGNN (proposed) | 0.993 | 0.983 | 0.970 | 0.898 | 0.803 | 0.683 | 0.757 |

### PEMS08 — flow forecasting (test set, ours = re-run here)

| Model | MAE@15min | MAE@30min | MAE@60min | MAE avg | RMSE avg | MAPE avg (%) |
|---|---|---|---|---|---|---|
| Historical average (+ persistence for risk) (n=1) | 23.29 | 23.27 | 23.24 | 23.27 | 40.52 | 14.50 |
| Linear AR (ridge) (n=1) | 18.00 | 22.12 | 31.45 | 22.96 | 35.17 | 19.19 |
| LSTM (no graph) (n=3) | 15.18 ± 0.05 | 16.53 ± 0.07 | 19.37 ± 0.07 | 16.68 ± 0.07 | 27.01 ± 0.10 | 10.73 ± 0.04 |
| MT-STGNN w/o graph (n=3) | 15.18 ± 0.03 | 16.50 ± 0.02 | 19.08 ± 0.02 | 16.57 ± 0.01 | 26.88 ± 0.02 | 10.58 ± 0.05 |
| MT-STGNN w/o adaptive graph (n=3) | 15.11 ± 0.05 | 16.31 ± 0.10 | 18.63 ± 0.18 | 16.36 ± 0.11 | 26.32 ± 0.12 | 10.54 ± 0.08 |
| MT-STGNN single-task (n=3) | 14.99 ± 0.03 | 16.27 ± 0.03 | 18.85 ± 0.03 | 16.38 ± 0.04 | 26.31 ± 0.06 | 10.63 ± 0.09 |
| MT-STGNN (proposed) (n=3) | 14.91 ± 0.01 | 16.00 ± 0.02 | 18.22 ± 0.06 | 16.08 ± 0.03 | 25.80 ± 0.09 | 10.29 ± 0.03 |

Reported in the literature (same protocol; DST-GTN, arXiv:2404.11996, Table 2):

| Model | MAE avg | RMSE avg | MAPE avg (%) |
|---|---|---|---|
| VAR | 22.07 | 31.02 | 14.04 |
| STGCN | 17.84 | 27.12 | 11.21 |
| DCRNN | 15.26 | 24.28 | 9.96 |
| ASTGCN(r) | 18.25 | 28.06 | 11.64 |
| Graph WaveNet | 15.06 | 24.86 | 9.51 |
| STSGCN | 17.13 | 26.80 | 10.96 |
| AGCRN | 15.32 | 24.41 | 10.03 |

### PEMS08 — high-risk congested-state prediction (test set)

| Model | AUROC@15 | AUROC@30 | AUROC@60 | AUPRC@15 | AUPRC@30 | AUPRC@60 | F1 avg |
|---|---|---|---|---|---|---|---|
| Historical average (+ persistence for risk) | 0.902 | 0.855 | 0.784 | 0.658 | 0.517 | 0.340 | 0.714 |
| LSTM (no graph) | 0.992 | 0.981 | 0.966 | 0.865 | 0.760 | 0.619 | 0.714 |
| MT-STGNN w/o graph | 0.993 | 0.982 | 0.966 | 0.876 | 0.773 | 0.632 | 0.727 |
| MT-STGNN w/o adaptive graph | 0.992 | 0.982 | 0.967 | 0.877 | 0.781 | 0.652 | 0.729 |
| MT-STGNN (proposed) | 0.992 | 0.982 | 0.968 | 0.875 | 0.780 | 0.649 | 0.725 |

Values are mean ± SD over training seeds when n > 1.