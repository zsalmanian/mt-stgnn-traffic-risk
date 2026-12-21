"""
train.py — Train / evaluate one forecasting model on PEMS04 or PEMS08.

usage:
    python src/train.py --data pems04 --model mtstgnn --seed 0 --epochs 40
models: mtstgnn | no_graph | no_adaptive | single_task | lstm | ha | linear
Results are appended to results/results.csv (one row per model x horizon).
Loss:  L = MAE_flow(normalised, masked) + lambda_r * BCE_risk(pos_weight)
"""
import argparse, os, sys, time, json, csv
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.dirname(__file__))
import data as data_mod
from data import load, Windows, masked_metrics, T_IN, T_OUT
from models import MTSTGNN, LSTMNet

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HORIZONS = [3, 6, 12]          # 15, 30, 60 min


def build(name, D):
    A = D["A"]
    if name == "mtstgnn":     return MTSTGNN(A)
    if name == "no_graph":    return MTSTGNN(A, use_graph=False, use_adaptive=False)
    if name == "no_adaptive": return MTSTGNN(A, use_adaptive=False)
    if name == "single_task": return MTSTGNN(A, use_risk_head=False)
    if name == "lstm":        return LSTMNet()
    raise ValueError(name)


def predict(model, loader, D):
    model.eval()
    P, Y, R, RY, CUR = [], [], [], [], []
    with torch.no_grad():
        dev = next(model.parameters()).device
        for x, y, r, cur in loader:
            f, rk = model(x.to(dev))
            P.append((f * D["flow_std"] + D["flow_mean"]).cpu().numpy()); Y.append(y.numpy())
            if rk is not None:
                R.append(torch.sigmoid(rk).cpu().numpy())
            RY.append(r.numpy()); CUR.append(cur.numpy())
    cat = lambda L: np.concatenate(L) if L else None
    return cat(P), cat(Y), cat(R), cat(RY), cat(CUR)


def risk_scores(prob, true, thr):
    p, t = prob.ravel(), true.ravel()
    return (roc_auc_score(t, p), average_precision_score(t, p),
            f1_score(t, p >= thr))


def best_threshold(prob, true):
    p, t = prob.ravel(), true.ravel()
    best, bt = -1, 0.5
    for th in np.linspace(0.05, 0.95, 19):
        f = f1_score(t, p >= th)
        if f > best:
            best, bt = f, th
    return bt


def write_rows(args, P, Y, R, RY, extra):
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    sfx = f"_{args.tag}" if getattr(args, "tag", "") else ""
    out = os.path.join(ROOT, "results", f"results{sfx}.csv")
    import fcntl                                     # parallel runs may append to the same file
    fh = open(out, "a", newline="")
    fcntl.flock(fh, fcntl.LOCK_EX)
    new = fh.tell() == 0
    w = csv.writer(fh)
    if new:
        w.writerow(["data", "model", "seed", "horizon", "MAE", "RMSE", "MAPE",
                    "AUROC", "AUPRC", "F1", "params", "train_s"])
    for h in HORIZONS + ["avg"]:
        if h == "avg":
            mae, rmse, mape = masked_metrics(P, Y)
            rs = risk_scores(R, RY, extra["thr"]) if R is not None else (None,) * 3
        else:
            mae, rmse, mape = masked_metrics(P[:, h - 1], Y[:, h - 1])
            rs = risk_scores(R[:, h - 1], RY[:, h - 1], extra["thr"]) if R is not None else (None,) * 3
        w.writerow([args.data, args.model, args.seed, h, f"{mae:.3f}", f"{rmse:.3f}",
                    f"{mape:.2f}"] + [("" if v is None else f"{v:.4f}") for v in rs] +
                   [extra.get("params", 0), extra.get("train_s", 0)])
        print(args.model, h, f"MAE {mae:.2f} RMSE {rmse:.2f} MAPE {mape:.1f}", rs, flush=True)


def classical(args, D):
    """Historical average, linear AR (ridge) and persistence (risk)."""
    te = Windows(D, "test")
    Y = np.stack([D["flow"][t + T_IN:t + T_IN + T_OUT] for t in te.idx])
    RY = np.stack([D["risk"][t + T_IN:t + T_IN + T_OUT] for t in te.idx])
    a, b = D["splits"]["train"]
    if args.model == "ha":
        tow = np.arange(len(D["flow"])) % (288 * 7)
        prof = np.zeros((288 * 7, D["N"]), np.float32)
        for k in range(288 * 7):
            sel = tow[a:b] == k
            prof[k] = D["flow"][a:b][sel].mean(0) if sel.any() else 0
        P = np.stack([prof[tow[t + T_IN:t + T_IN + T_OUT]] for t in te.idx])
        # persistence for the risk task: future state = current state
        R = np.repeat(np.stack([D["risk"][t + T_IN - 1] for t in te.idx])[:, None], T_OUT, 1)
        write_rows(args, P, Y, R, RY, dict(thr=0.5))
        return
    if args.model == "linear":
        f = D["flow"]
        tr_idx = Windows(D, "train").idx[::3]
        Xtr = np.concatenate([f[t:t + T_IN].T for t in tr_idx])
        Ytr = np.concatenate([f[t + T_IN:t + T_IN + T_OUT].T for t in tr_idx])
        reg = Ridge(alpha=1.0).fit(Xtr, Ytr)
        P = np.stack([reg.predict(f[t:t + T_IN].T).T for t in te.idx])
        write_rows(args, P, Y, None, RY, dict(thr=0.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="pems04")
    ap.add_argument("--model", default="mtstgnn")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--lambda_r", type=float, default=0.3)
    ap.add_argument("--rho", type=float, default=0.6, help="high-risk threshold: speed < rho * free-flow")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("--max_batches", type=int, default=0,
                    help="smoke test: stop each epoch after this many batches (0 = full)")
    ap.add_argument("--tag", default="", help="suffix for output files (e.g. smoke)")
    args = ap.parse_args()
    dev = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available())
                       else ("cpu" if args.device == "auto" else args.device))
    print(f"device: {dev}" + (f" ({torch.cuda.get_device_name(0)})" if dev.type == "cuda" else ""),
          flush=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    data_mod.RHO = args.rho
    D = load(args.data)
    if args.model in ("ha", "linear"):
        return classical(args, D)

    model = build(args.model, D).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    pin = dev.type == "cuda"
    tr = DataLoader(Windows(D, "train"), batch_size=args.batch, shuffle=True, drop_last=True,
                    pin_memory=pin)
    va = DataLoader(Windows(D, "val"), batch_size=64)
    te = DataLoader(Windows(D, "test"), batch_size=64)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    pw = torch.tensor((1 - D["prevalence"]) / D["prevalence"], device=dev)
    mu, sd = D["flow_mean"], D["flow_std"]
    best, best_state, bad, t0, log = 1e9, None, 0, time.time(), []
    for ep in range(args.epochs):
        model.train(); tl = 0; nb = 0
        for bi, (x, y, r, _) in enumerate(tr):
            if args.max_batches and bi >= args.max_batches:
                break
            x, y, r = (t.to(dev, non_blocking=True) for t in (x, y, r))
            f, rk = model(x)
            m = (y > 0).float()
            yn = (y - mu) / sd
            loss = (torch.abs(f - yn) * m).sum() / m.sum()
            if rk is not None:
                loss = loss + args.lambda_r * F.binary_cross_entropy_with_logits(
                    rk, r, pos_weight=pw)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); tl += loss.item(); nb += 1
        sched.step()
        P, Y, *_ = predict(model, va, D)
        vmae = masked_metrics(P, Y)[0]
        log.append(dict(epoch=ep + 1, train_loss=tl / max(nb, 1), val_mae=float(vmae),
                        sec=round(time.time() - t0)))
        print(json.dumps(log[-1]), flush=True)
        if vmae < best - 1e-3:
            best, bad = vmae, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    train_s = round(time.time() - t0)
    model.load_state_dict(best_state)
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    tag = f"{args.data}_{args.model}_s{args.seed}" + (f"_{args.tag}" if args.tag else "")
    torch.save(model.state_dict(), os.path.join(ROOT, "models", tag + ".pt"))
    json.dump(log, open(os.path.join(ROOT, "results", f"log_{tag}.json"), "w"))
    _, _, Rv, RYv, _ = predict(model, va, D)
    thr = best_threshold(Rv, RYv) if Rv is not None else 0.5
    P, Y, R, RY, _ = predict(model, te, D)
    write_rows(args, P, Y, R, RY, dict(thr=thr, params=n_params, train_s=train_s))


if __name__ == "__main__":
    main()
