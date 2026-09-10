"""Train / evaluate AKG-Net and its variants on ChestMNIST (real NIH ChestX-ray14
derived benchmark). Saves JSON metrics, checkpoints and test predictions."""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (roc_auc_score, average_precision_score,
                             accuracy_score, f1_score, hamming_loss)

from paths import DATA_DIR
from kg_data import build_graph, normalize_adjacency
from models import AKGNet, N_FINDINGS

DATA = DATA_DIR / "chestmnist.npz"
DEVICE = "cpu"


def get_data(subset, seed=42):
    d = np.load(DATA)
    Xtr = d["train_images"]; Ytr = d["train_labels"].astype(np.float32)
    rng = np.random.RandomState(seed)
    if subset and subset < len(Xtr):
        idx = rng.choice(len(Xtr), subset, replace=False)
        Xtr, Ytr = Xtr[idx], Ytr[idx]
    return (Xtr, Ytr, d["val_images"], d["val_labels"].astype(np.float32),
            d["test_images"], d["test_labels"].astype(np.float32))


def make_loader(X, Y, batch, shuffle, augment):
    X = torch.from_numpy(X).unsqueeze(1).float() / 255.0
    Y = torch.from_numpy(Y)
    ds = TensorDataset(X, Y)
    return DataLoader(ds, batch_size=batch, shuffle=shuffle,
                      num_workers=0, drop_last=shuffle)


def evaluate(model, loader, max_samples=None):
    model.eval()
    probs, trues, seen = [], [], 0
    with torch.no_grad():
        for x, y in loader:
            p = torch.sigmoid(model(x))
            probs.append(p.numpy()); trues.append(y.numpy())
            seen += len(x)
            if max_samples and seen >= max_samples:
                break
    P = np.concatenate(probs); T = np.concatenate(trues)
    aucs = []
    for c in range(N_FINDINGS):
        if T[:, c].min() < T[:, c].max():
            aucs.append(roc_auc_score(T[:, c], P[:, c]))
        else:
            aucs.append(float("nan"))
    pred = (P > 0.5).astype(int)
    return {
        "per_class_auc": aucs,
        "macro_auc": float(np.nanmean(aucs)),
        "micro_auc": float(roc_auc_score(T, P, average="micro")),
        "mAP": float(average_precision_score(T, P, average="macro")),
        "exact_match_acc": float(accuracy_score(T, pred)),
        "hamming_loss": float(hamming_loss(T, pred)),
        "f1_micro": float(f1_score(T, pred, average="micro", zero_division=0)),
        "f1_macro": float(f1_score(T, pred, average="macro", zero_division=0)),
    }, P, T


def main():
    global DATA
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA), help="ChestMNIST NPZ file")
    ap.add_argument("--variant", default="akg")
    ap.add_argument("--adj", default="full", choices=["full", "prior", "cooc", "none"])
    ap.add_argument("--subset", type=int, default=20000)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lambda-graph", type=float, default=0.05)
    ap.add_argument("--rand-init", action="store_true",
                    help="disable Laplacian spectral init; use random embeddings")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    DATA = args.data

    torch.set_num_threads(2)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    Xtr, Ytr, Xva, Yva, Xte, Yte = get_data(args.subset, args.seed)

    # ---------------- adjacency ----------------
    g = build_graph(Ytr)
    A_full = g["adjacency"].copy()
    if args.adj == "prior":           # curated relations only
        A = A_full.copy()
        C = g["pmi"].clip(0)
        mask = np.zeros_like(A); Cm = (C > g["stats"]["pmi_threshold"])
        A[:14, :14][Cm] = 0.0          # remove co-occurrence edges among labels
    elif args.adj == "cooc":           # data-driven graph only
        A = np.zeros_like(A_full)
        C = g["pmi"].clip(0)
        A[:14, :14] = np.where(C > g["stats"]["pmi_threshold"], C, 0.0)
    elif args.adj == "none":
        A = np.zeros_like(A_full)
    else:
        A = A_full
    A_norm = torch.from_numpy(normalize_adjacency(A)).float()

    # ---- graph-spectral initialization of node embeddings (Laplacian eigenmaps) ----
    L_sym = np.eye(A_norm.shape[0]) - A_norm.numpy()
    _, evecs = np.linalg.eigh(L_sym)
    U = evecs[:, 1:]                                  # drop trivial eigenvector (26 x 25)
    rng = np.random.RandomState(args.seed)
    Rm = rng.randn(U.shape[1], 128) / np.sqrt(U.shape[1])
    E0 = U @ Rm
    E0 = E0 / (np.linalg.norm(E0, axis=1, keepdims=True) + 1e-9) * 0.5
    init = torch.from_numpy(E0).float()
    if args.rand_init:
        init = torch.randn(init.shape[0], init.shape[1]) * 0.02

    model = AKGNet(A_norm, variant=args.variant, init=init).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    bce = nn.BCEWithLogitsLoss()

    tr_loader = make_loader(Xtr, Ytr, args.batch, True, True)
    va_loader = make_loader(Xva, Yva, 256, False, False)
    te_loader = make_loader(Xte, Yte, 256, False, False)

    hist, best = [], {"val_macro_auc": -1.0}
    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.time(); tot, nb = 0.0, 0
        for x, y in tr_loader:
            opt.zero_grad()
            if args.variant == "baseline":
                logits = model(x); loss = bce(logits, y)
            elif args.variant == "cosnogcn":
                logits = model(x); loss = bce(logits, y)  # no graph, no aux/smoothness
            else:
                logits, lg, _, _, _ = model(x, return_aux=True)
                loss = bce(logits, y) + 0.3 * bce(lg, y)
                loss = loss + args.lambda_graph * model.graph_smoothness()
            loss.backward(); opt.step()
            tot += loss.item(); nb += 1
        sched.step()
        vm, _, _ = evaluate(model, va_loader, max_samples=2000)
        rec = {"epoch": ep, "train_loss": tot / nb,
               "val_macro_auc": vm["macro_auc"], "sec": round(time.time() - t0, 1)}
        hist.append(rec)
        print(json.dumps(rec), flush=True)
        if vm["macro_auc"] > best["val_macro_auc"]:
            best = {"val_macro_auc": vm["macro_auc"], "epoch": ep,
                    "state": {k: v.clone() for k, v in model.state_dict().items()}}

    model.load_state_dict(best["state"])
    # tune a single decision threshold on the validation set (max micro-F1)
    _, Pv, Tv = evaluate(model, va_loader)
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.05, 0.95, 0.01):
        f1v = f1_score(Tv, (Pv > t).astype(int), average="micro", zero_division=0)
        if f1v > best_f1:
            best_f1, best_t = f1v, t
    vm, Pv, Tv = evaluate(model, va_loader, max_samples=None)
    tm, Pt, Tt = evaluate(model, te_loader)
    pred_t = (Pt > best_t).astype(int)
    tm["threshold"] = float(best_t)
    tm["exact_match_acc"] = float(accuracy_score(Tt, pred_t))
    tm["hamming_loss"] = float(hamming_loss(Tt, pred_t))
    tm["f1_micro"] = float(f1_score(Tt, pred_t, average="micro", zero_division=0))
    tm["f1_macro"] = float(f1_score(Tt, pred_t, average="macro", zero_division=0))
    with torch.no_grad():
        Z = model.knowledge().numpy()
        alpha = torch.sigmoid(model.alpha).item() if hasattr(model, "alpha") else None

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    torch.save(best["state"], args.out + ".pt")
    np.savez_compressed(args.out + "_preds.npz", probs=Pt, trues=Tt, Z=Z)
    out = {
        "variant": args.variant, "adj": args.adj, "subset": args.subset,
        "epochs": args.epochs, "lr": args.lr, "batch": args.batch,
        "lambda_graph": args.lambda_graph, "seed": args.seed,
        "best_epoch": best["epoch"], "best_val_macro_auc": best["val_macro_auc"],
        "alpha": alpha, "history": hist,
        "val": {k: v for k, v in vm.items()},
        "threshold": float(best_t), "val_micro_f1_at_threshold": float(best_f1),
        "test": {k: v for k, v in tm.items()},
        "graph_stats": g["stats"],
    }
    with open(args.out + ".json", "w") as f:
        json.dump(out, f, indent=2)
    print("TEST", json.dumps({k: tm[k] for k in
          ["macro_auc", "micro_auc", "mAP", "exact_match_acc", "f1_micro", "f1_macro"]}))


if __name__ == "__main__":
    main()
