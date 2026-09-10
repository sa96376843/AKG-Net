"""Transfer experiment: ChestMNIST-pretrained backbones -> PneumoniaMNIST (binary).
Compares (i) linear probe on frozen baseline backbone, (ii) linear probe on frozen
AKG-Net backbone, (iii) from-scratch CNN. Real Kermany et al. pediatric CXR data."""
import json
from paths import DATA_DIR, RESULTS_DIR
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score

from kg_data import build_graph, normalize_adjacency
from models import AKGNet

torch.set_num_threads(2)
torch.manual_seed(42); np.random.seed(42)
D = np.load(DATA_DIR / "pneumoniamnist.npz")


def loader(X, Y, bs, sh):
    X = torch.from_numpy(X).unsqueeze(1).float() / 255.0
    Y = torch.from_numpy(Y.astype(np.float32)).view(-1, 1)
    return DataLoader(TensorDataset(X, Y), batch_size=bs, shuffle=sh)


tr = loader(D["train_images"], D["train_labels"], 128, True)
va = loader(D["val_images"], D["val_labels"], 256, False)
te = loader(D["test_images"], D["test_labels"], 256, False)


def metrics(model, head, ld):
    model.eval(); head.eval()
    P, T = [], []
    with torch.no_grad():
        for x, y in ld:
            v, _ = model.backbone(x)
            p = torch.sigmoid(head(v))
            P.append(p.numpy().ravel()); T.append(y.numpy().ravel())
    P = np.concatenate(P); T = np.concatenate(T)
    pred = (P > 0.5).astype(int)
    return {"auc": float(roc_auc_score(T, P)),
            "acc": float(accuracy_score(T, pred)),
            "f1": float(f1_score(T, pred))}, P, T


def probe(ckpt, adj_mode, epochs=10, freeze=True):
    dch = np.load(DATA_DIR / "chestmnist.npz")
    g = build_graph(dch["train_labels"])
    A = g["adjacency"] if adj_mode == "full" else np.zeros_like(g["adjacency"])
    A_norm = torch.from_numpy(normalize_adjacency(A)).float()
    model = AKGNet(A_norm, variant="akg")
    model.load_state_dict(torch.load(ckpt, weights_only=True))
    if freeze:
        for p in model.backbone.parameters():
            p.requires_grad = False
    head = nn.Linear(128, 1)
    opt = torch.optim.Adam(filter(lambda p: p.requires_grad,
                                  list(model.parameters()) + list(head.parameters())), lr=1e-3)
    bce = nn.BCEWithLogitsLoss()
    best = {"auc": -1}
    for ep in range(epochs):
        model.train() if not freeze else model.eval()
        head.train()
        for x, y in tr:
            opt.zero_grad()
            v, _ = model.backbone(x)
            loss = bce(head(v), y)
            loss.backward(); opt.step()
        m, _, _ = metrics(model, head, va)
        if m["auc"] > best["auc"]:
            best = {**m, "head": {k: v.clone() for k, v in head.state_dict().items()}}
    head.load_state_dict(best["head"])
    m, P, T = metrics(model, head, te)
    return m, P, T


RESULTS_DIR.mkdir(parents=True, exist_ok=True)
out = {}
mb, Pb_, Tb_ = probe(RESULTS_DIR / "main_baseline.pt", "none")
ma, Pa_, Ta_ = probe(RESULTS_DIR / "main_akg.pt", "full")
out["probe_baseline_backbone"] = mb
out["probe_akg_backbone"] = ma
np.savez(RESULTS_DIR / "transfer_preds.npz", Pb=Pb_, Pa=Pa_, T=Tb_)

# from-scratch reference (same backbone + linear head, trained only on PneumoniaMNIST)
g = build_graph(np.zeros((10, 14)))
A_norm = torch.from_numpy(normalize_adjacency(g["adjacency"])).float()
model = AKGNet(A_norm, variant="baseline")
head = nn.Linear(128, 1)
opt = torch.optim.Adam(list(model.parameters()) + list(head.parameters()), lr=1e-3)
bce = nn.BCEWithLogitsLoss()
best = {"auc": -1}
for ep in range(6):
    model.train(); head.train()
    for x, y in tr:
        opt.zero_grad()
        v, _ = model.backbone(x)
        loss = bce(head(v), y)
        loss.backward(); opt.step()
    m, _, _ = metrics(model, head, va)
    if m["auc"] > best["auc"]:
        best = {**m, "state": ({k: v.clone() for k, v in model.state_dict().items()},
                               {k: v.clone() for k, v in head.state_dict().items()})}
model.load_state_dict(best["state"][0]); head.load_state_dict(best["state"][1])
ms, _, _ = metrics(model, head, te)
out["from_scratch"] = ms

out["dataset"] = {"train": int(len(D["train_images"])), "val": int(len(D["val_images"])),
                  "test": int(len(D["test_images"]))}
with open(RESULTS_DIR / "transfer_pneumonia.json", "w") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
