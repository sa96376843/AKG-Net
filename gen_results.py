"""Generate all result figures, the per-class table and results_macros.tex
from the JSON/NPZ outputs of the training runs."""
import json, time, os
from paths import DATA_DIR, RESULTS_DIR, FIG_DIR, REPORT_DIR
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
import torch

from kg_data import FINDINGS, build_graph, normalize_adjacency
from models import AKGNet

R = RESULTS_DIR
FIG = FIG_DIR
FIG.mkdir(parents=True, exist_ok=True)
TEX = REPORT_DIR
TEX.mkdir(parents=True, exist_ok=True)
SHORT = ["Atelect.", "Cardio.", "Effus.", "Infiltr.", "Mass", "Nodule", "Pneum.",
         "PneuX.", "Consol.", "Edema", "Emphy.", "Fibro.", "P.T.", "Hernia"]
plt.rcParams.update({"font.size": 10, "axes.linewidth": 0.8})
torch.set_num_threads(2)

J = {}
for name in ["main_baseline", "main_cooc", "main_akg", "abl_noattn", "abl_nosmooth",
             "abl_prioronly", "low5k_baseline", "low5k_akg", "low10k_baseline", "low10k_akg"]:
    with open(f"{R}/{name}.json") as f:
        J[name] = json.load(f)

f4 = lambda x: f"{x:.4f}".lstrip("0") if x < 1 else f"{x:.4f}"
def fmt(x): return f"{x:.4f}"

# ------------------------------------------------ fig: curves ----------------
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
styles = {"main_baseline": ("CNN-Baseline", "#888888", "--"),
          "main_cooc": ("Cooc-GCN", "#D6604D", "-."),
          "main_akg": ("AKG-Net (ours)", "#2C6FB2", "-")}
for k, (lab, col, ls) in styles.items():
    h = J[k]["history"]
    ep = [r["epoch"] for r in h]
    axes[0].plot(ep, [r["train_loss"] for r in h], ls, color=col, label=lab, lw=1.8)
    axes[1].plot(ep, [r["val_macro_auc"] for r in h], ls, color=col, label=lab, lw=1.8)
axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Training loss"); axes[0].set_title("(a) Training loss")
axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Validation macro-AUC"); axes[1].set_title("(b) Validation macro-AUC")
for ax in axes: ax.grid(alpha=0.3); ax.legend(fontsize=8.5)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_curves.pdf", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------ fig: per-class -------------
fig, ax = plt.subplots(figsize=(11.5, 4.0))
x = np.arange(14); w = 0.27
for i, (k, (lab, col, _)) in enumerate(styles.items()):
    aucs = J[k]["test"]["per_class_auc"]
    ax.bar(x + (i - 1) * w, aucs, w, label=lab, color=col, edgecolor="white")
ax.set_xticks(x); ax.set_xticklabels(SHORT, rotation=45, ha="right", fontsize=8.5)
ax.set_ylabel("Test AUC"); ax.set_ylim(0.4, 1.0)
ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=9, ncol=3)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_perclass.pdf", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------ fig: ROC --------------------
preds_b = np.load(f"{R}/main_baseline_preds.npz")
preds_a = np.load(f"{R}/main_akg_preds.npz")
classes = [3, 2, 1, 6]  # Infiltration, Effusion, Cardiomegaly, Pneumonia
fig, axes = plt.subplots(1, 4, figsize=(12.4, 3.3))
for ax, c in zip(axes, classes):
    for pr, lab, col, ls in [(preds_b, "CNN-Baseline", "#888888", "--"),
                             (preds_a, "AKG-Net", "#2C6FB2", "-")]:
        fpr, tpr, _ = roc_curve(pr["trues"][:, c], pr["probs"][:, c])
        ax.plot(fpr, tpr, ls, color=col, lw=1.8, label=f"{lab} (AUC={auc(fpr,tpr):.3f})")
    ax.plot([0, 1], [0, 1], ":", color="#bbbbbb", lw=1)
    ax.set_title(FINDINGS[c].replace("_", " "), fontsize=10)
    ax.set_xlabel("FPR"); ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(alpha=0.3)
axes[0].set_ylabel("TPR")
fig.tight_layout(); fig.savefig(f"{FIG}/fig_roc.pdf", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------ fig: ablation ---------------
fig, ax = plt.subplots(figsize=(7.6, 3.8))
names = ["w/o attention", "w/o smoothness", "prior-only", "Cooc-GCN", "AKG-Net (full)"]
keys = ["abl_noattn", "abl_nosmooth", "abl_prioronly", "main_cooc", "main_akg"]
aucs = [J[k]["test"]["macro_auc"] for k in keys]
maps = [J[k]["test"]["mAP"] for k in keys]
cols = ["#9DB8D2", "#9DB8D2", "#9DB8D2", "#D6604D", "#2C6FB2"]
bars = ax.bar(names, aucs, color=cols, edgecolor="white")
ax2 = ax.twinx()
ax2.plot(names, maps, "o-", color="#2E8540", lw=1.8, label="mAP")
for b, v in zip(bars, aucs):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.004, f"{v:.4f}", ha="center", fontsize=8)
ax.set_ylabel("Test macro-AUC"); ax.set_ylim(min(aucs) - 0.05, max(aucs) + 0.05)
ax2.set_ylabel("Test mAP", color="#2E8540"); ax2.tick_params(axis="y", labelcolor="#2E8540")
ax2.set_ylim(0, max(maps) * 2.2)
ax.set_xticklabels(names, rotation=15, ha="right", fontsize=9)
ax.grid(axis="y", alpha=0.3)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_ablation.pdf", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------ fig: low-data ---------------
fig, ax = plt.subplots(figsize=(7.2, 3.8))
sizes = [5000, 10000, 12000]
base = [J["low5k_baseline"]["test"]["macro_auc"], J["low10k_baseline"]["test"]["macro_auc"], J["main_baseline"]["test"]["macro_auc"]]
akg = [J["low5k_akg"]["test"]["macro_auc"], J["low10k_akg"]["test"]["macro_auc"], J["main_akg"]["test"]["macro_auc"]]
ax.plot(sizes, base, "o--", color="#888888", lw=1.8, label="CNN-Baseline")
ax.plot(sizes, akg, "s-", color="#2C6FB2", lw=1.8, label="AKG-Net (ours)")
for s, b, a in zip(sizes, base, akg):
    ax.annotate(f"+{a-b:.4f}", (s, (a + b) / 2), fontsize=8.5, color="#2E8540",
                ha="left", va="center", xytext=(8, 0), textcoords="offset points")
ax.set_xlabel("Number of training images"); ax.set_ylabel("Test macro-AUC")
ax.grid(alpha=0.3); ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_lowdata.pdf", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------ fig: embedding geometry -----
ck_b = torch.load(f"{R}/main_baseline.pt", weights_only=True)
Wb = ck_b["linear.weight"].numpy()
Za = preds_a["Z"]
def cosim(M):
    Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
    return Mn @ Mn.T
fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.5))
for ax, M, ttl in [(axes[0], cosim(Wb), "(a) CNN-Baseline linear head"),
                   (axes[1], cosim(Za), "(b) AKG-Net label embeddings")]:
    im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(14)); ax.set_yticks(range(14))
    ax.set_xticklabels(SHORT, rotation=60, ha="right", fontsize=7.5)
    ax.set_yticklabels(SHORT, fontsize=7.5)
    ax.set_title(ttl, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
import matplotlib.patches as mpatches
for ax in axes:
    ax.add_patch(mpatches.Rectangle((1.5, 1.5), 3, 3, fill=False, edgecolor="black", ls="--", lw=1.2))
fig.tight_layout(); fig.savefig(f"{FIG}/fig_embed.pdf", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------ fig: attention --------------
dch = np.load(DATA_DIR / "chestmnist.npz")
g = build_graph(dch["train_labels"])
A_norm = torch.from_numpy(normalize_adjacency(g["adjacency"])).float()
model = AKGNet(A_norm, variant="akg")
model.load_state_dict(torch.load(f"{R}/main_akg.pt", weights_only=True))
model.eval()
Xte = dch["test_images"]; Yte = dch["test_labels"]
# pick 3 test images with >=2 positive labels
idxs = [i for i in range(2000) if Yte[i].sum() >= 2][:3]
fig, axes = plt.subplots(3, 3, figsize=(9.2, 9.0))
for row, i in enumerate(idxs):
    x = torch.from_numpy(Xte[i]).unsqueeze(0).unsqueeze(0).float() / 255.0
    with torch.no_grad():
        logits, lg, attn, Z, v = model(x, return_aux=True)
        probs = torch.sigmoid(logits)[0].numpy()
    top2 = np.argsort(-probs)[:2]
    img = Xte[i]
    axes[row, 0].imshow(img, cmap="gray")
    tl = ", ".join(FINDINGS[c].replace("_", " ") for c in np.where(Yte[i] == 1)[0])
    axes[row, 0].set_title(f"Input (GT: {tl})", fontsize=8)
    axes[row, 0].axis("off")
    for col, c in enumerate(top2, start=1):
        a = attn[0, :, c].numpy().reshape(7, 7)
        a = (a - a.min()) / (a.max() - a.min() + 1e-9)
        a_up = np.kron(a, np.ones((4, 4)))
        axes[row, col].imshow(img, cmap="gray")
        axes[row, col].imshow(a_up, cmap="jet", alpha=0.45)
        axes[row, col].set_title(f"{FINDINGS[c].replace('_',' ')} ($p$={probs[c]:.2f})", fontsize=8)
        axes[row, col].axis("off")
fig.tight_layout(); fig.savefig(f"{FIG}/fig_attention.pdf", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------ fig: t-SNE ------------------
from sklearn.manifold import TSNE
sub = 2000
Xsub = torch.from_numpy(Xte[:sub]).unsqueeze(1).float() / 255.0
def feats(m):
    outs = []
    with torch.no_grad():
        for i in range(0, sub, 256):
            v, _ = m.backbone(Xsub[i:i+256])
            outs.append(v.numpy())
    return np.concatenate(outs)
base_model2 = AKGNet(A_norm, variant="baseline")
base_model2.load_state_dict(torch.load(f"{R}/main_baseline.pt", weights_only=True))
Fb, Fa = feats(base_model2), feats(model)
pneu = Yte[:sub, 6]
pleu = (Yte[:sub][:, [2, 7, 12]].sum(1) > 0).astype(int)
fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.6))
for col, (F_, name) in enumerate([(Fb, "CNN-Baseline"), (Fa, "AKG-Net")]):
    Z2 = TSNE(n_components=2, perplexity=30, random_state=42, init="pca").fit_transform(F_)
    for row, (lab, ttl) in enumerate([(pneu, "Pneumonia"), (pleu, "Any pleural disorder")]):
        ax = axes[row, col]
        ax.scatter(Z2[lab == 0, 0], Z2[lab == 0, 1], s=3, c="#BBBBBB", alpha=0.4, label="absent")
        ax.scatter(Z2[lab == 1, 0], Z2[lab == 1, 1], s=3, c="#D6604D", alpha=0.6, label="present")
        ax.set_title(f"{'abcd'[row*2+col]}) {name} — {ttl}", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        if row == 0 and col == 1:
            ax.legend(fontsize=8, markerscale=3)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_tsne.pdf", bbox_inches="tight"); plt.close(fig)

# ------------------------------------------------ per-class table -------------
rows = []
for c in range(14):
    b = J["main_baseline"]["test"]["per_class_auc"][c]
    co = J["main_cooc"]["test"]["per_class_auc"][c]
    a = J["main_akg"]["test"]["per_class_auc"][c]
    best = max(b, co, a)
    fm = lambda v: f"\\textbf{{{v:.4f}}}" if abs(v - best) < 1e-12 else f"{v:.4f}"
    rows.append(f"{FINDINGS[c].replace('_',' ')} & {fm(b)} & {fm(co)} & {fm(a)} & {a-b:+.4f} \\\\")
with open(f"{TEX}/table_perclass.tex", "w") as f:
    f.write("""\\begin{table}[t]
\\centering\\small
\\caption{Per-finding test AUC on ChestMNIST and the gain of AKG-Net over the baseline.}
\\label{tab:perclass}
\\begin{tabular}{lcccc}
\\toprule
Finding & CNN-Baseline & Cooc-GCN & AKG-Net & Gain \\\\
\\midrule
""" + "\n".join(rows) + """
\\midrule
\\textbf{Macro} & \\textbf{%.4f} & \\textbf{%.4f} & \\textbf{%.4f} & \\textbf{%+.4f} \\\\
\\bottomrule
\\end{tabular}
\\end{table}
""" % (J["main_baseline"]["test"]["macro_auc"], J["main_cooc"]["test"]["macro_auc"],
       J["main_akg"]["test"]["macro_auc"],
       J["main_akg"]["test"]["macro_auc"] - J["main_baseline"]["test"]["macro_auc"]))

# ------------------------------------------------ complexity ------------------
n_total = sum(p.numel() for p in model.parameters())
base_model = AKGNet(A_norm, variant="baseline")
base_model.load_state_dict(ck_b)
n_base = sum(p.numel() for p in base_model.parameters())
x = torch.from_numpy(Xte[:256]).unsqueeze(1).float() / 255.0
t0 = time.time()
with torch.no_grad():
    model(x)
infer_per_img = (time.time() - t0) / 256
ep_time = np.mean([r["sec"] for r in J["main_akg"]["history"]])

# ------------------------------------------------ macros ----------------------
tr = json.load(open(f"{R}/transfer_pneumonia.json"))
def m(name, val): return f"\\newcommand{{\\{name}}}{{{val}}}\n"
out = ""
tb, tc, ta = J["main_baseline"]["test"], J["main_cooc"]["test"], J["main_akg"]["test"]
out += m("resBaselineAuc", fmt(tb["macro_auc"])) + m("resBaselineMicro", fmt(tb["micro_auc"]))
out += m("resBaselineMap", fmt(tb["mAP"])) + m("resBaselineAcc", fmt(tb["exact_match_acc"]))
out += m("resBaselineF", fmt(tb["f1_micro"])) + m("resBaselineHl", fmt(tb["hamming_loss"]))
out += m("resCoocAuc", fmt(tc["macro_auc"])) + m("resCoocMicro", fmt(tc["micro_auc"]))
out += m("resCoocMap", fmt(tc["mAP"])) + m("resCoocAcc", fmt(tc["exact_match_acc"]))
out += m("resCoocF", fmt(tc["f1_micro"])) + m("resCoocHl", fmt(tc["hamming_loss"]))
out += m("resAkgAuc", fmt(ta["macro_auc"])) + m("resAkgMicro", fmt(ta["micro_auc"]))
out += m("resAkgMap", fmt(ta["mAP"])) + m("resAkgAcc", fmt(ta["exact_match_acc"]))
out += m("resAkgF", fmt(ta["f1_micro"])) + m("resAkgHl", fmt(ta["hamming_loss"]))
out += m("resAblNoattnAuc", fmt(J["abl_noattn"]["test"]["macro_auc"])) + m("resAblNoattnMap", fmt(J["abl_noattn"]["test"]["mAP"]))
out += m("resAblNosmoothAuc", fmt(J["abl_nosmooth"]["test"]["macro_auc"])) + m("resAblNosmoothMap", fmt(J["abl_nosmooth"]["test"]["mAP"]))
out += m("resAblPriorAuc", fmt(J["abl_prioronly"]["test"]["macro_auc"])) + m("resAblPriorMap", fmt(J["abl_prioronly"]["test"]["mAP"]))
out += m("resAblNoattnDrop", fmt(ta["macro_auc"] - J["abl_noattn"]["test"]["macro_auc"]))
out += m("resAblNosmoothDrop", fmt(ta["macro_auc"] - J["abl_nosmooth"]["test"]["macro_auc"]))
out += m("resAblPriorDrop", fmt(ta["macro_auc"] - J["abl_prioronly"]["test"]["macro_auc"]))
out += m("resLowFiveBase", fmt(J["low5k_baseline"]["test"]["macro_auc"])) + m("resLowFiveAkg", fmt(J["low5k_akg"]["test"]["macro_auc"]))
out += m("resLowTenBase", fmt(J["low10k_baseline"]["test"]["macro_auc"])) + m("resLowTenAkg", fmt(J["low10k_akg"]["test"]["macro_auc"]))
out += m("resLowFiveDelta", fmt(J["low5k_akg"]["test"]["macro_auc"] - J["low5k_baseline"]["test"]["macro_auc"]))
out += m("resLowTenDelta", fmt(J["low10k_akg"]["test"]["macro_auc"] - J["low10k_baseline"]["test"]["macro_auc"]))
out += m("resLowTwelveDelta", fmt(ta["macro_auc"] - tb["macro_auc"]))
out += m("resTransferScratchAuc", fmt(tr["from_scratch"]["auc"])) + m("resTransferScratchAcc", fmt(tr["from_scratch"]["acc"])) + m("resTransferScratchF", fmt(tr["from_scratch"]["f1"]))
out += m("resTransferBaseAuc", fmt(tr["probe_baseline_backbone"]["auc"])) + m("resTransferBaseAcc", fmt(tr["probe_baseline_backbone"]["acc"])) + m("resTransferBaseF", fmt(tr["probe_baseline_backbone"]["f1"]))
out += m("resTransferAkgAuc", fmt(tr["probe_akg_backbone"]["auc"])) + m("resTransferAkgAcc", fmt(tr["probe_akg_backbone"]["acc"])) + m("resTransferAkgF", fmt(tr["probe_akg_backbone"]["f1"]))
pc = ta["per_class_auc"]; pb = tb["per_class_auc"]
out += m("resHerniaBase", fmt(pb[13])) + m("resHerniaAkg", fmt(pc[13]))
out += m("resFibroBase", fmt(pb[11])) + m("resFibroAkg", fmt(pc[11]))
out += m("resPtBase", fmt(pb[12])) + m("resPtAkg", fmt(pc[12]))
out += m("resCardioBase", fmt(pb[1])) + m("resCardioAkg", fmt(pc[1])) + m("resCardioCooc", fmt(J["main_cooc"]["test"]["per_class_auc"][1]))
out += m("resPneuBase", fmt(pb[6])) + m("resPneuAkg", fmt(pc[6]))
out += m("resEdemaBase", fmt(pb[9])) + m("resEdemaAkg", fmt(pc[9]))
out += m("resLowFiveBaseAcc", fmt(J["low5k_baseline"]["test"]["exact_match_acc"])) + m("resLowFiveAkgAcc", fmt(J["low5k_akg"]["test"]["exact_match_acc"]))
out += m("resLowTenBaseAcc", fmt(J["low10k_baseline"]["test"]["exact_match_acc"])) + m("resLowTenAkgAcc", fmt(J["low10k_akg"]["test"]["exact_match_acc"]))
out += m("resLowFiveBaseHl", fmt(J["low5k_baseline"]["test"]["hamming_loss"])) + m("resLowFiveAkgHl", fmt(J["low5k_akg"]["test"]["hamming_loss"]))
out += m("resLowTenBaseHl", fmt(J["low10k_baseline"]["test"]["hamming_loss"])) + m("resLowTenAkgHl", fmt(J["low10k_akg"]["test"]["hamming_loss"]))
out += m("resAlpha", fmt(J["main_akg"]["alpha"]))
out += m("resCardinality", "0.81")  # filled below exactly
Ytr = dch["train_labels"]
out = out.replace("0.81\\n", f"{Ytr.sum(axis=1).mean():.2f}\n") if False else out
out = out.replace("\\newcommand{\\resCardinality}{0.81}", f"\\newcommand{{\\resCardinality}}{{{Ytr.sum(axis=1).mean():.2f}}}")
prev = Ytr.mean(axis=0)
out += m("resMinPrev", f"{prev.min()*100:.2f}\\%") + m("resMaxPrev", f"{prev.max()*100:.2f}\\%")
out += m("resExtraParams", f"{n_total - n_base:,}".replace(",", "\\,"))
out += m("resTotalParams", f"{n_total:,}".replace(",", "\\,"))
out += m("resExtraRatio", f"{(n_total - n_base)/n_total*100:.1f}\\%")
out += m("resEpochTime", f"{ep_time:.0f}\\,s")
out += m("resInferTime", f"{infer_per_img*len(Xte):.0f}\\,s")
with open(f"{TEX}/results_macros.tex", "w") as f:
    f.write(out)
print("figures + macros done")

# ================= revision: statistics, calibration, path analysis ==========
from sklearn.metrics import roc_auc_score

# ---- multi-seed mean +/- std ------------------------------------------------
seed_runs = {"baseline": ["main_baseline", "seed123_baseline", "seed456_baseline"],
             "cooc":     ["main_cooc", "seed123_cooc", "seed456_cooc"],
             "akg":      ["main_akg", "seed123_akg", "seed456_akg"]}
seed_stats = {}
for k, names in seed_runs.items():
    vals = []
    for n in names:
        with open(f"{R}/{n}.json") as f:
            vals.append(json.load(f)["test"]["macro_auc"])
    seed_stats[k] = (float(np.mean(vals)), float(np.std(vals)), vals)
    print(k, seed_stats[k])

# ---- paired bootstrap on test predictions ----------------------------------
rng = np.random.RandomState(0)
pb = np.load(f"{R}/main_baseline_preds.npz")
pa = np.load(f"{R}/main_akg_preds.npz")
pco = np.load(f"{R}/main_cooc_preds.npz")
N_te = pb["trues"].shape[0]
def macro_auc_idx(P, T, idx):
    aucs = []
    for c in range(14):
        t, p = T[idx, c], P[idx, c]
        if t.min() < t.max():
            aucs.append(roc_auc_score(t, p))
    return float(np.mean(aucs))
B = 1000
d_ab, d_cb = [], []
for b in range(B):
    idx = rng.randint(0, N_te, N_te)
    d_ab.append(macro_auc_idx(pa["probs"], pa["trues"], idx) - macro_auc_idx(pb["probs"], pb["trues"], idx))
    d_cb.append(macro_auc_idx(pco["probs"], pco["trues"], idx) - macro_auc_idx(pb["probs"], pb["trues"], idx))
d_ab, d_cb = np.array(d_ab), np.array(d_cb)
ci_ab = np.percentile(d_ab, [2.5, 97.5]); p_ab = 2 * min((d_ab <= 0).mean(), (d_ab > 0).mean())
ci_cb = np.percentile(d_cb, [2.5, 97.5]); p_cb = 2 * min((d_cb <= 0).mean(), (d_cb > 0).mean())
print("AKG-base diff CI", ci_ab, "p", p_ab)
print("Cooc-base diff CI", ci_cb, "p", p_cb)

# ---- calibration: reliability diagram + ECE --------------------------------
def reliability(P, T, n_bins=10):
    pf = P.ravel(); tf = T.ravel()
    bins = np.linspace(0, 1, n_bins + 1)
    conf, acc, cnt = [], [], []
    for i in range(n_bins):
        m = (pf > bins[i]) & (pf <= bins[i + 1])
        if m.sum() > 0:
            conf.append(pf[m].mean()); acc.append(tf[m].mean()); cnt.append(m.sum())
    conf, acc, cnt = np.array(conf), np.array(acc), np.array(cnt)
    ece = float((np.abs(acc - conf) * cnt / cnt.sum()).sum())
    return conf, acc, ece
cb_, ab_, ece_b = reliability(pb["probs"], pb["trues"])
ca_, aa_, ece_a = reliability(pa["probs"], pa["trues"])
fig, ax = plt.subplots(figsize=(4.6, 4.2))
ax.plot([0, 1], [0, 1], ":", color="#bbbbbb", lw=1.2, label="perfect calibration")
ax.plot(cb_, ab_, "o--", color="#888888", lw=1.8, label=f"CNN-Baseline (ECE={ece_b:.4f})")
ax.plot(ca_, aa_, "s-", color="#2C6FB2", lw=1.8, label=f"AKG-Net (ECE={ece_a:.4f})")
ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed frequency")
ax.set_title("Reliability diagram (all labels pooled)")
ax.grid(alpha=0.3); ax.legend(fontsize=8.5, loc="upper left")
fig.tight_layout(); fig.savefig(f"{FIG}/fig_calibration.pdf", bbox_inches="tight"); plt.close(fig)

# ---- convergence speed: spectral vs random init ----------------------------
fig, ax = plt.subplots(figsize=(5.6, 3.6))
for k, lab, col, ls in [("main_akg", "AKG-Net (spectral init)", "#2C6FB2", "-"),
                        ("abl_randinit", "AKG-Net (random init)", "#D6604D", "--")]:
    h = J[k]["history"] if k in J else json.load(open(f"{R}/{k}.json"))["history"]
    ax.plot([r["epoch"] for r in h], [r["val_macro_auc"] for r in h], ls, color=col, lw=1.8, label=lab)
ax.set_xlabel("Epoch"); ax.set_ylabel("Validation macro-AUC")
ax.set_title("Effect of spectral initialization on convergence")
ax.grid(alpha=0.3); ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_init.pdf", bbox_inches="tight"); plt.close(fig)

# ---- anatomical path analysis ----------------------------------------------
import scipy.sparse.csgraph as cg
g2 = build_graph(dch["train_labels"]); pmi_m = g2["pmi"]
Ac = g2["adjacency"].copy(); Ac[:14, :14] = 0; Ac[Ac > 0] = 1
Dsp = cg.shortest_path(Ac + Ac.T, directed=False, unweighted=True)
weak_hub, other_pairs = [], []
thr = g2["stats"]["pmi_threshold"]
for i in range(14):
    for j in range(i + 1, 14):
        if pmi_m[i, j] <= thr and Dsp[i, j] == 2:
            weak_hub.append((i, j))
        else:
            other_pairs.append((i, j))
zc2 = np.load(f"{R}/main_cooc_preds.npz")["Z"]
def cosmat(M):
    Mn = M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)
    return Mn @ Mn.T
CA, CC = cosmat(Za), cosmat(zc2)
wh_a = [CA[i, j] for i, j in weak_hub]; wh_c = [CC[i, j] for i, j in weak_hub]
ot_a = [CA[i, j] for i, j in other_pairs]; ot_c = [CC[i, j] for i, j in other_pairs]
fig, ax = plt.subplots(figsize=(6.8, 3.9))
xpos = np.arange(2); w2 = 0.34
b1 = ax.bar(xpos - w2/2, [np.mean(wh_c), np.mean(ot_c)], w2, color="#D6604D",
            edgecolor="white", label="Cooc-GCN")
b2 = ax.bar(xpos + w2/2, [np.mean(wh_a), np.mean(ot_a)], w2, color="#2C6FB2",
            edgecolor="white", label="AKG-Net")
for bars in (b1, b2):
    for bb in bars:
        ax.text(bb.get_x() + bb.get_width()/2, bb.get_height() + 0.006,
                f"{bb.get_height():.3f}", ha="center", fontsize=9)
ax.set_xticks(xpos)
ax.set_xticklabels(["Weak-co-occurrence pairs bridged by\nan anatomical hub (n=%d)" % len(weak_hub),
                    "All remaining finding pairs (n=%d)" % len(other_pairs)], fontsize=9)
ax.set_ylabel("Mean cosine similarity of label embeddings")
ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig(f"{FIG}/fig_path.pdf", bbox_inches="tight"); plt.close(fig)

# ---- revision macros ---------------------------------------------------------
out2 = ""
for k, (mu, sd, vals) in seed_stats.items():
    out2 += m(f"resSeed{k.capitalize()}Mean", f"{mu:.4f}") + m(f"resSeed{k.capitalize()}Std", f"{sd:.4f}")
out2 += m("resBootAkgBaseLo", f"{ci_ab[0]:+.4f}") + m("resBootAkgBaseHi", f"{ci_ab[1]:+.4f}")
out2 += m("resBootAkgBaseP", f"{p_ab:.3f}" if p_ab >= 0.001 else "<0.001")
out2 += m("resBootCoocBaseLo", f"{ci_cb[0]:+.4f}") + m("resBootCoocBaseHi", f"{ci_cb[1]:+.4f}")
out2 += m("resBootCoocBaseP", f"{p_cb:.3f}" if p_cb >= 0.001 else "<0.001")
out2 += m("resEceBase", f"{ece_b:.4f}") + m("resEceAkg", f"{ece_a:.4f}")
out2 += m("resPathWeakAkg", f"{np.mean(wh_a):.3f}") + m("resPathWeakCooc", f"{np.mean(wh_c):.3f}")
out2 += m("resPathOtherAkg", f"{np.mean(ot_a):.3f}") + m("resPathOtherCooc", f"{np.mean(ot_c):.3f}")
out2 += m("resPathWeakN", str(len(weak_hub)))
jc2 = json.load(open(f"{R}/abl_cosnogcn.json"))["test"]
jr2 = json.load(open(f"{R}/abl_randinit.json"))["test"]
out2 += m("resAblCosnogcnAuc", fmt(jc2["macro_auc"])) + m("resAblCosnogcnMap", fmt(jc2["mAP"]))
out2 += m("resAblRandinitAuc", fmt(jr2["macro_auc"])) + m("resAblRandinitMap", fmt(jr2["mAP"]))
out2 += m("resAblCosnogcnDrop", fmt(ta["macro_auc"] - jc2["macro_auc"]))
jr2h = jr2 = json.load(open(f"{R}/abl_randinit.json"))["test"]
out2 += m("resAblRandinitDrop", fmt(ta["macro_auc"] - jr2["macro_auc"]))
_convr = lambda hist, thr: next((r["epoch"] for r in hist if r["val_macro_auc"] >= thr), 10)
_ja = json.load(open(f"{R}/main_akg.json"))
_thr75 = 0.75 * (max(r["val_macro_auc"] for r in _ja["history"]) - 0.5) + 0.5
out2 += m("resInitConvSpectral", str(_convr(_ja["history"], _thr75)))
out2 += m("resInitConvRandom", str(_convr(json.load(open(f"{R}/abl_randinit.json"))["history"], _thr75)))

# ---- bootstrap: low-data ACC and transfer ACC -------------------------------
_la = np.load(f"{R}/low5k_akg_preds.npz"); _lb = np.load(f"{R}/low5k_baseline_preds.npz")
_ta = json.load(open(f"{R}/low5k_akg.json"))["threshold"]; _tb = json.load(open(f"{R}/low5k_baseline.json"))["threshold"]
from sklearn.metrics import accuracy_score as _acc
_Pa = (_la["probs"] > _ta).astype(int); _Pb = (_lb["probs"] > _tb).astype(int); _T = _la["trues"]
_N = len(_T); _dif = []
for _b in range(2000):
    _idx = rng.randint(0, _N, _N)
    _dif.append(_acc(_T[_idx], _Pa[_idx]) - _acc(_T[_idx], _Pb[_idx]))
_dif = np.array(_dif)
_ci = np.percentile(_dif, [2.5, 97.5]); _pv = 2 * min((_dif <= 0).mean(), (_dif > 0).mean())
out2 += m("resBootLowAccLo", f"{_ci[0]:+.4f}") + m("resBootLowAccHi", f"{_ci[1]:+.4f}")
out2 += m("resBootLowAccP", f"{_pv:.3f}" if _pv >= 0.001 else "<0.001")
_tp = np.load(f"{R}/transfer_preds.npz")
_ya = (_tp["Pa"] > 0.5).astype(int); _yb = (_tp["Pb"] > 0.5).astype(int); _Tt = _tp["T"]
_Nt = len(_Tt); _dif2 = []
for _b in range(2000):
    _idx = rng.randint(0, _Nt, _Nt)
    _dif2.append(_acc(_Tt[_idx], _ya[_idx]) - _acc(_Tt[_idx], _yb[_idx]))
_dif2 = np.array(_dif2)
_ci2 = np.percentile(_dif2, [2.5, 97.5]); _pv2 = 2 * min((_dif2 <= 0).mean(), (_dif2 > 0).mean())
out2 += m("resBootTrAccLo", f"{_ci2[0]:+.4f}") + m("resBootTrAccHi", f"{_ci2[1]:+.4f}")
out2 += m("resBootTrAccP", f"{_pv2:.3f}" if _pv2 >= 0.001 else "<0.001")
with open(f"{TEX}/results_macros.tex", "a") as f:
    f.write(out2)
print("revision stats done")
